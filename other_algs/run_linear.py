import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
import torch

from tqdm import tqdm
from datetime import datetime
import time, json, warnings, inspect, pickle

from lord_proxy import lord, utilities
import embedding.utils as utils


class FFBP(torch.nn.Module):
    def __init__(self, layer_sizes, device, dtype, activation=torch.nn.ReLU):
        """
        layer_sizes: e.g. [100, 3]
        """
        super().__init__()

        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(layer_sizes[i], layer_sizes[i+1], device=device, dtype=dtype)
            for i in range(len(layer_sizes) - 1)
        )

        self.activation = activation()

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)   # no activation for the last layer


class MyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X.to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def run_cross_validate(data_path, config_path, base_dir, cv_folds=10):
    # load configuration
    with open(config_path, "r") as cf:
        config = json.load(cf)

    # prepare arguments to train network
    config["device"] = torch.device(config["device"])
    config["dtype"] = utils.get_object(config["dtype"])
    config["optimizer_class"] = utils.get_object(config["optimizer_class"])
    config["loss_func_class"] = utils.get_object(config["loss_func_class"])
    
    if "cuda" in config["device"].type and not torch.cuda.is_available():
        warnings.warn("'cuda' is not available, use 'cpu' instead")
        config["device"] = torch.device("cpu")

    # Collect all arguments which allows for repeating the exact same function call
    locals_ = locals()
    arguments = {param: locals_[param] for param in inspect.signature(run_cross_validate).parameters}
    arguments.update(config)
    arguments["device"] = config["device"].type
    arguments["dtype"] = str(config["dtype"])
    arguments["optimizer_class"] = f'{config["optimizer_class"].__module__}.{config["optimizer_class"].__name__}'
    arguments["loss_func_class"] = f'{config["loss_func_class"].__module__}.{config["loss_func_class"].__name__}'

    data = pd.read_csv(data_path, dtype='string')   #  Java LORD needs all data as string

    # Split features and target
    target_column = data.columns[-1]
    X = data.drop(columns=[target_column])
    X = pd.get_dummies(X, dtype=int)   # convert categorical features to one-hot encoding, keep numerical features as the original
    y = data[target_column]
    classes = y.unique()
    n_classes = len(classes)
    n_inputs = X.shape[1]
    y = LabelEncoder().fit_transform(y) # encode labels to 0, 1, 2, etc.

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config['seed'])

    # for result
    runtimes = []
    accuracies = []
    f1s = []
    losses = []
    results = {"runtimes": runtimes, 
                "accuracies": accuracies,
                "f1s": f1s,
                "losses": losses,}
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        output_dir = os.path.join(base_dir, f'fold{fold_idx:02d}')
        os.makedirs(output_dir, exist_ok=True)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        train_ds = MyDataset(X_train, y_train)
        test_ds = MyDataset(X_test, y_test)
        print(f"Fold {fold_idx}")
        print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
        print("y_train length:", len(y_train), "y_test length:", len(y_test))

        utils.set_reproducibility(config['seed'])

        layer_sizes = [n_inputs, n_classes]
        model = FFBP(layer_sizes, config["device"], config["dtype"])
        model.to(config["device"])
        optimizer = config["optimizer_class"](model.parameters(), lr=config["learning_rate"])
        loss_fn = config["loss_func_class"]()
        
        start = time.perf_counter()
        model = linear_training(model, optimizer, loss_fn, train_ds, output_dir)
        test_loader = DataLoader(dataset=test_ds, batch_size=32, shuffle=False)
        loss, accuracy, f1 = utils.evaluate_model(test_loader, model, loss_fn)
        end = time.perf_counter()

        losses.append(loss)
        accuracies.append(accuracy)
        f1s.append(f1)
        runtimes.append(end-start)

        with open(os.path.join(output_dir, "applied_config.json"), "w") as f:
            arguments["layer_sizes"] = layer_sizes
            json.dump(arguments, f, indent=2)

    utilities.store_result(os.path.join(base_dir, "results.txt"), results)


def linear_training(model, optimizer, loss_fn, train_ds, output_dir):
    validate_scheduler = utils.ValidationScheduler(len(train_ds), len(train_ds))
    train_loader = DataLoader(dataset=train_ds, batch_size=validate_scheduler.batch_size, shuffle=True)

    print(f'Validate cycle: {validate_scheduler.validate_cycle}')

    # store the currently best model
    model_path = os.path.join(output_dir, "model.pt")
    best_accuracy, best_loss = 0.0, float("inf")

    # progress bar
    max_updates = n_update_extend = 10000
    progress_bar = tqdm(total=max_updates, desc=f"Start training", position=0)

    n_epochs = 0
    n_updates = 0
    losses = []
    still_train = True
    while still_train:
        for inputs, targets in train_loader:
            optimizer.zero_grad()  
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            loss.backward()
            optimizer.step()
            n_updates += 1

            progress_bar.set_description(desc=f"Updates: {n_updates}", refresh=True)
            # progress_bar.update()

            if n_updates % validate_scheduler.validate_cycle == 0:
                curr_accuracy, curr_loss = utils.validate_model(train_loader, model, loss_fn)
                losses.append(curr_loss)
                if curr_loss < best_loss and curr_accuracy >= best_accuracy:
                    torch.save(model, model_path)
                    best_loss = curr_loss
                    best_accuracy = curr_accuracy
                    print(f'\nNew best loss: {best_loss}, new best accuracy: {best_accuracy}')

                if len(losses) > 5 and (losses[-5] - np.mean(losses[-5:]) < 1e-5):
                    still_train = False
                    break
                validate_scheduler.update_validation_cycle(curr_loss)
                print(f'Validate cycle: {validate_scheduler.validate_cycle}')
        n_epochs += 1
        
        if n_updates > max_updates:
            # exceed the max_updates for the progress bar
            max_updates += n_update_extend
            progress_bar.total = max_updates

    progress_bar.close()

    return torch.load(model_path, weights_only=False)


######################
lord.start()

data_dir = "./data/real"
config_dir = "./configs/real"
data_config = utils.get_data_config_paths(data_dir, config_dir)
# data_config = {"data/real/bank.csv" : "configs/real/bank.json"}


exp_dir = os.path.join("outputs/other_algs/linear", datetime.now().strftime("%Y_%m_%d-%H_%M_%S"))
for data_path, config_path in data_config.items():
    filename = os.path.basename(data_path)
    file_name_no_ext = os.path.splitext(filename)[0]
    base_dir = os.path.join(exp_dir, file_name_no_ext)
    os.makedirs(base_dir, exist_ok=True)
    run_cross_validate(data_path, config_path, base_dir=base_dir)
