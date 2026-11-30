import sys
import os
sys.path.append(os.path.abspath("."))       # In order to see 'lord_proxy'

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader

import time, json, warnings, inspect
from datetime import datetime
from tqdm import tqdm

from lord_proxy import lord, utilities
import utils
from architectures import FFNet
from embedding import LordRuleEmbedding, LordRuleEmbeddingFFDataset




def run_cross_validate(data_path, config_path, base_dir, cv_folds=10):
    # load configuration
    with open(config_path, "r") as cf:
        config = json.load(cf)

    config["embed_type"] = 'binary'     # binary, heu, scaled, nominal 
    config["init"] = 0.0                # random, a float value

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
    with open(os.path.join(base_dir, "applied_config.json"), "w") as f:
        json.dump(arguments, f, indent=2)


    data = pd.read_csv(data_path, dtype='string')   #  Java LORD needs all data as string

    # Split features and target
    target_column = data.columns[-1]
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Create KFold object
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config['seed'])

    # for LORD
    lord_accuracies = []
    lord_f1s = []
    lord_runtimes = []
    rule_lengths = []
    rule_counts = []
    lord_results = {"rule_lengths": rule_lengths, 
                    "rule_counts": rule_counts, 
                    "runtimes": lord_runtimes, 
                    "accuracies": lord_accuracies,
                    "f1s": lord_f1s}
    
    # for LORD embedding
    embed_runtimes = []
    embed_accuracies = []
    embed_f1s = []
    losses = []
    embed_results = {"runtimes": embed_runtimes, 
                     "accuracies": embed_accuracies,
                     "f1s":embed_f1s,
                     "losses": losses}
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y), start=1):
        output_dir = os.path.join(base_dir, f'fold{fold_idx:02d}')
        os.makedirs(output_dir, exist_ok=True)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"Fold {fold_idx}")
        print("X_train shape:", X_train.shape, "X_test shape:", X_test.shape)
        print("y_train length:", len(y_train), "y_test length:", len(y_test))
        
        start = time.perf_counter()
        model = lord.LocalRuleClassifier_OneHotExporter()
        model.fit(X_train, y_train, file_chanel=False)
        y_pred = model.predict(X_test)
        end = time.perf_counter()
        acc = accuracy_score(y_test.tolist(), y_pred)
        f1 = f1_score(y_test.tolist(), y_pred, average="macro")
        lord_accuracies.append(acc)
        lord_f1s.append(f1)
        lord_runtimes.append(end-start)
        rule_counts.append(model.get_rule_count())
        rule_lengths.append(model.get_avg_rule_length())
        
        model.export_onehot(output_dir, y_test.tolist())

        utils.set_reproducibility(config['seed'])
        start = time.perf_counter()
        loss, embed_acc, embed_f1 = linear_training(config,
                                          os.path.join(output_dir, "rules_onehot.csv"),
                                          os.path.join(output_dir, "train_onehot.csv"),
                                          os.path.join(output_dir, "test_onehot.csv"),
                                          output_dir)
        end = time.perf_counter()
        embed_accuracies.append(embed_acc)
        embed_f1s.append(embed_f1)
        losses.append(loss)
        embed_runtimes.append(end-start)
        utils.remove_files(output_dir, ["csv", "txt"])

    utilities.store_result(os.path.join(base_dir, "results_lord.txt"), lord_results)
    utilities.store_result(os.path.join(base_dir, "results_embed.txt"), embed_results)


def scale_model(model: torch.nn.Module):
    W = model.layers[-1].weight.data
    b = model.layers[-1].bias.data
    print("Original weights:\n", W)
    print("Original bias:\n", b)

    max_abs = torch.max(W.abs().max(), b.abs().max())
    alpha = 1.0 / max_abs
    print("\nScaling factor:", alpha.item())

    W_scaled = alpha * W
    b_scaled = alpha * b

    with torch.no_grad():
        model.layers[-1].weight.copy_(W_scaled)
        model.layers[-1].bias.copy_(b_scaled)

    print("\nScaled weights:\n", model.layers[-1].weight)
    print("Scaled bias:\n", model.layers[-1].bias)

    return model


def linear_training(config: dict, rule_path: str, train_path: str, test_path: str, output_dir):
    # Load embedding dataset
    embed_converter = LordRuleEmbedding(rule_path, embed_type=config['embed_type'])
    train_ds = LordRuleEmbeddingFFDataset(embed_converter, train_path, config["device"], config["dtype"])
    validate_scheduler = utils.ValidationScheduler(len(train_ds), len(train_ds))
    train_loader = DataLoader(dataset=train_ds, batch_size=validate_scheduler.batch_size, shuffle=True)

    print(f'Validate cycle: {validate_scheduler.validate_cycle}')

    # only one Linear layer
    model = FFNet([train_ds.X.shape[1], embed_converter.n_classes], config["init"], config["device"], config["dtype"])
    model.to(config["device"])
    optimizer = config["optimizer_class"](model.parameters(), lr=config["learning_rate"])
    loss_fn = config["loss_func_class"]()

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
            org_loss = loss_fn(outputs, targets)
            org_loss.backward()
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

    # evaluate model
    test_ds = LordRuleEmbeddingFFDataset(embed_converter, test_path, config["device"], config["dtype"])
    test_loader = DataLoader(dataset=test_ds, batch_size=validate_scheduler.batch_size, shuffle=False)
    org_model = torch.load(model_path, weights_only=False)
    org_loss, org_accuracy, org_f1 = utils.evaluate_model(test_loader, org_model, loss_fn)

    scaled_model = scale_model(org_model)
    scaled_loss, scaled_accuracy, scaled_f1 = utils.evaluate_model(test_loader, scaled_model, loss_fn)
    if scaled_accuracy == org_accuracy:
        print("Equal")
    else:
        print("NOT equal")
    return scaled_loss, scaled_accuracy, scaled_f1



######################
lord.start()

data_dir = "./data/real"
config_dir = "./configs/real"
data_config = utils.get_data_config_paths(data_dir, config_dir)
# data_config = {"data/synthetic/005.csv" : "configs/synthetic/005.json"}
# data_config = {"data/real/wine.csv" : "configs/real/wine.json"}


exp_dir = os.path.join("outputs/embedding/ff_scaled", datetime.now().strftime("%Y_%m_%d-%H_%M_%S"))
for data_path, config_path in data_config.items():
    filename = os.path.basename(data_path)
    file_name_no_ext = os.path.splitext(filename)[0]
    base_dir = os.path.join(exp_dir, file_name_no_ext)
    os.makedirs(base_dir, exist_ok=True)
    run_cross_validate(data_path, config_path, base_dir=base_dir)
