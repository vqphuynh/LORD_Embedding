import importlib
import glob, os
import torch
from sklearn.metrics import accuracy_score, f1_score


def get_object(object_name: str) -> callable:
    """
    return the object specified by object_name.
    :param object_name: is expected as a full name including module names with '.' separator.
    :return:
    """
    module_parts = object_name.split('.')
    module_name = '.'.join(module_parts[:-1])
    module = importlib.import_module(module_name)
    # getattr(x, y) is equivalent to x.y
    return getattr(module, module_parts[-1])


def set_reproducibility(seed: int):
        """
        For reproducibility
        """

        try:
            import torch
            torch.manual_seed(seed)                 # Set seed for PyTorch CPU
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)         # Set seed for the current GPU
                torch.cuda.manual_seed_all(seed)     # Set seed for all GPUs (if using multi-GPU)
        except ImportError:
            pass

        try:
            import numpy as np
            np.random.seed(seed)
        except ImportError:
            pass

        try:
            import random
            random.seed(seed)
        except ImportError:
            pass


def get_data_config_paths(data_dir, config_dir) -> dict[str, str]:
    data_paths = glob.glob(pathname=os.path.join(data_dir, "*.csv"), recursive=False)
    config_paths = glob.glob(pathname=os.path.join(config_dir, "*.json"), recursive=False)
    
    config_dict = {}
    for config_path in config_paths:
        config_dict[os.path.basename(config_path).split(".")[0]] = config_path
    
    data_config = {}
    for data_path in data_paths:
        name = os.path.basename(data_path).split(".")[0]
        if config_dict.__contains__(name):
            data_config[data_path] = config_dict[name]
    return data_config


def remove_files(dir_path: str, filters: list):
    for file_path in glob.glob(pathname=os.path.join(dir_path, "*"), recursive=False):
        if any(filter in file_path for filter in filters):
            os.remove(file_path)



def ceiling(x):
    n = int(x)
    if x > n:
        return n + 1
    else:
        return n


def validate_model(dataloader, model, loss_fn):
    """
    :param dataloader: validating the model on dataloader
    :param model:
    :return:
    """
    model.eval()
    hit_counter = 0
    loss = 0
    total_counter = 0
    with torch.no_grad():  # not need gradients for evaluation
        for sample in dataloader:
            input, target = sample
            output = model(input)
            loss += loss_fn(output, target)
            hit_counter += (torch.argmax(output, dim=1) == target).sum()
            total_counter += len(target)
    model.train()
    return hit_counter.item()/total_counter, loss.item()/total_counter


def evaluate_model(dataloader, model, loss_fn):
    """
    :param validating_data: evaluate the model on test data
    :param model:
    :return: loss, accuracy, f1-score
    """
    model.eval()
    loss = 0
    all_preds = []
    all_targets = []
    with torch.no_grad():  # not need gradients for evaluation
        for sample in dataloader:
            input, target = sample
            output = model(input)
            loss += loss_fn(output, target)
            pred = torch.argmax(output, dim=1)
            all_preds.append(pred.cpu())
            all_targets.append(target.cpu())
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_targets).numpy()
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return loss.item()/len(y_true), accuracy, f1


def get_classification_details(dataloader, model):
    """
    :param validating_data: evaluate the model on test data
    :param model:
    :return: y_pred, y_true
    """
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():  # not need gradients for evaluation
        for sample in dataloader:
            input, target = sample
            output = model(input)
            pred = torch.argmax(output, dim=1)
            all_preds.append(pred.cpu())
            all_targets.append(target.cpu())
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_targets).numpy()
    return y_pred, y_true


class ValidationScheduler:
    def __init__(self, train_set_size, validation_set_size):
        self.batch_size = self.get_batch_size(train_set_size)
        self.steps_per_epoch = ceiling(train_set_size/self.batch_size)
        self.noise = 1/(validation_set_size**0.5)
        self.prev_loss = float("inf")
        self.min_steps = min(500, self.steps_per_epoch)
        self.validate_cycle = self.min_steps


    def get_batch_size(self, train_set_size):
        if train_set_size < 100_000:
            return 16
        elif train_set_size < 1_000_000:
            return 32
        elif train_set_size < 10_000_000:
            return 64
        else:
            return 128


    def update_validation_cycle(self, loss):
        delta = abs(loss - self.prev_loss)
        self.prev_loss = loss
        
        if delta < self.noise:
            tune_steps = int(self.validate_cycle * 1.5)
        else:
            tune_steps = self.validate_cycle
            
        self.validate_cycle = min(self.steps_per_epoch, tune_steps)
        return self.validate_cycle
