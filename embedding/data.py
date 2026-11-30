import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import glob
import os


def loadCSV(filename: str):
    df = pd.read_csv(filename, header=None)
    class_ids = list(
        df.iloc[0])  # first row contains class ids X Y <--> <rule heads> <class ids of example, one-hot encoding>

    min_class_id, n_classes = find_min_class_id(class_ids)

    by_class_index_groups = [[] for _ in range(n_classes)]
    for index in range(len(class_ids) - n_classes):
        class_id = int(class_ids[index])
        by_class_index_groups[class_id - min_class_id].append(index)

    X_groups = [df.iloc[1:, index_group] for index_group in by_class_index_groups]
    Y = df.iloc[1:, len(class_ids) - len(by_class_index_groups):]

    return X_groups, Y, class_ids, by_class_index_groups


def find_min_class_id(class_ids):
    min_class_id = -class_ids[-1]
    n_classes = 0;
    for c in class_ids[::-1]:
        if c < 0:
            n_classes += 1
            if -c < min_class_id:
                min_class_id = -c
        else:
            break
    return int(min_class_id), n_classes


class MyDataset(Dataset):

    def __init__(self, filename: str, device: str, one_hot_encoding: bool):
        # Initialize data, download, etc.
        X_groups, Y, self.columns, self.by_class_index_groups = loadCSV(filename)

        self.n_samples = Y.shape[0]
        self.X_groups = [torch.tensor(X.values, dtype=torch.float32, device=device) for X in X_groups]
        if one_hot_encoding:
            # this target can be used to calculate MSE and Cross-Entroy loss
            self.Y = torch.tensor(Y.values, dtype=torch.float32, device=device)
        else:
            # this target can only be used to calculate Cross-Entroy loss, but it help run faster
            # because void calculate argmax repeatedly on target when validation and evaluation
            self.Y = torch.argmax(torch.tensor(Y.values, dtype=torch.float32, device=device), dim=1)

    # support indexing such that dataset[i] can be used to get i-th sample
    def __getitem__(self, index):
        return [X_group[index] for X_group in self.X_groups], self.Y[index]

    # so that we can call len(dataset) to return the size
    def __len__(self):
        return self.n_samples


def get_train_and_validate_data(filename: str, device: str, train_ratio: float, batch_size: int = 4,
                                one_hot_encoding: bool = True):
    """
    :param filename: data file name
    :param device: cpu or cuda:0
    :param train_ratio: the ratio of examples used for training in the total examples loading from file
    :param batch_size: size of mini batches
    :param one_hot_encoding: True or False the targets in form of one-hot-encoding
    :return: (column list, by_class_index_groups,
                n_train_samples, training DataLoader,
                n_validate_samples, validation DataLoader)
    """
    dataset = MyDataset(filename, device, one_hot_encoding)
    split_point = int(len(dataset) * train_ratio)
    train_data = torch.utils.data.Subset(dataset=dataset,
                                         indices=np.arange(split_point))
    validate_data = torch.utils.data.Subset(dataset=dataset,
                                            indices=np.arange(split_point, len(dataset)))
    return dataset.columns, \
           dataset.by_class_index_groups, \
           len(train_data), \
           DataLoader(dataset=train_data,
                      batch_size=batch_size,
                      shuffle=False,
                      num_workers=0), \
           len(validate_data), \
           DataLoader(dataset=validate_data,
                      batch_size=1000,
                      shuffle=False,
                      num_workers=0)


def get_train_validate_samedata(filename: str, device: str, batch_size: int = 4,
                                one_hot_encoding: bool = True):
    """
    Using the same data for train loader and validation loader, but train loader has batch size > 1
    and validation loader has batch size = 1
    :param filename: data file name
    :param device: cpu or cuda:0
    :param batch_size: size of mini batches
    :param one_hot_encoding: True or False the targets in form of one-hot-encoding
    :return: (n_samples, column list, by_class_index_groups, train_loader, validate_loader)

    """

    dataset = MyDataset(filename, device, one_hot_encoding)
    return len(dataset), dataset.columns, \
           dataset.by_class_index_groups, \
           DataLoader(dataset=dataset,
                      batch_size=batch_size,
                      shuffle=False,
                      num_workers=0), \
           DataLoader(dataset=dataset,
                      batch_size=1000,
                      shuffle=False,
                      num_workers=0)


def get_data(filename: str, device: str, batch_size: int = 4, one_hot_encoding: bool = True):
    """
    :param filename: data file name
    :param device: cpu or cuda:0
    :param batch_size: size of mini batches
    :param one_hot_encoding: True or False the targets in form of one-hot-encoding
    :return: (n_samples, column list, by_class_index_groups, DataLoader object)

    """

    dataset = MyDataset(filename, device, one_hot_encoding)
    return len(dataset), dataset.columns, \
           dataset.by_class_index_groups, \
           DataLoader(dataset=dataset,
                      batch_size=batch_size,
                      shuffle=False,
                      num_workers=0)


def get_multi_data(data_dir: str, filter_str: str, device: str, batch_size: int = 4,
                   one_hot_encoding: bool = True):
    """
    :param data_dir: directory containing all training and testing files
    :param filter_str: to select expected files
    :param device: cpu or cuda:0
    :param batch_size: size of mini batches
    :return: an generator of tuples (file name, n_samples, column list, by_class_index_groups, DataLoader object)

    """

    filenames = glob.glob(pathname=os.path.join(data_dir, '**', filter_str), recursive=True)
    for filename in filenames:
        dataset = MyDataset(filename, device, one_hot_encoding)
        yield filename, len(dataset), dataset.columns, \
              dataset.by_class_index_groups, \
              DataLoader(dataset=dataset,
                         batch_size=batch_size,
                         shuffle=False,
                         num_workers=0)


def load_count_file(filename: str):
    with open(file=filename, mode='r') as cf:
        cf.readline()  # ignore the header row
        return [float(token) for token in cf.readline().split(sep=',')]


if __name__ == '__main__':
    # testing
    for filename, n_samples, columns, index_groups, batches in \
            get_multi_data("../data/mbest/lymphography/", "training_samples.csv", "cpu"):
        print(f'filename: {filename}')
        print(f'columns: {columns}')
        print(f'by_class_index_groups: {index_groups}')
        print(f'sample count: {n_samples}')
        for i, (inputs, targets) in enumerate(batches):
            print(f'mini batch: {i}')
            for x_group in inputs:
                print(f'x_group shape: {x_group.shape}')
            print(f'target shape: {targets.shape}')
            print(f'target: {targets}')
        print('\n')
        break
