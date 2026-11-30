import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd 


class LogicNN(torch.nn.Module):
    """
    Abstract class fo all logic networks
    """

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList()  # use ModuleList to register layers


    def forward(self, mb_x: torch.Tensor):
        output = mb_x
        for layer in self.layers:
            output = layer(output)
        
        return output
    
    def set_params(self, Ws: list[torch.Tensor]):
        with torch.no_grad():
            for w, layer in zip(Ws, self.layers):
                if w is not None:
                    layer.weight.copy_(w)

    def set_param(self, w: torch.Tensor, index: int):
        with torch.no_grad():
            if w is not None:
                self.layers[index].weight.copy_(w)

    def get_param(self, index: int):
        return self.layers[index]
    
    def remove_param(self, index: int):
        del self.layers[index]

    def add_param(self, param):
        self.layers.append(param)

    def layers_count(self):
        return len(self.layers)

    def deactive_param(self, index: int):
        self.layers[index].requires_grad_(False)

    def deactive_all(self):
        for layer in self.layers:
            layer.requires_grad_(False)


class LordRulelayer(torch.nn.Module):
    """
    AND layer
    """
    def __init__(self, w: torch.Tensor, requires_grad=False):
        super(LordRulelayer, self).__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=requires_grad)

    # def forward(self, x):
    #     w = self.weight
    #     # Element-wise AND logic, w plays as masks to selected elements from rows of x
    #     # x shape(N, n) -->  x[:, None, :] shape (N, 1, n), N batch size
    #     # w shape (m, n) --> w[None, :, :] shape (1, m, n)
    
    #     x1_w1_expanded = (x == 1.0)[:, None, :] & (w == 1.0)[None, :, :]            # shape (N, m, n)
    #     w_row_one_counts = torch.sum(w, dim=1)                                      # shape (m,)

    #     # Check if all selected elements from a row of X are 1.0
    #     output = torch.sum(x1_w1_expanded, dim=2) == w_row_one_counts[None, :]      # shape (N, m)
    #     output = output.float()

    #     # if all elements of a row of w are 0.0, the results from such row musts be 1.0   (empty rule)
    #     # output[:, w_row_one_counts == 0] = 1.0

    #     return output
    
    def forward(self, x):
        w = self.weight                     # shape (m, n)

        # Count ones in each row of w
        w_counts = w.sum(dim=1)             # (m,)

        # match_counts[i,j] = number of positions where x[i] == 1 and w[j] == 1
        match_counts = x @ w.T  # x.shape = (N, n), w.shape = (m, n), result shape (N, m)  integer values

        # Check if all required bits match
        output = (match_counts == w_counts)   # bool

        # Rows of w with zero 1-value must output 1, the row of w is corresponding to the empty rule.
        # However, the empty rule is not included into the rule set.
        # output[:, w_counts == 0] = True

        return output.float()


class EstimateValueLayer(torch.nn.Module):
    def __init__(self, w: torch.Tensor, requires_grad=False):
        """
        w is a vector of estimated value of LORD rules, shape (m,)
        """
        super(EstimateValueLayer, self).__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=requires_grad)

    def forward(self, x):
        """
        x shape (n, m)
        """
        
        # Broadcasting automatically applies element-wise multiplication row-wise
        return x * self.weight


class LordRuleEmbedding(LogicNN):
    """
        Generate Lord rule embedding, binary (0, 1) or float
        
        :param file_path: file path to rule in one-hot-encoding format
        :param embed_type: True for float, False for binary
    """

    def __init__(self, file_path: str, embed_type):
        super().__init__()

        rules = np.loadtxt(file_path, delimiter=",", dtype=np.float32, skiprows=1)

        self.unique_classes, self.class_freqs = np.unique(rules[:, -4], return_counts=True)
        self.n_classes = len(self.unique_classes)
        self.classes = rules[:, -4]                                             # class
        self.estimated_values = rules[:, -3]                                    # estimated values
        bodies = rules[:, :-(self.n_classes+4)]                                 # and layer

        if embed_type == "binary":
            self.layers.append(LordRulelayer(torch.from_numpy(bodies)))
        elif embed_type == "scaled":
            heuristic = rules[:, -3]                                            # heuristic value of rules
            h_scaled = (heuristic - heuristic.min()) / (heuristic.max() - heuristic.min())
            self.layers.append(LordRulelayer(torch.from_numpy(bodies)))
            self.layers.append(EstimateValueLayer(torch.from_numpy(h_scaled)))
        elif embed_type == "nominal":
            heuristic = rules[:, -3]                                            # heuristic value of rules
            h_nominal = (heuristic - heuristic.mean()) / heuristic.std()
            self.layers.append(LordRulelayer(torch.from_numpy(bodies)))
            self.layers.append(EstimateValueLayer(torch.from_numpy(h_nominal)))
        else:
            heuristic = rules[:, -3]                                            # heuristic value of rules
            self.layers.append(LordRulelayer(torch.from_numpy(bodies)))
            self.layers.append(EstimateValueLayer(torch.from_numpy(heuristic)))

            

class LordRuleEmbeddingDataset(Dataset):

    def __init__(self, embed_converter: LordRuleEmbedding, data_path: str, device, dtype):
        super().__init__()

        # data_path: file path to data in one-hot-encoding format
        data = np.loadtxt(data_path, delimiter=",", dtype=np.float32)                   # shape (examples#, one_hot_features#)
        X = embed_converter(torch.from_numpy(data[:, :-embed_converter.n_classes]))     # shape (examples#, rules#)
        # X[X==0] = -1
        if device.type == 'cuda' or dtype != torch.float32:
            X = X.to(device=device, dtype=dtype)

        self.subXs = []
        start = 0
        for freq in embed_converter.class_freqs:
            end = start + freq
            self.subXs.append(X[:, start:end])
            start = end

        self.y = torch.from_numpy(data[:, -embed_converter.n_classes:].argmax(axis=1))
        # y_onehot = torch.from_numpy(data[:, -embed_converter.n_classes:])

    # support indexing such that dataset[i] can be used to get i-th sample
    def __getitem__(self, index):
        return [subX[index] for subX in self.subXs], self.y[index]

    # so that we can call len(dataset) to return the size
    def __len__(self):
        return len(self.y)
    

class LordRuleEmbeddingFFDataset(Dataset):

    def __init__(self, embed_converter: LordRuleEmbedding, data_path: str, device, dtype):
        super().__init__()

        # data_path: file path to data in one-hot-encoding format
        data = np.loadtxt(data_path, delimiter=",", dtype=np.float32)                   # shape (examples#, one_hot_features#)
        self.X = embed_converter(torch.from_numpy(data[:, :-embed_converter.n_classes]))     # shape (examples#, rules#)
        # self.X[self.X==0] = -1
        if device.type == 'cuda' or dtype != torch.float32:
            self.X = self.X.to(device=device, dtype=dtype)

        self.y = torch.from_numpy(data[:, -embed_converter.n_classes:].argmax(axis=1))
        # y_onehot = torch.from_numpy(data[:, -embed_converter.n_classes:])

    # support indexing such that dataset[i] can be used to get i-th sample
    def __getitem__(self, index):
        return self.X[index], self.y[index]

    # so that we can call len(dataset) to return the size
    def __len__(self):
        return len(self.y)
    

class LordRuleEmbeddingOrgDataset(Dataset):

    def __init__(self, embed_converter: LordRuleEmbedding, data_path: str, org_X, device, dtype):
        super().__init__()

        # data_path: file path to data in one-hot-encoding format
        data = np.loadtxt(data_path, delimiter=",", dtype=np.float32)                   # shape (examples#, one_hot_features#)
        self.X = embed_converter(torch.from_numpy(data[:, :-embed_converter.n_classes]))     # shape (examples#, rules#)
        # self.X[self.X==0] = -1
        org_X = torch.tensor(org_X.values, dtype=dtype)
        self.X = torch.cat([org_X, self.X], dim=1)

        if device.type == 'cuda' or dtype != torch.float32:
            self.X = self.X.to(device=device, dtype=dtype)

        self.y = torch.from_numpy(data[:, -embed_converter.n_classes:].argmax(axis=1))
        # y_onehot = torch.from_numpy(data[:, -embed_converter.n_classes:])

    # support indexing such that dataset[i] can be used to get i-th sample
    def __getitem__(self, index):
        return self.X[index], self.y[index]

    # so that we can call len(dataset) to return the size
    def __len__(self):
        return len(self.y)
    

def store_lordrule_embed(embed_converter: LordRuleEmbedding, data_path: str, out_path):
    # data_path: file path to data in one-hot-encoding format
    data = np.loadtxt(data_path, delimiter=",", dtype=np.float32)   # shape (examples#, one_hot_features#)
    X = data[:, :-embed_converter.n_classes]
    X = embed_converter(torch.from_numpy(X))
    # X[X==0] = -1
    y = torch.from_numpy(data[:, -embed_converter.n_classes:].argmax(axis=1)).view(-1, 1)
    embedding = torch.cat((X, y), dim=1)
    np.savetxt(out_path, embedding.numpy(), delimiter=",", fmt="%g")


def investigate_and_store_lordrule_embed(embed_converter: LordRuleEmbedding, data_path: str, out_path):
    # data_path: file path to data in one-hot-encoding format
    data = np.loadtxt(data_path, delimiter=",", dtype=np.float32)   # shape (examples#, one_hot_features#)
    X = data[:, :-embed_converter.n_classes]
    X = embed_converter(torch.from_numpy(X))
    y = torch.from_numpy(data[:, -embed_converter.n_classes:].argmax(axis=1)).view(-1, 1)
    embedding = torch.cat((X, y), dim=1)     
    np.savetxt(out_path, embedding.numpy(), delimiter=",", fmt="%g")

    rule_classes = torch.from_numpy(embed_converter.classes)
    inst_classes = embedding[:, -1]
    n_ex = embedding.shape[0]
    # coverage = torch.count_nonzero(embedding[:, :-1], dim=0).float().mean()
    coverage = torch.count_nonzero(embedding[:, :-1]).item()
    # replace rules which covers the example with their class
    embedding = torch.where(embedding[:, :-1] != 0, rule_classes, -1)   # -1 for rules which do not cover the example
    mixed_true, mixed_false, consistent_true, consistent_false, not_cover = 0, 0, 0, 0, 0
    for inst, c in zip(embedding, inst_classes):
        # this is all distinct classes of the rules which cover the example
        distinct_classes = set(torch.unique(inst).tolist())
        distinct_classes.remove(-1)
        if c.item() in distinct_classes:
            if len(distinct_classes) > 1:
                mixed_true += 1
            else:
                consistent_true += 1
        else:
            if len(distinct_classes) > 1:
                mixed_false += 1
            elif len(distinct_classes) == 1:
                consistent_false += 1
            else:
                not_cover += 1
    return mixed_true/n_ex, mixed_false/n_ex, consistent_true/n_ex, consistent_false/n_ex, not_cover/n_ex, coverage/n_ex


def generate_lordrule_embed(embed_converter: LordRuleEmbedding, data_path: str):
    # data_path: file path to data in one-hot-encoding format
    data = np.loadtxt(data_path, delimiter=",", dtype=np.float32)   # shape (examples#, one_hot_features#)
    X = data[:, :-embed_converter.n_classes]
    X = embed_converter(torch.from_numpy(X))
    # X[X==0] = -1
    y = torch.from_numpy(data[:, -embed_converter.n_classes:].argmax(axis=1)).view(-1, 1)
    
    return X.numpy(), y.numpy()

    