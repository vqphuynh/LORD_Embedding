import torch
    

class RuleWeightingModule(torch.nn.Module):
    def __init__(self, n_input_list: list, init: float, device=torch.device('cpu'), dtype=torch.float32):
        """
        Construct a network to learn weights of rules from a given rule set

        :param n_input_list: list of input counts each of which is the number of rules
         sharing the same rule head (class)
        :param init: value 'random', or any float 

        """
        super().__init__()

        self.params = torch.nn.ParameterList()
        self.bias = torch.nn.ParameterList()

        if isinstance(init, (int, float)):
            for n_input in n_input_list:                
                w = torch.nn.Parameter(data=torch.empty(size=(n_input,), device=device, dtype=dtype).fill_(init), requires_grad=True)
                b = torch.nn.Parameter(data=torch.empty(size=(1,), device=device, dtype=dtype).fill_(init), requires_grad=True)
                self.params.append(w)
                self.bias.append(b)
        else:
            bound = 1 / (sum(n_input_list) ** 0.5)
            with torch.no_grad():
                for n_input in n_input_list:
                    w = torch.nn.Parameter(data=torch.empty(size=(n_input,), device=device, dtype=dtype, requires_grad=True))
                    b = torch.nn.Parameter(data=torch.empty(size=(1,), device=device, dtype=dtype, requires_grad=True))
                    torch.nn.init.uniform_(w, -bound, bound)
                    torch.nn.init.uniform_(b, -bound, bound)
                    self.params.append(w)
                    self.bias.append(b)

    def forward(self, xb):
        result_tensors = [torch.matmul(xb_group, param) + b for xb_group, param, b in zip(xb, self.params, self.bias)]
        return torch.stack(result_tensors, dim=1)


class LinearLayer(torch.nn.Module):
    def __init__(self, n_in, n_out, init='random', device=torch.device('cpu'), dtype=torch.float32):
        super().__init__()

        self.n_in = n_in
        self.n_out = n_out

        # Weight parameter
        self.weight = torch.nn.Parameter(data=torch.empty(n_out, n_in, device=device, dtype=dtype), requires_grad=True)
        self.bias = torch.nn.Parameter(data=torch.empty(n_out, device=device, dtype=dtype), requires_grad=True)

        self.reset_parameters(init)

    def reset_parameters(self, init):
        with torch.no_grad():
            if isinstance(init, (int, float)):
                self.weight.fill_(init)
                self.bias.fill_(init)
            else:
                # initialize randomly
                bound = 1 / (self.n_in ** 0.5)
                torch.nn.init.uniform_(self.weight, -bound, bound)
                torch.nn.init.uniform_(self.bias, -bound, bound)
        
    def forward(self, x):
        # (b, n_in) * transpose(n_out, n_in) + (n_out, )
        return x @ self.weight.T + self.bias


class FFNet(torch.nn.Module):
    def __init__(self, layer_sizes, init, device, dtype, activation=torch.nn.ReLU):
        """
        layer_sizes: e.g. [100, 3]
        """
        super().__init__()

        self.layers = torch.nn.ModuleList(
            LinearLayer(layer_sizes[i], layer_sizes[i+1], init, device, dtype)
            for i in range(len(layer_sizes) - 1)
        )

        self.activation = activation()

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)   # no activation for the last layer




if __name__ == '__main__':
    torch.manual_seed(0)

    # rw_module = RuleWeightingModule([3, 6], 1, torch.device('cpu'), torch.float32)
    # for i, param in enumerate(rw_module.parameters()):
    #     print(f'parameter {i}\n{param}\n')
    # x = [torch.ones(size=(4, 3)), torch.ones(size=(4, 6))]
    # output = rw_module(x)
    # target = torch.tensor([1, 0, 0, 1], dtype=torch.long)
    # print(f'output shape: {output.shape}')
    # print(f'target shape: {target.shape}')
    # print(f'output: {output}')
    # print(f'target: {target}')
    # loss_fn = torch.nn.CrossEntropyLoss()
    # loss = loss_fn(output, target)
    # loss.backward()
    # print(f'loss: {loss}')
    # for param in rw_module.params:
    #     print(f'gradient: {param.grad}')
    # predict = torch.argmax(output, dim=1)
    # print(f'predicts: {predict}')
    # correct_count = (target == predict).sum()
    # print(f'correct count: {correct_count}')

    rw_module = FFNet([6, 3], 'random', torch.device('cpu'), torch.float32)
    for i, param in enumerate(rw_module.parameters()):
        print(f'parameter {i}\n{param}\n')
    x = torch.ones(size=(2, 6))
    output = rw_module(x)
    target = torch.tensor([1, 2], dtype=torch.long)

    print(f'output shape: {output.shape}')
    print(f'target shape: {target.shape}')
    print(f'output: {output}')
    print(f'target: {target}')
    loss_fn = torch.nn.CrossEntropyLoss()
    loss = loss_fn(output, target)
    loss.backward()
    print(f'loss: {loss}')
    for l in rw_module.layers:
        print(f'weight gradient: {l.weight.grad}')
        print(f'bias gradient: {l.bias.grad}')

    predict = torch.argmax(output, dim=1)
    print(f'predicts: {predict}')
    correct_count = (target == predict).sum()
    print(f'correct count: {correct_count}')
