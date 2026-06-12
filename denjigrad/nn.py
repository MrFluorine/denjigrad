import numpy as np
from denjigrad.dengrad import Tensor
class Module:
    def parameters(self):
        return []
    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()

class Linear(Module):
    def __init__(self, in_features, out_features, bias=True, nonlinearity=None):
        self.weight = Tensor.randn(out_features, in_features)
        self.bias = Tensor.randn(out_features, 1) if bias else None
        self.nonlinearity = nonlinearity

    def parameters(self):
        return [self.weight] + ([self.bias] if self.bias is not None else [])
    def forward(self, x):
        out = self.weight @ x
        if self.bias is not None:
            out = out + self.bias
        if self.nonlinearity == 'relu':
            out = out.relu()
        return out
    def __call__(self, x):
        return self.forward(x)
    def __repr__(self):
        return f"Linear(in_features={self.weight.shape[1]}, out_features={self.weight.shape[0]}, bias={self.bias is not None}, nonlinearity={self.nonlinearity})"   
    
class MLP(Module):
    def __init__(self, layer_sizes, nonlinearity='relu'):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Linear(layer_sizes[i], layer_sizes[i+1], bias=True, nonlinearity=nonlinearity if i < len(layer_sizes) - 2 else None))
    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    def __call__(self, x):
        return self.forward(x)
    def __repr__(self):
        return f"MLP(layers={len(self.layers)}, layer_sizes={[layer.weight.shape[1] for layer in self.layers] + [self.layers[-1].weight.shape[0]]}, nonlinearity={self.layers[0].nonlinearity})"
    
