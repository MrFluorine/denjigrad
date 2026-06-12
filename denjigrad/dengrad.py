import math
import numpy as np
class Number:
    def __init__(self, value, _parent=(), _operation=''):
        self.value = value
        self.grad = 0
        self._backward = lambda: None
        self._prev = set(_parent)
        self._operation = _operation
    def __add__(self, other):
        other = other if isinstance(other, Number) else Number(other)
        out = Number(self.value + other.value, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out
    def __mul__(self, other):
        other = other if isinstance(other,Number) else Number(other)
        out = Number(self.value * other.value, (self, other), '*')
        def _backward():
            self.grad += other.value * out.grad
            other.grad += self.value * out.grad
        out._backward = _backward
        return out
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "Only supports int/float powers"
        out = Number(self.value ** other, (self,), '**')
        def _backward():
            self.grad += other * (self.value ** (other - 1)) * out.grad
        out._backward = _backward
        return out
    def relu(self):
        out = Number(0 if self.value < 0 else self.value, (self,), 'ReLU')
        def _backward():
            self.grad += (out.value > 0) * out.grad
        out._backward = _backward
        return out
    
    def __neg__(self):
        return self * -1
    def __sub__(self, other):
        return self + (-other)
    def __truediv__(self, other):
        return self * other**-1
    def __radd__(self, other):
        return self + other
    def __rmul__(self, other):
        return self * other
    def __rsub__(self, other):
        return other + (-self)
    def __rtruediv__(self, other):
        return other * self**-1
    def __repr__(self):
        return f"Number(value={self.value}, grad={self.grad})"
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for node in reversed(topo):
            node._backward()
class Tensor:
    def __init__(self, data: np.ndarray, requires_grad: bool, _parent=(), _operation=''):
        self.data = np.array(data, dtype=float)
        self.requires_grad = requires_grad
        self.shape = np.shape(self.data)
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self._backward = lambda: None
        self._prev = set(_parent)
        self._operation = _operation
    @classmethod
    def randn(cls, *shape):
        return cls(np.random.randn(*shape), requires_grad=True)
    @classmethod
    def zeros(cls, *shape):
        return cls(np.zeros(shape), requires_grad=True)
    @classmethod
    def ones(cls, *shape):
        return cls(np.ones(shape), requires_grad=True)
    def zero_grad(self):
        if self.requires_grad:
            self.grad = np.zeros_like(self.data)
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other), requires_grad=False)
        if self.shape != other.shape:
            raise ValueError("Shapes must be the same for addition")
        
        out = Tensor(self.data + other.data,
                     requires_grad=True if self.requires_grad or other.requires_grad else False,
                     _parent=(self, other),
                     _operation='+')
        def _backward():
            if self.requires_grad:
                self.grad += out.grad
            if other.requires_grad:
                other.grad += out.grad
        out._backward = _backward
        return out
    def __mul__(self, other):
        other = (
            other
            if isinstance(other, Tensor)
            else Tensor(
                np.array(other),
                requires_grad=False
            )
        )
        # v1: exact shape match or scalar tensor
        if self.shape != other.shape and other.shape != ():
            raise ValueError(
                "Shapes must match or other must be scalar"
            )
        out = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _parent=(self, other),
            _operation='*'
        )

        def _backward():

            if self.requires_grad:
                self.grad += other.data * out.grad
            if other.requires_grad:
                other.grad += self.data * out.grad
        out._backward = _backward

        return out
    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(np.array(other), requires_grad=False)
        if  len(self.shape) != 2 or len(other.shape) != 2:
                raise ValueError("Only supports 2D matrices for matmul")

        if self.shape[1] != other.shape[0]:
            raise ValueError("Incompatible matrix dimensions")

        out = Tensor(np.matmul(self.data, other.data),
                        requires_grad=self.requires_grad or other.requires_grad,
                        _parent=(self, other),
                        _operation='@')
        def _backward():
            if self.requires_grad:
                self.grad += np.matmul(out.grad, other.data.T)
            if other.requires_grad:
                other.grad += np.matmul(self.data.T, out.grad)
        out._backward = _backward
        return out
    def sum(self, dim:int=None):
        out = Tensor(np.sum(self.data, axis=dim),
                     requires_grad=self.requires_grad,
                     _parent=(self,),
                     _operation='sum')
        def _backward():
            if dim is None:
                if self.requires_grad:
                    self.grad += np.ones_like(self.data) * out.grad
            else:
                if self.requires_grad:
                    self.grad += np.ones_like(self.data) * np.expand_dims(out.grad, axis=dim)
        out._backward = _backward
        return out
    def relu(self):
        out = Tensor(np.maximum(0, self.data),
                     requires_grad=self.requires_grad,
                     _parent=(self,),
                     _operation='ReLU')
        def _backward():
            if self.requires_grad:
                self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out
    @property
    def T(self):

        if len(self.shape) != 2:
            raise ValueError(
                "T currently only supports 2D tensors"
            )

        out = Tensor(
            self.data.T,
            requires_grad=self.requires_grad,
            _parent=(self,),
            _operation='T'
        )

        def _backward():

            if self.requires_grad:
                self.grad += out.grad.T

        out._backward = _backward

        return out
    def mean(self, dim:int=None):
        out = Tensor(np.mean(self.data, axis=dim),
                     requires_grad=self.requires_grad,
                     _parent=(self,),
                     _operation='mean')
        def _backward():
            if dim is None:
                if self.requires_grad:
                    self.grad += np.ones_like(self.data) * out.grad / self.data.size
            else:
                if self.requires_grad:
                    self.grad += np.ones_like(self.data) * np.expand_dims(out.grad, axis=dim) / self.data.shape[dim]
        out._backward = _backward
        return out
    def __pow__(self, power):
        assert isinstance(power, (int, float)), "Only supports int/float powers"
        out = Tensor(
            self.data ** power,
            requires_grad=self.requires_grad,
            _parent=(self,),
            _operation='**'
        )

        def _backward():

            if self.requires_grad:
                self.grad += (
                    power
                    * (self.data ** (power - 1))
                    * out.grad
                )

        out._backward = _backward
        return out
    def __neg__(self):
        out = Tensor(-self.data,
                     requires_grad=self.requires_grad,
                     _parent=(self,),
                     _operation='neg')
        def _backward():
            if self.requires_grad:
                self.grad += -out.grad
        out._backward = _backward
        return out  
    def __sub__(self, other):
        return self + (-other)
    def __truediv__(self, other):
        return self * (1/other)
    def __radd__(self, other):
        return self + other
    def __rmul__(self, other):
        return self * other
    def __rsub__(self, other):
        return other + (-self)
    def __repr__(self):
        return f"Tensor(data={self.data}, grad={self.grad})"
    def backward(self):
        if self.data.size != 1:
            raise ValueError(
                "backward() only supported on scalar outputs"
            )
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()