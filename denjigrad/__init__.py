"""denjigrad: a tiny NumPy-backed autograd engine and neural net library.

Public API:
    Tensor          - reverse-mode autodiff tensor (NumPy-backed)
    Number          - scalar autodiff value (micrograd-style)
    Module, Linear, MLP - minimal neural network building blocks
"""

from denjigrad.dengrad import Tensor, Number
from denjigrad.nn import Module, Linear, MLP

__version__ = "0.1.0"

__all__ = ["Tensor", "Number", "Module", "Linear", "MLP", "__version__"]
