# denjigrad

A tiny, readable **autograd engine** built on NumPy, with a minimal neural-network
library on top. Think [micrograd](https://github.com/karpathy/micrograd), but with
real tensors: matrix multiplication, broadcasting-free element-wise ops, and reverse-mode
automatic differentiation in a few hundred lines you can read in one sitting.

## Why this exists

`denjigrad` was written **purely as a study project**. The fastest way to actually
understand backpropagation, the chain rule, and how frameworks like PyTorch build and
walk a computation graph is to build one yourself — so that's what this is. If you're
learning, the most useful thing you can do isn't to `pip install` this; it's to read the
~275 lines of [dengrad.py](denjigrad/dengrad.py), then try to **re-implement it from
scratch** and add the next operation yourself.

> The best way to learn it is to build it.

It is **not** meant for production training — see [Limitations](#limitations).

## Features

- `Tensor` — a NumPy-backed value that records the operations performed on it and
  computes gradients via reverse-mode autodiff (`.backward()`).
- Supported ops: `+`, `-`, `*`, `@` (matmul), `**`, unary negation, `.T`,
  `.sum()`, `.mean()`, and `.relu()`.
- `Number` — a scalar-only autograd value (micrograd-style) for the simplest demos.
- `nn` module — `Module`, `Linear`, and `MLP` building blocks with `.parameters()`
  and `.zero_grad()`.

## Installation

From source (editable, recommended while developing):

```bash
git clone https://github.com/MrFluorine/denjigrad.git
cd denjigrad
pip install -e .
```

Or a regular install:

```bash
pip install .
```

This pulls in NumPy as the only runtime dependency.

## Quick start

### Autograd on tensors

```python
import numpy as np
from denjigrad import Tensor

# Leaf tensors that we want gradients for
W = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
x = Tensor(np.array([[1.0], [1.0]]), requires_grad=True)

# Forward pass — operations are recorded on a graph
y = (W @ x).relu()
loss = y.sum()

# Reverse-mode autodiff: loss must be a scalar
loss.backward()

print(W.grad)   # dloss/dW
print(x.grad)   # dloss/dx
```

`backward()` is only valid on a scalar output (a tensor with a single element).

### Training an MLP (XOR)

```python
from denjigrad import Tensor
from denjigrad.nn import MLP

X = [
    Tensor([[0.0], [0.0]], requires_grad=False),
    Tensor([[0.0], [1.0]], requires_grad=False),
    Tensor([[1.0], [0.0]], requires_grad=False),
    Tensor([[1.0], [1.0]], requires_grad=False),
]
Y = [
    Tensor([[0.0]], requires_grad=False),
    Tensor([[1.0]], requires_grad=False),
    Tensor([[1.0]], requires_grad=False),
    Tensor([[0.0]], requires_grad=False),
]

model = MLP([2, 4, 1], nonlinearity="relu")
lr = 0.01

for epoch in range(1000):
    model.zero_grad()

    total_loss = Tensor(0.0, requires_grad=True)
    for x, y in zip(X, Y):
        pred = model(x)
        loss = ((pred - y) * (pred - y)).mean()
        total_loss = total_loss + loss

    total_loss.backward()

    # Manual SGD step
    for param in model.parameters():
        param.data -= lr * param.grad

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss.data}")

print("\nPredictions after training:")
for x in X:
    print(f"Input: {x.data.flatten()}, Predicted: {model(x).data.flatten()}")
```

A runnable version of this example lives in [test.py](test.py).

## API reference

### `Tensor(data, requires_grad, ...)`

| Method / property        | Description                                              |
| ------------------------ | -------------------------------------------------------- |
| `Tensor.randn(*shape)`   | Tensor of standard-normal values, `requires_grad=True`.  |
| `Tensor.zeros(*shape)`   | Zeros tensor, `requires_grad=True`.                      |
| `Tensor.ones(*shape)`    | Ones tensor, `requires_grad=True`.                       |
| `t.zero_grad()`          | Reset the gradient to zeros.                             |
| `t + s`, `t - s`         | Element-wise add/subtract (shapes must match).           |
| `t * s`                  | Element-wise multiply (matching shape, or scalar tensor).|
| `t @ s`                  | 2D matrix multiplication.                                |
| `t ** p`                 | Element-wise power (`p` is an int/float).                |
| `t.T`                    | Transpose of a 2D tensor.                                |
| `t.sum(dim=None)`        | Sum over all elements or a single axis.                  |
| `t.mean(dim=None)`       | Mean over all elements or a single axis.                 |
| `t.relu()`               | Element-wise ReLU.                                       |
| `t.backward()`           | Backprop from a scalar tensor through the graph.         |

### `nn`

- `Linear(in_features, out_features, bias=True, nonlinearity=None)` — affine layer
  `W @ x (+ b)`, optionally followed by ReLU when `nonlinearity="relu"`.
- `MLP(layer_sizes, nonlinearity="relu")` — stack of `Linear` layers; the
  nonlinearity is applied to all but the final layer.
- Both expose `.parameters()` and `.zero_grad()`, and are callable (`model(x)`).

## Limitations

This is a teaching library, so the scope is deliberately small and there are sharp
edges left in on purpose — finding and fixing them is part of the exercise. Known ones:

- **No broadcasting.** Element-wise ops require *exactly matching shapes*. The only
  exception is multiplying by a scalar tensor (`shape ()`).
- **Python-scalar arithmetic is incomplete.** `t - 5`, `5 - t`, and similar expressions
  raise `ValueError` because they route through shape-strict addition. Wrap scalars in a
  matching-shape `Tensor`, or multiply (`t * 0.5` works, since `*` allows a scalar).
- **`tensor / tensor` is unsupported** and raises `TypeError`. Division by a Python
  scalar (`t / 2`) works; division by another tensor does not.
- **Gradients can't flow into a scalar (`shape ()`) tensor.** Using a `requires_grad=True`
  scalar tensor as an operand and then calling `.backward()` raises a broadcasting error.
- `@` only supports 2D matrices; `.T` only supports 2D tensors.
- The only built-in nonlinearity is ReLU.
- `requires_grad` is a required argument on `Tensor(...)` — there is no default.
- No optimizers. Update `param.data` manually using `param.grad` (see the example above).
- Weights are initialized with plain `randn` (no fan-in scaling), so training larger
  networks can be unstable.

The core autograd is correct, though — every operation passes a finite-difference
gradient check. The limitations above are about *coverage*, not wrong math.

## License

[MIT](LICENSE)
