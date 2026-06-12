# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Optional NumPy-style broadcasting for element-wise ops.
- `tensor / tensor` element-wise division with a proper backward pass.
- Gradient support for scalar (`shape ()`) tensors used as operands.
- A `tests/` suite wired to the `dev` extra (finite-difference gradient checks).

## [0.1.0] - 2026-06-12

Initial release. Packaged the existing study-project autograd engine into an
installable library.

### Added
- `Tensor` — reverse-mode autograd value backed by NumPy, supporting `+`, `-`,
  `*`, `@` (2D matmul), `**`, unary negation, `.T`, `.sum(dim)`, `.mean(dim)`,
  `.relu()`, and `.backward()` from a scalar output.
- `Tensor.randn` / `Tensor.zeros` / `Tensor.ones` constructors and `.zero_grad()`.
- `Number` — scalar-only autograd value (micrograd-style).
- `nn` module — `Module`, `Linear`, and `MLP` building blocks with `.parameters()`
  and `.zero_grad()`.
- Package metadata in `pyproject.toml` (setuptools backend, `numpy>=1.20` runtime
  dependency, `pytest` `dev` extra), MIT `LICENSE`, and `.gitignore`.
- Public API exports and `__version__` in `denjigrad/__init__.py`.
- `README.md` with motivation, install steps, autograd and XOR-training quick
  starts, an API reference, and a documented limitations section.
- `test.py` runnable XOR-training example.

### Verified
- All `Tensor` operations pass finite-difference gradient checks
  (analytic vs. numeric agreement to ~1e-9).

### Known limitations
- No broadcasting; element-wise ops require exactly matching shapes (scalar-tensor
  multiplication excepted).
- Python-scalar arithmetic such as `t - 5` / `5 - t` raises `ValueError`.
- `tensor / tensor` is unsupported (`TypeError`); division by a Python scalar works.
- Gradients cannot flow into a scalar (`shape ()`) tensor operand.
- `@` and `.T` only support 2D tensors; ReLU is the only built-in nonlinearity.
- `requires_grad` is a required argument on `Tensor(...)` (no default).
- No optimizers; parameters are updated manually via `param.data` / `param.grad`.

[Unreleased]: https://github.com/MrFluorine/denjigrad/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MrFluorine/denjigrad/releases/tag/v0.1.0
