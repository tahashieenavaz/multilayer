# multilayer

[![PyPI version](https://img.shields.io/pypi/v/multilayer)](https://pypi.org/project/multilayer/)
[![PyPI downloads](https://img.shields.io/pypi/dm/multilayer)](https://pypi.org/project/multilayer/)
[![Python versions](https://img.shields.io/pypi/pyversions/multilayer)](https://pypi.org/project/multilayer/)
[![License](https://img.shields.io/pypi/l/multilayer)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/tahashieenavaz/multilayer)](https://github.com/tahashieenavaz/multilayer/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/tahashieenavaz/multilayer)](https://github.com/tahashieenavaz/multilayer/network/members)
[![GitHub issues](https://img.shields.io/github/issues/tahashieenavaz/multilayer)](https://github.com/tahashieenavaz/multilayer/issues)
[![GitHub last commit](https://img.shields.io/github/last-commit/tahashieenavaz/multilayer)](https://github.com/tahashieenavaz/multilayer/commits)
[![GitHub contributors](https://img.shields.io/github/contributors/tahashieenavaz/multilayer)](https://github.com/tahashieenavaz/multilayer/graphs/contributors)
[![Built with PyTorch](https://img.shields.io/badge/Built%20with-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

**A lightweight PyTorch utility for building multilayer perceptrons (MLPs) with minimal boilerplate.**

`multilayer` provides a simple, flexible interface for constructing feedforward neural networks without manually defining repetitive `Linear`, normalization, and activation layers.

## Installation

Install the latest stable release from PyPI:

```bash
pip install multilayer
```

### Install from Source

To install the latest development version, clone the repository and install it in editable mode:

```bash
git clone git@github.com:tahashieenavaz/multilayer.git
cd multilayer
pip install -e .
```

## Usage

### Basic Usage

Create a multilayer perceptron with a single function call:

```python
import torch
from multilayer import mlp

encoder = mlp(32 * 32, 10, 512)
```

This is equivalent to manually defining the following PyTorch module:

```python
encoder = torch.nn.Sequential(
    torch.nn.Linear(32 * 32, 512, bias=False),
    torch.nn.LayerNorm(512),
    torch.nn.GELU(),
    torch.nn.Linear(512, 10),
)
```

The `mlp` function automatically constructs the corresponding network architecture, reducing boilerplate and keeping your model definitions concise.

### Function Aliases

`multilayer` and `mlp` are interchangeable aliases:

```python
from multilayer import multilayer, mlp

assert multilayer == mlp
```

Both functions provide exactly the same functionality.

### Custom Activation Functions

By default, `mlp` uses GELU as its activation function. You can customize this behavior by passing a PyTorch activation module.

For example, to use `Tanh` instead:

```python
import torch
from multilayer import mlp

feedforward = mlp(
    10,
    37,
    256,
    512,
    256,
    activation=torch.nn.Tanh,
)
```

This produces the following architecture:

```text
Sequential(
  (0): Linear(in_features=10, out_features=256, bias=False)
  (1): LayerNorm((256,), eps=1e-05, elementwise_affine=True, bias=True)
  (2): Tanh()
  (3): Linear(in_features=256, out_features=512, bias=False)
  (4): LayerNorm((512,), eps=1e-05, elementwise_affine=True, bias=True)
  (5): Tanh()
  (6): Linear(in_features=512, out_features=256, bias=False)
  (7): LayerNorm((256,), eps=1e-05, elementwise_affine=True, bias=True)
  (8): Tanh()
  (9): Linear(in_features=256, out_features=37, bias=True)
)
```

### Layer-Specific Activation Functions

For more granular control, you can provide a list of activation modules.

The list must contain exactly one activation per hidden layer, allowing you to use different activation functions throughout the network.

```python
import torch
from multilayer import mlp

block = mlp(
    10,
    37,
    32,
    64,
    128,
    activation=[
        torch.nn.ReLU,
        torch.nn.Tanh,
        torch.nn.SiLU,
    ],
)
```

This allows you to mix and match activation functions while keeping the network definition compact.

## License

See the repository for license information.