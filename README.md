## Installation

Use PyPI for production: 

```bash
pip install multilayer
```

For development, first clone the repo then use `-e` flag. 

```bash
git clone git@github.com:tahashieenavaz/multilayer.git
pip install -e .
```

## Examples

### Basic Usage

```py
from multilayer import mlp

# use ↓

encoder = mlp(32 * 32, 10, 512)

# instead of ↓

encoder = torch.nn.Sequential(
    torch.nn.Linear(32 * 32, 512, bias=False),
    torch.nn.LayerNorm(512),
    torch.nn.GELU(),
    torch.nn.Linear(512, 10),
)
```

### Alias Functions

```python
from multilayer import multilayer, mlp

assert multilayer == mlp

# they are the same thing
```

### Customize Activation

You need to pass the activation function as a `torch.nn.Module`:

```python
from multilayer import mlp

feedforward = mlp(10, 37, 256, 512, 256, activation=torch.nn.Tanh)
```

```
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

Alternatively, you can pass a list of modules whose length must be equal to length of your hidden layers, if you wish to customize the activation of each layer:


```python
from multilayer import mlp

block = mlp(10, 37, 32, 64, 128, activation=[torch.nn.ReLU, torch.nn.Tanh, torch.nn.SiLU])
```