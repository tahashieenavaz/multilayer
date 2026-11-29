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
```