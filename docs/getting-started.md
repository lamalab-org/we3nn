# Getting started

## Install

Use Python 3.10 or later. Installation from the repository includes PyTorch
and e3nn (`>=0.6,<0.7`); escnn is not required for normal use.

```bash
python -m pip install git+https://github.com/lamalab-org/we3nn.git
```

For an editable checkout and tests, see [development](development.md).

## Build an equivariant network

A feature representation describes the final axis of a tensor. Here each
sample contains two invariant scalars followed by a Cartesian vector.
The hidden representation is two copies of the regular representation,
whose coordinates are permuted by group operations.

```python
import torch
from we3nn import group

torch.manual_seed(0)
G = group.point_group("Oh")
features = 2 * G.trivial_repr + G.standard_representation
hidden = 2 * G.regular_representation()

model = torch.nn.Sequential(
    group.nn.WELinear(features, hidden),
    group.nn.PointActiv(hidden, torch.relu),
    group.nn.WELinear(hidden, features),
)
x = torch.randn(16, features.size)
y = model(x)
assert y.shape == (16, 5)
```

`Oh` has 48 elements, so each regular field has 48 coordinates and `hidden`
has 96. This makes pointwise nonlinearities convenient, but also makes field
counts different from scalar channel counts.

## Check the transformation law

For row-vector batches, transform coordinates by right-multiplying the
transpose of the representation matrix. This checks every operation of the
group, including reflections:

```python
for g in G.elements:
    rho = features.matrix(g, dtype=x.dtype)
    torch.testing.assert_close(
        model(x @ rho.T), y @ rho.T, atol=2e-5, rtol=2e-5
    )
```

The two scalars are unchanged by every operation; the last three coordinates
transform as a vector. The tolerance accounts for floating-point arithmetic.

## Optional representation checks

A tensor's shape does not identify its representation. Wrap inputs to check
representation compatibility and propagate metadata through layers:

```python
from we3nn import RepresentationTensor

typed_x = RepresentationTensor(x, features)
typed_y = model(typed_x)
torch.testing.assert_close(typed_y.tensor, y)
```

Tensor products emit `MissingRepresentationMetadataWarning` for raw inputs.
When all representation-carrying inputs are wrapped, they validate metadata
and return a wrapped output. Mixed wrapped/raw tensor-product inputs warn
and return an ordinary tensor. Reduced scalar weights need no wrapper.

Next: [the mathematical construction](concepts.md) or
[a complete message-passing example](message-passing.md).
