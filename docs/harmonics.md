# Harmonics

## Circular features

`CircularHarmonics` evaluates planar angles through
`e3nn.o3.spherical_harmonics_alpha`, adapting ordering, normalization, and
representation metadata to the finite group. Use it with the planar cyclic
and dihedral classes.

```python
import torch
from we3nn import group

G = group.DihedralGroup(6)
angular = group.CircularHarmonics(G, max_frequency=3)
angles = torch.linspace(0, 2 * torch.pi, 16)
values = angular(angles)
assert values.shape == (16, angular.out_type.size)
```

Without an explicit cutoff, the full finite-group defaults are
$L(C_n)=\lfloor n/2\rfloor$ and $L(D_n)=n$. Frequencies run from zero through
that cutoff. These defaults provide irrep coverage, not a task-specific
accuracy optimum.

## Restricted spherical harmonics

`RestrictedSphericalHarmonics` evaluates `e3nn.o3.spherical_harmonics` at 3D
vectors. `PointGroup` uses its native Cartesian action; planar groups are
embedded in O(3) by fixing the z coordinate.

```python
G = group.point_group("Oh")
harmonics = group.RestrictedSphericalHarmonics(
    G, degrees=[0, 1, 2], normalize=True, normalization="component"
)
vectors = torch.randn(16, 3)
y = harmonics(vectors)
assert y.shape == (16, 9)  # 1 + 3 + 5
```

`normalize=True` evaluates angular features on normalized directions.
`normalization` accepts `"component"`, `"norm"`, and `"integral"`.
Zero-length edges have no physical direction; exclude self-edges when
constructing directional messages unless your model defines their treatment.

## Choosing coordinates and bandwidth

```python
adapted = group.RestrictedSphericalHarmonics(
    G, degrees=[0, 1, 2], basis="finite_irreps"
)
y_adapted = adapted(vectors)
assert y_adapted.shape == y.shape
```

The default `basis="o3"` retains e3nn's coordinates.
`basis="finite_irreps"` applies a numerical change of basis to finite-group
irrep coordinates, retaining all multiplicities. It does not discard
nontrivial irreps or project onto invariant features only. Different valid
bases may differ in signs, ordering, and rotations among equivalent copies.

Omitting `degrees` selects the smallest full band containing every real
irrep (`0` through `9` for `Oh`). Explicit low degrees are often substantially
cheaper and should be selected using validation on your task. Learnable
finite-group kernels still use all coupling paths allowed by those selected
representations.

See [message passing](message-passing.md) for a radial network coupled to
these angular features.
