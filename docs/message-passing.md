# Equivariant message passing

A graph layer can combine invariant radial weights, equivariant angular
features, and source-node fields:

$$m_{ij}=\sum_p w_p(\lVert r_{ij}\rVert)\,C_p(x_j\otimes Y(r_{ij})),
\qquad x'_i=\sum_{j\in\mathcal N(i)}m_{ij}.$$

Here $C_p$ is a finite-group intertwiner. The kernel constructs the maps
from the feature and harmonic representations. The radial network learns
the scalar weights $w_p$.

The example below builds directed edges for a small complete graph and
predicts vector messages under `D4h`. It needs no graph-library dependency.

```python
import torch
from we3nn import group, RepresentationTensor

torch.manual_seed(0)
G = group.point_group("D4h")
fields = 2 * G.standard_representation
harmonics = group.RestrictedSphericalHarmonics(G, degrees=[0, 1, 2])
kernel = group.nn.SphericalKernelTensorProduct(
    fields, harmonics, fields, connection_mode="uvu"
)
radial = torch.nn.Sequential(
    torch.nn.Linear(1, 16), torch.nn.SiLU(),
    torch.nn.Linear(16, kernel.weight_numel),
)

n = 5
positions = torch.randn(n, 3)
features = torch.randn(n, fields.size)
source, target = torch.where(~torch.eye(n, dtype=torch.bool))

def aggregate(pos, x):
    edge_vectors = pos[source] - pos[target]
    distances = edge_vectors.norm(dim=-1, keepdim=True)
    weights = radial(distances)
    messages = kernel.forward_from_points(
        RepresentationTensor(x[source], fields), edge_vectors, weights
    ).tensor
    return x.new_zeros(n, fields.size).index_add(0, target, messages)

output = aggregate(positions, features)
assert output.shape == (n, fields.size)
loss = output.square().mean()
loss.backward()
assert radial[0].weight.grad is not None
```

## Verify spatial and feature transformations together

Both coordinates and node features must transform. Distances stay invariant,
so the same radial network remains valid under the group action:

```python
for g in G.elements:
    spatial = G.standard_representation.matrix(g, dtype=positions.dtype)
    feature_action = fields.matrix(g, dtype=features.dtype)
    transformed = aggregate(positions @ spatial.T, features @ feature_action.T)
    torch.testing.assert_close(
        transformed, output @ feature_action.T, atol=3e-5, rtol=3e-5
    )
```

Sum aggregation also respects node relabeling when edge indices are relabeled
consistently. In a real model, use a symmetry-compatible neighbor rule, such
as a distance cutoff with consistent treatment of boundary ties. Periodic
images and lattice-relative features require application-specific construction.
The point-group library does not construct these for you.

## Choosing hidden features

For nonlinear message MLPs, regular fields permit arbitrary pointwise scalar
activations through `PointActiv`. For smaller irrep or vector fields, use
valid tensor-product nonlinearities or invariant gates. ReLU directly on a
Cartesian vector is generally not equivariant.

The radial MLP above uses distances only. It can also receive scalar chemical
features or other invariants. Passing raw vector components into that MLP
would remove the guarantee.

For larger graphs, start with the [performance guide](performance.md):
restrict the harmonic band, inspect `weight_numel`, and choose channel wiring
before increasing the radial network width.
