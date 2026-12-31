# Tensor products and kernels

## Choose an operation

| Module in `group.nn` | Purpose | Weights |
| --- | --- | --- |
| `TensorProduct` | Select or combine equivariant coupling paths | Internal or external |
| `FullyConnectedTensorProduct` | Include every compatible path | Internal or external |
| `FullTensorProduct` | Unprojected Kronecker product in product coordinates | None |
| `KernelTensorProduct` | Couple features to externally evaluated filters | External |
| `SphericalKernelTensorProduct` | Couple features to restricted e3nn spherical harmonics | External |

All validate representation metadata when inputs are wrapped. Tensor shapes
alone cannot distinguish representations with equal dimensions.

## Couple two feature fields

```python
import torch
from we3nn import group, RepresentationTensor

G = group.DihedralGroup(6)
vector = G.standard_representation()
left = 2 * vector
output = 3 * G.trivial_repr
product = group.nn.FullyConnectedTensorProduct(left, vector, output)
x = RepresentationTensor(torch.randn(12, left.size), left)
y = RepresentationTensor(torch.randn(12, vector.size), vector)
z = product(x, y)
assert z.tensor.shape == (12, output.size)
```

By default, reduced weights are trainable parameters shared over samples.
With `internal_weights=False`, supply weights as the third argument.
`shared_weights=True` expects `(weight_numel,)`; `False` expects
`(..., weight_numel)` matching the leading sample dimensions. Only invariant
quantities may determine these weights if equivariance is to be preserved.

## Kernel bases

Construct `kernel = group.nn.KernelTensorProduct(rep_in, rep_filter, rep_out)`.
Call `kernel(features, filter_features, reduced_weights)` with the sampled
features and invariant coefficients. Its
`sample_kernel_basis(filter_features)` returns
`(..., weight_numel, output_dim, input_dim)`.

`SphericalKernelTensorProduct` can own a `RestrictedSphericalHarmonics`
evaluator. Its `forward_from_points(features, points, reduced_weights)`
evaluates the harmonics and contracts the kernel directly. Its
`sample_kernel_basis(points)` instead expands each matrix-valued basis
function. See the runnable [message-passing tutorial](message-passing.md).
Point evaluation requires an attached harmonic evaluator. Sampling the basis
requires weighted blocks throughout. Sampling a full basis is useful for inspection but can consume much more
memory than directly evaluating messages.

## Connection modes

For multiplicities $U$, $V$, and $W$ of a compatible representation triple:

- **`uvw`** independently mixes every left/right field pair into every output field.
- **`uvu`** pairs left and output occurrences, requiring $W=U$ for each compatible block.

For $P$ independent real coupling directions, the corresponding reduced
weight counts are $UVWP$ and $UVP$. `uvu` is a restriction on channel wiring,
not an equivalent faster implementation of an arbitrary `uvw` model.
A separate equivariant linear layer can mix output channels afterward.

## Chunks and mixed connection modes

A chunk is a group of fields carrying the same representation. By default,
all occurrences of an equal representation form one chunk, even when they
are noncontiguous. Chunk indices address these groups, not coordinates or
individual fields.

This example splits eight scalar fields into two independently wired groups:

```python
scalar_fields = 8 * G.trivial_repr
filter_fields = G.trivial_repr
chunks = [
    group.nn.MultiplicityChunkSpec(tuple(range(0, 4))),
    group.nn.MultiplicityChunkSpec(tuple(range(4, 8))),
]
mixed = group.nn.TensorProduct(
    scalar_fields, filter_fields, scalar_fields,
    in1_chunks=chunks,
    out_chunks=chunks,
    block_instructions=[
        group.nn.TensorProductBlockInstruction(0, 0, 0, connection_mode="uvu"),
        group.nn.TensorProductBlockInstruction(1, 0, 1, connection_mode="uvw"),
    ],
)
result = mixed(
    RepresentationTensor(torch.randn(12, 8), scalar_fields),
    RepresentationTensor(torch.randn(12, 1), filter_fields),
)
assert result.tensor.shape == (12, 8)
assert mixed.weight_numel == 4 + 16
```

Explicit chunk specs must cover every field exactly once; each chunk must
have a single representation. Field order within a chunk determines
occurrence pairing. Inspect `in1_chunks`, `in2_chunks`, `out_chunks`, and
`weight_layout` before building a radial head for a custom plan.

`block_instructions` may select different connection modes per block.
External weights are concatenated in block-instruction order, with shapes
and slices exposed through `weight_layout`. Reordering blocks therefore
changes checkpoint and external-weight semantics. Custom chunks also use
block-contiguous weights. The implicit fully connected `uvw` mode with
automatic chunks retains its established output/left/right/coupling ordering.

`instructions` is the alternative field-level API. It cannot be combined
with `block_instructions`. For automatically grouped products, the exposed
`instructions` sequence is lazy: avoid materializing it for large field counts.

## Multiple real maps for one output copy

Consider a scalar $s$ and a planar vector $v$ under sixfold rotations.
The product contains one vector copy. Two independent maps are allowed,
$sv$ and $sJv$, where $J$ rotates a vector by 90 degrees. Both commute
with all six rotations. Adding a reflection rules out the second map
because a reflection reverses the sense of rotation.

```python
from we3nn import group

for G, expected in [(group.CyclicGroup(6), 2), (group.DihedralGroup(6), 1)]:
    scalar, vector = G.trivial_repr, G.standard_representation
    assert group.tensor_product_multiplicity(scalar, vector, vector) == 1
    assert group.clebsch_gordan(scalar, vector, vector).shape == (1, 2, 1, 2)
    maps = group.finite_group_couplings(scalar, vector, vector)
    assert maps.shape == (expected, 2, 1, 2)
    layer = group.nn.TensorProduct(scalar, vector, vector)
    assert layer.weight_numel == expected
```

The vector occurs once in each product, so `clebsch_gordan` returns one
map in both cases. The number of independent weights differs. Under
$C_6$ the layer can learn $a s v + b s Jv$. Under $D_6$ only $a s v$
is allowed. If a radial network supplies the weights, its final layer
therefore needs two outputs for this $C_6$ example and one for $D_6$.
Use `layer.weight_numel` for this width.

## Checkpoints

The grouped implementation can migrate older per-path checkpoints into a
matching implicit fully connected `uvw` module with automatic chunks.
This compatibility does not extend to custom chunk partitions or reordered
explicit blocks. Save the group, representation order, bandwidth, and wiring
configuration together with a model's state dictionary.
