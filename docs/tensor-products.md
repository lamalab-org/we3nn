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

`KernelTensorProduct(features, filter_features, reduced_weights)` separates
fixed equivariant couplings from learnable coefficients. Its
`sample_kernel_basis(filter_features)` returns
`(..., weight_numel, output_dim, input_dim)`.

`SphericalKernelTensorProduct` can own a `RestrictedSphericalHarmonics`
evaluator. Its `forward_from_points(features, points, reduced_weights)`
evaluates the harmonics and contracts the kernel directly. Its
`sample_kernel_basis(points)` instead expands each matrix-valued basis
function. See the runnable [message-passing tutorial](message-passing.md).
Sampling a full basis is useful for inspection but can consume much more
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

## Multiplicity versus real coupling dimension

`clebsch_gordan(left, right, output)` returns tensors with shape
`(multiplicity, output_dim, left_dim, right_dim)`. For irreps, its leading
axis counts representation copies, as does `tensor_product_multiplicity`.
`finite_group_couplings` instead spans every independent real Hom-space path.
For a complex-type real irrep, one representation copy contributes two real
endomorphism directions. Neural tensor-product modules include those extra
directions automatically.

## Checkpoints

The grouped implementation can migrate older per-path checkpoints into a
matching implicit fully connected `uvw` module with automatic chunks.
This compatibility does not extend to custom chunk partitions or reordered
explicit blocks. Save the group, representation order, bandwidth, and wiring
configuration together with a model's state dictionary.
