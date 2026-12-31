# API guide

Import `from we3nn import group` for the finite-group API. The same core
objects are also exported directly from `we3nn`; neural layers live in
`we3nn.nn` and `group.nn`. This is a separate namespace from `e3nn.o3`.

## Groups and representations

| Entry point | Contract |
| --- | --- |
| `point_group(symbol)` | Cached crystallographic group from a Hermann–Mauguin or Schoenflies symbol. |
| `crystallographic_point_groups()` | All 32 crystallographic groups. |
| `CyclicGroup(n)`, `DihedralGroup(n)` | Planar rotations, or planar rotations and reflections. |
| `MatrixFiniteGroup(...)` | Group supplied by element labels and operation tables. |
| `G.elements`, `G.generators` | Deterministic group elements and generating elements. |
| `G.combine(g, h)`, `G.inverse(g)` | Multiplication and inversion. |
| `G.irrep_ids()`, `G.irrep(*id)` | Inspect and select the real irrep catalog of a built-in group. |
| `G.trivial_repr`, `G.standard_representation` | Invariant scalar and standard spatial action. |
| `G.regular_representation()` | Permutation action on one coordinate per group element. |
| `rep.size`, `rep.dim` | Coordinate dimension. |
| `rep.matrix(g, dtype=..., device=...)` | Matrix acting on feature coordinates. |
| `a * rep1 + b * rep2` | Ordered direct sum of repeated fields. |

See [group conventions](groups.md) and
[source definitions](https://github.com/lamalab-org/we3nn/blob/main/we3nn/representations.py).

## Tensor metadata

`RepresentationTensor(tensor, representation_or_field_type)` wraps a tensor
with its transformation law. Access data through `.tensor` and metadata
through `.field_type`. `FieldType.wrap(tensor)` provides the same association.
A field type records ordered fields; two equal total dimensions need not
represent compatible feature spaces.

The library supports ordinary `torch.Tensor` inputs. Tensor products warn
when metadata is absent, and return a typed result only when all their
representation-carrying inputs are typed.

## Linear maps and activations

```text
WELinear(in_type, out_type, bias=True, initialize=True,
         *, backend="auto", execution="dense")
PointActiv(representation, activation)
```

`in_type` and `out_type` accept a representation or `FieldType`. Inputs have
shape `(..., in_type.size)`; outputs have shape `(..., out_type.size)`.
Biases live only in invariant output directions. `expand_parameters()`
returns the expanded weight and bias.

`PointActiv` applies a callable elementwise only in a supported permutation
basis. `group.nn.ReLU` and `ELU` are convenience layers using `FieldType`.
`SequentialModule` offers typed composition; the quick start also demonstrates
ordinary `torch.nn.Sequential`.

## Angular evaluators

```text
CircularHarmonics(space_or_group, max_frequency=None, normalization="component")
RestrictedSphericalHarmonics(space_or_group=None, degrees=None, *,
                            group=None, ls=None, normalize=True,
                            normalization="component", embedding=None, basis="o3")
```

Circular input is an angle tensor `(...)`; spherical input is `(..., 3)`.
Outputs are ordinary tensors with feature dimension given by `.out_type.size`.
`.out_type` and `.rep_out` describe their finite-group action.
Use `degrees` explicitly to select a band; see [harmonics](harmonics.md).
`O3Embedding` and `restrict_o3` provide explicit restriction and decomposition
when a custom embedding is needed.

## Tensor products

```text
TensorProduct(in1_type, in2_type, out_type, instructions=None, *,
              block_instructions=None, in1_chunks=None, in2_chunks=None,
              out_chunks=None, connection_mode="uvw",
              internal_weights=True, shared_weights=True)
KernelTensorProduct(rep_in, rep_filter, rep_out, *, shared_weights=False, ...)
SphericalKernelTensorProduct(rep_in, rep_filter, rep_out, *,
                             harmonics=None, shared_weights=False, ...)
```

`TensorProduct` and `FullyConnectedTensorProduct` evaluate
`module(x, y, weight=None)`. The internal-weight default learns parameters;
external weights have final dimension `.weight_numel`.
`FullTensorProduct` produces unprojected product coordinates without weights.

Kernel modules require external weights. A spherical kernel can receive a
`RestrictedSphericalHarmonics` module as `rep_filter`, then evaluate
`forward_from_points(features, points, reduced_weights)`.

Inspect `.in1_type`, `.in2_type`, `.out_type`, `.weight_numel`, `.weight_layout`,
and the chunk collections. `MultiplicityChunkSpec` partitions field indices;
`TensorProductBlockInstruction` addresses chunks and specifies a connection
mode. See [wiring and weight layouts](tensor-products.md).

## Mathematical utilities

| Function | Result |
| --- | --- |
| `intertwiner_basis(rep_in, rep_out)` | Basis of equivariant linear maps; shape `(paths, out_dim, in_dim)`. |
| `invariant_basis(rep)` | Basis for vectors fixed by every group operation. |
| `clebsch_gordan(left, right, output)` | When both inputs and the output are `Irrep` objects, returns one normalized map for each occurrence of the output irrep in the product. Otherwise returns a basis of all equivariant bilinear maps. |
| `tensor_product_multiplicity(left, right, output)` | Number of output-irrep copies. |
| `finite_group_couplings(left, right, output)` | Basis of all real equivariant bilinear maps. |
| `tensor_product_representation(left, right)` | Representation on product coordinates. |
| `subspace_distance`, `subspace_diagnostics` | Compare numerical subspaces without relying on basis signs/order. |

Both `clebsch_gordan` and `finite_group_couplings` return tensors of shape
`(number_of_maps, output_dim, left_dim, right_dim)`. Each slice along the
first axis describes one map from the two input fields to the output field.

See [how layers construct their maps](concepts.md#tensor-products-produce-new-feature-types)
and [why a single copy can admit two maps](tensor-products.md#multiple-real-maps-for-one-output-copy).

## Graph utilities

`we3nn.utils` (also available through `group.utils`) provides `scatter_sum`,
`scatter`, `edge_radial_basis`, and `edge_wa_joint_features` for aggregation
and planar geometric features. These helpers do not infer graph topology
or periodic boundary conditions. Consult their
[source signatures](https://github.com/lamalab-org/we3nn/blob/main/we3nn/utils.py)
when integrating an existing graph pipeline.
