# Making models and messages faster

Measure construction time, forward time, backward time, and memory separately.
The best choice depends on the group, field multiplicities, device, and batch
size. These options preserve equivariance, but some change model capacity.

## 1. Control the harmonic band

Choose explicit `degrees`, for example `[0, 1, 2]`, when full irrep coverage
is unnecessary. The default `Oh` band reaches degree 9, which carries many
more angular coordinates and coupling paths. Lowering the band changes the
model's angular expressiveness; compare validation accuracy as well as speed.

Construct groups, harmonics, and kernel modules once in `__init__`, then reuse
them. Their representation and coupling construction should not occur inside
the training forward pass.

## 2. Reduce radial output size with channel wiring

The radial MLP emits `kernel.weight_numel` scalars per edge. Inspect this
number before allocating a large edge batch. A compatible multiplicity block
with $U,V,W$ fields and $P$ coupling directions uses $UVWP$ weights in `uvw`
mode; `uvu` requires $W=U$ and uses $UVP$.

```python
from we3nn import group

G = group.DihedralGroup(6)
fields = 8 * G.standard_representation()
filter_rep = G.trivial_repr
full = group.nn.KernelTensorProduct(fields, filter_rep, fields)
paired = group.nn.KernelTensorProduct(
    fields, filter_rep, fields, connection_mode="uvu"
)
assert full.weight_numel == 8 * paired.weight_numel
```

`uvu` pairs left/output channel occurrences; it removes independent mixing
weights. Follow it with `WELinear` when the architecture needs channel mixing,
or use [mixed block instructions](tensor-products.md#chunks-and-mixed-connection-modes)
to retain full mixing only where needed.

## 3. Choose linear execution independently of the model

`WELinear(..., execution=...)` provides four strategies for the same
parameterized linear map:

| Strategy | Behavior |
| --- | --- |
| `dense` (default) | Expand the global dense operator; cache it during no-gradient inference. |
| `direct` | Contract reduced weights with representation structure without expanding a global weight matrix. |
| `auto` | Use direct execution when gradients are enabled and all pairs favor it. Otherwise use dense execution. |
| `auto_hybrid` | Mix direct and pair-local dense execution. Use global dense execution if no pair favors direct. |

Benchmark the strategies with your actual shapes; `direct` is not guaranteed
to be faster. `backend="structured"` or `"generic"` controls basis
construction, independently of execution. `expand_parameters()` returns the
physical dense operator for inspection under every strategy.

## 4. Avoid unnecessary expansions

Use `forward_from_points` to evaluate spherical-kernel messages directly.
Materializing a sampled basis has size
`edges × weight_numel × output_dim × input_dim`; reserve
`sample_kernel_basis` for analysis or a measured reuse benefit.

Grouped products already batch repeated representation triples. Avoid
converting their lazy `instructions` to a list. Custom multiplicity chunks
control wiring, not a guaranteed execution-time reduction.

## 5. Benchmark the full workload

Use representative edge counts, dtype, device, and thread counts. Warm up
before timing, synchronize accelerator work, and measure gradients separately
from `torch.no_grad()` inference. Include the radial network and aggregation
when comparing message layers. Never reuse detached inference outputs during
training.

Repository benchmarks:

```bash
python benchmarks/finite_ops.py
python benchmarks/linear_vs_escnn.py
```

The first measures construction and forward passes for linear layers and
tensor products. It also times a forward and backward step for linear layers. The second compares a D6 regular-representation trunk with escnn
when the optional reference dependency is installed. It measures latency and
persistent parameter/buffer storage; Python allocation statistics are not a
substitute for tensor-device peak memory. See the
[benchmark protocol](https://github.com/lamalab-org/we3nn/blob/main/benchmarks/README.md).
