# D6 message-trunk benchmark

`linear_vs_escnn.py` builds a four-linear, three-ReLU regular-representation
trunk. It uses a 2048-edge batch, 50 scalar inputs and two planar vectors per edge
(54 coordinates), 16 hidden regular fields (192 coordinates), float32 CPU tensors, and one PyTorch thread.

Reference run on Apple Silicon with PyTorch 2.13.0 and escnn 1.0.11:

| implementation | median forward | persistent tensor storage |
| --- | ---: | ---: |
| we3nn | 0.528 ms | 537.3 KiB |
| escnn | 0.726 ms | 570.1 KiB |

The script exits unsuccessfully if we3nn exceeds escnn by more than a 5%
timing-noise allowance or uses more persistent parameter/buffer storage.
Numbers above are one reference run; use the script for results on the current
machine and PyTorch build.

Persistent storage counts parameters and registered buffers. The script also
reports peak Python allocations via `tracemalloc`; tensor allocator peak
memory is backend-specific and should be measured with the relevant CPU/GPU
profiler for production workloads.

The reported we3nn storage includes version-invalidated expanded operators
cached during `no_grad()` inference. Training remains fully differentiable
and expands directly from the minimal learnable intertwiner coefficients.

`finite_ops.py` measures construction and forward time for 1, 4 and 16 D6
regular-field linear maps and for two tensor products (E1 × E1 and regular × E1).
Only the linear benchmark times a combined forward and backward step.
Both report learnable parameter counts and tensor storage.
