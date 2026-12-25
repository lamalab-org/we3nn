<p align="center">
  <img src="docs/assets/we3nn.svg" width="420" alt="we3nn: point-group equivariance. A red w extends the chrome e3nn wordmark beneath an octahedral symmetry diagram.">
</p>

<p align="center">
  <strong>Point-group equivariant neural networks in PyTorch.</strong><br>
  <a href="https://lamalab-org.github.io/we3nn/">Documentation</a> ·
  <a href="https://lamalab-org.github.io/we3nn/getting-started/">Quick start</a> ·
  <a href="https://arxiv.org/abs/2611.39891">Paper</a>
</p>

**we3nn extends the e3nn ecosystem to finite point groups**, adapting
[escnn](https://quva-lab.github.io/escnn/)'s representation-based approach to
an [e3nn](https://e3nn.org/)-style API. It combines explicit finite-group
representations and equivariant maps with e3nn's harmonic evaluators.
escnn is an optional reference dependency; e3nn and PyTorch are runtime dependencies.

- **Groups:** planar cyclic and dihedral groups, plus all 32 crystallographic point groups.
- **Layers:** equivariant linear maps, pointwise activations on permutation representations, and complete finite-group tensor products.
- **Geometry:** circular and restricted spherical harmonics, with steerable kernels for message passing.
- **PyTorch integration:** ordinary tensors, autograd, and optional representation metadata checks.

The library supplies point-group operations. Lattice translations, screw axes,
glide translations, and crystal-frame standardization belong to the application.

## Installation

Requires Python 3.10 or later.

```bash
python -m pip install git+https://github.com/lamalab-org/we3nn.git
```

## Quick start

Build a network equivariant to the full octahedral group, including reflections:

```python
import torch
from we3nn import group

G = group.point_group("Oh")
features = 2 * G.trivial_repr + G.standard_representation
hidden = 2 * G.regular_representation()

model = torch.nn.Sequential(
    group.nn.WELinear(features, hidden),
    group.nn.PointActiv(hidden, torch.relu),
    group.nn.WELinear(hidden, features),
)
x = torch.randn(16, features.size)
y = model(x)  # shape: (16, 5)
```

Continue with [representations and equivariance](https://lamalab-org.github.io/we3nn/concepts/),
[message passing](https://lamalab-org.github.io/we3nn/message-passing/),
or [performance guidance](https://lamalab-org.github.io/we3nn/performance/).

## Citation

If you use we3nn in your research, please cite
[WallpaperNet: A General Blueprint for Wallpaper-Group-Equivariant Graph Neural Networks](https://arxiv.org/abs/2611.39891):

```bibtex
@misc{fedorov2026wallpapernet,
  title         = {WallpaperNet: A General Blueprint for Wallpaper-Group-Equivariant Graph Neural Networks},
  author        = {Rostislav Fedorov and Lilliana Flòrido Martins and Kevin Maik Jablonka and Ganna Gryn'ova},
  year          = {2026},
  eprint        = {2611.39891},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.39891}
}
```

## Contributing

See the [development guide](https://lamalab-org.github.io/we3nn/development/) for
local setup, tests, benchmarks, and the source-code map.
Report bugs or request features through [GitHub Issues](https://github.com/lamalab-org/we3nn/issues).

[MIT license](LICENSE).
