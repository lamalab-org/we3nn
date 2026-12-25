# Citation and credits

## Cite we3nn

If you use we3nn in your research, please cite:

Rostislav Fedorov, Lilliana Flòrido Martins, Kevin Maik Jablonka, and Ganna
Gryn'ova. **WallpaperNet: A General Blueprint for Wallpaper-Group-Equivariant
Graph Neural Networks** (2026). [arXiv:2611.39891](https://arxiv.org/abs/2611.39891).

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

A machine-readable preferred citation is provided in
[CITATION.cff](https://github.com/lamalab-org/we3nn/blob/main/CITATION.cff).

## Relationship to e3nn and escnn

we3nn adapts [escnn](https://quva-lab.github.io/escnn/)'s representation-based
approach to an [e3nn](https://e3nn.org/)-style finite-group API. In particular,
feature representations determine allowed linear maps and nonlinearities,
and steerable kernels are parameterized by equivariant coupling spaces.

[e3nn](https://github.com/e3nn/e3nn) supplies the runtime circular and spherical
harmonic evaluators and O(3) representation machinery.
[escnn](https://github.com/QUVA-Lab/escnn) provides an optional independent
reference for interoperability checks. It is not required at runtime, and
we3nn does not claim complete compatibility with escnn's API.
Please also follow the respective projects' citation guidance when their
methods or software contribute to your work.

## Image provenance

The emblem adapts the public-domain
[Sphere symmetry group oh.svg](https://commons.wikimedia.org/wiki/File:Sphere_symmetry_group_oh.svg)
from Wikimedia Commons. Its geometry is retained, with a new palette, axis
marker styling, and vector wordmark. The unmodified source is included as
`docs/assets/oh-source.svg`. The lettering uses DejaVu Sans through matplotlib.

## License

we3nn is distributed under the
[MIT license](https://github.com/lamalab-org/we3nn/blob/main/LICENSE).
