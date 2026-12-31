# Development

## Local setup

```bash
git clone https://github.com/lamalab-org/we3nn.git
cd we3nn
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
pytest
```

The optional `reference` extra installs escnn for cross-library checks.
CI uses Python 3.10 for that environment because escnn's legacy dependencies
can be difficult to build with newer Python versions.

```bash
python -m pip install -e '.[test,reference]'
pytest -m escnn
```

## Verification

The test suite separates fast checks, optional escnn comparisons, and slower
mathematical or performance checks:

```bash
pytest -m 'not escnn and not slow'
pytest -m slow
python scripts/check_docs_examples.py
```

When adding a representation or layer, verify group composition,
representation dimensions, equivariance, and gradients as appropriate.
Compare coupling subspaces rather than individual basis tensors: independent
implementations can choose different signs or bases for the same space.

## Source-code map

| Path | Responsibility |
| --- | --- |
| `we3nn/groups.py`, `point_groups.py` | Planar groups, crystallographic groups, and real irrep catalogs. |
| `we3nn/representations.py`, `matrix_group.py` | Representations, direct sums, and supplied finite groups. |
| `we3nn/intertwiner.py`, `clebsch_gordan.py` | Equivariant linear and bilinear solution spaces. |
| `we3nn/embedding.py`, `harmonics.py` | O(3) restriction, decomposition, and angular evaluation. |
| `we3nn/nn/linear.py`, `nonlinearities.py` | Equivariant affine maps and permutation-basis nonlinearities. |
| `we3nn/nn/tensor_product.py`, `kernel_tensor_product.py` | Couplings, multiplicity wiring, and sampled kernels. |
| `we3nn/nn/field_type.py`, `representation_tensor.py` | Ordered field descriptions and runtime metadata. |
| `tests/` | Mathematical, API, gradient, and interoperability checks. |
| `benchmarks/` | Reproducible performance comparisons. |
| `docs/` | Documentation pages and site assets. |

## Build the documentation

```bash
python -m pip install -r docs/requirements.txt
python scripts/check_docs_examples.py
python -m mkdocs build --strict
python -m mkdocs serve
```

The checker executes Python fences in the README and top-level `docs/*.md` files.
The checker runs blocks in page order with a fresh namespace for each page.
Use `text` fences for signatures and pseudocode. Keep code examples small,
self-contained, and deterministic.

The documentation workflow checks examples and builds the site on pull
requests. Updates merged into `main` deploy to GitHub Pages; a manual run on
`main` can redeploy it. Build artifacts live in `site/` and are not source files.

## Visual assets

`docs/assets/we3nn.svg` is the vector brand image. It combines the octahedral
symmetry schematic with a red italic **w** and chrome **e3nn** wordmark.
It is a symmetry-element diagram, not a Cayley graph or a metrically exact
stereographic projection. Curves indicate mirrors; squares, triangles,
and ellipses indicate four-, three-, and twofold axes.

Regenerate with `python scripts/render_brand.py` after installing matplotlib.
Lettering is stored as vector paths, so the image does not depend on viewer
fonts. The source diagram and attribution are recorded in [credits](citing.md).
