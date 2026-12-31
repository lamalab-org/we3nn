# Groups and representations

## Crystallographic point groups

Use `point_group()` with a short Hermann–Mauguin or Schoenflies symbol.
Aliases return the same cached group, including `S6` for `C3i`.
`crystallographic_point_groups()` returns all 32 groups in the order below.
The catalog follows the [IUCr crystallographic point-group classification](https://www.iucr.org/what-we-do/education/pamphlets/symmetry).

| Crystal system | Hermann–Mauguin symbols | Schoenflies symbols |
| --- | --- | --- |
| Triclinic | `1`, `-1` | `C1`, `Ci` |
| Monoclinic | `2`, `m`, `2/m` | `C2`, `Cs`, `C2h` |
| Orthorhombic | `222`, `mm2`, `mmm` | `D2`, `C2v`, `D2h` |
| Tetragonal | `4`, `-4`, `4/m`, `422`, `4mm`, `-42m`, `4/mmm` | `C4`, `S4`, `C4h`, `D4`, `C4v`, `D2d`, `D4h` |
| Trigonal | `3`, `-3`, `32`, `3m`, `-3m` | `C3`, `C3i`, `D3`, `C3v`, `D3d` |
| Hexagonal | `6`, `-6`, `6/m`, `622`, `6mm`, `-6m2`, `6/mmm` | `C6`, `C3h`, `C6h`, `D6`, `C6v`, `D3h`, `D6h` |
| Cubic | `23`, `m-3`, `432`, `-43m`, `m-3m` | `T`, `Th`, `O`, `Td`, `Oh` |

```python
from we3nn import group

G = group.point_group("m-3m")  # same object as point_group("Oh")
vector = G.standard_representation  # faithful 3D Cartesian action
scalar = G.trivial_repr
layer = group.nn.WELinear(2 * scalar + vector, 4 * scalar + 2 * vector)
harmonics = group.RestrictedSphericalHarmonics(G, degrees=[0, 1, 2])
axial_vector = G.restrict_o3("1e")
embedding = group.point_group_o3(G)
```

Each group supplies elements, generators, multiplication and inverses, a
regular representation, and a complete catalog of real irreps. Use these
representations with `WELinear`, tensor products and spherical kernels. Use `G.irrep_ids()` to discover
IDs and `G.irrep(*irrep_id)` to select an irrep. Axial groups reuse the IDs of
their abstract cyclic/dihedral models. For `T`, `O` and `Td`, the IDs are `(0,)` for the trivial
irrep, `(2,)` for traceless diagonal quadratics and `(3,)` for Cartesian
vectors; `O` and `Td` also have `(1,)` for coordinate-permutation parity and
`(4,)` for its vector twist. Centrosymmetric extensions append a parity bit:
`0` means even under inversion and `1` means odd. Complex-type real irreps
of `T`, `Th` and cyclic models retain their two-dimensional endomorphism
metadata. In `Oh`, the polar vector has ID `(3, 1)` and the axial vector
has ID `(3, 0)`.

Coordinates are orthonormal Cartesian coordinates, with the principal axis
along z and secondary twofold axes along x. `Cs` reverses z.
The vertical mirror generator in $C_{nv}$ reverses y. Cubic groups use coordinate-axis rotations; `T` and `Td` preserve
the tetrahedron with vertices `(1,1,1)`, `(1,-1,-1)`, `(-1,1,-1)`, `(-1,-1,1)`.
These are fixed representative orientations, not space-group setting or
fractional-coordinate conversions. The API covers point groups; it does not
model lattice translations, screw axes or glide translations.

`point_group("D4")` uses proper 3D rotations, whereas the existing
`dihedral_group(4)` keeps its planar rotation/reflection action. Their group
objects and representations are distinct. Circular harmonics continue to
use the planar classes. Spherical harmonics choose the native 3D embedding
for `PointGroup`; an explicit `O3Embedding` can override it. Omitting
`degrees` selects the smallest band `0, ..., L` containing every real irrep
at least once (`L=9` for `Oh`). Use explicit degrees for a smaller filter.
Both `basis="o3"` and `basis="finite_irreps"` are supported.


## Planar groups

`group.CyclicGroup(n)` represents planar rotations. Its real irreps use
`G.irrep(k)`. `group.DihedralGroup(n)` includes planar reflections and uses
`G.irrep(j, k)`; `(0, 0)` is scalar and `(1, 1)` is the standard vector for
`n > 2`. The lowercase factories `cyclic_group` and `dihedral_group` are
also available. Reuse a single group instance when composing representations.

## Inspecting representations

```python
from we3nn import group

G = group.point_group("D4h")
for irrep_id in G.irrep_ids():
    rep = G.irrep(*irrep_id)
    assert rep.size > 0

fields = 3 * G.trivial_repr + 2 * G.standard_representation
assert fields.size == 9
assert G.order() == 16
```

Representations expose `.size` (also `.dim`), `.matrix(g, dtype=..., device=...)`,
and their group. Use addition and integer multiplication to build direct sums.
`FieldType` additionally stores the ordered list of fields, which matters for
[tensor-product chunking](tensor-products.md#chunks-and-mixed-connection-modes).

## Supplied finite groups

`MatrixFiniteGroup` accepts deterministic element labels, multiplication and
inverse tables, and an identity index. Elements need not be matrices.
Attach an orthogonal representation with `G.representation(...)`, then use
`intertwiner_basis`, `WELinear`, and tensor products. Automatic irrep enumeration
and character-theory decomposition require an irrep catalog and are not
provided for an arbitrary supplied group.
