"""Crystallographic point groups in orthonormal Cartesian coordinates.

The principal axis is z, with secondary twofold axes along x. These actions
are distinct from the planar actions of :class:`DihedralGroup`.
"""

from functools import cached_property, lru_cache
import math

import torch

from .groups import cyclic_group, dihedral_group
from .matrix_group import MatrixFiniteGroup
from .representations import Irrep, Representation


# Short Hermann--Mauguin symbols, in crystallographic order.
_SYMBOLS = {
    "1": "C1", "-1": "Ci", "2": "C2", "m": "Cs", "2/m": "C2h",
    "222": "D2", "mm2": "C2v", "mmm": "D2h",
    "4": "C4", "-4": "S4", "4/m": "C4h", "422": "D4",
    "4mm": "C4v", "-42m": "D2d", "4/mmm": "D4h",
    "3": "C3", "-3": "C3i", "32": "D3", "3m": "C3v", "-3m": "D3d",
    "6": "C6", "-6": "C3h", "6/m": "C6h", "622": "D6",
    "6mm": "C6v", "-6m2": "D3h", "6/mmm": "D6h",
    "23": "T", "m-3": "Th", "432": "O", "-43m": "Td", "m-3m": "Oh",
}
_CENTROSYMMETRIC = {
    "Ci": "C1", "C2h": "C2", "D2h": "D2", "C4h": "C4",
    "D4h": "D4", "C3i": "C3", "D3d": "D3", "C6h": "C6", "D6h": "D6",
    "Th": "T", "Oh": "O",
}


def _canonical_symbol(symbol):
    if not isinstance(symbol, str):
        raise ValueError("point-group symbol must be a string")
    key = symbol.replace(" ", "").replace("_", "").lower()
    aliases = {hm.lower(): name for hm, name in _SYMBOLS.items()}
    aliases.update({name.lower(): name for name in _SYMBOLS.values()})
    aliases["s6"] = "C3i"
    try:
        return aliases[key]
    except KeyError:
        raise ValueError(f"unknown crystallographic point group {symbol!r}; choose from {tuple(_SYMBOLS)}") from None


def _rotation(n):
    angle = 2 * math.pi / n
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float64)


def _key(matrix):
    # Products of the supported rotations have entries in a small exact set;
    # rounding removes only floating-point trigonometric roundoff.
    return tuple(round(float(x), 9) for x in matrix.flatten())


def _axial_data(name):
    horizontal = torch.diag(torch.tensor([1., 1., -1.], dtype=torch.float64))
    twofold = torch.diag(torch.tensor([1., -1., -1.], dtype=torch.float64))
    vertical = torch.diag(torch.tensor([1., -1., 1.], dtype=torch.float64))
    if name == "Cs":
        abstract, rotation, reflection = cyclic_group(2), horizontal, None
    elif name in ("S4", "C3h"):
        abstract = cyclic_group(4 if name == "S4" else 6)
        rotation, reflection = _rotation(4 if name == "S4" else 3) @ horizontal, None
    elif name in ("D2d", "D3h"):
        abstract = dihedral_group(4 if name == "D2d" else 6)
        rotation, reflection = _rotation(4 if name == "D2d" else 3) @ horizontal, twofold
    else:
        n = int(name[1])
        dihedral = name.startswith("D") or name.endswith("v")
        abstract = dihedral_group(n) if dihedral else cyclic_group(n)
        rotation = _rotation(n)
        reflection = vertical if name.endswith("v") else twofold
    matrices = []
    for element in abstract.elements:
        flip, power = element.value if isinstance(element.value, tuple) else (0, element.value)
        matrix = torch.linalg.matrix_power(rotation, power)
        matrices.append(matrix @ reflection if flip else matrix)
    specs = [
        (rep.id, rep.irrep_type == "complex", [rep(g) for g in abstract.elements])
        for rep in abstract.irreps()
    ]
    generators = [abstract.elements.index(g) for g in abstract.generators]
    return matrices, specs, generators, abstract.trivial_id


def _cubic_data(name):
    # Signed coordinate permutations preserve the cube. T and Td preserve
    # the tetrahedron with vertices (1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1).
    cycle = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]], dtype=torch.float64)
    twofold = torch.diag(torch.tensor([1., -1., -1.], dtype=torch.float64))
    generators = [cycle, twofold]
    if name == "O":
        generators.append(_rotation(4))
    elif name == "Td":
        generators.append(torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=torch.float64))
    matrices = [torch.eye(3, dtype=torch.float64)]
    indices = {_key(matrices[0]): 0}
    for matrix in matrices:
        for generator in generators:
            product = matrix @ generator
            key = _key(product)
            if key not in indices:
                indices[key] = len(matrices)
                matrices.append(product)
    # The traceless diagonal quadratics form a 2D real irrep (complex type
    # for T). Coordinate-permutation parity supplies the second 1D irrep
    # of O/Td and twists the Cartesian vector into the other 3D irrep.
    basis = torch.tensor([[1 / math.sqrt(2), 1 / math.sqrt(6)],
                          [-1 / math.sqrt(2), 1 / math.sqrt(6)],
                          [0., -2 / math.sqrt(6)]], dtype=torch.float64)
    signs = [round(float(torch.linalg.det(matrix.square()))) for matrix in matrices]
    specs = [((0,), False, [torch.ones(1, 1, dtype=torch.float64) for _ in matrices])]
    if name != "T":
        specs.append(((1,), False, [torch.tensor([[sign]], dtype=torch.float64) for sign in signs]))
    specs.extend([
        ((2,), name == "T", [basis.T @ matrix.square() @ basis for matrix in matrices]),
        ((3,), False, matrices),
    ])
    if name != "T":
        specs.append(((4,), False, [sign * matrix for sign, matrix in zip(signs, matrices)]))
    return matrices, specs, [indices[_key(g)] for g in generators], (0,)


class PointGroup(MatrixFiniteGroup):
    """A 3D crystallographic point group, selected by HM or Schoenflies symbol.

    Elements have deterministic integer indices. ``standard_representation``
    is the faithful Cartesian 3D action. Irrep IDs are available through
    ``irrep_ids()``; centrosymmetric extensions append a parity bit (0 even,
    1 odd) to the base-group ID.
    """

    def __init__(self, symbol: str):
        name = _canonical_symbol(symbol)
        self.schoenflies_symbol = name
        self.hermann_mauguin_symbol = next(hm for hm, value in _SYMBOLS.items() if value == name)
        if name in _CENTROSYMMETRIC:
            base = point_group(_CENTROSYMMETRIC[name])
            base_matrices = [base.standard_representation(g) for g in base.elements]
            matrices = base_matrices + [-m for m in base_matrices]
            specs = [
                ((*rep.id, parity), rep.irrep_type == "complex",
                 [rep(g) for g in base.elements] + [(-1) ** parity * rep(g) for g in base.elements])
                for parity in (0, 1) for rep in base.irreps()
            ]
            generators = [g.value for g in base.generators] + [base.order()]
            trivial_id = (*base.trivial_id, 0)
        elif name in ("T", "Td", "O"):
            matrices, specs, generators, trivial_id = _cubic_data(name)
        else:
            matrices, specs, generators, trivial_id = _axial_data(name)
        indices = {_key(matrix): i for i, matrix in enumerate(matrices)}
        if len(indices) != len(matrices):
            raise RuntimeError("point-group construction produced duplicate matrices")
        table = [[indices[_key(a @ b)] for b in matrices] for a in matrices]
        inverses = [indices[_key(matrix.T)] for matrix in matrices]
        super().__init__(range(len(matrices)), table, inverses, 0, name=name, generators=generators)
        self.trivial_id = trivial_id
        self._spatial_matrices = tuple(matrices)
        self._irreps = {
            irrep_id: Irrep(self, irrep_id, values[0].shape[0],
                            lambda g, values=tuple(values): values[g.value], complex_type=complex_type)
            for irrep_id, complex_type, values in specs
        }

    def __repr__(self):
        return f"PointGroup({self.schoenflies_symbol!r})"

    def irrep_ids(self):
        return tuple(self._irreps)

    def irreps(self):
        return tuple(self._irreps.values())

    def irrep(self, *irrep_id):
        if len(irrep_id) == 1 and isinstance(irrep_id[0], tuple):
            irrep_id = irrep_id[0]
        try:
            return self._irreps[irrep_id]
        except KeyError:
            raise ValueError(f"{irrep_id} is not an irrep ID of {self.name}; choose from {self.irrep_ids()}") from None

    @cached_property
    def trivial_representation(self):
        return self.irrep(*self.trivial_id)

    @cached_property
    def standard_representation(self):
        return Representation(self, "standard", 3, lambda g: self._spatial_matrices[g.value])

    @cached_property
    def full_harmonic_bandlimit(self):
        """Smallest L whose polar spherical degrees 0..L contain every irrep."""
        remaining = set(self.irrep_ids())
        angles_and_parities = []
        for matrix in self._spatial_matrices:
            parity = round(float(torch.linalg.det(matrix)))
            cosine = max(-1., min(1., (float(torch.trace(parity * matrix)) - 1) / 2))
            angles_and_parities.append((math.acos(cosine), parity))
        # Polynomial interpolation on a generic orbit of |G| points ensures
        # degree <= |G|-1 contains the regular action and hence every irrep.
        for degree in range(self.order()):
            characters = [
                parity ** degree * (2 * degree + 1 if abs(angle) < 1e-7 else
                                    math.sin((degree + .5) * angle) / math.sin(angle / 2))
                for angle, parity in angles_and_parities
            ]
            for irrep_id in tuple(remaining):
                rep = self.irrep(*irrep_id)
                inner = sum(c * rep.character(g) for c, g in zip(characters, self.elements))
                if round(inner / self.order() / rep.sum_of_squares_constituents) > 0:
                    remaining.remove(irrep_id)
            if not remaining:
                return degree
        raise RuntimeError("spherical harmonics did not resolve the point-group irrep catalog")


def point_group(symbol: str) -> PointGroup:
    """Return a cached point group; aliases share the same group identity."""
    return _point_group(_canonical_symbol(symbol))


@lru_cache(maxsize=None)
def _point_group(symbol):
    return PointGroup(symbol)


def crystallographic_point_groups() -> tuple[PointGroup, ...]:
    """Return all 32 point groups in crystallographic order."""
    return tuple(point_group(symbol) for symbol in _SYMBOLS)
