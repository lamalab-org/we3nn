import itertools

import pytest
import torch

from we3nn import PointGroup, crystallographic_point_groups, point_group


# Independent catalog: short HM symbol, Schoenflies symbol, order.
CATALOG = [
    ("1", "C1", 1), ("-1", "Ci", 2), ("2", "C2", 2), ("m", "Cs", 2), ("2/m", "C2h", 4),
    ("222", "D2", 4), ("mm2", "C2v", 4), ("mmm", "D2h", 8),
    ("4", "C4", 4), ("-4", "S4", 4), ("4/m", "C4h", 8), ("422", "D4", 8),
    ("4mm", "C4v", 8), ("-42m", "D2d", 8), ("4/mmm", "D4h", 16),
    ("3", "C3", 3), ("-3", "C3i", 6), ("32", "D3", 6), ("3m", "C3v", 6), ("-3m", "D3d", 12),
    ("6", "C6", 6), ("-6", "C3h", 6), ("6/m", "C6h", 12), ("622", "D6", 12),
    ("6mm", "C6v", 12), ("-6m2", "D3h", 12), ("6/mmm", "D6h", 24),
    ("23", "T", 12), ("m-3", "Th", 24), ("432", "O", 24), ("-43m", "Td", 24), ("m-3m", "Oh", 48),
]


@pytest.mark.parametrize("hm,name,order", CATALOG)
def test_catalog_and_faithful_cartesian_action(hm, name, order):
    group = point_group(hm)
    assert group is point_group(name) is point_group(name.lower())
    assert group.order() == order
    assert group.hermann_mauguin_symbol == hm
    assert group.schoenflies_symbol == name
    spatial = group.standard_representation
    assert spatial.size == 3
    assert spatial.check_representation()
    assert len({tuple(torch.round(spatial(g).flatten() * 1e8).tolist()) for g in group}) == order
    reached = {group.identity}
    while True:
        expanded = reached | {g * h for g in reached for h in group.generators}
        if expanded == reached:
            break
        reached = expanded
    assert len(reached) == order
    for a, b, c in itertools.product(group, repeat=3):
        assert (a * b) * c == a * (b * c)


@pytest.mark.parametrize("hm,name,order", CATALOG)
def test_complete_real_irrep_catalog(hm, name, order):
    group = point_group(hm)
    assert group.trivial_repr is group.irrep(*group.trivial_id)
    assert sum(rep.size**2 / rep.sum_of_squares_constituents for rep in group.irreps()) == order
    characters = torch.tensor([[rep.character(g) for g in group] for rep in group.irreps()], dtype=torch.float64)
    expected = torch.diag(torch.tensor([rep.sum_of_squares_constituents for rep in group.irreps()], dtype=torch.float64))
    torch.testing.assert_close(characters @ characters.T / order, expected, atol=1e-12, rtol=1e-12)
    for rep in group.irreps():
        assert rep.check_representation()
        assert group.irrep(rep.id) is rep
        assert group.tensor_product(group.trivial_repr, rep) == [(1, rep.id)]
    assert group.regular_repr.check_representation()


def test_catalog_factory_and_errors():
    assert tuple(g.name for g in crystallographic_point_groups()) == tuple(name for _, name, _ in CATALOG)
    assert point_group("S6") is point_group("-3")
    assert point_group(" C_4v ") is point_group("4mm")
    assert PointGroup("C2") is not PointGroup("C2")
    for symbol in ("C5", "Ih", "P1", "", None, 4):
        with pytest.raises(ValueError, match="point.group"):
            point_group(symbol)
    with pytest.raises(ValueError, match="irrep ID"):
        point_group("C2").irrep(99)
    with pytest.raises(ValueError):
        point_group("C2").standard_representation(point_group("Cs").identity)


def test_spatial_actions_distinguish_abstractly_isomorphic_groups():
    d4 = point_group("D4")
    c4v = point_group("C4v")
    assert all(torch.linalg.det(d4.standard_representation(g)) > 0 for g in d4)
    assert sum(torch.linalg.det(c4v.standard_representation(g)) < 0 for g in c4v) == 4
    for name in ("Ci", "C2h", "D2h", "C4h", "D4h", "C3i", "D3d", "C6h", "D6h"):
        group = point_group(name)
        inversion = next(g for g in group if torch.allclose(group.standard_representation(g), -torch.eye(3, dtype=torch.float64)))
        for rep in group.irreps():
            torch.testing.assert_close(rep(inversion), (-1)**rep.id[-1] * torch.eye(rep.size, dtype=torch.float64))


def test_cubic_actions_preserve_polyhedra():
    tetrahedron = torch.tensor([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]], dtype=torch.float64)
    cube = torch.tensor(list(itertools.product((-1., 1.), repeat=3)), dtype=torch.float64)
    for name, vertices in (("T", tetrahedron), ("Td", tetrahedron), ("O", cube), ("Oh", cube)):
        group = point_group(name)
        for g in group:
            transformed = vertices @ group.standard_representation(g).T
            assert torch.cdist(transformed, vertices).min(dim=1).values.max() < 1e-12
            if name in ("T", "O"):
                assert torch.linalg.det(group.standard_representation(g)) > 0


@pytest.mark.parametrize("name", ["T", "Th", "O", "Td", "Oh"])
def test_cubic_tensor_products_reconstruct_characters(name):
    group = point_group(name)
    for left, right in itertools.product(group.irreps(), repeat=2):
        decomposition = group.tensor_product(left, right)
        assert all(multiplicity > 0 for multiplicity, _ in decomposition)
        for g in group:
            actual = sum(mul * group.irrep(*irrep_id).character(g) for mul, irrep_id in decomposition)
            assert actual == pytest.approx(left.character(g) * right.character(g), abs=1e-12)
