import pytest
import torch

from we3nn import (
    RestrictedSphericalHarmonics, RepresentationTensor, crystallographic_point_groups,
    full_harmonic_bandlimit, nn, point_group, point_group_o3,
)


@pytest.mark.parametrize("group", crystallographic_point_groups(), ids=lambda g: g.name)
def test_spherical_harmonics_full_band_and_equivariance(group):
    harmonics = RestrictedSphericalHarmonics(group, basis="finite_irreps")
    assert harmonics.degrees == tuple(range(full_harmonic_bandlimit(group) + 1))
    assert {rep.id for rep in harmonics.out_type} == set(group.irrep_ids())
    lower = [group.restrict_o3(f"{degree}{'e' if degree % 2 == 0 else 'o'}")
             for degree in harmonics.degrees[:-1]]
    assert {irrep.id for rep in lower for irrep in rep.decompose().irreps} != set(group.irrep_ids())
    vectors = torch.randn(4, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    values = harmonics(vectors)
    original = RestrictedSphericalHarmonics(group, degrees=[0, 1, 2])
    for element in group:
        transformed = vectors @ group.standard_representation(element).T
        torch.testing.assert_close(harmonics(transformed), values @ harmonics.rep_out(element).T, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(original(transformed), original(vectors) @ original.rep_out(element).T, atol=5e-6, rtol=5e-6)
    embedding = point_group_o3(group)
    assert embedding is point_group_o3(group)
    assert embedding.check_embedding()
    polar = group.restrict_o3("1o")
    axial = group.restrict_o3("1e")
    for element in group:
        matrix = embedding.matrix(element)
        torch.testing.assert_close(polar(element), matrix, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(axial(element), torch.linalg.det(matrix) * matrix, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("group", crystallographic_point_groups(), ids=lambda g: g.name)
def test_linear_tensor_product_and_gradients(group):
    vector = group.standard_representation
    scalar = group.trivial_repr
    features = 2 * scalar + vector
    layer = nn.WELinear(features, features).double()
    product = nn.TensorProduct(vector, vector, scalar).double()
    x = torch.randn(4, features.dim, dtype=torch.float64, requires_grad=True)
    v = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    y = layer(RepresentationTensor(x, features)).tensor
    z = product(RepresentationTensor(v, vector), RepresentationTensor(v, vector)).tensor
    for element in group:
        transformed = layer(RepresentationTensor(x @ features(element).T, features)).tensor
        torch.testing.assert_close(transformed, y @ features(element).T, atol=1e-10, rtol=1e-10)
        transformed_product = product(RepresentationTensor(v @ vector(element).T, vector),
                                      RepresentationTensor(v @ vector(element).T, vector)).tensor
        torch.testing.assert_close(transformed_product, z, atol=1e-10, rtol=1e-10)
    (y.square().sum() + z.square().sum()).backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(v.grad).all()


@pytest.mark.parametrize("name", ["D3d", "Td", "Oh"])
def test_spherical_kernel_equivariance(name):
    group = point_group(name)
    vector = group.standard_representation
    harmonics = RestrictedSphericalHarmonics(group, degrees=[0, 1, 2], basis="finite_irreps")
    kernel = nn.SphericalKernelTensorProduct(vector, harmonics, vector).double()
    features = torch.randn(4, 3, dtype=torch.float64)
    points = torch.randn(4, 3, dtype=torch.float64)
    weights = torch.randn(4, kernel.weight_numel, dtype=torch.float64)
    expected = kernel.forward_from_points(RepresentationTensor(features, vector), points, weights).tensor
    for element in group:
        matrix = vector(element)
        actual = kernel.forward_from_points(RepresentationTensor(features @ matrix.T, vector), points @ matrix.T, weights).tensor
        torch.testing.assert_close(actual, expected @ matrix.T, atol=2e-5, rtol=2e-5)


def test_reject_mismatched_embedding():
    with pytest.raises(ValueError, match="embedding must belong"):
        RestrictedSphericalHarmonics(point_group("T"), degrees=1, embedding=point_group_o3(point_group("O")))
