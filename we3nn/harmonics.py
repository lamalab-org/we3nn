"""Circular harmonics for finite subgroups of O(2)."""

from __future__ import annotations

import math

import torch
from torch import nn
from e3nn import o3

from .groups import CyclicGroup, DihedralGroup, FiniteGroup
from .gspaces import GSpace, no_base_space
from .nn.field_type import FieldType
from .embedding import O3Embedding, default_o3, restrict_o3
from .point_groups import PointGroup


def full_harmonic_bandlimit(group: FiniteGroup) -> int:
    """Default maximum harmonic degree resolving the full finite-group action."""
    if isinstance(group, CyclicGroup):
        return group.n // 2
    if isinstance(group, DihedralGroup):
        return group.n
    if isinstance(group, PointGroup):
        return group.full_harmonic_bandlimit
    raise TypeError("full harmonic bandlimits require a built-in finite group")


class CircularHarmonics(nn.Module):
    """e3nn angular harmonics adapted to C_n or D_n irrep coordinates.

    Numerical evaluation uses :func:`e3nn.o3.spherical_harmonics_alpha`.
    This wrapper supplies finite-group metadata, normalization and ordering.

    Frequencies from zero through ``max_frequency`` are returned in ascending
    order. The default is ``floor(n / 2)`` for C_n and ``n`` for D_n. D_n
    frequencies above Nyquist are retained as distinct harmonic functions and
    carry the metadata of their equivalent real irreps.

    ``normalization`` follows e3nn terminology:

    * ``"norm"``: each cosine/sine pair has unit norm;
    * ``"component"``: each nonconstant component has unit angular variance;
    * ``"integral"``: orthonormal under integration over ``[0, 2*pi)``.
    """

    def __init__(
        self,
        space_or_group: GSpace | FiniteGroup,
        max_frequency: int | None = None,
        normalization: str = "component",
    ):
        super().__init__()
        self.space = space_or_group if isinstance(space_or_group, GSpace) else no_base_space(space_or_group)
        self.group = self.space.fibergroup
        if not isinstance(self.group, (CyclicGroup, DihedralGroup)):
            raise TypeError("circular harmonics require a cyclic or dihedral group")
        maximum = full_harmonic_bandlimit(self.group)
        self.max_frequency = maximum if max_frequency is None else int(max_frequency)
        if not 0 <= self.max_frequency <= maximum:
            raise ValueError(f"max_frequency must be between 0 and {maximum} for {self.group.name}")
        if normalization not in {"norm", "component", "integral"}:
            raise ValueError("normalization must be 'norm', 'component', or 'integral'")
        self.normalization = normalization

        representations = []
        layout: list[tuple[int, str]] = [(0, "cos")]
        representations.append(self.group.trivial_representation)
        for frequency in range(1, self.max_frequency + 1):
            residue = frequency % self.group.n
            nyquist = self.group.n % 2 == 0 and residue == self.group.n // 2
            if isinstance(self.group, CyclicGroup):
                if nyquist:
                    representations.extend((self.group.irrep(frequency), self.group.irrep(frequency)))
                    layout.extend(((frequency, "cos"), (frequency, "sin")))
                else:
                    representations.append(self.group.irrep(frequency))
                    layout.append((frequency, "pair"))
            elif residue == 0:
                representations.extend((self.group.irrep(0, 0), self.group.irrep(1, 0)))
                layout.extend(((frequency, "cos"), (frequency, "sin")))
            elif nyquist:
                representations.extend(
                    (self.group.irrep(0, residue), self.group.irrep(1, residue))
                )
                layout.extend(((frequency, "cos"), (frequency, "sin")))
            elif residue > self.group.n // 2:
                representations.append(self.group.irrep(1, self.group.n - residue))
                layout.append((frequency, "conjugate_pair"))
            else:
                representations.append(self.group.irrep(1, residue))
                layout.append((frequency, "pair"))
        self.out_type = FieldType(self.space, representations)
        self.rep_out = self.out_type.representation
        self._layout = tuple(layout)

    def _scales(self, frequency: int, *, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.normalization == "norm":
            pair_scale = 1.0
            scalar_scale = 1.0
        elif self.normalization == "component":
            pair_scale = math.sqrt(2.0)
            scalar_scale = 1.0 if frequency == 0 else math.sqrt(2.0)
        else:
            pair_scale = 1.0 / math.sqrt(math.pi)
            scalar_scale = 1.0 / math.sqrt(2.0 * math.pi) if frequency == 0 else 1.0 / math.sqrt(math.pi)
        return (
            torch.as_tensor(pair_scale, device=device, dtype=dtype),
            torch.as_tensor(scalar_scale, device=device, dtype=dtype),
        )

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        if not isinstance(angles, torch.Tensor) or not angles.is_floating_point():
            raise TypeError("angles must be a floating-point torch.Tensor")
        # e3nn orders its component-normalized Fourier basis as
        # [sqrt(2) sin(L a), ..., sqrt(2) sin(a), 1,
        #  sqrt(2) cos(a), ..., sqrt(2) cos(L a)].
        alpha = o3.spherical_harmonics_alpha(self.max_frequency, angles)
        values = []
        for frequency, mode in self._layout:
            pair_scale, scalar_scale = self._scales(frequency, device=angles.device, dtype=angles.dtype)
            cosine = alpha[..., self.max_frequency + frequency]
            if frequency:
                cosine = cosine / math.sqrt(2.0)
            sine = alpha[..., self.max_frequency - frequency] / math.sqrt(2.0)
            if mode == "pair":
                values.append(pair_scale * torch.stack((cosine, sine), dim=-1))
            elif mode == "conjugate_pair":
                values.append(pair_scale * torch.stack((cosine, -sine), dim=-1))
            elif mode == "cos":
                values.append((scalar_scale * cosine).unsqueeze(-1))
            else:
                values.append((scalar_scale * sine).unsqueeze(-1))
        return torch.cat(values, dim=-1)

    def from_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.shape[-1] != 2:
            raise ValueError("vectors must have final dimension 2")
        return self(torch.atan2(vectors[..., 1], vectors[..., 0]))


def circular_harmonics(
    group: FiniteGroup,
    angles: torch.Tensor,
    max_frequency: int | None = None,
    normalization: str = "component",
) -> torch.Tensor:
    """Functional circular harmonics returning an untyped tensor."""
    return CircularHarmonics(group, max_frequency, normalization)(angles)


class RestrictedSphericalHarmonics(nn.Module):
    """Ordinary e3nn 3D spherical harmonics restricted to finite groups.

    C_n and D_n are embedded in O(3) by acting on ``(x, y)`` and leaving
    ``z`` fixed. PointGroup uses its native Cartesian 3D action.
    The numerical harmonics are computed by
    :func:`e3nn.o3.spherical_harmonics`; this wrapper supplies their exact
    restricted finite-group representation as module metadata.

    The ``basis`` option controls the returned coordinates:

    * ``"o3"`` keeps e3nn's original spherical-harmonic coordinates;
    * ``"finite_irreps"`` changes to finite-group irrep coordinates while
      retaining every multiplicity present in the selected O(3) degrees.

    Both options preserve the complete selected spherical-harmonic space;
    neither projects away repeated finite-group irreps.
    """

    def __init__(
        self,
        space_or_group: GSpace | FiniteGroup | None = None,
        degrees: int | list[int] | tuple[int, ...] | None = None,
        *,
        group: FiniteGroup | None = None,
        ls: int | list[int] | tuple[int, ...] | None = None,
        normalize: bool = True,
        normalization: str = "component",
        embedding: O3Embedding | None = None,
        basis: str = "o3",
    ):
        super().__init__()
        if space_or_group is None:
            space_or_group = group
        if degrees is None:
            degrees = ls
        if space_or_group is None:
            raise ValueError("supply a group/space")
        self.space = space_or_group if isinstance(space_or_group, GSpace) else no_base_space(space_or_group)
        self.group = self.space.fibergroup
        if degrees is None:
            degrees = range(full_harmonic_bandlimit(self.group) + 1)
        self.degrees = (int(degrees),) if isinstance(degrees, int) else tuple(map(int, degrees))
        if not self.degrees or any(degree < 0 for degree in self.degrees):
            raise ValueError("degrees must contain nonnegative integers")
        if normalization not in {"integral", "component", "norm"}:
            raise ValueError("unsupported spherical-harmonic normalization")
        self.normalize = bool(normalize)
        self.normalization = normalization
        self.embedding = embedding or default_o3(self.group)
        if self.embedding.group is not self.group:
            raise ValueError("embedding must belong to the supplied group")
        representations = [restrict_o3(o3.Irrep(degree, (-1) ** degree), self.embedding) for degree in self.degrees]
        valid_bases = {"o3", "finite_irreps"}
        if basis not in valid_bases:
            raise ValueError("basis must be 'o3' or 'finite_irreps'")
        self.basis = basis
        if basis == "finite_irreps":
            decompositions = [rep.decompose() for rep in representations]
            finite_reps = [irrep for decomposition in decompositions for irrep in decomposition.irreps]
            change_inv = torch.block_diag(
                *(torch.linalg.inv(decomposition.change_of_basis) for decomposition in decompositions)
            )
            self.out_type = FieldType(self.space, finite_reps)
        else:
            change_inv = torch.eye(sum(rep.dim for rep in representations), dtype=torch.float64)
            self.out_type = FieldType(self.space, representations)
        self.register_buffer("change_to_output_basis", change_inv, persistent=True)
        self.rep_out = self.out_type.representation

    def forward(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.shape[-1] != 3 or not vectors.is_floating_point():
            raise ValueError("vectors must be a floating-point tensor with final dimension 3")
        values = [
            o3.spherical_harmonics(
                degree,
                vectors,
                normalize=self.normalize,
                normalization=self.normalization,
            )
            for degree in self.degrees
        ]
        values = torch.cat(values, dim=-1)
        change = self.change_to_output_basis.to(device=values.device, dtype=values.dtype)
        return values @ change.T


def spherical_harmonics(
    group: FiniteGroup,
    degrees: int | list[int] | tuple[int, ...] | torch.Tensor | None = None,
    vectors: torch.Tensor | None = None,
    *,
    normalize: bool = True,
    normalization: str = "component",
) -> torch.Tensor:
    """Functional restricted e3nn spherical harmonics with a full-band default."""
    if vectors is None and isinstance(degrees, torch.Tensor):
        vectors = degrees
        degrees = None
    if vectors is None:
        raise ValueError("supply vectors as the second or third argument")
    return RestrictedSphericalHarmonics(
        group, degrees, normalize=normalize, normalization=normalization
    )(vectors)
