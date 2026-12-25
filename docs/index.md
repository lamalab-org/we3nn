# Point-group equivariant learning

![we3nn: a red w extends e3nn beneath an octahedral symmetry diagram](assets/we3nn.svg){ .brand }

**we3nn extends the e3nn ecosystem to finite point groups.** It adapts
[escnn](https://quva-lab.github.io/escnn/)'s representation-based approach to
an [e3nn](https://e3nn.org/)-style PyTorch API: choose how features transform,
then construct layers that respect those transformations.

It supports planar cyclic and dihedral groups and all 32 crystallographic
point groups. Linear maps, tensor products, and harmonic kernels can be
combined into equivariant MLPs and graph message-passing models.

## Start here

| Your task | Guide |
| --- | --- |
| Build and verify your first model | [Getting started](getting-started.md) |
| Understand why the layers are equivariant | [Concepts](concepts.md) |
| Choose a group and feature representation | [Groups and representations](groups.md) |
| Encode directions | [Harmonics](harmonics.md) |
| Couple features and construct kernels | [Tensor products](tensor-products.md) |
| Implement a graph layer | [Message passing](message-passing.md) |
| Reduce execution time and memory | [Performance](performance.md) |
| Find an operation or constructor | [API guide](api.md) |

## Scope

The library models **point-group actions on features and directions**.
It does not identify a crystal's space group or canonical frame, construct
periodic graphs, or implement lattice translations, screws, or glides.
Those choices are part of the application. Equivariance to a finite group
also does not imply equivariance to every rotation in SO(3).

The [WallpaperNet paper](https://arxiv.org/abs/2611.39891) describes a broader
construction that combines point-group equivariance with lattice-relative
translational symmetry. See [citation and credits](citing.md).
