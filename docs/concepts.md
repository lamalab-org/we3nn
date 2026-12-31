# How the library works

## Representations specify the transformation law

A representation assigns a matrix $\rho(g)$ to each group element, satisfying
$\rho(gh)=\rho(g)\rho(h)$. Feature tensors have shape `(..., representation.size)`.
The same group action applies independently to each leading index.

- A **trivial representation** carries an invariant scalar.
- The **standard representation** carries a spatial vector in the group's declared coordinates.
- An **irrep** is an irreducible building block over the real numbers.
- A **direct sum** concatenates fields. `3 * rep` means three copies of a representation, not three coordinates.
- The **regular representation** has one coordinate per group element. Group actions permute these coordinates.

A spatial graph model also permutes nodes when the input is relabeled.
Representation matrices handle feature transformations; graph construction,
neighbor selection, and aggregation must respect the corresponding spatial action.

## Linear maps are constrained, learnable combinations

An equivariant linear map satisfies

$$W\rho_{\mathrm{in}}(g)=\rho_{\mathrm{out}}(g)W\quad\text{for every }g\in G.$$

`WELinear` constructs a basis $B_p$ of this solution space and learns only
its coefficients: $W=\sum_p w_p B_p$. Biases are restricted to invariant
output directions. Analytic structured paths are used where available;
generic representations can use numerical intertwiner construction.

This constrains the layer itself. It does not rely on rotated training
examples or a penalty encouraging equivariance.

## Nonlinearities depend on the basis

For a permutation matrix $P$, an elementwise scalar function satisfies
$\sigma(Px)=P\sigma(x)$. This is why `PointActiv` supports the regular
representation and other declared permutation representations.

An ordinary ReLU generally fails this identity for vectors or nontrivial
irreps in their irrep coordinates. `PointActiv` rejects unsupported bases.
Use regular hidden fields, equivariant tensor products, or explicitly
constructed invariant gates instead. The library does not currently expose
a separate general-purpose gated-activation module.

## Tensor products produce new feature types

Bilinear coupling tensors obey

$$C_p(\rho_1(g)x\otimes\rho_2(g)y)=\rho_o(g)C_p(x\otimes y).$$

Here $C_p$ denotes a basis map. The default fully connected product learns
one coefficient per independent real equivariant bilinear map for each
field triple. Explicit instructions can restrict this set.

The layers construct these maps directly from the finite group. They do
not call the public `clebsch_gordan` helper or use a table of O(3)
Clebsch–Gordan coefficients. The construction depends on the fields.

- **Regular field present.** The layer exploits the permutation action to
  reconstruct the map from its values at the identity coordinate.
- **Three irreps.** The layer averages elementary tensors over the group
  (Reynolds projection), then uses an SVD to extract an orthonormal basis
  of the invariant span.
- **Other field triples.** The layer solves the linear equivariance
  constraints from the product representation to the output by computing
  a null space. This includes restricted O(3) filters without regular fields.

A separate utility, `restricted_o3_couplings`, uses e3nn's Wigner 3j
tensors to inspect the inherited O(3) paths. A finite group can allow
additional maps. See [the worked example](tensor-products.md#multiple-real-maps-for-one-output-copy).

## Harmonics connect geometry to features

Circular harmonics encode planar directions. Spherical harmonics encode 3D
directions using e3nn's evaluator. Restricting their representation to a
finite group changes which transformations must be respected; it does not
change the evaluated functions unless a basis transformation is requested.

`basis="finite_irreps"` decomposes each spherical-harmonic degree into real
finite-group irreps, preserving repeated copies. The default `basis="o3"`
retains e3nn's coordinates. Both describe the same selected function space.

A steerable kernel combines these angular features with invariant radial
coefficients. The coefficients may depend on distances or other invariant
features, but arbitrary directional inputs to the radial MLP would generally
break the equivariance guarantee.

## Frames and the boundary of the guarantee

Point-group matrices use a fixed Cartesian frame. Rotating a crystal into
another frame also conjugates its point-group action. Applications must keep
positions, feature representations, and target tensors in consistent frames.
Supporting all 32 crystallographic point groups does not automatically
handle space-group translations or arbitrary-orientation canonicalization.
