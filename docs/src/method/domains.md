# [Non-circular domains](@id method-domains)

A `Domain` is the image of the unit disk under a map ``z = f(\zeta)``. Functions on it are sampled at the mapped grid
points `Ω.z = f.(D.z)`, and the operators are pulled back to the disk:

```math
\mathcal{S}_\Omega[u](f(\zeta)) = \frac{1}{4\pi} \int_D \frac{u(f(\eta))}{|f(\zeta) - f(\eta)|}\, J(\eta)\, d\eta,
```

with ``J`` the Jacobian of the map. The singularity at ``\eta = \zeta`` comes from the factor ``1/|\zeta - \eta|``,
and the rest of the kernel is smooth. Keeping the disk's PSH for the singular factor makes the operators on
``\Omega`` as accurate as on the disk.

The weight is still the disk's, `Ω.w` ``= \sqrt{1 - |\zeta|^2}``. Because the maps are smooth up to the boundary,
it vanishes like the square root of the distance to ``\partial\Omega``, which is the edge behavior of the
densities on ``\Omega``. Densities on a `Domain` are therefore the same forms as on the disk (``g/w``, ``w g``).

## Ellipses

`ellipse(a, b, Mℓ, Mₘ)` uses the affine map ``f(\zeta) = a\,\mathrm{Re}\,\zeta + i\, b\,\mathrm{Im}\,\zeta``. Then
``|f(\zeta) - f(\eta)| = \rho(\phi)\, |\zeta - \eta|`` exactly, with ``\phi`` the angle of ``\zeta - \eta`` and
``\rho(\phi) = \sqrt{a^2\cos^2\phi + b^2\sin^2\phi}``. The single layer on the ellipse is the angular kernel
``ab/\rho(\phi)`` on the disk, and the Stokes single layer is three angular kernels, the entries of

```math
A_0(\phi) = \frac{ab}{\rho(\phi)}\left(\mathbf{I} + \hat\gamma\hat\gamma^T\right), \qquad \hat\gamma = \frac{(a\cos\phi,\, b\sin\phi)}{\rho(\phi)}.
```

All are sparse in coefficient space (see [Angular kernels](@ref method-stokes)). They have more diagonals than
the disk's, since ``1/\rho(\phi)`` has infinitely many Fourier modes. The number kept is set by their decay to
1e-14, and grows as ``b/a`` decreases. Building an ellipse is cheap: about 3 ms and 1.3 MiB at ``M = 16``, and
0.02 s and 5 MiB at ``M = 24``.

The hypersingular kernel is ``ab/(\rho(\phi)^3|\zeta - \eta|^3)``, again an angular kernel, now on the odd PSH.
Since ``e^{in\phi}/r^3 = \Delta(e^{in\phi}/r)/(1 - n^2)`` and the density vanishes on the edge, each Fourier mode
(``n`` even) is ``4/(1 - n^2)\,\partial_\zeta S_n \partial_{\bar\zeta}``, with ``S_n`` the single layer operator of
``e^{in\phi}/r``. The derivatives shift the order by one, so each mode is again a single diagonal, known in
closed form (`laplace3d_angular_hypersingular_matrix`).

The ellipse also stores the Fourier coefficients of ``A_0`` (`Ω.ext`, an `EllipseGeometry`), which the
[close evaluation](@ref method-suspensions) between bodies uses.

## Mapped domains

!!! warning "Experimental"
    Mapped domains (`domain`) are experimental: their accuracy and interface may change. Their operators are
    dense. For ellipses, use `ellipse`.

`domain(γ, Mℓ, Mₘ)` discretizes the inside of a closed curve, the image of the disk under the Winslow map ``F``, with
``F(e^{it}) = \gamma(t)``. `γ` is the curve, counterclockwise: either its samples at ``t_j = 2\pi j/N``, ``j = 0, \dots, N-1`` (a repeated endpoint ``\gamma(2\pi) = \gamma(0)``, as from `range(0, 2π, N)`, is dropped with a warning), or a ``2\pi``-periodic function `t -> γ(t)`, which is sampled at ``N = 64, 128, \dots`` points until its Fourier coefficients are resolved to machine precision.

!!! note "Other maps"
    The option `map = :conformal` chooses the conformal map, an older map kept in the code for comparison. It
    should not be used: it is inaccurate on elongated shapes. (Only the conformal map builds the hypersingular operator `𝒩`.)

**The map.** The Winslow map is the map whose *inverse* ``\zeta(z)`` is harmonic on ``\Omega``, with boundary values
``e^{it}`` at ``\gamma(t)``. The disk is convex, so by the Radó–Kneser–Choquet theorem the inverse, and so the map, is
one-to-one for any smooth simply connected domain. It is the elliptic grid generator of Winslow. The real and imaginary
parts of ``\zeta(z)`` solve Dirichlet problems on ``\Omega``, by a second-kind double-layer equation on the boundary,
and are evaluated by the barycentric Cauchy formula, accurate up to the boundary. The boundary is upsampled until the
derivatives of ``\zeta(z)`` there stop changing. ``F`` at any point of the disk follows by Newton's method, and its
derivatives from those of the inverse: with ``\alpha = \partial\zeta``, ``\beta = \bar\partial\zeta`` and ``J =
|\alpha|^2 - |\beta|^2``, ``\partial F = \bar\alpha/J`` and ``\bar\partial F = -\beta/J``.

**The kernel.** The distance on ``\Omega`` depends on the direction as well as the distance on the disk. With the
divided differences ``F(\zeta) - F(\eta) = P\,(\zeta - \eta) + Q\,\overline{(\zeta - \eta)}``, both smooth, and
``\mu = Q/P``,

```math
\frac{1}{|F(\zeta) - F(\eta)|} = \frac{1}{|P|}\,\frac{1}{|1 + \mu e^{-2i\phi}|}\,\frac{1}{|\zeta - \eta|},
```

with ``\phi`` the angle of ``\zeta - \eta``. The angular factor is a Fourier series in ``e^{2ik\phi}``, with
coefficients ``\mu^{|k|}`` or ``\bar\mu^{|k|}`` times functions of ``|\mu|^2``, interpolated once per domain. So
the single layer is a sum over ``k`` of smooth coefficients times the disk operators of the kernels
``e^{2ik\phi}/|\zeta - \eta|``. The Stokes kernels expand the same way. There is no hypersingular operator `𝒩`
(`ellipse` has one). For ``\gamma = a\cos t + i b \sin t`` the map is affine, ``\mu`` is constant, and `domain` gives the
operators of `ellipse(a, b, M)`.

**The divided differences** come from the inverse map. It is harmonic, so ``\zeta(z) = h(z) + \overline{g(z)}`` with
``h = (H_\xi + iH_\eta)/2`` and ``g = (H_\xi - iH_\eta)/2`` holomorphic in ``\Omega``, known at every grid point from the
Cauchy integrals above. Their holomorphic divided differences ``A = \Delta h/\Delta z`` and ``C = \overline{\Delta
g/\Delta z}`` give ``\Delta\zeta = A\,\Delta z + C\,\overline{\Delta z}`` exactly, and inverting,

```math
P = \frac{\bar A}{|A|^2 - |C|^2}, \qquad Q = \frac{-C}{|A|^2 - |C|^2},
```

which are ``\partial F`` and ``\bar\partial F`` on the diagonal. Both are smooth in the two points and cost
``O(1)`` per pair. Since ``\zeta`` maps ``\Omega`` one-to-one onto a convex domain, ``h - e^{i\varphi} g`` is
one-to-one for every ``\varphi`` (the shear theorem of Clunie and Sheil-Small), so ``|\Delta g| < |\Delta h|`` and
``|\mu| = |C|/|A| < 1`` for every pair.

The split is not unique: for any ``\tau``,

```math
P' = P + \tau\,Q\,e^{-2i\phi}, \qquad Q' = (1 - \tau)\,Q, \qquad
\mu' = \frac{(1 - \tau)\,\mu}{1 + \tau\,\mu\,e^{-2i\phi}}
```

satisfies the same identity, and ``\tau = 1`` gives ``\mu' = 0`` and ``P' = (F(\zeta) - F(\eta))/(\zeta - \eta)``, which
is never zero. If any pair has ``|\mu| > m_1``, ``\tau`` is a smooth step in ``|\mu|``, from 0 at ``m_0 > k`` to 1 at
``m_1 < 1`` (with ``k`` the largest ``|\bar\partial F/\partial F|``), so that only the pairs of large ``|\mu|`` change.
By the bound above this is a guard only: none of the shapes tested needs it.

**Accuracy.** The operators converge more slowly as ``|\mu|`` approaches 1 and the Jacobian of the map becomes small. A
chiral pinwheel with five arms, ``z = r(s)\,e^{i(s + 0.6(r(s) - 1))}``, ``r = 1 + 0.3\cos 5s`` (``|\mu| \le 0.75``),
converges to six digits in its capacitance, drag and torque at ``M = 32``:

| `M` | capacitance | drag | torque |
|:--|:--|:--|:--|
| 16 | 8.761121 | 5.877047 | 7.902231 |
| 24 | 8.761112 | 5.876909 | 7.902230 |
| 32 | 8.761112 | 5.876909 | 7.902221 |

Strong spirals build, but are not accurate: with ``r = 1 + 0.4\cos 5s`` and a twist of 3 in place of 0.6, ``|\mu|``
reaches 0.985 and the capacitance is good to about two digits at ``M = 16``–32.

The parametrization places the grid, and must stay smooth. Resampling a curve at equal arc length gives its
high-curvature parts (tips, lobes) only a small share of the parameter, so the curve needs hundreds of Fourier modes
(271 for a 4:1 ellipse, which ``a\cos t + i b\sin t`` gives with one) and the grid cannot resolve the map.

**Cost.** The operators are assembled one ring of source points at a time (the sources at one radius, all angles).
For a ring, the tables of the disk operators of ``e^{2ik\phi}/|\zeta - \eta|`` are formed from their coefficients:
each of these operators is diagonal in the degree and shifts the order by ``2k``, so the coefficients of all of them
take ``O(M^3)`` memory, kept for each ``M``. Each column of the grid operators (one source point) is computed from the
tables and the smooth factors, transformed by an FFT and projected radially; every eight rings, the rows of the result
are transformed in the source angle and added to the coefficient matrices. Neither the grid operators nor the tables
of all the sources are formed. The sum over ``k`` stops, for each pair, where ``|\mu|^{|k|}`` falls below
rounding, and the coefficients of the angular expansion come from a three-term recurrence in ``k`` (run backwards, by
Miller's algorithm). The targets on one radial line are taken together, so that the recurrence and the sum over ``k``
are vectorized over the radius. This takes at most ``O(N^2 M)`` time per disk operator, and memory little more than
that of the coefficient matrices. The bean of the tests builds in 0.025 s at ``M = 16`` and the pinwheel above in
0.13 s, both in about 0.85 s at ``M = 40`` (laptop, 8 threads); a three-lobed star builds in 3.7 s at ``M = 64`` and in
25 s at ``M = 100``, where its coefficient matrices take 1.6 GiB and the build 2.6 GiB at its peak. The grid operators
`Ω.K_S` and `Ω.K_G` are formed when accessed, as dense ``N \times N`` matrices. A mapped domain keeps the LU factorization of each of its
operators, made by the first solve with it, so later solves are triangular solves. For one or a few solves, `𝒮⁻¹` and
`𝒮_st⁻¹` with `method=:gmres` solve by GMRES preconditioned by the disk's operator instead, without a factorization: the
number of iterations does not grow with ``M`` (25 for `K̂_S` and 29 for `K̂_G` on a three-lobed star at ``M = 32``–64),
and at ``M = 64`` one Stokes solve takes 0.26 s against 2.7 s for the factorization. A domain whose shape changes must be built again, with its factorizations; a moving rigid body need
not, as its operators are those of its own frame. [Close evaluation](@ref method-suspensions) between bodies
continues the Winslow map off the body.

**Hermitian form.** The kernel of the grid operators carries the Jacobian ``J`` of the source point, so `K̂_S` and
`K̂_G` are not symmetric. `domain(γ, M; hermitian=true)` takes ``w\sigma J`` as the unknown of the single-layer
operators, in place of ``w\sigma``: their kernel is then symmetric in the two points, and `K̂_S` and the ``2 \times 2``
block operator `K̂_G` are Hermitian positive definite, with condition numbers close to the disk's. Each is kept as one
array (`K̂_G` as one ``2n \times 2n`` array, whose blocks `Ω.K̂_G[i, j]` apply through it), which the first solve
replaces by its Cholesky factor: the operator and its factorization take the memory of the operator alone. `𝒮`, `𝒮⁻¹`,
`𝒮_st` and `𝒮_st⁻¹` take and return densities as before; `solve` and `apply` with `Ω.K̂_S` or `Ω.K̂_G` act on the
coefficients of the new unknown, `psh(σ .* Ω.weight, Ω)` (``\texttt{Ω.weight} = wJ``). Integrated quantities agree with
the default form to discretization accuracy (on the pinwheel at ``M = 16``, the charge to ``2 \times 10^{-7}`` and the mobility matrix to
``2 \times 10^{-6}``);
the density itself is somewhat less accurate pointwise at low ``M`` (2% against 0.7% at ``M = 16``, the same at
``M = 24``), as ``w\sigma J`` carries the variation of ``J``. At ``M = 100`` (a three-lobed star, laptop) a domain
with both operators factored keeps 2.0 GiB against 3.6 GiB, the first Laplace and Stokes solves take 10 s against 19 s,
and the peak memory is 3.9 GiB against 6.8 GiB.

**Laplace only.** `domain(γ, M; operators=:laplace)` builds `K̂_S` alone, for Laplace problems: the kernels of
`K̂_G` are not summed and its rows are not transformed, and `K̂_G`, four times the size of `K̂_S`, is not kept.
`Ω.K̂_G` and `Ω.K_G` are then `nothing`, and the Stokes operators and suspensions are not available. It combines with
`hermitian=true`.
