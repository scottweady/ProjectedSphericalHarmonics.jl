# Limits

What the method does not do, and where it needs care.

**Geometry**
- Surfaces are flat: a disk, an ellipse, or the inside of one smooth closed curve, in the plane ``z = 0``. There
  are no holes, no corners, and no curved surfaces.
- Mapped domains (`domain`) are experimental; the next items are their known limits.
- Mapped domains have no hypersingular operator `𝒩` (`ellipse` has one).
- How deformed a mapped domain can be is limited by the spectral discretization: the operators converge more slowly as
  ``|\mu|`` approaches 1. Chiral pinwheels like the one in [Mapped domains](@ref method-domains) reach six digits at
  ``M = 32``; strong spirals are good to about two digits at ``M = 16``.
- The curve must be smooth and resolved by its samples.
- `domain` builds dense matrices in coefficient space, of size about ``N/4`` (``N`` grid points): 10 MiB at
  ``M = 24`` and 1.6 GiB at ``M = 100``, growing like ``M^4`` in memory and at most ``M^5`` in build time (25 s at
  ``M = 100``). The build needs little more memory than these matrices (2.6 GiB at its peak at ``M = 100``). The LU
  factorization made by the first solve grows like ``M^6`` in time and needs as much memory again; `method=:gmres`
  avoids it, and `hermitian=true` factors the operators in place by Cholesky (see
  [Non-circular domains](@ref method-domains)). The grid operators `Ω.K_S` and `Ω.K_G`, formed on access, are dense ``N \times N`` matrices (26 GB at
  ``M = 100``). Ellipses should use `ellipse`, which is sparse and cheap.

**Operators**
- `ℬ` is a dense direct sum, ``O(N^2)``, and converges algebraically. `𝒱` and `𝒯_vol` are spectral only for
  smooth densities; `𝒯_vol` at off-grid targets costs a polar quadrature per distinct ``|x|``.
- The differential operators (`∂ζ`, `∂ζ̄`, `grad`, `∂x`, `∂y`, `div`, `lap`) divide by ``w`` in coefficient space,
  which is ill-conditioned. They lose digits as the resolution grows. `∂n` does not have this problem.
- These are defined on the disk only: `𝒱`, `ℬ`, `𝒯`, `𝒯_vol`, `𝒮𝒩⁻¹`, `Δ⁻¹`, the differential operators, and the shape
  derivatives. The layer potentials `𝒮`, `𝒩`, their inverses, and the Stokes operators work on every domain,
  except `𝒩` and `𝒩⁻¹` on `domain`.
- Densities must have the edge behavior the operator expects: ``g/w`` for `𝒮`, `𝒯` and `𝒮_st`, ``w g`` for `𝒩`.
  A density without it, such as a smooth density passed to `𝒮`, still converges, but only algebraically.
- `𝒮_st(tgt, f, Ω)` (the flow off a body) is direct quadrature over the grid, inaccurate within a few grid spacings
  of the body.

**Normal forces**
- The normal (out-of-plane) problem is defined in free space only (`μ`, one fluid above and below). It is
  available for single bodies; the suspension solver is in-plane only.

**Suspensions**
- Every body is a copy of the same `Ω`. Bodies of different shapes or sizes need separate discretizations, which
  the solver does not support.
- Bodies must not overlap. The close-evaluation setup throws if a grid point of one is inside another. Bodies from
  `domain` with `map = :conformal` are not checked, and have no close evaluation.
- Close evaluation of a `domain` loses accuracy in tight inward dents: the relative error is about 5e-6 in those of the
  star ``1 + 0.6\cos 3t`` and of the pinwheel, against 1e-8 or better on mildly deformed shapes.
- Close evaluation of a `domain` is slow to set up: about 0.8 s of one thread for each target very close to a body, once
  per solve.
- If the map of a `domain` cannot be extended to a target, a warning says so, and the result there may be inaccurate.
- The close-evaluation zone `close_radius` is fixed (``c = 8`` grid spacings by default) and does not follow `eps`.
  At loose `eps` it corrects more targets than needed. At tight `eps` and low ``M`` it corrects too few: for two
  disks at ``M = 16``, the cross velocity levels off at 2e-10, set by the targets just outside the zone, and
  `close_radius = 20` brings it to 3e-12 (see [Validation](@ref)).
- The Ewald sum is tested against FMM3D at `eps` 1e-6 and 1e-10 (relative differences 1.7e-9 and 4.8e-10 on 12
  disks), not at tighter tolerances.
- The fast sums run on all threads, with their own OpenMP threads alongside Julia's. A heavily loaded machine, or a
  multithreaded BLAS spinning between steps, slows them noticeably.
