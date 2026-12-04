# Examples

The scripts in `examples/` check the package against exact solutions. They have their own environment: from the
package root, run `julia --project=examples -e 'using Pkg; Pkg.instantiate()'` once, then
`julia --project=examples examples/<name>.jl`. Below, each script's key lines are followed by its output, from a
laptop. Each script takes 8–20 s, most of it compilation, except the pinwheel. The figures are drawn from the
same computations, with the resolution varied where they show convergence (`docs/figures/make_examples_data.jl`).

## Eigenfunctions of the single layer (`eigenfunctions.jl`)

Applies `𝒮` to ``y_5^3/w`` and `𝒮⁻¹` to ``y_5^3``, and compares with the eigenvalue relation
``\mathcal{S}[y_\ell^m/w] = (\lambda_\ell^m/4)\, y_\ell^m``:

```julia
D = disk(64, 16)
ζ, w = D.ζ, D.w

l, m = 5, 3
u = ylm(l, m, ζ)

err = 𝒮(u ./ w, D) - (λlm(l, m) * u / 4.0)
err = 𝒮⁻¹(u, D) - (4.0 / λlm(l, m)) * (u ./ w)
```

```
Max error in 𝒮 for (l,m) = (5,3): 4.4e-16
Max error in 𝒮⁻¹ for (l,m) = (5,3): 4.2e-9
```

The inverse's error comes from dividing by ``w`` near the rim, where ``w`` is small, which amplifies rounding.
The figure shows ``y_5^3`` (a) and the error at each node against ``w`` (b): the error of `𝒮` is rounding everywhere,
and the error of `𝒮⁻¹` grows toward the rim, from 1e-12 inside to 4e-9 at the outermost ring of nodes.

![Two panels: the real part of the projected spherical harmonic of degree 5 and order 3 on the disk; the error at the nodes against the weight w, near 1e-16 for the single layer and growing from 1e-12 to 4e-9 toward the rim for its inverse](assets/examples-eigenfunctions-light.png)
![Two panels: the real part of the projected spherical harmonic of degree 5 and order 3 on the disk; the error at the nodes against the weight w, near 1e-16 for the single layer and growing from 1e-12 to 4e-9 toward the rim for its inverse](assets/examples-eigenfunctions-dark.png)

## The Poisson problem (`poisson.jl`)

Solves ``\Delta u = -1`` in the disk with ``u = 0`` on the rim, against ``u = (1 - r^2)/4``:

```julia
D = disk(64, 16)
u = Δ⁻¹(-1, 0, D)                  # right-hand side f = -1, boundary data g = 0
err = maximum(abs.(u .- 0.25 * (1 .- abs2.(D.ζ))))
```

```
Max error in Δ⁻¹ for f = -1, g = 0: 6.0e-15
```

The solution is a polynomial, which the expansion represents exactly at any resolution, so the error is rounding at
every ``M`` (a, c). The figure also solves a problem whose solution is not a polynomial, ``u = e^x \sin y +
\cos(2x + y)``, with ``f = -5\cos(2x + y)`` and ``g = u`` on the rim (b). Its error falls geometrically and reaches
rounding at ``M = 16`` (c).

![Three panels: the solution (1 - r^2)/4 on the disk; the solution e^x sin y + cos(2x + y) on the disk; the maximum relative error against M, at rounding for the first at every M, and falling geometrically from 1e-2 at M = 4 to 1e-14 at M = 16 for the second](assets/examples-poisson-light.png)
![Three panels: the solution (1 - r^2)/4 on the disk; the solution e^x sin y + cos(2x + y) on the disk; the maximum relative error against M, at rounding for the first at every M, and falling geometrically from 1e-2 at M = 4 to 1e-14 at M = 16 for the second](assets/examples-poisson-dark.png)

## Drag and torque on a disk (`stokes.jl`)

The force on a disk translating at unit speed and the torque on one rotating at unit rate, in its plane, under a
stress-free surface (the default viscosities). Both are ``16/3``. Then the same disk moving out of its plane in free
space: broadside, with drag ``16\mu``, and tilting about a diameter, with torque ``32\mu/3``. The normal force
density is ``f_z = 2\mu\, \mathcal{S}^{-1}[u_z]``.

```julia
D = disk(128, 64)
x, y = real.(D.ζ), imag.(D.ζ)

# in-plane, under a stress-free surface
f = 𝒮_st⁻¹((1.0, 0.0), D)
F = real(sum(f[1] .* D.dζ))                            # 16/3

f = 𝒮_st⁻¹((-y, x), D)
T = real(sum((-y .* f[1] + x .* f[2]) .* D.dζ))        # 16/3

# out of the plane, free space with viscosity μ
μ = 1.0
f = 𝒮_st⁻¹((0.0, 0.0, 1.0), D; μ=μ)
Fz = real(sum(f[3] .* D.dζ))                           # 16μ

f = 𝒮_st⁻¹((0.0, 0.0, y), D; μ=μ)
Tx = real(sum(y .* f[3] .* D.dζ))                      # 32μ/3
```

```
force on a translating disk: 5.333333333336814
torque on a rotating disk: 5.333333333338558
force on a disk moving broadside: 16.000000000010445
torque on a tilting disk: 10.666666666676285
```

The force densities are ``8/(3\pi w)`` (translating), ``(4/\pi)(-y, x)/w`` (rotating), ``8/(\pi w)`` (broadside) and
``(16/\pi)\, y/w`` (tilting), single modes of the expansion. The computed densities match them at every node, to
1e-10 at the outermost nodes where ``1/w`` is largest. Since each density is a single mode, the error is rounding
at every ``M``, and there is no convergence to show.

![Two panels of force density along a diameter of the disk, computed at the nodes and the closed forms as dashed lines: in plane, the translating and rotating disks; out of plane, the broadside and tilting disks. All blow up like 1/w at the rim](assets/examples-stokes-light.png)
![Two panels of force density along a diameter of the disk, computed at the nodes and the closed forms as dashed lines: in plane, the translating and rotating disks; out of plane, the broadside and tilting disks. All blow up like 1/w at the rim](assets/examples-stokes-dark.png)

## An ellipse, two ways (`ellipse.jl`)

Two quantities for an ellipse with ``a = 1.5``, ``b = 1``, at ``M = 32``: the charge density at unit potential,
and the drag when it translates along its major axis. The ellipse is discretized twice: by `ellipse` (the affine
map) and by `domain` from 127 samples of its boundary (the Winslow map, experimental). The references are the
closed forms ``\sigma\sqrt{1 - x^2/a^2 - y^2/b^2} = 2/(b\,K(1 - b^2/a^2))`` and the drag ``4\pi/A``, with ``A``
from complete elliptic integrals:

```julia
θ = range(0, 2π, 128)[1:end-1]
γ = a * cos.(θ) + im * b * sin.(θ)

for Ω in (ellipse(a, b, M), domain(γ, M))
    σ = 𝒮⁻¹(1.0, Ω)                                     # charge density at unit potential
    x, y = real.(Ω.z), imag.(Ω.z)
    err = σ .* sqrt.(1 .- (x/a).^2 .- (y/b).^2) .- 2 / (b * ellipk(1 - (b/a)^2))

    f = 𝒮_st⁻¹((1.0, 0.0), Ω)                           # translating along the major axis
    F = integral(f[1], Ω)
end
```

```
Using angle discretization
Error in single layer potential: 8.8e-11
Error in drag force on an ellipse: 9.9e-14
Using the Winslow map (domain)
Error in single layer potential: 7.3e-9
Error in drag force on an ellipse: 9.9e-14
```

The affine map is exact, and ``w_e\,\sigma`` is constant, a single mode of the expansion. So `ellipse` has no
truncation error at any ``M``: its errors are rounding, which grows with ``M`` (b). Sampled as ``a\cos t + i b \sin
t``, the ellipse's Winslow map is the same affine map, so `domain` gives the same drag, and a charge density that
agrees to about 1e-8. Its error is largest at the outermost ring of nodes (a) and also grows with ``M``.

![Two panels: the nodes of the Winslow-map discretization of the ellipse at M = 32, colored by the relative error of the charge density, 1e-14 inside and 1e-8 at the outermost ring; the relative errors of the charge density and the drag against M for both discretizations, growing from rounding at M = 4](assets/examples-ellipse-light.png)
![Two panels: the nodes of the Winslow-map discretization of the ellipse at M = 32, colored by the relative error of the charge density, 1e-14 inside and 1e-8 at the outermost ring; the relative errors of the charge density and the drag against M for both discretizations, growing from rounding at M = 4](assets/examples-ellipse-dark.png)

## A pinwheel (`pinwheel.jl`)

The capacitance of a non-convex shape, a pinwheel with five arms, ``z(s) = r(s)\,e^{i(s + 0.6(r(s) - 1))}`` with
``r(s) = 1 + 0.3\cos 5s``, by `domain` (the Winslow map, experimental) from 256 samples of its boundary. There is no
closed form. The script refines the grid, then solves again at the finest grid with the boundary points moved along
the curve, which changes the map and the grid but not the shape:

```julia
capacitance(γ, M) = (Ω = domain(γ, M); real(integral(𝒮⁻¹(1.0, Ω), Ω)))

C = [capacitance(pinwheel.(t), M) for M in (8, 12, 16, 20, 24)]
c = capacitance(pinwheel.(t .+ 0.1 .* sin.(t)), 24)
```

```
M =  8, capacitance = 8.7593198238, difference from M = 24: 2.0e-04
M = 12, capacitance = 8.7608561969, difference from M = 24: 2.9e-05
M = 16, capacitance = 8.7611147307, difference from M = 24: 2.7e-07
M = 20, capacitance = 8.7611131716, difference from M = 24: 9.2e-08
M = 24, capacitance = 8.7611123658, difference from M = 24: 0.0e+00
M = 24, second parametrization: 8.7611092631, difference: 3.5e-07
```

The refinement changes the capacitance by 9e-8 from ``M = 20`` to ``M = 24``. The second parametrization differs by
3.5e-7, so the capacitance is 8.76111, with an error of a few units in the seventh digit. This script takes about 40 s.
The figure shows the grid of the Winslow map (a): the images of circles and rays of the disk. It shows the charge
density, times the weight ``w`` of the reference disk, which removes its edge singularity (b). It also shows the
capacitance against ``M`` (c).

![Three panels: the five-armed pinwheel with the image of a polar grid under the Winslow map; the charge density times w, largest at the center and smallest at the tips of the arms; the relative difference of the capacitance from M = 24, falling from 2e-4 at M = 8 to 9e-8 at M = 20, with the second parametrization at 3.5e-7](assets/examples-pinwheel-light.png)
![Three panels: the five-armed pinwheel with the image of a polar grid under the Winslow map; the charge density times w, largest at the center and smallest at the tips of the arms; the relative difference of the capacitance from M = 24, falling from 2e-4 at M = 8 to 9e-8 at M = 20, with the second parametrization at 3.5e-7](assets/examples-pinwheel-dark.png)

## A second-kind equation by GMRES (`concentration.jl`)

Solves ``\sigma + 2\beta\, \mathcal{S}[\sigma] = 2\beta`` in coefficient space with the package's `gmres` wrapper,
for ``\beta = 0.1, 1, 10, 100``. As ``\beta \to \infty`` the solution tends to that of ``\mathcal{S}[\sigma] = 1``,
``\sigma_0 = 4/(\pi w)``:

```julia
D = disk(128, 64)
σ₀ = 𝒮⁻¹(1, D)                                          # the β → ∞ limit

function L̂!(b̂, σ̂)                                       # σ + 2β 𝒮[σ], on PSH coefficients
    σ̂ = reshape(σ̂, size(D.ζ))
    σ̂w = psh(ipsh(σ̂, D) .* D.w, D)
    b̂ .= vec(σ̂ + 2β * D.K̂_S .* σ̂w)                      # 𝒮 is diagonal: λ/4 on the even modes
end

σ̂ = gmres(L̂!, psh(2β, D))
σ = ipsh(σ̂, D)
```

```
β = 0.1,  |σ(0) - σ₀(0)| = 1.09    (GMRES: 3 iterations)
β = 1,    |σ(0) - σ₀(0)| = 0.314   (5 iterations)
β = 10,   |σ(0) - σ₀(0)| = 0.0879  (8 iterations)
β = 100,  |σ(0) - σ₀(0)| = 0.0218  (17 iterations)
```

The iteration count grows with ``\beta``, as the operator approaches the first-kind ``\mathcal{S}``. The density
tends to ``\sigma_0`` inside the disk, but stays finite at the rim, where ``\sigma_0`` blows up like ``1/w`` (a). The
difference at the center is not monotone in ``\beta``: ``\sigma(0)`` passes ``\sigma_0(0)`` near ``\beta = 3`` (the
script's output is near the center, at the innermost node, ``r = 0.013``). The total charge ``Q = \int \sigma``
approaches its limit ``8`` monotonically, with ``1 - Q/8`` falling like ``\beta^{-0.8}`` between ``\beta = 10`` and
``100`` (b).

![Two panels: the density along a radius for beta = 0.1, 1, 10 and 100, approaching 4/(pi w) inside the disk; against beta, the relative deficit of the total charge, falling monotonically, and the difference at the center, which dips near beta = 3, with GMRES iteration counts from 3 to 17](assets/examples-concentration-light.png)
![Two panels: the density along a radius for beta = 0.1, 1, 10 and 100, approaching 4/(pi w) inside the disk; against beta, the relative deficit of the total charge, falling monotonically, and the difference at the center, which dips near beta = 3, with GMRES iteration counts from 3 to 17](assets/examples-concentration-dark.png)

## Stability of a growing droplet (`microbial_droplet.jl`)

A linear stability calculation that combines most of the Laplace operators. A droplet grows from a uniform
concentration with buoyant forcing (``\mathrm{Ra} = \beta = 1``, ``\gamma = 0``). Its base state is built from:
- the volume potentials `𝒱` and `ℬ`;
- `𝒩⁻¹` for the pressure;
- `𝒮` for the stream function;
- `∂n` for the normal velocity of the rim.

The perturbation for each azimuthal mode ``m`` comes from the shape derivatives `δ𝒩`, `δ𝒮`, `δ𝒱` and `δℬ`:

```julia
D = disk(32)

# base state
σ₀ = 2β
f₀ = (γ / 2β) * σ₀ .+ (Ra / 16) * 𝒱(σ₀, D)
p₀ = -𝒩⁻¹(f₀, D)                                        # pressure
ψ₀ = 𝒮(p₀, D) .+ (Ra / 16) * ℬ(σ₀, D)
U₀ = -∂n(ψ₀, D)                                         # normal velocity of the rim

# perturbation of mode m
f₁ = δ𝒩(p₀, m, D) .+ (Ra / 16) * δ𝒱(σ₀, m, D)
p₁ = -𝒩⁻¹(f₁, D)
ψ₁ = 𝒮(p₁, D) .+ δ𝒮(p₀, m, D) .+ (Ra / 16) * δℬ(σ₀, m, D)
U₁ = -(m + 1) * U₀ .- ∂n(ψ₁, D)
σₘ = real(U₁[1])                                        # growth rate of mode m
```

The script prints ``\sigma_m`` for ``m = 0, \dots, 8``. For ``m \ge 2`` these agree to 2–5e-6 with the closed form
``\sigma_b = \frac{\beta\,\mathrm{Ra}}{96}\left(\frac{m\,\lambda_1^0\lambda_m^m}{4} - \frac{9}{2(m - 1)(2m +
1)}\right)``, which the script computes but does not print (``-0.0015625`` at ``m = 2``, ``0.0064174`` at
``m = 3``). The rates for ``m = 0`` and ``1``, about 1e-6, are zero up to the same error.

```
(m, σₘ) = (2, -0.001560448350202179)
(m, σₘ) = (3, 0.006420022296074067)
(m, σₘ) = (4, 0.009660193515409412)
…
(m, σₘ) = (8, 0.015975572486573913)
```

The figure compares the rates with the closed form (a) and shows the differences, 2–5e-6 for ``m \ge 2`` and the
rates for ``m = 0, 1`` (b).

![Two panels: the growth rate against the azimuthal mode m from 0 to 8, computed and closed form, negative at m = 2 and increasing after; the difference from the closed form, 2e-6 to 5e-6 for m at least 2, and the rates for m = 0 and 1, about 1e-6](assets/examples-droplet-light.png)
![Two panels: the growth rate against the azimuthal mode m from 0 to 8, computed and closed form, negative at m = 2 and increasing after; the difference from the closed form, 2e-6 to 5e-6 for m at least 2, and the rates for m = 0 and 1, about 1e-6](assets/examples-droplet-dark.png)
