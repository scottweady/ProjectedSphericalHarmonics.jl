# Examples

The scripts in `examples/` check the package against exact solutions, or by refinement where there is none. They
have their own environment: from the package root, run `julia --project=examples -e 'using Pkg; Pkg.instantiate()'`
once, then `julia --project=examples examples/<name>.jl`. Below, each script's key lines are followed by its output,
from a laptop. Each script takes 8–20 s, most of it compilation, except the pinwheel and the suspension. The figures
are drawn from the same computations, with the resolution varied where they show convergence
(`docs/figures/make_examples_data.jl`). The folder has more scripts than this page describes, among them
`poisson.jl` (the Poisson problem on the disk) and `microbial_droplet.jl` (the stability of a growing droplet).

## Capacitance of a disk (`capacitance.jl`)

Solves ``\mathcal{S}[\sigma] = 1`` on the unit disk for the charge density at unit potential, against the closed
form ``\sigma = 4/(\pi w)``, which is infinite at the rim, and the capacitance ``\int \sigma = 8``:

```julia
D = disk(32)
σ = 𝒮⁻¹(1.0, D)                                     # charge density at unit potential
err = maximum(abs.(σ .- 4 ./ (π .* D.w)) .* D.w)
C = real(integral(σ, D))                            # the capacitance
```

```
Max error in w σ: 6.6e-13
Capacitance: 7.999999999999887, error: 1.1e-13
```

The density has the edge singularity ``1/w`` of every single-layer density, which the expansion carries in its
basis: ``w\,\sigma = 4/\pi`` is a single mode, so there is no truncation error at any ``M``.

## Drag and torque on a disk (`stokes.jl`)

The force on a disk translating at unit speed and the torque on one rotating at unit rate, in its plane, under a
stress-free surface (the default viscosities). Both are ``16/3``. Then the same disk moving out of its plane in free
space: broadside, with drag ``16\mu``, and tilting about a diameter, with torque ``32\mu/3``. The normal force
density is ``f_z = 2\mu\, \mathcal{S}^{-1}[u_z]``.

```julia
D = disk(16, 8)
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
force on a translating disk: 5.333333333333317
torque on a rotating disk: 5.3333333333333055
force on a disk moving broadside: 15.99999999999997
torque on a tilting disk: 10.6666666666665
```

The force densities are ``8/(3\pi w)`` (translating), ``(4/\pi)(-y, x)/w`` (rotating), ``8/(\pi w)`` (broadside) and
``(16/\pi)\, y/w`` (tilting), single modes of the expansion. The computed densities match them at every node, to
5e-11 at the outermost nodes, where ``1/w`` is largest. Since each density is a single mode, the error is rounding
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
truncation error at any ``M``: its errors are rounding. Sampled as ``a\cos t + i b \sin t``, the ellipse's Winslow
map is the same affine map, so `domain` gives the same drag and charge density (a). The error of ``w_e\,\sigma``
stays at rounding level to within a few rings of the rim, then rises at the last rings (b). That rise is in the
check, not in ``\sigma``: evaluating ``w_e`` at a node amplifies an error in its position by ``1/w_e^2``, about 6e5
at the outermost ring. The nodes of `ellipse` are off by rounding, about 1e-16. The Winslow map places those of
`domain` about 6e-15 from the affine ones. Measured against the weight of the reference disk instead, the error of
`domain` is below 3e-13 at every node.

![Two panels: the charge density on the ellipse by the Winslow-map discretization at M = 32, about 1 inside and growing toward the rim; the largest relative error of the charge density on each ring of nodes against the radius of the reference disk, for both discretizations, near 1e-13 to 1e-14 inside and rising at the rim to 1e-10 for ellipse and 1e-8 for domain](assets/examples-ellipse-light.png)
![Two panels: the charge density on the ellipse by the Winslow-map discretization at M = 32, about 1 inside and growing toward the rim; the largest relative error of the charge density on each ring of nodes against the radius of the reference disk, for both discretizations, near 1e-13 to 1e-14 inside and rising at the rim to 1e-10 for ellipse and 1e-8 for domain](assets/examples-ellipse-dark.png)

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

## A suspension of ellipses (`suspension.jl`)

Eight ellipses with ``a = 1``, ``b = 0.45``, placed at random on the surface of the fluid, each under a unit force in
a random direction and a random torque. The bodies move together, coupled by the flow:
`suspension_mobility_solve` finds the force density on each and the velocities ``(U_x, U_y, \omega)`` of all of them.
Its cross terms are a fast sum (Ewald), corrected by close evaluation where bodies are near each other:

```julia
F = [[cos(φ), sin(φ), 0.5 * randn(rng)] for φ in 2π .* rand(rng, 8)]       # [Fx, Fy, T] on each body

velocities(M) = suspension_mobility_solve(xcm, θcm, nothing, nothing, F, ellipse(a, b, M);
                                          eps=1e-10, gmrestol=1e-10)[2]
U = velocities(16)                                                         # U[i] = [Ux, Uy, ω]
```

```
Velocities at M = 16:
  body 1: U = ( 0.409393, -0.150127), ω = -0.229680
  body 2: U = ( 0.159109, -0.227991), ω = -0.015356
  body 3: U = ( 0.340657,  0.060033), ω = -0.063739
  body 4: U = ( 0.338263, -0.022290), ω = -0.567662
  body 5: U = (-0.017520, -0.229855), ω =  0.211623
  body 6: U = ( 0.311416,  0.016950), ω = -0.226092
  body 7: U = ( 0.046492, -0.334001), ω = -0.415176
  body 8: U = ( 0.293668, -0.283591), ω = -0.148898
M =  4, difference from M = 24: 9.1e-05
M =  8, difference from M = 24: 7.6e-07
M = 12, difference from M = 24: 1.2e-08
M = 16, difference from M = 24: 1.1e-10
```

There is no closed form, so the script refines the resolution ``M`` of every body. The velocities converge
geometrically, by about a factor of 10 for every increase of 2 in ``M``, and reach 8e-13 at ``M = 20`` with the
solver tolerances at 1e-12 (b). The velocities turn away from the applied forces by 4° to 35° (a): an ellipse moves
at an angle to the force on it, and each body is carried by the flow of the others. The figure's flow is a direct
sum over the nodes of every body, with the closed-form exterior map of an ellipse near it. This script takes about 1
minute.

![Two panels: eight ellipses on the surface of the fluid with the streamlines of the flow around them, colored inside by the force density times w, with arrows for the applied forces and for the velocities; the relative difference of the velocities from M = 24 against M, falling geometrically from 1e-4 at M = 4 to 1e-12 at M = 20](assets/examples-suspension-light.png)
![Two panels: eight ellipses on the surface of the fluid with the streamlines of the flow around them, colored inside by the force density times w, with arrows for the applied forces and for the velocities; the relative difference of the velocities from M = 24 against M, falling geometrically from 1e-4 at M = 4 to 1e-12 at M = 20](assets/examples-suspension-dark.png)
