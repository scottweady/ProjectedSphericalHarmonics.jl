
module ProjectedSphericalHarmonics

"""
Useful operations
"""

Base.broadcasted(::typeof(+), u::Tuple, w::AbstractArray) = 
  map(x -> x .+ w, u)

Base.broadcasted(::typeof(-), u::Tuple, w::AbstractArray) = 
  map(x -> x .- w, u)

Base.:-(u::Tuple) = map(x -> -x, u)

Base.:+(u::Tuple, v::Tuple) = map(+, u, v)
Base.:-(u::Tuple, v::Tuple) = map(-, u, v)

Base.broadcasted(::typeof(*), u::Tuple, w::AbstractArray) = 
  map(x -> x .* w, u) 

Base.broadcasted(::typeof(/), u::Tuple, w::AbstractArray) = 
  map(x -> x ./ w, u) 



"""
Domain data types and initializers
"""

# Disk
include("domains/disk.jl")
export disk, Disk

# Non-circular domains
include("domains/conformal.jl")
include("domains/winslow.jl")
include("domains/hermitian.jl")
include("domains/domain.jl")
include("domains/kernels/kernels.jl")
include("domains/kernels/kernel_series.jl")
include("domains/kernels/mapped_kernels.jl")
include("domains/kernels/pair_kernel.jl")
include("domains/kernels/factored_transforms.jl")
include("domains/ellipse.jl")
include("domains/surface.jl")

export domain, ellipse, Domain, surface, stokes_resistance_matrix

"""
Spectral discretization
"""

# Grids
include("spectral/grids.jl")

# Eigenfunctions
include("spectral/eigenfunctions.jl")
export ylm, ∂ylm∂ζ, Nlm, λlm, Clmn

# Transforms
include("spectral/transforms.jl")
export psh, ipsh, psh!, ipsh!, upsample, resize_coefficients, embedding_matrix, mode_orders

"""
Integral and differential operators
"""

# Integral operators
include("operators/matrices.jl")
include("operators/integral.jl")
include("operators/volume.jl")
include("operators/stokes.jl")
include("operators/volume_domain.jl")
include("operators/line_domain.jl")
export 𝒮, 𝒩, 𝒮⁻¹, 𝒩⁻¹, 𝒮𝒩⁻¹
export 𝒱, ℬ, 𝒯, 𝒯_vol, volume_matrix, line_matrix, divdiff
export 𝒮_st, 𝒮_st⁻¹

# Differential operators
include("operators/differential.jl")
export ∂n, ∂ζ, ∂ζ̄, ∂x, ∂y, grad, div, lap

# Other operators
include("operators/operators.jl")
export trace, integral, apply, solve

# Extend operators to non-circular domains (overloads 𝒮, 𝒩, etc.)
include("domains/shape_derivatives.jl")
export δ𝒮, δ𝒩, δ𝒱, δℬ

"""
Solvers
"""

include("solvers/solvers.jl")
export Δ⁻¹, gmres

include("suspensions/stokes.jl")

# FINUFFT's threaded FFTs cannot run under FFTW.jl's Julia-threads callback (installed when
# Julia has more than one thread), so restore FFTW's own threading at load time
function __init__()
  if FFTW.fftw_provider == "fftw" && Threads.nthreads() > 1
    FFTW.dlopen(FFTW.libfftw3); FFTW.dlopen(FFTW.libfftw3f)
    ccall((:fftw_threads_set_callback, FFTW.libfftw3), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), C_NULL, C_NULL)
    ccall((:fftwf_threads_set_callback, FFTW.libfftw3f), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), C_NULL, C_NULL)
  end
end

end