# constructors.jl
# Named constructors for TriangularOperator, one per logical operator.
# Each constructor materializes the per-frequency sparse matrices by applying
# the corresponding per-frequency kernel to each standard basis vector.

"""
    _materialize_op(op_apply!, ::Type{T}, n_in, n_out) -> SparseMatrixCSC

Build a `(n_out × n_in)` sparse matrix by applying `op_apply!(res, eᵢ)` to each
standard basis vector `eᵢ ∈ ℂⁿ_ⁱⁿ`. Returns a zero matrix when `n_in` or `n_out`
is zero.
"""
function _materialize_op(op_apply!, ::Type{T}, n_in::Int, n_out::Int) where T<:Real
    CT = Complex{T}
    if n_in == 0 || n_out == 0
        return spzeros(CT, n_out, n_in)
    end
    A   = zeros(CT, n_out, n_in)
    eᵢ  = zeros(CT, n_in)
    res = zeros(CT, n_out)
    for i in 1:n_in
        fill!(eᵢ, 0)
        eᵢ[i] = 1
        op_apply!(res, eᵢ)
        A[:, i] .= res
    end
    return sparse(A)
end

# ── Same-frequency operators ───────────────────────────────────────────────────

"""
    Ĝ_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for Δ⁻¹ (`Ĝᵐ`).

# Arguments
- `lmax`     : maximum spherical-harmonic degree
- `Mspan`    : frequency list
- `T`        : real element type (default `Float64`)
- `aliasing` : include one extra aliased output mode per frequency (default `false`)
"""
function Ĝ_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                    aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = size_current_m(lmax, m; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            Ĝᵐ!(res, f, lmax, m)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, 0, aliasing)
end

"""
    ζ_∂Ĝ∂ζ_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for ζ·∂ζ Δ⁻¹ (`ζ_∂Ĝᵐ∂ζ`).
"""
function ζ_∂Ĝ∂ζ_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                           aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = size_current_m(lmax, m; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            ζ_∂Ĝᵐ∂ζ!(res, f, lmax, m)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, 0, aliasing)
end

"""
    ζ̄_∂Ĝ∂ζ̄_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for ζ̄·∂ζ̄ Δ⁻¹ (`ζ̄_∂Ĝᵐ∂ζ̄`).
"""
function ζ̄_∂Ĝ∂ζ̄_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                            aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = size_current_m(lmax, m; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            ζ̄_∂Ĝᵐ∂ζ̄!(res, f, lmax, m)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, 0, aliasing)
end

"""
    ∂²Ĝ∂ζ∂ζ̄_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for ∂ζ∂ζ̄ Δ⁻¹ = 1/4 · I (`∂²Ĝᵐ∂ζ∂ζ̄`).
"""
function ∂²Ĝ∂ζ∂ζ̄_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                             aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n = size_current_m(lmax, m)
        matrices[i] = _materialize_op(T, n, n) do res, f
            ∂²Ĝᵐ∂ζ∂ζ̄!(res, f, lmax, m)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, 0, aliasing)
end

"""
    r_∂Ĝ∂r_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for r·∇ Δ⁻¹ = ζ∂ζΔ⁻¹ + ζ̄∂ζ̄Δ⁻¹ (`r_∂Ĝᵐ∂r`).
"""
function r_∂Ĝ∂r_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                           aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = size_current_m(lmax, m; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            r_∂Ĝᵐ∂r!(res, f, lmax, m)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, 0, aliasing)
end

# ── Frequency-shifting operators ──────────────────────────────────────────────

"""
    ∂Ĝ∂ζ_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for ∂ζ Δ⁻¹ (`∂Ĝᵐ∂ζ`, shift = −1).

The result for input frequency `m` is written to `mode_coefficients(res, m - 1)`.
"""
function ∂Ĝ∂ζ_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                         aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = ∂ζ_indexing_sparse(lmax, m; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            ∂Ĝᵐ∂ζ!(res, f, lmax, m; aliasing=aliasing)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, -1, aliasing)
end

"""
    ∂Ĝ∂ζ̄_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for ∂ζ̄ Δ⁻¹ (`∂Ĝᵐ∂ζ̄`, shift = +1).

The result for input frequency `m` is written to `mode_coefficients(res, m + 1)`.
"""
function ∂Ĝ∂ζ̄_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                          aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = ∂ζ̄_indexing_sparse(lmax, m; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            ∂Ĝᵐ∂ζ̄!(res, f, lmax, m; aliasing=aliasing)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, 1, aliasing)
end

"""
    ∂²Ĝ∂ζ²_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for ∂ζ² Δ⁻¹ (`∂²Ĝᵐ∂ζ²`, shift = −2).

The result for input frequency `m` is written to `mode_coefficients(res, m - 2)`.
"""
function ∂²Ĝ∂ζ²_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                           aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = ∂ζ∂ζ_indexing_sparse(lmax, m; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            ∂²Ĝᵐ∂ζ²!(res, f, lmax, m)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, -2, aliasing)
end

"""
    ∂²Ĝ∂ζ̄²_operator(lmax, Mspan[, T]; aliasing=false) -> TriangularOperator

Precompute the per-frequency sparse matrices for ∂ζ̄² Δ⁻¹ (`∂²Ĝᵐ∂ζ̄²`, shift = +2).

The result for input frequency `m` is written to `mode_coefficients(res, m + 2)`.
"""
function ∂²Ĝ∂ζ̄²_operator(lmax::Int, Mspan::Vector{Int}, ::Type{T}=Float64;
                            aliasing::Bool=false) where T<:Real
    matrices = Vector{SparseMatrixCSC{Complex{T}, Int}}(undef, length(Mspan))
    for (i, m) in enumerate(Mspan)
        n_in  = size_current_m(lmax, m)
        n_out = size_current_m(lmax, m + 2; aliasing=aliasing)
        matrices[i] = _materialize_op(T, n_in, n_out) do res, f
            ∂²Ĝᵐ∂ζ̄²!(res, f, lmax, m)
        end
    end
    return TriangularOperator{T}(matrices, copy(Mspan), lmax, 2, aliasing)
end
