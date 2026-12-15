using SparseArrays

"""
    TriangularOperator{T<:Real}

Precomputed operator acting on a `TriangularCoeffArray` via stored per-frequency
sparse matrices.

The per-frequency matrices are built once at construction time by materializing
the corresponding per-frequency kernel from `PerFrequencyOperators/apply_sparse.jl`.
Applying the stored matrices is more efficient than the functional API when the
same operator is used repeatedly (e.g., time-stepping, iterative solvers).

# Fields
- `matrices` : per-frequency sparse matrices; `matrices[i]` acts on
               `mode_coefficients(f̂, Mspan[i])` and writes output at frequency
               `Mspan[i] + shift`
- `Mspan`    : frequency list; must match the input `TriangularCoeffArray`
- `lmax`     : maximum spherical-harmonic degree
- `shift`    : output frequency offset (0 for same-frequency operators; ±1, ±2 for shifting)
- `aliasing` : whether the matrices include one extra aliased output row

# Usage
Apply via `mul!(res, op, f̂)` (in-place) or `op * f̂` (out-of-place).

For `aliasing=false` (default), `res = similar(f̂)` is always a valid allocation.
For `aliasing=true`, `res` must have one extra element per frequency column.
"""
struct TriangularOperator{T<:Real}
    matrices :: Vector{SparseMatrixCSC{Complex{T}, Int}}
    Mspan    :: Vector{Int}
    lmax     :: Int
    shift    :: Int
    aliasing :: Bool
end
