import LinearAlgebra: mul!

"""
    mul!(res, op, f̂) -> res

Apply a precomputed `TriangularOperator` to `f̂` in-place, accumulating into `res`.

For each input frequency `m ∈ op.Mspan`:
- Computes `m_out = m + op.shift`
- Skips if `size_current_m(op.lmax, m_out) == 0` (boundary guard)
- Applies `op.matrices[i]` to `mode_coefficients(f̂, m)`, writing to
  `mode_coefficients(res, m_out)`

`res` must be pre-allocated with column sizes compatible with the operator's
matrices. For `aliasing=false`, `res = similar(f̂)` is always valid.

# Arguments
- `res` : output `TriangularCoeffArray`; same Mspan as `f̂`
- `op`  : precomputed `TriangularOperator`
- `f̂`  : input `TriangularCoeffArray`

# Returns
- `res`
"""
function mul!(res::TriangularCoeffArray, op::TriangularOperator, f̂::TriangularCoeffArray)
    for (i, m) in enumerate(op.Mspan)
        m_out = m + op.shift
        size_current_m(op.lmax, m_out) > 0 || continue
        r_m = mode_coefficients(res, m_out)
        f_m = mode_coefficients(f̂, m)
        nr  = size(op.matrices[i], 1)
        nc  = size(op.matrices[i], 2)
        # Views allow op.lmax < data lmax (e.g. odd-MR disks where _lmax(f̂)
        # underestimates by 1, leaving extra modes in the data columns).
        mul!(view(r_m, 1:nr), op.matrices[i], view(f_m, 1:nc))
    end
    return res
end

"""
    op * f̂ -> TriangularCoeffArray

Out-of-place application of a `TriangularOperator`. Allocates a zero-filled
`res = similar(f̂)` and delegates to `mul!`.
"""
function Base.:*(op::TriangularOperator, f̂::TriangularCoeffArray)
    res = similar(f̂)
    fill!(res, 0)
    return mul!(res, op, f̂)
end
