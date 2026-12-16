using LinearAlgebra

# ---- Hermitian positive definite operators, factored in place -----------------------------------------------------
# The operators of a domain built with `hermitian=true` (see `domain`) are Hermitian positive definite. Each is kept in
# one array A, of which the upper triangle is used. The first solve replaces A by its Cholesky factor U (A = UᴴU) in the
# same array, and products use U from then on: the operator and its factorization take the memory of A alone.
mutable struct _HermitianOperator
  A::Matrix{ComplexF64}
  @atomic factored::Bool
  lock::ReentrantLock
end
_HermitianOperator(A::Matrix{ComplexF64}) = _HermitianOperator(A, false, ReentrantLock())

Base.size(H::_HermitianOperator) = size(H.A)
Base.size(H::_HermitianOperator, i::Integer) = size(H.A, i)
Base.eltype(::_HermitianOperator) = ComplexF64

Base.show(io::IO, H::_HermitianOperator) =
  print(io, "Hermitian positive definite operator of size $(size(H.A, 1))$(H.factored ? ", factored in place" : "")")

# Factor A in place (once; a product waiting on the lock sees the factor)
function _factor!(H::_HermitianOperator)
  (@atomic H.factored) && return H
  lock(H.lock) do
    if !(@atomic H.factored)
      cholesky!(Hermitian(H.A, :U))
      @atomic H.factored = true
    end
  end
  return H
end

function LinearAlgebra.mul!(y::AbstractVecOrMat, H::_HermitianOperator, x::AbstractVecOrMat)
  if @atomic H.factored
    U = UpperTriangular(H.A)
    copyto!(y, x)
    lmul!(U, y)
    lmul!(U', y)
  else
    lock(H.lock) do
      (@atomic H.factored) ? mul!(y, H, x) : mul!(y, Hermitian(H.A, :U), x)
    end
  end
  return y
end
Base.:*(H::_HermitianOperator, x::AbstractVector) = mul!(zeros(ComplexF64, size(H, 1)), H, x)
Base.:*(H::_HermitianOperator, x::AbstractMatrix) = mul!(zeros(ComplexF64, size(H, 1), size(x, 2)), H, x)

function LinearAlgebra.ldiv!(H::_HermitianOperator, b::AbstractVecOrMat)
  _factor!(H)
  U = UpperTriangular(H.A)
  ldiv!(U', b)
  ldiv!(U, b)
  return b
end
Base.:\(H::_HermitianOperator, b::AbstractVecOrMat) = ldiv!(H, Array{ComplexF64}(b))

# The operator as a dense matrix (a copy)
Base.Matrix(H::_HermitianOperator) = (@atomic H.factored) ? (U = UpperTriangular(H.A); Matrix(U' * U)) :
                                                             Matrix(Hermitian(H.A, :U))

# A block (i, j) of a 2×2 block operator [A₁₁ A₁₂; A₂₁ A₂₂] kept as one Hermitian operator (`K̂_G` of a domain
# built with `hermitian=true`): `Ω.K̂_G[i, j] * x` applies the block, through the whole operator
struct _HermitianBlock
  op::_HermitianOperator
  i::Int
  j::Int
  n::Int
end
_hermitian_blocks(op::_HermitianOperator) = (n = size(op, 1) ÷ 2; [_HermitianBlock(op, i, j, n) for i = 1 : 2, j = 1 : 2])

Base.size(B::_HermitianBlock) = (B.n, B.n)
Base.size(B::_HermitianBlock, i::Integer) = i <= 2 ? B.n : 1
Base.eltype(::_HermitianBlock) = ComplexF64
Base.show(io::IO, B::_HermitianBlock) = print(io, "block ($(B.i), $(B.j)) of a ", B.op)

function Base.:*(B::_HermitianBlock, x::AbstractVector)
  z = zeros(ComplexF64, 2B.n)
  z[(B.j - 1) * B.n .+ (1 : B.n)] .= x
  return (B.op * z)[(B.i - 1) * B.n .+ (1 : B.n)]
end

Base.Matrix(B::_HermitianBlock) = Matrix(B.op)[(B.i - 1) * B.n .+ (1 : B.n), (B.j - 1) * B.n .+ (1 : B.n)]
