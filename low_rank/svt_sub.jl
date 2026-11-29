using LinearAlgebra

"""Compute approximation of the rescaled observation matrix Y ./ P."""
function svt(Y, P; r=1)
  F = svd(map((y, p) -> iszero(p) ? zero(y) : y / p, Y, P))
  F.U[:, 1:r] * Diagonal(F.S[1:r]) * F.Vt[1:r, :]
end



"""
   Estimate (i,j) using rows [k] ∪ {i}, columns [k] ∪ {j} sub-matrix
  # Arguments:
  - `Y`: observation matrix
  - 'P': probability matrix 

  # keywords:
  -  `k`: size of base sub-matrix

"""
function svt_sub(Y, P; r::Int=1, k::Int=50)
  n, _ = size(Y)
  @assert size(P) == (n, n)
  @assert 1 ≤ r ≤ k ≤ min(n, n)

  H = zeros(n, n)
  core = 1:k
  H[core, core] = svt(Y[core, core], P[core, core]; r)

  for i in k+1:n
    I = [core; i]
    H[i, core] = svt(Y[I, core], P[I, core]; r)[end, :]
  end

  for j in k+1:n
    J = [core; j]
    H[core, j] = svt(Y[core, J], P[core, J]; r)[:, end]
  end

  for j in k+1:n, i in k+1:n
    I, J = [core; i], [core; j]
    H[i, j] = svt(Y[I, J], P[I, J]; r)[end, end]
  end

  return H
end

