using KittyTerminalImages
using Plots
using Random
using Distributions

include("svt_sub.jl")


"""Compute block constant"""
function define_block(n, k)
  P = zeros(n, n)
  for i in 1:n, j in 1:n
    if i <= k || j <= k
      P[i, j] = 0.9
    else
      P[i, j] = 0.05
    end
  end
  return P
end


function define_block_non_uniform(n, k)
  P = zeros(n, n)
  for i in 1:n, j in 1:n
    if i <= k && j <= k
      P[i, j] = 0
    elseif (i > k && j <= k) || (j > k && i <= k)
      P[i, j] = 0.95
    else
      P[i, j] = 0.03
    end
  end
  return P
end

function define_SBM(W, com_sizes)
  n = sum(com_sizes)
  A = zeros(Int, n, n)
  labels = [c for c in eachindex(com_sizes) for _ in com_sizes[c]]
  for j in 2:n, i in 1:(j-1)
    A[i, j] = A[j, i] = rand() < W[labels[i], labels[j]]
  end
  return A
end

"""Compare with SVT on the entire matrix. """
function experiment_four_blocks(n, block_size, P; num_experiments=20)
  d_latent = Normal(0, 1)
  d_noise = Normal(0, 0.1)
  improve_rel = zeros(n, n)
  err_sub = zeros(n, n)
  err_whole = zeros(n, n)
  for _ in 1:num_experiments
    v = Vector{Float64}(undef, n)
    E = Matrix{Float64}(undef, n, n)
    rand!(d_latent, v)
    M = v * v'

    E = triu(rand(d_noise, n, n))
    E = E + transpose(triu(E, 1))

    Omega = triu(rand(n, n) .< P)
    Omega = Omega + transpose(triu(Omega, 1))

    Y = (M .+ E) .* Omega
    M_hat_sub = svt_sub(Y, P; r=1, k=block_size)
    M_hat_whole = svt_sub(Y, P; r=1, k=n)
    err_sub .+= abs.(M .- M_hat_sub)
    err_whole .+= abs.(M .- M_hat_whole)
  end
  err_sub = err_sub ./ num_experiments
  err_whole = err_whole ./ num_experiments
  improve_rel .= (err_whole .- err_sub) ./ err_whole
  return err_sub, err_whole, improve_rel
end



k, n = 2, 100
P = define_block_non_uniform(n, k)

@time err_sub, err_whole, D = experiment_four_blocks(n, 30, P)
# heatmap(improv, yflip=true, color=:thermal)
println(
  mean(D[1:k, 1:k])
)

# experiment_one(10)




# P = define_block(100, 50)
# heatmap(P, yflip=true, color=:viridis)

