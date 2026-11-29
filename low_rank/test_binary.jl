using KittyTerminalImages
using Plots
using Random
using Distributions

include("spectral_contraction.jl")
include("visualization.jl")
include("binary_sync.jl")



"""
Compare the error rates of spectral estimation on the entire graph
and the spectral contraction algorithm.
"""

function experiment_binary_sync(G, entry; labels, num_trials=10)
  s, t = entry
  err_contraction = 0.0 # error of applying contraction alg
  err_whole = 0.0 # error of applying spectral to the whole graph
  err_bayes = 0.0

  for _ in 1:num_trials
    σ = Dict(v => rand((-1, 1)) for v in G.nodes)

    Y = [
      σ[e.u] * σ[e.v] * (rand() < e.p ? -1.0 : 1.0)
      for e in G.edges
    ]

    true_sign = σ[s] * σ[t]

    est_contraction = spectral_contraction(G, Y, entry, labels)
    est_whole = spectral(G, Y, entry)
    est_bayes = posterior_mean(G, Y, s, t)

    err_contraction += (est_contraction >= 0 ? 1 : -1) != true_sign
    err_whole += (est_whole >= 0 ? 1 : -1) != true_sign
    err_bayes += (est_bayes >= 0 ? 1 : -1) != true_sign

  end

  err_contraction /= num_trials
  err_whole /= num_trials
  err_bayes /= num_trials
  improve_rel = (err_whole - err_contraction) / err_whole

  return err_contraction, err_whole, improve_rel, err_bayes
end

"""
Construct a two-cluster graph 
"""
function deterministic_two_clusters()
  # Construct the deterministic graph
  G = Graph()
  p = 0.3

  E1 = [
    (1, 2), (1, 4), (1, 5),
    (2, 3), (2, 5), (3, 4), (4, 5)
  ]

  E2 = [
    (6, 7), (7, 8), (8, 9), (9, 10), (10, 11),
    (11, 12), (12, 13), (13, 14), (14, 15), (15, 6),
    (6, 8), (9, 11), (12, 14), (15, 7)
  ]

  E_cross = [(3, 6), (5, 11)]

  for (u, v) in vcat(E1, E2, E_cross)
    add_edge!(G, u, v, p)
  end
  labels = Dict(v => (v <= 5 ? 1 : 2) for v in G.nodes)

  return G, labels
end

function deterministic_one_cluster()
  # Construct the deterministic graph
  G = Graph()
  p = 0.3

  E1 = [
    (1, 2), (1, 4), (1, 5),
    (2, 3), (2, 5), (3, 4), (4, 5)
  ]


  for (u, v) in E1
    add_edge!(G, u, v, p)
  end
  labels = Dict(v => (v <= 5 ? 1 : 2) for v in G.nodes)

  return G, labels
end


G, labels = deterministic_two_clusters()
# G_one, labels_one = deterministic_one_cluster()

plot_graph(G, labels)
# plot_graph(G_one, labels_one)

# Run the experiment
# @time err_sub, err_whole, improve_rel, err_bayes =
#   experiment_binary_sync(G, (2, 7); labels=labels, num_trials=1000)




# err_sub, err_whole, improve_rel =
#   experiment_binary_sync(G, (1, 2); labels=labels, num_trials=1000)

# err_sub, err_whole, improve_rel =
#   experiment_binary_sync(G_one, (1, 2); labels=labels_one, num_trials=1000)


println()
println("Contraction error: ", err_sub)
println("Full spectral error: ", err_whole)
println("Bayes error: ", err_bayes)
println("Relative improvement: ", improve_rel)





# experiment_one(10)




# P = define_block(100, 50)
# heatmap(P, yflip=true, color=:viridis)

