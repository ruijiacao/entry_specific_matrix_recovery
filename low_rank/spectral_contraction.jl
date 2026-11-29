using LinearAlgebra
include("binary_sync.jl")

"""
Given a graph G and observations Y, estimate the posterior mean of an entry using the spectral method.

# Arguments:
  - `G`: a graph object
  - `Y`: a vector, indexed by edges of the graph, representing the observations on the edges
  - `entry`: a pair of vertices

"""
function spectral(G::Graph, Y::Vector, entry::Tuple)
  n = length(G.nodes)
  A = zeros(n, n)
  node_idx = Dict(node => i for (i, node) in enumerate(G.nodes))
  s, t = entry
  # construct signed adjacency matrix
  for (edge_id, edge) in enumerate(G.edges)
    i, j = node_idx[edge.u], node_idx[edge.v]
    A[i, j] += Y[edge_id]
    A[j, i] += Y[edge_id]
  end

  F = eigen(A)
  top_vec = F.vectors[:, end] # getting the top eigenvector

  return top_vec[node_idx[s]] * top_vec[node_idx[t]]
end



"""
Estimate the posterior mean of sigma_s sigma_t by running the spectral method on each community and then contracting the communities.
"""
function spectral_contraction(G::Graph, Y::Vector, entry::Tuple, labels::Dict)
  s, t = entry
  cross_edges = [
    e_id for (e_id, e) in enumerate(G.edges)
    if labels[e.u] != labels[e.v]
  ]
  nodes_retained = Set([s, t])
  for e_id in cross_edges
    e = G.edges[e_id]
    push!(nodes_retained, e.u, e.v)
  end

  H = Graph() # contracted graph
  Y_H = Float64[]


  for v in G.nodes
    v in nodes_retained && add_node!(H, v)
  end

  communities = unique(labels[v] for v in G.nodes) #set of communities

  for c in communities
    cur_clique = Graph()

    for v in G.nodes
      labels[v] == c && add_node!(cur_clique, v)
    end

    # vertex set of the contracted clique
    T = [v for v in cur_clique.nodes if v in nodes_retained]

    Y_c = Float64[]
    for (e_id, e) in enumerate(G.edges)
      if labels[e.u] == c && labels[e.v] == c
        add_edge!(cur_clique, e.u, e.v, e.p)
        push!(Y_c, Y[e_id])
      end
    end

    for i in 1:length(T), j in (i+1):length(T)
      u, v = T[i], T[j]

      z = sign(spectral(cur_clique, Y_c, (u, v)))
      post_mean = spectral(cur_clique, Y_c, (u, v))
      post_p = (1 - abs(post_mean)) / 2


      add_edge!(H, u, v, post_p)
      push!(Y_H, z)

    end

  end

  # println(H.edges)


  for e_id in cross_edges
    e = G.edges[e_id]
    add_edge!(H, e.u, e.v, e.p)
    push!(Y_H, Y[e_id])
  end


  return posterior_mean(H, Y_H, s, t)
end




# # A small test
# G = Graph()
# p = 0.3
#
# # First triangle
# add_edge!(G, 1, 2, p)
# add_edge!(G, 2, 3, p)
# add_edge!(G, 1, 3, p)
#
# # Second triangle
# add_edge!(G, 4, 5, p)
# add_edge!(G, 5, 6, p)
# add_edge!(G, 4, 6, p)
#
# # Bridges
# add_edge!(G, 2, 4, p)
# add_edge!(G, 3, 5, p)
#
# labels = Dict(i => (i <= 3 ? 1 : 2) for i in 1:6)
#
# Y = [1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0]
#
# entry = (1, 6)
#
# f = spectral_contraction(G, Y, entry, labels)
#
# println("Estimate: ", f)
#
# @assert isfinite(f)
# @assert -1 <= f <= 1
#

