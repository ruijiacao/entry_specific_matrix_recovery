using LinearAlgebra

struct Edge
  u
  v
  p::Float64
end

"""Undirected multigraph with an independent flipping probability per edge."""
struct Graph
  nodes::Vector{Any}
  _node_set::Set{Any}
  edges::Vector{Edge}
end

Graph() = Graph(Any[], Set{Any}(), Edge[])

"""Add an isolated vertex if it is not already present."""
function add_node!(g, node)
  if node ∉ g._node_set
    push!(g._node_set, node)
    push!(g.nodes, node)
  end
  return nothing
end

"""Add an edge and return its 1-based edge ID.

Parallel edges are allowed; self-loops are not.
The flipping probability must lie in [0, 1).
"""
function add_edge!(g, u, v, p)
  u == v && throw(ArgumentError("Self-loops are not supported."))
  0 <= p < 1 || throw(ArgumentError("p must lie in [0, 1)."))

  add_node!(g, u)
  add_node!(g, v)

  push!(g.edges, Edge(u, v, Float64(p)))
  return length(g.edges)
end

"""Return node => [(neighbor, edge_id), ...], preserving parallel edges."""
function adjacency(g)
  adj = Dict{Any,Vector{Tuple{Any,Int}}}(
    u => Tuple{Any,Int}[] for u in g.nodes
  )

  for (edge_id, edge) in enumerate(g.edges)
    push!(adj[edge.u], (edge.v, edge_id))
    push!(adj[edge.v], (edge.u, edge_id))
  end

  return adj
end


Base.in(node, g::Graph) = node in g._node_set
Base.length(g::Graph) = length(g.nodes)


"""Compute the posterior mean"""

function posterior_mean(G::Graph, Y, s, t)
  nodes = [u for u in G.nodes if u != s]
  σ = Dict{Any,Int}(s => 1)

  numerator = denominator = 0

  for spins in Iterators.product(ntuple(_ -> (-1, 1), length(nodes))...)
    for (u, spin) in zip(nodes, spins)
      if u != s
        σ[u] = spin
      end
    end

    weight = 1

    for (i, edge) in enumerate(G.edges)
      weight *= 1 + (1 - 2 * edge.p) * σ[edge.u] * σ[edge.v] * Y[i]
    end

    numerator += σ[t] * weight
    denominator += weight
  end

  return numerator / denominator
end


