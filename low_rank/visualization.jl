using Plots

function plot_graph(G::Graph, labels::Dict)
  pos = Dict{Any,Tuple{Float64,Float64}}()
  communities = unique(labels[v] for v in G.nodes)

  for (k, c) in enumerate(communities)
    nodes = [v for v in G.nodes if labels[v] == c]
    radius = k == 1 ? 0.8 : 1.3
    center = 4.0 * (k - 1)

    for (i, v) in enumerate(nodes)
      θ = 2π * (i - 1) / length(nodes)
      pos[v] = (center + radius * cos(θ), radius * sin(θ))
    end
  end


  plt = plot(
    legend=false,
    aspect_ratio=:equal,
    axis=false,
    size=(500, 300),
    dpi=150
  )
  for e in G.edges
    x1, y1 = pos[e.u]
    x2, y2 = pos[e.v]
    plot!(plt, [x1, x2], [y1, y2], color=:gray, lw=1.5)
  end

  for (k, c) in enumerate(communities)
    nodes = [v for v in G.nodes if labels[v] == c]

    scatter!(
      plt,
      [pos[v][1] for v in nodes],
      [pos[v][2] for v in nodes],
      markersize=10,
      color=k == 1 ? :steelblue : :orange
    )

    for v in nodes
      x, y = pos[v]
      annotate!(plt, x, y, text(string(v), 9, :white))
    end
  end

  display(plt)
  return nothing
end
