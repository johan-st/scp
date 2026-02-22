package topology

import (
	"sort"

	"scp/engine"
)

// ApplyRCM returns a new Topology with nodes reindexed by Reverse Cuthill-McKee for better locality.
// The input topology must be valid; call engine.ValidateTopology before ApplyRCM if needed.
func ApplyRCM(t engine.Topology) (engine.Topology, error) {
	if err := engine.ValidateTopology(t); err != nil {
		return engine.Topology{}, err
	}
	n := t.NumNodes
	if n == 0 {
		return t, nil
	}
	// Build undirected adjacency (symmetric).
	adj := make([][]engine.NodeIndex, n)
	for i := int32(0); i < n; i++ {
		deg := int(t.EdgeOffsets[i+1] - t.EdgeOffsets[i])
		adj[i] = make([]engine.NodeIndex, 0, deg)
	}
	for i := int32(0); i < n; i++ {
		start := t.EdgeOffsets[i]
		end := t.EdgeOffsets[i+1]
		for e := start; e < end; e++ {
			j := t.EdgeSources[e]
			adj[i] = append(adj[i], j)
			has := false
			for _, k := range adj[j] {
				if k == engine.NodeIndex(i) {
					has = true
					break
				}
			}
			if !has {
				adj[j] = append(adj[j], engine.NodeIndex(i))
			}
		}
	}

	// Min-degree start node.
	start := engine.NodeIndex(0)
	mindeg := int32(len(adj[0]))
	for i := int32(1); i < n; i++ {
		d := int32(len(adj[i]))
		if d < mindeg {
			mindeg = d
			start = engine.NodeIndex(i)
		}
	}

	// BFS with levels; within each level sort by degree (ascending). Handle disconnected graphs.
	visited := make([]bool, n)
	var bfsOrder []engine.NodeIndex
	var level []engine.NodeIndex
	for int32(len(bfsOrder)) < n {
		if len(level) == 0 {
			// pick next unvisited (min degree as start)
			start = engine.NodeIndex(-1)
			mindeg = n + 1
			for i := int32(0); i < n; i++ {
				if !visited[i] && int32(len(adj[i])) < mindeg {
					mindeg = int32(len(adj[i]))
					start = engine.NodeIndex(i)
				}
			}
			if start < 0 {
				break
			}
			visited[start] = true
			level = []engine.NodeIndex{start}
		}
		for len(level) > 0 {
			sort.Slice(level, func(a, b int) bool {
				return len(adj[level[a]]) < len(adj[level[b]])
			})
			for _, u := range level {
				bfsOrder = append(bfsOrder, u)
			}
			var next []engine.NodeIndex
			for _, u := range level {
				for _, v := range adj[u] {
					if !visited[v] {
						visited[v] = true
						next = append(next, v)
					}
				}
			}
			level = next
		}
	}

	// RCM = reverse of BFS order. inv[newIdx] = old index of node at newIdx.
	inv := make([]engine.NodeIndex, n)
	used := make([]bool, n)
	rcmLen := int32(len(bfsOrder))
	for newIdx := int32(0); newIdx < rcmLen; newIdx++ {
		oldIdx := bfsOrder[rcmLen-1-newIdx]
		inv[newIdx] = oldIdx
		used[oldIdx] = true
	}
	k := rcmLen
	for i := int32(0); i < n && k < n; i++ {
		if !used[i] {
			inv[k] = engine.NodeIndex(i)
			k++
		}
	}
	// Permutation: oldToNew[oldIdx] = newIdx
	oldToNew := make([]engine.NodeIndex, n)
	for newIdx := int32(0); newIdx < n; newIdx++ {
		oldToNew[inv[newIdx]] = engine.NodeIndex(newIdx)
	}

	// Rebuild topology with new indices: edges (oldTarget, oldSource) -> (newTarget, newSource)
	type edge struct {
		target, source engine.NodeIndex
		weight         float32
	}
	var edges []edge
	for i := int32(0); i < n; i++ {
		start := t.EdgeOffsets[i]
		end := t.EdgeOffsets[i+1]
		for e := start; e < end; e++ {
			j := t.EdgeSources[e]
			edges = append(edges, edge{
				target: oldToNew[i],
				source: oldToNew[j],
				weight: t.Weights[e],
			})
		}
	}
	sort.Slice(edges, func(a, b int) bool {
		if edges[a].target != edges[b].target {
			return edges[a].target < edges[b].target
		}
		return edges[a].source < edges[b].source
	})

	edgeOffsets := make([]engine.EdgeIndex, n+1)
	edgeSources := make([]engine.NodeIndex, len(edges))
	weights := make([]float32, len(edges))
	biases := make([]float32, n)
	var idx int32
	for i := int32(0); i < n; i++ {
		edgeOffsets[i] = engine.EdgeIndex(idx)
		for idx < int32(len(edges)) && edges[idx].target == engine.NodeIndex(i) {
			edgeSources[idx] = edges[idx].source
			weights[idx] = edges[idx].weight
			idx++
		}
	}
	edgeOffsets[n] = engine.EdgeIndex(len(edges))
	for newIdx := int32(0); newIdx < n; newIdx++ {
		biases[newIdx] = t.Biases[inv[newIdx]]
	}

	inputNodes := make([]engine.NodeIndex, len(t.InputNodes))
	for i, oldIdx := range t.InputNodes {
		inputNodes[i] = oldToNew[oldIdx]
	}
	outputNodes := make([]engine.NodeIndex, len(t.OutputNodes))
	for i, oldIdx := range t.OutputNodes {
		outputNodes[i] = oldToNew[oldIdx]
	}

	return engine.Topology{
		NumNodes:     n,
		NumEdges:     int32(len(edges)),
		EdgeOffsets:  edgeOffsets,
		EdgeSources:  edgeSources,
		Weights:      weights,
		Biases:       biases,
		InputNodes:   inputNodes,
		OutputNodes:  outputNodes,
		OutputLabels: t.OutputLabels,
	}, nil
}
