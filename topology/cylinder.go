package topology

import (
	"math"
	"math/rand"
	"sort"

	"scp/engine"
	"scp/errors"
)

// CylinderConfig configures a spatial cylinder topology.
type CylinderConfig struct {
	N          int32   // number of nodes
	Radius     float64 // R
	Length     float64 // L (z in [0, L])
	Dist       float64 // connect nodes with distance <= D
	Seed       int64
	WeightInit WeightInit
	UseRCM     bool    // apply Reverse Cuthill-McKee reindexing
	ZInputMax  float64 // nodes with z <= this are input; default 0 means only z==0 (if any) are inputs
	ZOutputMin float64 // nodes with z >= this are output; default 0 means all nodes (z in [0,L]) are outputs
}

// Point3 holds 3D coordinates for a node.
type Point3 struct{ X, Y, Z float64 }

func (p Point3) dist(q Point3) float64 {
	dx := p.X - q.X
	dy := p.Y - q.Y
	dz := p.Z - q.Z
	return math.Sqrt(dx*dx + dy*dy + dz*dz)
}

// BuildCylinder places N nodes in a cylinder (z in [0,L], x²+y² ≤ R²), connects pairs with distance ≤ D.
func BuildCylinder(cfg CylinderConfig) (engine.Topology, error) {
	if cfg.N <= 0 {
		return engine.Topology{}, errors.ErrInvalidTopology
	}
	if cfg.Radius <= 0 || cfg.Length <= 0 || cfg.Dist <= 0 {
		return engine.Topology{}, errors.ErrInvalidTopology
	}

	rng := rand.New(rand.NewSource(cfg.Seed))
	pts := make([]Point3, cfg.N)
	for i := int32(0); i < cfg.N; i++ {
		pts[i].Z = rng.Float64() * cfg.Length
		for {
			x := (rng.Float64()*2 - 1) * cfg.Radius
			y := (rng.Float64()*2 - 1) * cfg.Radius
			if x*x+y*y <= cfg.Radius*cfg.Radius {
				pts[i].X, pts[i].Y = x, y
				break
			}
		}
	}

	// Collect directed edges (target, source) for CSR. Bidirectional: if dist(i,j) <= D add (j,i) and (i,j).
	type edge struct{ target, source engine.NodeIndex }
	maxEdges := cfg.N * (cfg.N - 1) // each pair at most 2 directed edges
	edges := make([]edge, 0, maxEdges)
	for i := int32(0); i < cfg.N; i++ {
		for j := i + 1; j < cfg.N; j++ {
			d := pts[i].dist(pts[j])
			if d <= cfg.Dist {
				edges = append(edges, edge{engine.NodeIndex(j), engine.NodeIndex(i)}, edge{engine.NodeIndex(i), engine.NodeIndex(j)})
			}
		}
	}
	sort.Slice(edges, func(a, b int) bool {
		if edges[a].target != edges[b].target {
			return edges[a].target < edges[b].target
		}
		return edges[a].source < edges[b].source
	})

	numEdges := int32(len(edges))
	edgeOffsets := make([]engine.EdgeIndex, cfg.N+1)
	edgeSources := make([]engine.NodeIndex, numEdges)
	weights := make([]float32, numEdges)
	biases := make([]float32, cfg.N)

	var idx int32
	for i := int32(0); i < cfg.N; i++ {
		edgeOffsets[i] = engine.EdgeIndex(idx)
		for idx < numEdges && edges[idx].target == engine.NodeIndex(i) {
			edgeSources[idx] = edges[idx].source
			idx++
		}
	}
	edgeOffsets[cfg.N] = engine.EdgeIndex(numEdges)

	if err := InitWeights(weights, cfg.WeightInit, cfg.Seed); err != nil {
		return engine.Topology{}, err
	}
	if err := InitBiases(biases, cfg.WeightInit, cfg.Seed+2); err != nil {
		return engine.Topology{}, err
	}

	var inputNodes, outputNodes []engine.NodeIndex
	for i := int32(0); i < cfg.N; i++ {
		if pts[i].Z <= cfg.ZInputMax {
			inputNodes = append(inputNodes, engine.NodeIndex(i))
		}
		if pts[i].Z >= cfg.ZOutputMin {
			outputNodes = append(outputNodes, engine.NodeIndex(i))
		}
	}

	t := engine.Topology{
		NumNodes:    cfg.N,
		NumEdges:    numEdges,
		EdgeOffsets: edgeOffsets,
		EdgeSources: edgeSources,
		Weights:     weights,
		Biases:      biases,
		InputNodes:  inputNodes,
		OutputNodes: outputNodes,
	}
	if cfg.UseRCM {
		var err error
		t, err = ApplyRCM(t)
		if err != nil {
			return engine.Topology{}, err
		}
	}
	return t, nil
}
