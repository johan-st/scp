package topology

import (
	"scp/engine"
	"scp/errors"
)

// LayeredConfig configures a layered (feedforward) topology.
type LayeredConfig struct {
	Layers       []int32  // layer sizes from input to output
	FanIn        int32    // max incoming edges per node in layers 1..; 0 = no cap
	OutputLabels []string // optional; if set, len must equal last layer size; order = output node order
	WeightInit   WeightInit
	Seed         int64
}

// BuildLayered returns a Topology for a layered graph: edges from layer k to layer k+1.
// InputNodes = first layer, OutputNodes = last layer.
func BuildLayered(cfg LayeredConfig) (engine.Topology, error) {
	if len(cfg.Layers) == 0 {
		return engine.Topology{}, nil
	}
	var numNodes int32
	for _, s := range cfg.Layers {
		if s <= 0 {
			return engine.Topology{}, errors.ErrInvalidTopology
		}
		numNodes += s
	}
	offsets := LayerOffsets(cfg.Layers)

	// Collect edges (target, source) for CSR by target.
	type edge struct{ target, source engine.NodeIndex }
	var numEdgesEst int32
	for layer := 1; layer < len(cfg.Layers); layer++ {
		targetSize := offsets[layer+1] - offsets[layer]
		sourceSize := offsets[layer] - offsets[layer-1]
		fanIn := cfg.FanIn
		if fanIn <= 0 || fanIn > sourceSize {
			fanIn = sourceSize
		}
		numEdgesEst += targetSize * fanIn
	}
	edges := make([]edge, 0, numEdgesEst)
	for layer := 1; layer < len(cfg.Layers); layer++ {
		targetStart := offsets[layer]
		targetEnd := offsets[layer+1]
		sourceStart := offsets[layer-1]
		sourceEnd := offsets[layer]
		sourceSize := sourceEnd - sourceStart
		fanIn := cfg.FanIn
		if fanIn <= 0 || fanIn > sourceSize {
			fanIn = sourceSize
		}
		for t := targetStart; t < targetEnd; t++ {
			for s := sourceStart; s < sourceStart+fanIn; s++ {
				edges = append(edges, edge{engine.NodeIndex(t), engine.NodeIndex(s)})
			}
		}
	}

	numEdges := int32(len(edges))
	// Build CSR: already grouped by target if we iterate in order (we do: target increases, then source).
	EdgeOffsets := make([]engine.EdgeIndex, numNodes+1)
	EdgeSources := make([]engine.NodeIndex, numEdges)
	Weights := make([]float32, numEdges)
	Biases := make([]float32, numNodes)

	var idx int32
	for i := int32(0); i < numNodes; i++ {
		EdgeOffsets[i] = engine.EdgeIndex(idx)
		for idx < numEdges && edges[idx].target == engine.NodeIndex(i) {
			EdgeSources[idx] = edges[idx].source
			idx++
		}
	}
	EdgeOffsets[numNodes] = engine.EdgeIndex(numEdges)

	if err := InitWeights(Weights, cfg.WeightInit, cfg.Seed); err != nil {
		return engine.Topology{}, err
	}
	if err := InitBiases(Biases, cfg.WeightInit, cfg.Seed+2); err != nil {
		return engine.Topology{}, err
	}

	inputNodes := make([]engine.NodeIndex, offsets[1]-offsets[0])
	for i := range inputNodes {
		inputNodes[i] = engine.NodeIndex(offsets[0] + int32(i))
	}
	outputNodes := make([]engine.NodeIndex, offsets[len(offsets)-1]-offsets[len(offsets)-2])
	for i := range outputNodes {
		outputNodes[i] = engine.NodeIndex(offsets[len(offsets)-2] + int32(i))
	}

	t := engine.Topology{
		NumNodes:     numNodes,
		NumEdges:     numEdges,
		EdgeOffsets:  EdgeOffsets,
		EdgeSources:  EdgeSources,
		Weights:      Weights,
		Biases:       Biases,
		InputNodes:   inputNodes,
		OutputNodes:  outputNodes,
		OutputLabels: cfg.OutputLabels,
	}
	if len(cfg.OutputLabels) != 0 && len(cfg.OutputLabels) != len(outputNodes) {
		return engine.Topology{}, errors.ErrInvalidTopology
	}
	return t, nil
}
