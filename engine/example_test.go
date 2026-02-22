package engine_test

import (
	"fmt"

	"scp/activation"
	"scp/engine"
)

func ExampleNewEngine() {
	// Minimal topology: 2 nodes, 1 edge 0->1
	topo := engine.Topology{
		NumNodes:    2,
		NumEdges:    1,
		EdgeOffsets: []engine.EdgeIndex{0, 0, 1},
		EdgeSources: []engine.NodeIndex{0},
		Weights:     []float32{0.5},
		Biases:      []float32{0, 0},
		InputNodes:  []engine.NodeIndex{0},
		OutputNodes: []engine.NodeIndex{1},
	}
	eng, err := engine.NewEngine(topo, engine.EngineConfig{
		InferenceRate: 0.3,
		Activation:    activation.ReLU{},
		Workers:       1,
	})
	if err != nil {
		fmt.Println("NewEngine:", err)
		return
	}
	input := []float32{1.0}
	_ = eng.Tick(input, nil) // first tick: propagate input
	_ = eng.Tick(input, nil) // second tick: output reflects input
	_ = eng.Learn()
	out := eng.OutputActivations()
	fmt.Printf("output activation: %.2f\n", out[0])
	// Output: output activation: 0.15
}
