package topology

import (
	"testing"

	"scp/engine"
	"scp/errors"
)

func TestBuildLayered_Invariants(t *testing.T) {
	cfg := LayeredConfig{
		Layers:     []int32{2, 3, 1},
		WeightInit: WeightInit{Mode: "constant", A: 0},
		Seed:       42,
	}
	topo, err := BuildLayered(cfg)
	if err != nil {
		t.Fatalf("BuildLayered: %v", err)
	}
	if topo.NumNodes != 6 {
		t.Errorf("NumNodes = %d, want 6", topo.NumNodes)
	}
	if err := engine.ValidateTopology(topo); err != nil {
		t.Errorf("invalid topology: %v", err)
	}
	// Edges: layer0->layer1: 2*3=6, layer1->layer2: 3*1=3. Total 9.
	if topo.NumEdges != 9 {
		t.Errorf("NumEdges = %d, want 9", topo.NumEdges)
	}
	if len(topo.InputNodes) != 2 {
		t.Errorf("InputNodes len = %d, want 2", len(topo.InputNodes))
	}
	if len(topo.OutputNodes) != 1 {
		t.Errorf("OutputNodes len = %d, want 1", len(topo.OutputNodes))
	}
}

func TestBuildLayered_FanIn(t *testing.T) {
	cfg := LayeredConfig{
		Layers:     []int32{4, 2},
		FanIn:      2,
		WeightInit: WeightInit{Mode: "constant", A: 0},
		Seed:       1,
	}
	topo, err := BuildLayered(cfg)
	if err != nil {
		t.Fatalf("BuildLayered: %v", err)
	}
	// Each of 2 nodes in layer 1 has 2 incoming (from first 2 of layer 0). So 4 edges.
	if topo.NumEdges != 4 {
		t.Errorf("NumEdges with FanIn=2: %d, want 4", topo.NumEdges)
	}
	if err := engine.ValidateTopology(topo); err != nil {
		t.Errorf("invalid topology: %v", err)
	}
}

func TestBuildLayered_Empty(t *testing.T) {
	topo, err := BuildLayered(LayeredConfig{Layers: []int32{}})
	if err != nil {
		t.Fatal(err)
	}
	if topo.NumNodes != 0 || topo.NumEdges != 0 {
		t.Errorf("empty layers: got %d nodes, %d edges", topo.NumNodes, topo.NumEdges)
	}
}

func TestBuildLayered_InvalidLayer(t *testing.T) {
	_, err := BuildLayered(LayeredConfig{Layers: []int32{1, -1}})
	if err != errors.ErrInvalidTopology {
		t.Errorf("want ErrInvalidTopology, got %v", err)
	}
}

func TestBuildCylinder_Invariants(t *testing.T) {
	cfg := CylinderConfig{
		N:          10,
		Radius:     1,
		Length:     2,
		Dist:       0.5,
		Seed:       123,
		WeightInit: WeightInit{Mode: "constant", A: 0},
		ZInputMax:  0.1,
		ZOutputMin: 1.9,
	}
	topo, err := BuildCylinder(cfg)
	if err != nil {
		t.Fatalf("BuildCylinder: %v", err)
	}
	if topo.NumNodes != 10 {
		t.Errorf("NumNodes = %d, want 10", topo.NumNodes)
	}
	if err := engine.ValidateTopology(topo); err != nil {
		t.Errorf("invalid topology: %v", err)
	}
}

func TestBuildLayered_SingleLayer(t *testing.T) {
	// Single layer: all nodes are both input and output.
	topo, err := BuildLayered(LayeredConfig{
		Layers:     []int32{3},
		WeightInit: WeightInit{Mode: "constant", A: 0},
		Seed:       0,
	})
	if err != nil {
		t.Fatalf("BuildLayered single layer: %v", err)
	}
	if err := engine.ValidateTopology(topo); err != nil {
		t.Errorf("invalid: %v", err)
	}
	if topo.NumNodes != 3 || topo.NumEdges != 0 {
		t.Errorf("single layer: NumNodes=%d NumEdges=%d, want 3 0", topo.NumNodes, topo.NumEdges)
	}
	if len(topo.InputNodes) != 3 || len(topo.OutputNodes) != 3 {
		t.Errorf("single layer: InputNodes=%d OutputNodes=%d, want 3 3", len(topo.InputNodes), len(topo.OutputNodes))
	}
}

func TestBuildLayered_LayerSizeZero(t *testing.T) {
	// Layer size 0 is rejected.
	_, err := BuildLayered(LayeredConfig{
		Layers:     []int32{2, 0, 1},
		WeightInit: WeightInit{Mode: "constant", A: 0},
		Seed:       0,
	})
	if err != errors.ErrInvalidTopology {
		t.Errorf("layer size 0: want ErrInvalidTopology, got %v", err)
	}
}

func TestBuildCylinder_ZInputZOutput(t *testing.T) {
	// Default ZInputMax=0, ZOutputMin=0: only z=0 is input; all nodes output (z>=0).
	cfg := CylinderConfig{
		N: 5, Radius: 1, Length: 2, Dist: 1.5,
		Seed:       1,
		WeightInit: WeightInit{Mode: "constant", A: 0},
	}
	topo, err := BuildCylinder(cfg)
	if err != nil {
		t.Fatalf("BuildCylinder: %v", err)
	}
	if err := engine.ValidateTopology(topo); err != nil {
		t.Errorf("invalid: %v", err)
	}
	if len(topo.OutputNodes) != 5 {
		t.Errorf("default ZOutputMin=0: OutputNodes len = %d, want 5", len(topo.OutputNodes))
	}
}

func TestBuildCylinder_Invalid(t *testing.T) {
	_, err := BuildCylinder(CylinderConfig{N: 0})
	if err != errors.ErrInvalidTopology {
		t.Errorf("N=0: want ErrInvalidTopology, got %v", err)
	}
	_, err = BuildCylinder(CylinderConfig{N: 5, Radius: -1})
	if err != errors.ErrInvalidTopology {
		t.Errorf("Radius<0: want ErrInvalidTopology, got %v", err)
	}
}

func TestBuildCylinder_WithRCM(t *testing.T) {
	cfg := CylinderConfig{
		N:          5,
		Radius:     1,
		Length:     1,
		Dist:       2,
		Seed:       1,
		WeightInit: WeightInit{Mode: "constant", A: 0},
		UseRCM:     true,
	}
	topo, err := BuildCylinder(cfg)
	if err != nil {
		t.Fatalf("BuildCylinder: %v", err)
	}
	if err := engine.ValidateTopology(topo); err != nil {
		t.Errorf("invalid topology after RCM: %v", err)
	}
}

func TestApplyRCM_PreservesStructure(t *testing.T) {
	topo := engine.Topology{
		NumNodes:    3,
		NumEdges:    4,
		EdgeOffsets: []engine.EdgeIndex{0, 1, 3, 4},
		EdgeSources: []engine.NodeIndex{1, 0, 1, 2},
		Weights:     []float32{1, 1, 1, 1},
		Biases:      []float32{0, 0, 0},
	}
	out, err := ApplyRCM(topo)
	if err != nil {
		t.Fatalf("ApplyRCM: %v", err)
	}
	if err := engine.ValidateTopology(out); err != nil {
		t.Errorf("ApplyRCM invalid: %v", err)
	}
	if out.NumNodes != topo.NumNodes || out.NumEdges != topo.NumEdges {
		t.Errorf("RCM changed node or edge count")
	}
}

func TestApplyRCM_InvalidInput(t *testing.T) {
	// Invalid topology: ApplyRCM must return error, not panic.
	invalid := engine.Topology{
		NumNodes: 2, NumEdges: 1,
		EdgeOffsets: []engine.EdgeIndex{0, 2, 1}, // not monotonic
		EdgeSources: []engine.NodeIndex{0},
		Weights:     []float32{0},
		Biases:      []float32{0, 0},
	}
	_, err := ApplyRCM(invalid)
	if err == nil {
		t.Fatal("ApplyRCM(invalid) should return error")
	}
}

func TestWeightInit(t *testing.T) {
	w := make([]float32, 100)
	if err := InitWeights(w, WeightInit{Mode: "constant", A: 3}, 0); err != nil {
		t.Fatal(err)
	}
	for i := range w {
		if w[i] != 3 {
			t.Errorf("constant init: w[%d]=%g", i, w[i])
		}
	}
	if err := InitWeights(w, WeightInit{Mode: "uniform", A: 0, B: 1}, 0); err != nil {
		t.Fatal(err)
	}
	for i := range w {
		if w[i] < 0 || w[i] > 1 {
			t.Errorf("uniform init: w[%d]=%g", i, w[i])
		}
	}
}
