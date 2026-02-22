package store

import (
	"bytes"
	"encoding/binary"
	"errors"
	"testing"

	"scp/activation"
	"scp/engine"
	scperrors "scp/errors"
	"scp/topology"
)

func TestSaveLoadTopology_Layered(t *testing.T) {
	cfg := topology.LayeredConfig{
		Layers:     []int32{2, 3, 1},
		WeightInit: topology.WeightInit{Mode: "constant", A: 0},
		Seed:       42,
	}
	orig, err := topology.BuildLayered(cfg)
	if err != nil {
		t.Fatalf("BuildLayered: %v", err)
	}

	var buf bytes.Buffer
	if err := SaveTopology(orig, &buf); err != nil {
		t.Fatalf("SaveTopology: %v", err)
	}

	loaded, err := LoadTopology(&buf)
	if err != nil {
		t.Fatalf("LoadTopology: %v", err)
	}

	if loaded.NumNodes != orig.NumNodes || loaded.NumEdges != orig.NumEdges {
		t.Errorf("NumNodes=%d NumEdges=%d, want %d %d", loaded.NumNodes, loaded.NumEdges, orig.NumNodes, orig.NumEdges)
	}
	for i := int32(0); i <= orig.NumNodes; i++ {
		if loaded.EdgeOffsets[i] != orig.EdgeOffsets[i] {
			t.Errorf("EdgeOffsets[%d] = %d, want %d", i, loaded.EdgeOffsets[i], orig.EdgeOffsets[i])
		}
	}
	for i := int32(0); i < orig.NumEdges; i++ {
		if loaded.EdgeSources[i] != orig.EdgeSources[i] {
			t.Errorf("EdgeSources[%d] = %d, want %d", i, loaded.EdgeSources[i], orig.EdgeSources[i])
		}
		if loaded.Weights[i] != orig.Weights[i] {
			t.Errorf("Weights[%d] = %g, want %g", i, loaded.Weights[i], orig.Weights[i])
		}
	}
	for i := int32(0); i < orig.NumNodes; i++ {
		if loaded.Biases[i] != orig.Biases[i] {
			t.Errorf("Biases[%d] = %g, want %g", i, loaded.Biases[i], orig.Biases[i])
		}
	}
	if len(loaded.InputNodes) != len(orig.InputNodes) || len(loaded.OutputNodes) != len(orig.OutputNodes) {
		t.Errorf("InputNodes len=%d OutputNodes len=%d, want %d %d",
			len(loaded.InputNodes), len(loaded.OutputNodes), len(orig.InputNodes), len(orig.OutputNodes))
	}
}

func TestSaveLoadTopology_Cylinder(t *testing.T) {
	cfg := topology.CylinderConfig{
		N:          10,
		Radius:     1,
		Length:     2,
		Dist:       0.5,
		Seed:       123,
		WeightInit: topology.WeightInit{Mode: "uniform", A: -0.1, B: 0.1},
		ZInputMax:  0.1,
		ZOutputMin: 1.9,
	}
	orig, err := topology.BuildCylinder(cfg)
	if err != nil {
		t.Fatalf("BuildCylinder: %v", err)
	}

	var buf bytes.Buffer
	if err := SaveTopology(orig, &buf); err != nil {
		t.Fatalf("SaveTopology: %v", err)
	}

	loaded, err := LoadTopology(&buf)
	if err != nil {
		t.Fatalf("LoadTopology: %v", err)
	}

	if loaded.NumNodes != orig.NumNodes || loaded.NumEdges != orig.NumEdges {
		t.Errorf("NumNodes=%d NumEdges=%d, want %d %d", loaded.NumNodes, loaded.NumEdges, orig.NumNodes, orig.NumEdges)
	}
	for i := int32(0); i < orig.NumEdges; i++ {
		if loaded.Weights[i] != orig.Weights[i] {
			t.Errorf("Weights[%d] = %g, want %g", i, loaded.Weights[i], orig.Weights[i])
		}
	}
}

func TestSaveTopology_InvalidTopology(t *testing.T) {
	// SaveTopology validates first; invalid topology must return error, not panic.
	var buf bytes.Buffer
	empty := engine.Topology{}
	if err := SaveTopology(empty, &buf); err == nil {
		t.Fatal("SaveTopology(empty) should return error")
	}
	invalid := engine.Topology{
		NumNodes: 2, NumEdges: 1,
		EdgeOffsets: []engine.EdgeIndex{0, 2, 1}, // not monotonic
		EdgeSources: []engine.NodeIndex{0},
		Weights:     []float32{0},
		Biases:      []float32{0, 0},
	}
	if err := SaveTopology(invalid, &buf); err == nil {
		t.Fatal("SaveTopology(invalid) should return error")
	}
}

func TestLoadTopology_InvalidMagic(t *testing.T) {
	buf := bytes.NewBuffer([]byte("XXXX\x01\x00\x00\x00\x00\x00\x00\x00"))
	_, err := LoadTopology(buf)
	if err == nil {
		t.Fatal("expected error for invalid magic")
	}
}

// TestLoadTopology_ValidationReturnsSentinel verifies that validation failures wrap sentinels so errors.Is works.
func TestLoadTopology_ValidationReturnsSentinel(t *testing.T) {
	// Build bytes that pass magic/version/size reads but fail validation (EdgeOffsets not monotonic).
	var buf bytes.Buffer
	buf.Write([]byte(magic))
	buf.WriteByte(formatVersion)
	binary.Write(&buf, binary.LittleEndian, int32(2))  // NumNodes
	binary.Write(&buf, binary.LittleEndian, int32(2))  // NumEdges
	binary.Write(&buf, binary.LittleEndian, []int32{0, 2, 1}) // EdgeOffsets: not monotonic
	binary.Write(&buf, binary.LittleEndian, []int32{0, 1})    // EdgeSources
	binary.Write(&buf, binary.LittleEndian, []float32{0.5, 0.5})
	binary.Write(&buf, binary.LittleEndian, []float32{0, 0})
	binary.Write(&buf, binary.LittleEndian, int32(0))
	binary.Write(&buf, binary.LittleEndian, int32(0))
	_, err := LoadTopology(&buf)
	if err == nil {
		t.Fatal("expected error for invalid topology")
	}
	if !IsValidationError(err) {
		t.Errorf("expected validation sentinel in chain, got %v", err)
	}
	if !errors.Is(err, scperrors.ErrInvalidTopology) {
		t.Errorf("errors.Is(ErrInvalidTopology) = false, want true")
	}
}

func TestLoadTopology_InvalidVersion(t *testing.T) {
	buf := bytes.NewBuffer([]byte("PCT1\x99\x00\x00\x00\x00\x00\x00\x00"))
	_, err := LoadTopology(buf)
	if err == nil {
		t.Fatal("expected error for unsupported version")
	}
}

func TestLoadTopology_TruncatedOrCorrupt(t *testing.T) {
	// Truncated: only magic, no version
	r := bytes.NewReader([]byte("PCT1"))
	_, err := LoadTopology(r)
	if err == nil {
		t.Fatal("expected error for truncated input")
	}
	// Truncated after version: NumNodes/NumEdges missing
	r2 := bytes.NewReader([]byte("PCT1\x01"))
	_, err = LoadTopology(r2)
	if err == nil {
		t.Fatal("expected error for truncated input after version")
	}
}

func TestSaveLoadTopology_OutputLabels(t *testing.T) {
	cfg := topology.LayeredConfig{
		Layers:       []int32{2, 3},
		OutputLabels: []string{"0", "1", "2"},
		WeightInit:   topology.WeightInit{Mode: "constant", A: 0},
		Seed:         42,
	}
	orig, err := topology.BuildLayered(cfg)
	if err != nil {
		t.Fatalf("BuildLayered: %v", err)
	}
	var buf bytes.Buffer
	if err := SaveTopology(orig, &buf); err != nil {
		t.Fatalf("SaveTopology: %v", err)
	}
	loaded, err := LoadTopology(&buf)
	if err != nil {
		t.Fatalf("LoadTopology: %v", err)
	}
	if len(loaded.OutputLabels) != 3 || loaded.OutputLabels[0] != "0" || loaded.OutputLabels[1] != "1" || loaded.OutputLabels[2] != "2" {
		t.Errorf("OutputLabels = %v, want [0 1 2]", loaded.OutputLabels)
	}
}

func TestSaveLoadTopology_Minimal(t *testing.T) {
	// Minimal valid topology: 2 nodes, 1 edge 0->1
	orig := engine.Topology{
		NumNodes:    2,
		NumEdges:    1,
		EdgeOffsets: []engine.EdgeIndex{0, 0, 1},
		EdgeSources: []engine.NodeIndex{0},
		Weights:     []float32{0.5},
		Biases:      []float32{0, 0},
		InputNodes:  []engine.NodeIndex{0},
		OutputNodes: []engine.NodeIndex{1},
	}
	if err := engine.ValidateTopology(orig); err != nil {
		t.Fatalf("invalid test topology: %v", err)
	}

	var buf bytes.Buffer
	if err := SaveTopology(orig, &buf); err != nil {
		t.Fatalf("SaveTopology: %v", err)
	}
	loaded, err := LoadTopology(&buf)
	if err != nil {
		t.Fatalf("LoadTopology: %v", err)
	}
	if loaded.NumNodes != 2 || loaded.NumEdges != 1 || loaded.Weights[0] != 0.5 {
		t.Errorf("loaded: %+v", loaded)
	}
}

func TestSaveLoadCheckpoint(t *testing.T) {
	cfg := topology.LayeredConfig{
		Layers:     []int32{2, 2},
		WeightInit: topology.WeightInit{Mode: "constant", A: 0.1},
		Seed:       1,
	}
	topo, err := topology.BuildLayered(cfg)
	if err != nil {
		t.Fatalf("BuildLayered: %v", err)
	}
	eng, err := engine.NewEngine(topo, engine.EngineConfig{
		InferenceRate:    0.3,
		LearningRate:     0.01,
		BiasLearningRate: 0.01,
		Activation:       activation.ReLU{},
		Workers:          1,
	})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	// Run one tick to change activations (2 input nodes for layers 2,2)
	input := []float32{1, 0}
	_ = eng.Tick(input, nil)

	var buf bytes.Buffer
	if err := SaveCheckpoint(eng, "relu", &buf); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}
	cp, err := LoadCheckpoint(&buf)
	if err != nil {
		t.Fatalf("LoadCheckpoint: %v", err)
	}
	if cp.ActivationName != "relu" {
		t.Errorf("ActivationName = %q, want relu", cp.ActivationName)
	}
	if cp.InferenceRate != 0.3 || cp.LearningRate != 0.01 || cp.BiasLearningRate != 0.01 {
		t.Errorf("rates: inf=%g lr=%g blr=%g", cp.InferenceRate, cp.LearningRate, cp.BiasLearningRate)
	}
	if len(cp.Activations) != int(cp.Topology.NumNodes) {
		t.Errorf("Activations len = %d, want %d", len(cp.Activations), cp.Topology.NumNodes)
	}
	// Rebuild engine and set activations
	eng2, err := engine.NewEngine(cp.Topology, engine.EngineConfig{
		InferenceRate:    cp.InferenceRate,
		LearningRate:     cp.LearningRate,
		BiasLearningRate: cp.BiasLearningRate,
		Activation:       activation.ReLU{},
		Workers:          1,
	})
	if err != nil {
		t.Fatalf("NewEngine from checkpoint: %v", err)
	}
	if err := eng2.SetActivations(cp.Activations); err != nil {
		t.Fatalf("SetActivations: %v", err)
	}
	act1 := eng.Activations()
	act2 := eng2.Activations()
	for i := range act1 {
		if act1[i] != act2[i] {
			t.Errorf("Activations[%d] = %g, want %g", i, act2[i], act1[i])
		}
	}
}
