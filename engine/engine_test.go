package engine_test

import (
	"bytes"
	"errors"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"scp/activation"
	"scp/engine"
	scperrors "scp/errors"
	"scp/store"
)

const digitsNumInput = 784
const digitsNumOutput = 10

func loadTopology(t *testing.T, name string) engine.Topology {
	t.Helper()
	path := filepath.Join("..", "testdata", ".genfixtures", name+".topo")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read testdata %s: %v", name, err)
	}
	topo, err := store.LoadTopology(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("load topology %s: %v", name, err)
	}
	return topo
}

func TestValidateTopology_Invalid(t *testing.T) {
	valid := loadTopology(t, "valid_2n1e")
	if err := engine.ValidateTopology(valid); err != nil {
		t.Fatalf("valid topology should pass: %v", err)
	}

	t.Run("EdgeOffsets length", func(t *testing.T) {
		topo := valid
		topo.EdgeOffsets = []engine.EdgeIndex{0, 1}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrLengthMismatch {
			t.Errorf("want ErrLengthMismatch, got %v", err)
		}
	})
	t.Run("EdgeSources length", func(t *testing.T) {
		topo := valid
		topo.EdgeSources = []engine.NodeIndex{}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrLengthMismatch {
			t.Errorf("want ErrLengthMismatch, got %v", err)
		}
	})
	t.Run("monotonic offsets", func(t *testing.T) {
		topo := valid
		topo.EdgeOffsets = []engine.EdgeIndex{1, 0, 1}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrInvalidTopology {
			t.Errorf("want ErrInvalidTopology, got %v", err)
		}
	})
	t.Run("last offset equals NumEdges", func(t *testing.T) {
		topo := valid
		topo.EdgeOffsets = []engine.EdgeIndex{0, 1, 1}
		topo.NumEdges = 2
		topo.EdgeSources = []engine.NodeIndex{0, 0}
		topo.Weights = []float32{0, 0}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrInvalidTopology {
			t.Errorf("want ErrInvalidTopology (EdgeOffsets[NumNodes]!=NumEdges), got %v", err)
		}
	})
	t.Run("out of range source", func(t *testing.T) {
		topo := valid
		topo.EdgeSources = []engine.NodeIndex{2}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrOutOfRangeIndex {
			t.Errorf("want ErrOutOfRangeIndex, got %v", err)
		}
	})
	t.Run("negative source", func(t *testing.T) {
		topo := valid
		topo.EdgeSources = []engine.NodeIndex{-1}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrOutOfRangeIndex {
			t.Errorf("want ErrOutOfRangeIndex, got %v", err)
		}
	})
	t.Run("InputNodes out of range", func(t *testing.T) {
		topo := valid
		topo.InputNodes = []engine.NodeIndex{2} // 2 >= NumNodes (2)
		if err := engine.ValidateTopology(topo); err != scperrors.ErrOutOfRangeIndex {
			t.Errorf("want ErrOutOfRangeIndex, got %v", err)
		}
	})
	t.Run("OutputNodes out of range", func(t *testing.T) {
		topo := valid
		topo.OutputNodes = []engine.NodeIndex{0, 1, 2} // 2 is out of range for NumNodes=2
		if err := engine.ValidateTopology(topo); err != scperrors.ErrOutOfRangeIndex {
			t.Errorf("want ErrOutOfRangeIndex, got %v", err)
		}
	})
	t.Run("NumNodes negative", func(t *testing.T) {
		topo := engine.Topology{NumNodes: -1, NumEdges: 0}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrInvalidTopology {
			t.Errorf("want ErrInvalidTopology, got %v", err)
		}
	})
	t.Run("NumEdges negative", func(t *testing.T) {
		topo := engine.Topology{NumNodes: 0, NumEdges: -1}
		if err := engine.ValidateTopology(topo); err != scperrors.ErrInvalidTopology {
			t.Errorf("want ErrInvalidTopology, got %v", err)
		}
	})
	t.Run("nil slices no panic", func(t *testing.T) {
		topo := engine.Topology{NumNodes: 2, NumEdges: 1}
		// EdgeOffsets nil: len 0 != NumNodes+1
		err := engine.ValidateTopology(topo)
		if err == nil {
			t.Error("expected validation error for nil slices")
		}
	})
}

func TestTickSingleEdge(t *testing.T) {
	topo := loadTopology(t, "single_edge")
	eng, err := engine.NewEngine(topo, engine.EngineConfig{
		InferenceRate: 0.5,
		Activation:    activation.ReLU{},
	})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	act := eng.Activations()
	act[0] = 2
	act[1] = 1
	err = eng.Tick(nil, nil)
	if err != nil {
		t.Fatalf("Tick: %v", err)
	}
	pred := eng.Predictions()
	errv := eng.Errors()
	if pred[1] != 2 {
		t.Errorf("Predictions[1] = %g, want 2", pred[1])
	}
	if errv[1] != -1 {
		t.Errorf("Errors[1] = %g, want -1", errv[1])
	}
	act = eng.Activations()
	if math.Abs(float64(act[1]-1.5)) > 1e-5 {
		t.Errorf("Activations[1] = %g, want 1.5", act[1])
	}
	if math.Abs(float64(act[0]-1)) > 1e-5 {
		t.Errorf("Activations[0] = %g, want 1", act[0])
	}
}

func TestTickInputOutputClamp(t *testing.T) {
	topo := loadTopology(t, "two_nodes_io")
	eng, _ := engine.NewEngine(topo, engine.EngineConfig{InferenceRate: 0.5, Activation: activation.ReLU{}})
	eng.Activations()[0] = 10
	eng.Activations()[1] = 20
	// two_nodes_io: InputNodes [0], OutputNodes [1]; pass input/target by position
	input := []float32{1}
	target := []float32{4}
	if err := eng.Tick(input, target); err != nil {
		t.Fatal(err)
	}
	act := eng.Activations()
	if act[0] != 1 || act[1] != 4 {
		t.Errorf("clamp: got activations %g, %g; want 1, 4", act[0], act[1])
	}
}

func TestTickLengthMismatch(t *testing.T) {
	topo := loadTopology(t, "two_nodes_empty") // no InputNodes, no OutputNodes
	eng, _ := engine.NewEngine(topo, engine.EngineConfig{Activation: activation.ReLU{}})
	tests := []struct {
		name   string
		input  []float32
		target []float32
	}{
		{"input when no InputNodes", []float32{1}, nil},
		{"target when no OutputNodes", nil, []float32{1, 2, 3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := eng.Tick(tt.input, tt.target)
			if err == nil || !errors.Is(err, scperrors.ErrLengthMismatch) {
				t.Errorf("want ErrLengthMismatch, got %v", err)
			}
		})
	}
}

func TestLearn(t *testing.T) {
	topo := loadTopology(t, "learn")
	eng, _ := engine.NewEngine(topo, engine.EngineConfig{
		InferenceRate:    0.5,
		LearningRate:     0.1,
		BiasLearningRate: 0.01,
		Activation:       activation.ReLU{},
	})
	eng.Activations()[0] = 2
	eng.Activations()[1] = 1
	_ = eng.Tick(nil, nil)
	eng.Learn()
	t2 := eng.Topology()
	if t2.Weights[0] != 0.1 {
		t.Errorf("Weights[0] = %g, want 0.1", t2.Weights[0])
	}
	if t2.Biases[1] != 0.01 {
		t.Errorf("Biases[1] = %g, want 0.01", t2.Biases[1])
	}
}

func TestNewEngineInvalidConfig(t *testing.T) {
	topo := loadTopology(t, "one_node")
	_, err := engine.NewEngine(topo, engine.EngineConfig{Activation: nil})
	if err == nil || !errors.Is(err, scperrors.ErrInvalidConfig) {
		t.Errorf("want ErrInvalidConfig, got %v", err)
	}
}

func TestParallelTickLearn(t *testing.T) {
	topo := loadTopology(t, "chain_10")
	eng, err := engine.NewEngine(topo, engine.EngineConfig{
		InferenceRate: 0.2, LearningRate: 0.01, BiasLearningRate: 0.001,
		Activation: activation.ReLU{}, Workers: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := range eng.Activations() {
		eng.Activations()[i] = float32(i) * 0.1
	}
	for i := 0; i < 3; i++ {
		if err := eng.Tick(nil, nil); err != nil {
			t.Fatalf("Tick: %v", err)
		}
		if err := eng.Learn(); err != nil {
			t.Fatalf("Learn: %v", err)
		}
	}
}

func TestDeterministicReproducibility(t *testing.T) {
	topo := loadTopology(t, "three_nodes")
	cfg := engine.EngineConfig{InferenceRate: 0.3, Activation: activation.ReLU{}, Workers: 1}
	eng1, _ := engine.NewEngine(topo, cfg)
	eng2, _ := engine.NewEngine(topo, cfg)
	for i := range eng1.Activations() {
		eng1.Activations()[i] = float32(i + 1)
		eng2.Activations()[i] = float32(i + 1)
	}
	for step := 0; step < 5; step++ {
		_ = eng1.Tick(nil, nil)
		_ = eng2.Tick(nil, nil)
	}
	for i := range eng1.Activations() {
		if eng1.Activations()[i] != eng2.Activations()[i] {
			t.Errorf("step 5 activations[%d]: %g != %g", i, eng1.Activations()[i], eng2.Activations()[i])
		}
	}
}

// loadDigitsForTest loads digits topology and samples from .mnist_png/training (28×28 PNGs).
// Skips if .genfixtures topology or .mnist_png data is not present.
func loadDigitsForTest(t *testing.T) (engine.Topology, []digitsBenchSample) {
	t.Helper()
	topoPath := filepath.Join("..", "testdata", "digits_784_10.topo")
	topoData, err := os.ReadFile(topoPath)
	if err != nil {
		t.Skipf("digits topology not found (run go run ./cmd/genfixtures): %v", err)
	}
	topo, err := store.LoadTopology(bytes.NewReader(topoData))
	if err != nil {
		t.Fatalf("load digits topology: %v", err)
	}
	mnistRoot := filepath.Join("..", ".mnist_png", "training")
	samples, err := loadMNISTSamples(mnistRoot, 30) // up to 30 per digit for test speed
	if err != nil || len(samples) == 0 {
		t.Skipf("MNIST data not found in %s (see README, myleott/mnist_png): %v", mnistRoot, err)
	}
	return topo, samples
}

// loadMNISTSamples reads 28×28 PNGs from .mnist_png layout: training/<label>/<id>.png.
// maxPerDigit limits samples per digit (0-9). Returns samples with Input length digitsNumInput, Target length digitsNumOutput.
func loadMNISTSamples(trainDir string, maxPerDigit int) ([]digitsBenchSample, error) {
	var samples []digitsBenchSample
	for label := 0; label < 10; label++ {
		dir := filepath.Join(trainDir, strconv.Itoa(label))
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		n := 0
		for _, e := range entries {
			if n >= maxPerDigit {
				break
			}
			if e.IsDir() {
				continue
			}
			ext := filepath.Ext(e.Name())
			if ext != ".png" && ext != ".PNG" {
				continue
			}
			path := filepath.Join(dir, e.Name())
			f, err := os.Open(path)
			if err != nil {
				continue
			}
			img, _, err := image.Decode(f)
			f.Close()
			if err != nil {
				continue
			}
			b := img.Bounds()
			if b.Dx() != 28 || b.Dy() != 28 {
				continue
			}
			input := make([]float32, digitsNumInput)
			for y := 0; y < 28; y++ {
				for x := 0; x < 28; x++ {
					r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
					gray := (float32(r) + float32(g) + float32(bl)) / (3 * 0xFFFF)
					if gray > 1 {
						gray = 1
					}
					input[y*28+x] = gray
				}
			}
			target := make([]float32, digitsNumOutput)
			target[label] = 1
			samples = append(samples, digitsBenchSample{Input: input, Target: target})
			n++
		}
	}
	return samples, nil
}

func sampleExpectedDigit(s digitsBenchSample) int {
	for i := 0; i < digitsNumOutput; i++ {
		if s.Target[i] > 0.5 {
			return i
		}
	}
	return 0
}

func TestInferDigits(t *testing.T) {
	topo, samples := loadDigitsForTest(t)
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
	// Two Ticks with target per sample so that Learn() sees error = target-pred at output
	// (after first Tick, activations=target at outputs; after second Tick, errors=target-pred).
	epochs := 100
	for e := 0; e < epochs; e++ {
		for _, s := range samples {
			if err := eng.Tick(s.Input, s.Target); err != nil {
				t.Fatalf("Tick: %v", err)
			}
			if err := eng.Tick(s.Input, s.Target); err != nil {
				t.Fatalf("Tick: %v", err)
			}
			if err := eng.Learn(); err != nil {
				t.Fatalf("Learn: %v", err)
			}
		}
	}
	// Infer: run a few Ticks with input only, then argmax output nodes
	outNodes := eng.Topology().OutputNodes
	if len(outNodes) != 10 {
		t.Fatalf("expected 10 output nodes, got %d", len(outNodes))
	}
	ticksInfer := 5
	var correct int
	for i, s := range samples {
		for j := 0; j < ticksInfer; j++ {
			if err := eng.Tick(s.Input, nil); err != nil {
				t.Fatalf("infer Tick: %v", err)
			}
		}
		act := eng.Activations()
		best := 0
		for j := 1; j < len(outNodes); j++ {
			if act[outNodes[j]] > act[outNodes[best]] {
				best = j
			}
		}
		expected := sampleExpectedDigit(samples[i]) // from one-hot target
		if best == expected {
			correct++
		} else {
			t.Logf("sample %d (digit %d): inferred %d (activations %v)", i, expected, best, activationsForNodes(act, outNodes))
		}
	}
	// Sanity check: expect at least 70% correct (MNIST + short training; may be flaky).
	minCorrect := len(samples) * 7 / 10
	if minCorrect < 1 {
		minCorrect = 1
	}
	if correct < minCorrect {
		t.Errorf("inferred %d/%d digits correctly; want at least %d (sanity check)", correct, len(samples), minCorrect)
	}
}

func activationsForNodes(act []float32, nodes []engine.NodeIndex) []float32 {
	out := make([]float32, len(nodes))
	for i, n := range nodes {
		out[i] = act[n]
	}
	return out
}
