package main

import (
	"encoding/binary"
	"fmt"
	"image"
	_ "image/png"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"scp/activation"
	"scp/engine"
)

const mnistNumInput = 784
const mnistNumOutput = 10
const mnistNumNodes = mnistNumInput + mnistNumOutput

// TrainingSample is one input/target pair (full-length vectors for all nodes).
type TrainingSample struct {
	Input  []float32
	Target []float32
}

// Training data binary format:
//   - int32 numSamples, int32 numNodes (little-endian)
//   - for each sample: numNodes float32 (input), then numNodes float32 (target)
// Only input/output node indices are used by the engine; full vectors are stored for simplicity.

// LoadTrainingData reads the binary training format described above.
func LoadTrainingData(r io.Reader) ([]TrainingSample, int32, error) {
	order := binary.LittleEndian
	var numSamples, numNodes int32
	if err := binary.Read(r, order, &numSamples); err != nil {
		return nil, 0, fmt.Errorf("read num samples: %w", err)
	}
	if err := binary.Read(r, order, &numNodes); err != nil {
		return nil, 0, fmt.Errorf("read num nodes: %w", err)
	}
	if numSamples < 0 || numNodes <= 0 {
		return nil, 0, fmt.Errorf("invalid numSamples=%d numNodes=%d", numSamples, numNodes)
	}
	samples := make([]TrainingSample, numSamples)
	for i := int32(0); i < numSamples; i++ {
		samples[i].Input = make([]float32, numNodes)
		if err := binary.Read(r, order, samples[i].Input); err != nil {
			return nil, 0, fmt.Errorf("read sample %d input: %w", i, err)
		}
		samples[i].Target = make([]float32, numNodes)
		if err := binary.Read(r, order, samples[i].Target); err != nil {
			return nil, 0, fmt.Errorf("read sample %d target: %w", i, err)
		}
	}
	return samples, numNodes, nil
}

// WriteTrainingData writes samples in the binary format expected by LoadTrainingData.
func WriteTrainingData(w io.Writer, samples []TrainingSample, numNodes int32) error {
	order := binary.LittleEndian
	numSamples := int32(len(samples))
	if err := binary.Write(w, order, &numSamples); err != nil {
		return err
	}
	if err := binary.Write(w, order, &numNodes); err != nil {
		return err
	}
	for _, s := range samples {
		if int32(len(s.Input)) != numNodes || int32(len(s.Target)) != numNodes {
			return fmt.Errorf("sample input/target length must be numNodes=%d", numNodes)
		}
		if err := binary.Write(w, order, s.Input); err != nil {
			return err
		}
		if err := binary.Write(w, order, s.Target); err != nil {
			return err
		}
	}
	return nil
}

// LoadTrainingDataFromDir loads MNIST-style PNGs from a directory layout:
// <dir>/<label>/<id>.png (e.g. mnist_png/training/0/1.png). 28×28 grayscale → float32 [0,1].
// Returns samples with numNodes = 794 (784 input + 10 one-hot target).
func LoadTrainingDataFromDir(dir string) ([]TrainingSample, int32, error) {
	var samples []TrainingSample
	for label := 0; label < 10; label++ {
		labelDir := filepath.Join(dir, strconv.Itoa(label))
		entries, err := os.ReadDir(labelDir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if e.IsDir() {
				continue
			}
			ext := filepath.Ext(e.Name())
			if ext != ".png" && ext != ".PNG" {
				continue
			}
			path := filepath.Join(labelDir, e.Name())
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
			input := make([]float32, mnistNumNodes)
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
			target := make([]float32, mnistNumNodes)
			target[mnistNumInput+label] = 1
			samples = append(samples, TrainingSample{Input: input, Target: target})
		}
	}
	if len(samples) == 0 {
		return nil, 0, fmt.Errorf("no 28×28 PNGs found under %s (expect <dir>/<0-9>/*.png)", dir)
	}
	return samples, mnistNumNodes, nil
}

func activationFromName(name string) engine.ActivationFn {
	switch name {
	case "relu":
		return activation.ReLU{}
	case "tanh":
		return activation.Tanh{}
	default:
		return nil
	}
}
