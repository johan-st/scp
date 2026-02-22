package main

import (
	"encoding/binary"
	"fmt"
	"image"
	_ "image/png"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"

	"scp/activation"
	"scp/engine"
)

const mnistNumInput = 784
const mnistNumOutput = 10

// TrainingSample is one input/target pair. Input length = number of input nodes, Target length = number of output nodes.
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
// <dir>/<label>/<id>.png (e.g. .mnist_png/training/0/1.png). 28×28 grayscale → float32 [0,1].
// Files are indexed and trained in file name order (sorted by path), not grouped by label.
// Returns samples with Input length 784 and Target length 10 (one-hot), and the output label order (output index i = labels[i]).
func LoadTrainingDataFromDir(dir string) ([]TrainingSample, []string, error) {
	outputLabels := make([]string, 10)
	for i := 0; i < 10; i++ {
		outputLabels[i] = strconv.Itoa(i)
	}
	type pathLabel struct {
		path  string
		label int
	}
	var files []pathLabel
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
			files = append(files, pathLabel{filepath.Join(labelDir, e.Name()), label})
		}
	}
	if len(files) == 0 {
		return nil, nil, fmt.Errorf("no 28×28 PNGs found under %s (expect <dir>/<0-9>/*.png)", dir)
	}
	sort.Slice(files, func(i, j int) bool { return filepath.Base(files[i].path) < filepath.Base(files[j].path) })
	samples := make([]TrainingSample, 0, len(files))
	var skipped int
	for _, fl := range files {
		f, err := os.Open(fl.path)
		if err != nil {
			skipped++
			continue
		}
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			skipped++
			continue
		}
		b := img.Bounds()
		if b.Dx() != 28 || b.Dy() != 28 {
			skipped++
			continue
		}
		input := make([]float32, mnistNumInput)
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
		target := make([]float32, mnistNumOutput)
		target[fl.label] = 1
		samples = append(samples, TrainingSample{Input: input, Target: target})
	}
	if skipped > 0 {
		fmt.Fprintf(os.Stderr, "LoadTrainingDataFromDir: skipped %d file(s) (open/decode failed or not 28×28)\n", skipped)
	}
	return samples, outputLabels, nil
}

// activationFromName returns the activation for name or nil. Prefer activation.ByName for clear errors.
func activationFromName(name string) engine.ActivationFn {
	act, _ := activation.ByName(name)
	return act
}
