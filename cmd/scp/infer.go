package main

import (
	"bufio"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"scp/engine"
	"scp/store"
)

func runInfer(args []string) {
	fs := flag.NewFlagSet("infer", flag.ExitOnError)
	modelPath := fs.String("model", "", "path to topology file")
	inputStr := fs.String("input", "", "input: image path (PNG/JPEG; grayscale, flattened to one slice; pixel count must match model input nodes), text file path, or inline comma-separated values")
	ticks := fs.Int("ticks", 10, "number of inference ticks")
	outPath := fs.String("out", "", "output path for activations (CSV)")
	actName := fs.String("activation", "relu", "activation: relu or tanh (must match model)")

	if err := fs.Parse(args); err != nil {
		os.Exit(1)
	}
	if *modelPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "infer: -model and -out are required")
		fs.PrintDefaults()
		os.Exit(1)
	}

	f, err := os.Open(*modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: open model: %v\n", err)
		os.Exit(1)
	}
	topo, err := store.LoadTopology(f)
	f.Close()
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: load topology: %v\n", err)
		os.Exit(1)
	}

	act := activationFromName(*actName)
	if act == nil {
		fmt.Fprintf(os.Stderr, "infer: unknown activation %q\n", *actName)
		os.Exit(1)
	}
	cfg := engine.EngineConfig{
		InferenceRate: 0.3,
		Activation:    act,
		Workers:       1,
	}
	eng, err := engine.NewEngine(topo, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: NewEngine: %v\n", err)
		os.Exit(1)
	}

	var input []float32
	if *inputStr != "" {
		if imgInput, err := loadImageAsInput(*inputStr, topo.NumNodes, topo.InputNodes); err == nil {
			input = imgInput
		} else {
			// text: file (one line) or inline comma-separated
			line := *inputStr
			if _, err := os.Stat(*inputStr); err == nil {
				rf, _ := os.Open(*inputStr)
				sc := bufio.NewScanner(rf)
				if sc.Scan() {
					line = sc.Text()
				}
				rf.Close()
			}
			parts := strings.Split(line, ",")
			input = make([]float32, topo.NumNodes)
			for i, p := range parts {
				if i >= int(topo.NumNodes) {
					break
				}
				p = strings.TrimSpace(p)
				if p == "" {
					continue
				}
				v, err := strconv.ParseFloat(p, 32)
				if err != nil {
					fmt.Fprintf(os.Stderr, "infer: parse input %q: %v\n", p, err)
					os.Exit(1)
				}
				input[i] = float32(v)
			}
		}
	}
	if input != nil && len(input) != int(topo.NumNodes) {
		full := make([]float32, topo.NumNodes)
		copy(full, input)
		input = full
	}

	for i := 0; i < *ticks; i++ {
		if err := eng.Tick(input, nil); err != nil {
			fmt.Fprintf(os.Stderr, "infer: Tick: %v\n", err)
			os.Exit(1)
		}
	}

	out, err := os.Create(*outPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: create out: %v\n", err)
		os.Exit(1)
	}
	defer out.Close()
	actv := eng.Activations()
	for i, v := range actv {
		if i > 0 {
			fmt.Fprint(out, ",")
		}
		fmt.Fprint(out, v)
	}
	fmt.Fprintln(out)
	fmt.Fprintf(os.Stderr, "wrote %s (%d values)\n", *outPath, len(actv))
}

// loadImageAsInput loads an image and returns a full input vector. The image is treated as
// grayscale (R+G+B)/3 and flattened row-by-row to a single slice of values in [0,1]. That
// slice must have exactly len(inputNodes) elements or an error is returned.
func loadImageAsInput(path string, numNodes int32, inputNodes []engine.NodeIndex) ([]float32, error) {
	ext := strings.ToLower(filepath.Ext(path))
	if ext != ".png" && ext != ".jpg" && ext != ".jpeg" {
		return nil, fmt.Errorf("not an image extension")
	}
	if len(inputNodes) == 0 {
		return nil, fmt.Errorf("model has no input nodes")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	dx, dy := b.Dx(), b.Dy()
	nPixels := dx * dy
	if nPixels != len(inputNodes) {
		return nil, fmt.Errorf("image has %d pixels (%d×%d), model expects %d input values", nPixels, dx, dy, len(inputNodes))
	}
	pixels := make([]float32, nPixels)
	for y := 0; y < dy; y++ {
		for x := 0; x < dx; x++ {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			gray := (float32(r) + float32(g) + float32(bl)) / (3 * 0xFFFF)
			if gray > 1 {
				gray = 1
			}
			pixels[y*dx+x] = gray
		}
	}
	input := make([]float32, numNodes)
	for i, idx := range inputNodes {
		input[idx] = pixels[i]
	}
	return input, nil
}
