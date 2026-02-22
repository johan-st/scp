package main

import (
	"bufio"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"scp/activation"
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
	workers := fs.Int("workers", 0, "number of workers (0 = all CPUs)")
	progress := fs.Bool("progress", false, "print progress to stderr at most every 2s")

	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}
	if *modelPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "infer: -model and -out are required")
		fs.PrintDefaults()
		os.Exit(2)
	}
	if *workers == 0 {
		*workers = runtime.NumCPU()
	}

	f, err := os.Open(*modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: open model: %v\n", err)
		os.Exit(1)
	}
	defer f.Close()
	var topo engine.Topology
	if cp, err := store.LoadCheckpoint(f); err == nil {
		topo = cp.Topology
		*actName = cp.ActivationName
	} else {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			fmt.Fprintf(os.Stderr, "infer: seek: %v\n", err)
			os.Exit(1)
		}
		var loadErr error
		topo, loadErr = store.LoadTopology(f)
		if loadErr != nil {
			fmt.Fprintf(os.Stderr, "infer: load model: %v\n", loadErr)
			os.Exit(1)
		}
	}

	act, err := activation.ByName(*actName)
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: %v\n", err)
		os.Exit(2)
	}
	cfg := engine.EngineConfig{
		InferenceRate: 0.3,
		Activation:    act,
		Workers:       *workers,
	}
	eng, err := engine.NewEngine(topo, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: NewEngine: %v\n", err)
		os.Exit(1)
	}

	var input []float32
	if *inputStr != "" {
		if imgInput, err := loadImageAsInput(*inputStr, topo.InputNodes); err == nil {
			input = imgInput
		} else {
			// text: file (one line) or inline comma-separated; expect len(InputNodes) values
			line := *inputStr
			if _, err := os.Stat(*inputStr); err == nil {
				rf, err := os.Open(*inputStr)
				if err != nil {
					fmt.Fprintf(os.Stderr, "infer: open input file: %v\n", err)
					os.Exit(1)
				}
				defer rf.Close()
				sc := bufio.NewScanner(rf)
				if sc.Scan() {
					line = sc.Text()
				}
			}
			parts := strings.Split(line, ",")
			nIn := len(topo.InputNodes)
			input = make([]float32, nIn)
			for i, p := range parts {
				if i >= nIn {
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

	start := time.Now()
	var lastProgress time.Time
	if *progress {
		lastProgress = start
	}
	for i := 0; i < *ticks; i++ {
		if err := eng.Tick(input, nil); err != nil {
			fmt.Fprintf(os.Stderr, "infer: Tick: %v\n", err)
			os.Exit(1)
		}
		isLast := i == *ticks-1
		if *progress && (ShouldPrintProgress(lastProgress) || isLast) {
			topo := eng.Topology()
			fmt.Fprintf(os.Stderr, "tick %d/%d  %s  elapsed %s\n",
				i+1, *ticks, FormatTopOutputs(topo, eng.Activations()), time.Since(start).Round(time.Millisecond))
			lastProgress = time.Now()
		}
	}

	out, err := os.Create(*outPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "infer: create out: %v\n", err)
		os.Exit(1)
	}
	defer out.Close()
	actv := eng.OutputActivations()
	for i, v := range actv {
		if i > 0 {
			fmt.Fprint(out, ",")
		}
		fmt.Fprint(out, v)
	}
	fmt.Fprintln(out)
	fmt.Fprintf(os.Stderr, "wrote %s (%d output values)\n", *outPath, len(actv))
}

// loadImageAsInput loads an image as grayscale (R+G+B)/3, flattened row-by-row, values in [0,1].
// Returns a slice of length len(inputNodes); image must have exactly that many pixels.
func loadImageAsInput(path string, inputNodes []engine.NodeIndex) ([]float32, error) {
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
	return pixels, nil
}
