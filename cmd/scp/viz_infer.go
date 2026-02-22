package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"strconv"
	"strings"

	"scp/engine"
	"scp/internal/viz"
	"scp/store"

	tea "github.com/charmbracelet/bubbletea"
)

func runVizInfer(args []string) {
	fs := flag.NewFlagSet("viz infer", flag.ExitOnError)
	modelPath := fs.String("model", "", "path to topology file")
	inputStr := fs.String("input", "", "input: image path (PNG/JPEG; grayscale, flattened), text file path, or inline comma-separated values")
	ticks := fs.Int("ticks", 10, "number of inference ticks")
	outPath := fs.String("out", "", "output path for activations (CSV)")
	actName := fs.String("activation", "relu", "activation: relu or tanh (must match model)")
	workers := fs.Int("workers", 0, "number of workers (0 = all CPUs)")
	progress := fs.Bool("progress", false, "print progress to stderr at most every 2s (no-op in viz)")
	layersStr := fs.String("layers", "", "comma-separated layer sizes; use * to hide middle layers (e.g. 784,*,10)")
	_ = progress

	if err := fs.Parse(args); err != nil {
		os.Exit(1)
	}
	if *workers == 0 {
		*workers = runtime.NumCPU()
	}
	if *modelPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "viz infer: -model and -out are required")
		fs.PrintDefaults()
		os.Exit(1)
	}

	f, err := os.Open(*modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "viz infer: open model: %v\n", err)
		os.Exit(1)
	}
	var topo engine.Topology
	if cp, err := store.LoadCheckpoint(f); err == nil {
		f.Close()
		topo = cp.Topology
		*actName = cp.ActivationName
	} else {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			fmt.Fprintf(os.Stderr, "viz infer: seek: %v\n", err)
			f.Close()
			os.Exit(1)
		}
		var loadErr error
		topo, loadErr = store.LoadTopology(f)
		f.Close()
		if loadErr != nil {
			fmt.Fprintf(os.Stderr, "viz infer: load model: %v\n", loadErr)
			os.Exit(1)
		}
	}

	act := activationFromName(*actName)
	if act == nil {
		fmt.Fprintf(os.Stderr, "viz infer: unknown activation %q\n", *actName)
		os.Exit(1)
	}
	cfg := engine.EngineConfig{
		InferenceRate: 0.3,
		Activation:    act,
		Workers:       *workers,
	}
	eng, err := engine.NewEngine(topo, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "viz infer: NewEngine: %v\n", err)
		os.Exit(1)
	}

	var input []float32
	if *inputStr != "" {
		if imgInput, err := loadImageAsInput(*inputStr, topo.InputNodes); err == nil {
			input = imgInput
		} else {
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
					fmt.Fprintf(os.Stderr, "viz infer: parse input %q: %v\n", p, err)
					os.Exit(1)
				}
				input[i] = float32(v)
			}
		}
	}

	layerSizes, layerHidden := parseLayerSpec(*layersStr)
	opts := viz.Opts{
		Ticks:       *ticks,
		LayerSizes:  layerSizes,
		LayerHidden: layerHidden,
	}
	metricsCh := make(chan any, 256)
	m := viz.NewModel(metricsCh)
	viz.RunInferViz(eng, input, *ticks, opts, metricsCh)
	p := tea.NewProgram(m)
	if _, err := p.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "viz infer: %v\n", err)
		os.Exit(1)
	}
	out, err := os.Create(*outPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "viz infer: create out: %v\n", err)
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
	fmt.Fprintf(os.Stderr, "wrote %s (%d values)\n", *outPath, len(actv))
}
