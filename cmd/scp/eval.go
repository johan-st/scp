package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"time"

	"scp/activation"
	"scp/engine"
	"scp/store"
)

func runEval(args []string) {
	fs := flag.NewFlagSet("eval", flag.ExitOnError)
	modelPath := fs.String("model", "", "path to topology or checkpoint file")
	dataPath := fs.String("data", "", "path to test data directory (MNIST PNG layout)")
	ticks := fs.Int("ticks", 10, "inference ticks per sample")
	actName := fs.String("activation", "relu", "activation (used only if model is topology; must match training)")
	workers := fs.Int("workers", 0, "number of workers (0 = all CPUs)")
	progress := fs.Bool("progress", false, "print progress every 2s")
	maxSamples := fs.Int("max-samples", 0, "max samples to evaluate (0 = all; use for quick smoke tests)")

	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}
	if *modelPath == "" || *dataPath == "" {
		fmt.Fprintln(os.Stderr, "eval: -model and -data are required")
		fs.PrintDefaults()
		os.Exit(2)
	}
	if *workers == 0 {
		*workers = runtime.NumCPU()
	}

	f, err := os.Open(*modelPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval: open model: %v\n", err)
		os.Exit(1)
	}
	defer f.Close()
	var topo engine.Topology
	if cp, err := store.LoadCheckpoint(f); err == nil {
		topo = cp.Topology
		*actName = cp.ActivationName
	} else {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			fmt.Fprintf(os.Stderr, "eval: seek: %v\n", err)
			os.Exit(1)
		}
		var loadErr error
		topo, loadErr = store.LoadTopology(f)
		if loadErr != nil {
			fmt.Fprintf(os.Stderr, "eval: load model: %v\n", loadErr)
			os.Exit(1)
		}
	}

	act, err := activation.ByName(*actName)
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval: %v\n", err)
		os.Exit(2)
	}
	cfg := engine.EngineConfig{
		InferenceRate: 0.3,
		Activation:    act,
		Workers:       *workers,
	}
	eng, err := engine.NewEngine(topo, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval: NewEngine: %v\n", err)
		os.Exit(1)
	}

	samples, dataOutputLabels, err := LoadTrainingDataFromDir(*dataPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "eval: load data: %v\n", err)
		os.Exit(1)
	}
	if len(samples) == 0 {
		fmt.Fprintln(os.Stderr, "eval: no samples")
		os.Exit(1)
	}
	if len(samples[0].Input) != len(topo.InputNodes) || len(samples[0].Target) != len(topo.OutputNodes) {
		fmt.Fprintf(os.Stderr, "eval: data input len=%d (want %d), target len=%d (want %d)\n",
			len(samples[0].Input), len(topo.InputNodes), len(samples[0].Target), len(topo.OutputNodes))
		os.Exit(1)
	}
	if len(topo.OutputLabels) > 0 && len(dataOutputLabels) > 0 {
		if len(dataOutputLabels) != len(topo.OutputLabels) {
			fmt.Fprintf(os.Stderr, "eval: data has %d output labels, model has %d\n", len(dataOutputLabels), len(topo.OutputLabels))
			os.Exit(1)
		}
		for i := range topo.OutputLabels {
			if dataOutputLabels[i] != topo.OutputLabels[i] {
				fmt.Fprintf(os.Stderr, "eval: label mismatch at %d: data %q vs model %q\n", i, dataOutputLabels[i], topo.OutputLabels[i])
				os.Exit(1)
			}
		}
	}

	n := len(samples)
	if *maxSamples > 0 && *maxSamples < n {
		n = *maxSamples
	}
	var correct int
	start := time.Now()
	var lastProgress time.Time
	if *progress {
		lastProgress = start
	}
	for i, s := range samples {
		if i >= n {
			break
		}
		for t := 0; t < *ticks; t++ {
			if err := eng.Tick(s.Input, nil); err != nil {
				fmt.Fprintf(os.Stderr, "eval: Tick: %v\n", err)
				os.Exit(1)
			}
		}
		out := eng.OutputActivations()
		pred := argmax(out)
		trueLabel := argmax(s.Target)
		if pred == trueLabel {
			correct++
		}
		if *progress && ShouldPrintProgress(lastProgress) {
			fmt.Fprintf(os.Stderr, "eval %d/%d  accuracy %.2f%%  elapsed %s\n",
				i+1, n, 100*float64(correct)/(float64(i+1)), time.Since(start).Round(time.Millisecond))
			lastProgress = time.Now()
		}
	}
	total := n
	acc := 100 * float64(correct) / float64(total)
	fmt.Printf("accuracy: %.2f%% (%d/%d)\n", acc, correct, total)
}

func argmax(x []float32) int {
	if len(x) == 0 {
		return 0
	}
	j := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[j] {
			j = i
		}
	}
	return j
}
