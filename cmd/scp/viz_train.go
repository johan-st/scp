package main

import (
	"flag"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"

	"scp/engine"
	"scp/internal/viz"
	"scp/store"

	tea "github.com/charmbracelet/bubbletea"
)

func runVizTrain(args []string) {
	fs := flag.NewFlagSet("viz train", flag.ExitOnError)
	modelPath := fs.String("model", "", "path to topology file (ignored if -checkpoint is set)")
	checkpointPath := fs.String("checkpoint", "", "path to checkpoint file (overrides -model)")
	dataPath := fs.String("data", "", "path to training data: binary file or MNIST PNG directory")
	infRate := fs.Float64("inference-rate", 0.3, "inference rate (alpha)")
	learnRate := fs.Float64("learning-rate", 0.01, "learning rate (eta)")
	biasLearnRate := fs.Float64("bias-learning-rate", 0.01, "bias learning rate (eta_b)")
	actName := fs.String("activation", "relu", "activation: relu or tanh")
	workers := fs.Int("workers", 0, "number of workers (0 = all CPUs)")
	ticks := fs.Int("ticks", 10, "ticks per sample")
	learnEvery := fs.Int("learn-every", 1, "run learning pass every N ticks")
	checkpointEvery := fs.Int("checkpoint-every", 0, "save checkpoint every N samples (0 = disabled)")
	checkpointEveryTicks := fs.Int("checkpoint-every-ticks", 0, "save checkpoint every N ticks (0 = disabled)")
	epochs := fs.Int("epochs", 1, "number of passes over the dataset")
	checkpointEveryEpochs := fs.Int("checkpoint-every-epochs", 0, "save checkpoint after every N full passes (0 = disabled)")
	checkpointDir := fs.String("checkpoint-dir", ".", "directory for checkpoints")
	savePath := fs.String("save", "", "path to save final topology (optional)")
	progress := fs.Bool("progress", false, "print progress to stderr at most every 2s (no-op in viz)")
	magic := fs.Bool("magic", false, "adjust learning rate by global error (higher error → higher LR)")
	layersStr := fs.String("layers", "", "comma-separated layer sizes; use * to hide middle layers (e.g. 784,*,10)")
	_ = progress

	if err := fs.Parse(args); err != nil {
		os.Exit(1)
	}
	if *workers == 0 {
		*workers = runtime.NumCPU()
	}
	if *checkpointPath == "" && *modelPath == "" {
		fmt.Fprintln(os.Stderr, "viz train: -model or -checkpoint is required")
		fs.PrintDefaults()
		os.Exit(1)
	}
	if *dataPath == "" {
		fmt.Fprintln(os.Stderr, "viz train: -data is required")
		fs.PrintDefaults()
		os.Exit(1)
	}

	act := activationFromName(*actName)
	if act == nil {
		fmt.Fprintf(os.Stderr, "viz train: unknown activation %q\n", *actName)
		os.Exit(1)
	}

	var topo engine.Topology
	var activations []float32
	if *checkpointPath != "" {
		f, err := os.Open(*checkpointPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "viz train: open checkpoint: %v\n", err)
			os.Exit(1)
		}
		cp, err := store.LoadCheckpoint(f)
		f.Close()
		if err != nil {
			fmt.Fprintf(os.Stderr, "viz train: load checkpoint: %v\n", err)
			os.Exit(1)
		}
		topo = cp.Topology
		activations = cp.Activations
		*infRate = float64(cp.InferenceRate)
		*learnRate = float64(cp.LearningRate)
		*biasLearnRate = float64(cp.BiasLearningRate)
		*actName = cp.ActivationName
		act = activationFromName(*actName)
	} else {
		f, err := os.Open(*modelPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "viz train: open model: %v\n", err)
			os.Exit(1)
		}
		t, err := store.LoadTopology(f)
		f.Close()
		if err != nil {
			fmt.Fprintf(os.Stderr, "viz train: load topology: %v\n", err)
			os.Exit(1)
		}
		topo = t
	}

	cfg := engine.EngineConfig{
		InferenceRate:    float32(*infRate),
		LearningRate:     float32(*learnRate),
		BiasLearningRate: float32(*biasLearnRate),
		Activation:       act,
		Workers:          *workers,
	}
	eng, err := engine.NewEngine(topo, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "viz train: NewEngine: %v\n", err)
		os.Exit(1)
	}
	if activations != nil {
		if err := eng.SetActivations(activations); err != nil {
			fmt.Fprintf(os.Stderr, "viz train: SetActivations: %v\n", err)
			os.Exit(1)
		}
	}

	var samples []TrainingSample
	if info, e := os.Stat(*dataPath); e == nil && info.IsDir() {
		var dataOutputLabels []string
		samples, dataOutputLabels, err = LoadTrainingDataFromDir(*dataPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "viz train: load data: %v\n", err)
			os.Exit(1)
		}
		if len(topo.OutputLabels) > 0 && len(dataOutputLabels) > 0 {
			if len(dataOutputLabels) != len(topo.OutputLabels) {
				fmt.Fprintf(os.Stderr, "viz train: output label count mismatch\n")
				os.Exit(1)
			}
			for i := range topo.OutputLabels {
				if dataOutputLabels[i] != topo.OutputLabels[i] {
					fmt.Fprintf(os.Stderr, "viz train: output label mismatch at %d\n", i)
					os.Exit(1)
				}
			}
		}
	} else {
		f, openErr := os.Open(*dataPath)
		if openErr != nil {
			fmt.Fprintf(os.Stderr, "viz train: open data: %v\n", openErr)
			os.Exit(1)
		}
		fullSamples, numNodes, loadErr := LoadTrainingData(f)
		f.Close()
		if loadErr != nil {
			fmt.Fprintf(os.Stderr, "viz train: load data: %v\n", loadErr)
			os.Exit(1)
		}
		if numNodes != topo.NumNodes {
			fmt.Fprintf(os.Stderr, "viz train: binary data numNodes=%d, topology NumNodes=%d\n", numNodes, topo.NumNodes)
			os.Exit(1)
		}
		samples = fullSamplesToIO(fullSamples, &topo)
	}
	if len(samples) > 0 && (len(samples[0].Input) != len(topo.InputNodes) || len(samples[0].Target) != len(topo.OutputNodes)) {
		fmt.Fprintf(os.Stderr, "viz train: data input len=%d (want %d), target len=%d (want %d)\n",
			len(samples[0].Input), len(topo.InputNodes), len(samples[0].Target), len(topo.OutputNodes))
		os.Exit(1)
	}

	vizSamples := make([]viz.Sample, len(samples))
	for i := range samples {
		vizSamples[i] = viz.Sample{Input: samples[i].Input, Target: samples[i].Target}
	}

	layerSizes, layerHidden := parseLayerSpec(*layersStr)
	opts := viz.Opts{
		Ticks:                 *ticks,
		LearnEvery:            *learnEvery,
		Epochs:                *epochs,
		LayerSizes:            layerSizes,
		LayerHidden:           layerHidden,
		CheckpointEvery:       *checkpointEvery,
		CheckpointEveryTicks:  *checkpointEveryTicks,
		CheckpointEveryEpochs: *checkpointEveryEpochs,
		CheckpointDir:         *checkpointDir,
		SavePath:              *savePath,
		ActivationName:        *actName,
		Magic:                 *magic,
		BaseLearningRate:      *learnRate,
		BaseBiasLearnRate:     *biasLearnRate,
	}
	metricsCh := make(chan any, 256)
	m := viz.NewModel(metricsCh)
	viz.RunTrainViz(eng, vizSamples, opts, metricsCh)
	p := tea.NewProgram(m)
	if _, err := p.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "viz train: %v\n", err)
		os.Exit(1)
	}
}

// parseLayerSpec parses -layers (e.g. "784,128,10" or "784,*,10").
// * means arbitrary size (hidden in viz); returns sizes (-1 for *) and hidden (true for *).
func parseLayerSpec(s string) (sizes []int32, hidden []bool) {
	if s == "" {
		return nil, nil
	}
	parts := strings.Split(s, ",")
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if p == "*" {
			sizes = append(sizes, -1)
			hidden = append(hidden, true)
			continue
		}
		n, err := strconv.ParseInt(p, 10, 32)
		if err != nil {
			return nil, nil
		}
		sizes = append(sizes, int32(n))
		hidden = append(hidden, false)
	}
	return sizes, hidden
}
