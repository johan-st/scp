package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"scp/activation"
	"scp/engine"
	"scp/store"
)

func runTrain(args []string) {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	modelPath := fs.String("model", "", "path to topology file (ignored if -checkpoint is set)")
	checkpointPath := fs.String("checkpoint", "", "path to checkpoint file (overrides -model)")
	dataPath := fs.String("data", "", "path to training data: binary file, or directory of MNIST PNGs (e.g. .mnist_png/training)")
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
	progress := fs.Bool("progress", false, "print progress to stderr at most every 2s")
	magic := fs.Bool("magic", false, "adjust learning rate by global error (higher error → higher LR)")
	lrDecay := fs.Float64("lr-decay", 0, "multiply learning rate by this each epoch (0 = no decay; e.g. 0.95)")
	twoPhase := fs.Bool("two-phase", false, "equilibrium propagation: free phase (input only) then nudged phase (input+target), learn from contrast")
	maxSamples := fs.Int("max-samples", 0, "max samples per epoch (0 = all; use for quick smoke tests)")

	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}
	if *workers == 0 {
		*workers = runtime.NumCPU()
	}
	if *checkpointPath == "" && *modelPath == "" {
		fmt.Fprintln(os.Stderr, "train: -model or -checkpoint is required")
		fs.PrintDefaults()
		os.Exit(2)
	}

	act, err := activation.ByName(*actName)
	if err != nil {
		fmt.Fprintf(os.Stderr, "train: %v\n", err)
		os.Exit(2)
	}

	var topo engine.Topology
	var activations []float32
	if *checkpointPath != "" {
		f, err := os.Open(*checkpointPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: open checkpoint: %v\n", err)
			os.Exit(1)
		}
		defer f.Close()
		cp, err := store.LoadCheckpoint(f)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: load checkpoint: %v\n", err)
			os.Exit(1)
		}
		topo = cp.Topology
		activations = cp.Activations
		*infRate = float64(cp.InferenceRate)
		*learnRate = float64(cp.LearningRate)
		*biasLearnRate = float64(cp.BiasLearningRate)
		*actName = cp.ActivationName
		var actErr error
		act, actErr = activation.ByName(*actName)
		if act == nil {
			fmt.Fprintf(os.Stderr, "train: checkpoint activation %q: %v\n", *actName, actErr)
			os.Exit(1)
		}
	} else {
		f, err := os.Open(*modelPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: open model: %v\n", err)
			os.Exit(1)
		}
		defer f.Close()
		t, err := store.LoadTopology(f)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: load topology: %v\n", err)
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
		fmt.Fprintf(os.Stderr, "train: NewEngine: %v\n", err)
		os.Exit(1)
	}
	if activations != nil {
		if err := eng.SetActivations(activations); err != nil {
			fmt.Fprintf(os.Stderr, "train: SetActivations: %v\n", err)
			os.Exit(1)
		}
	}
	if *dataPath == "" {
		fmt.Fprintln(os.Stderr, "train: warning: no -data path; no training samples will be run (only checkpoint/topology save if requested)")
	}

	if *dataPath != "" {
		var samples []TrainingSample
		var dataOutputLabels []string
		var err error
		if info, e := os.Stat(*dataPath); e == nil && info.IsDir() {
			samples, dataOutputLabels, err = LoadTrainingDataFromDir(*dataPath)
		} else {
			f, openErr := os.Open(*dataPath)
			if openErr != nil {
				fmt.Fprintf(os.Stderr, "train: open data: %v\n", openErr)
				os.Exit(1)
			}
			fullSamples, numNodes, loadErr := LoadTrainingData(f)
			f.Close()
			if loadErr != nil {
				err = loadErr
			} else if numNodes != topo.NumNodes {
				fmt.Fprintf(os.Stderr, "train: binary data numNodes=%d, topology NumNodes=%d (must match)\n", numNodes, topo.NumNodes)
				os.Exit(1)
			} else {
				samples = fullSamplesToIO(fullSamples, &topo)
			}
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: load data: %v\n", err)
			os.Exit(1)
		}
		if len(samples) > 0 && (len(samples[0].Input) != len(topo.InputNodes) || len(samples[0].Target) != len(topo.OutputNodes)) {
			fmt.Fprintf(os.Stderr, "train: data input len=%d (want %d), target len=%d (want %d)\n",
				len(samples[0].Input), len(topo.InputNodes), len(samples[0].Target), len(topo.OutputNodes))
			os.Exit(1)
		}
		if len(topo.OutputLabels) > 0 && len(dataOutputLabels) > 0 {
			if len(dataOutputLabels) != len(topo.OutputLabels) {
				fmt.Fprintf(os.Stderr, "train: data has %d output labels, topology has %d; labels must match\n", len(dataOutputLabels), len(topo.OutputLabels))
				os.Exit(1)
			}
			for i := range topo.OutputLabels {
				if dataOutputLabels[i] != topo.OutputLabels[i] {
					fmt.Fprintf(os.Stderr, "train: output label mismatch at index %d: data %q vs topology %q\n", i, dataOutputLabels[i], topo.OutputLabels[i])
					os.Exit(1)
				}
			}
		}
		numSamples := len(samples)
		totalTicks := 0
		start := time.Now()
		var lastProgress time.Time
		if *progress {
			lastProgress = start
		}
		baseLearnRate := float32(*learnRate)
		baseBiasLearnRate := float32(*biasLearnRate)
		samplesPerEpoch := numSamples
		if *maxSamples > 0 && *maxSamples < numSamples {
			samplesPerEpoch = *maxSamples
		}
		for epoch := 0; epoch < *epochs; epoch++ {
			epochLR := baseLearnRate
			epochBLR := baseBiasLearnRate
			if *lrDecay > 0 && *lrDecay < 1 {
				decay := float32(1)
				for e := 0; e < epoch; e++ {
					decay *= float32(*lrDecay)
				}
				epochLR = baseLearnRate * decay
				epochBLR = baseBiasLearnRate * decay
			}
			eng.SetLearningRate(epochLR)
			eng.SetBiasLearningRate(epochBLR)
			for i, s := range samples {
				if i >= samplesPerEpoch {
					break
				}
				if *twoPhase {
					// Free phase: input only, no target
					for t := 0; t < *ticks; t++ {
						if err := eng.Tick(s.Input, nil); err != nil {
							fmt.Fprintf(os.Stderr, "train: Tick (free): %v\n", err)
							os.Exit(1)
						}
						totalTicks++
					}
					actFree := make([]float32, len(eng.Activations()))
					copy(actFree, eng.Activations())
					// Nudged phase: input + target
					for t := 0; t < *ticks; t++ {
						if err := eng.Tick(s.Input, s.Target); err != nil {
							fmt.Fprintf(os.Stderr, "train: Tick (nudged): %v\n", err)
							os.Exit(1)
						}
						totalTicks++
					}
					if *magic {
						eng.ApplyMagicLR(epochLR, epochBLR)
					}
					if err := eng.LearnFromContrast(actFree); err != nil {
						fmt.Fprintf(os.Stderr, "train: LearnFromContrast: %v\n", err)
						os.Exit(1)
					}
				} else {
					for t := 0; t < *ticks; t++ {
						if err := eng.Tick(s.Input, s.Target); err != nil {
							fmt.Fprintf(os.Stderr, "train: Tick: %v\n", err)
							os.Exit(1)
						}
						if (t+1)%*learnEvery == 0 {
							if *magic {
								eng.ApplyMagicLR(epochLR, epochBLR)
							}
							if err := eng.Learn(); err != nil {
								fmt.Fprintf(os.Stderr, "train: Learn: %v\n", err)
								os.Exit(1)
							}
						}
						totalTicks++
						if *checkpointEveryTicks > 0 && totalTicks%*checkpointEveryTicks == 0 {
							path := checkpointFilePath(*checkpointDir, fmt.Sprintf("checkpoint_%d_ticks.bin", totalTicks))
							if err := writeCheckpoint(path, eng, *actName); err != nil {
								fmt.Fprintf(os.Stderr, "train: checkpoint %s: %v\n", path, err)
							} else {
								fmt.Fprintf(os.Stderr, "saved %s\n", path)
							}
						}
					}
				}
				if *progress && ShouldPrintProgress(lastProgress) {
					topo := eng.Topology()
					act := eng.Activations()
					fmt.Fprintf(os.Stderr, "[sample %d/%d]  %s  elapsed %s\n",
						i+1, numSamples, FormatTopOutputs(topo, act), time.Since(start).Round(time.Millisecond))
					lastProgress = time.Now()
				}
				if *checkpointEvery > 0 && (i+1)%*checkpointEvery == 0 {
					path := checkpointFilePath(*checkpointDir, fmt.Sprintf("checkpoint_%d.bin", i+1))
					if err := writeCheckpoint(path, eng, *actName); err != nil {
						fmt.Fprintf(os.Stderr, "train: checkpoint %s: %v\n", path, err)
					} else {
						fmt.Fprintf(os.Stderr, "saved %s\n", path)
					}
				}
			}
			if *checkpointEveryEpochs > 0 && (epoch+1)%*checkpointEveryEpochs == 0 {
				path := checkpointFilePath(*checkpointDir, fmt.Sprintf("checkpoint_epoch_%d.bin", epoch+1))
				if err := writeCheckpoint(path, eng, *actName); err != nil {
					fmt.Fprintf(os.Stderr, "train: checkpoint %s: %v\n", path, err)
				} else {
					fmt.Fprintf(os.Stderr, "saved %s\n", path)
				}
			}
		}
	}

	if *savePath != "" {
		w, err := os.Create(*savePath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: create save file: %v\n", err)
			os.Exit(1)
		}
		defer w.Close()
		if err := store.SaveTopology(eng.Topology(), w); err != nil {
			fmt.Fprintf(os.Stderr, "train: save topology: %v\n", err)
			os.Exit(1)
		}
		fmt.Fprintf(os.Stderr, "wrote %s\n", *savePath)
	}
}

// checkpointFilePath returns the path for a checkpoint file in dir.
func checkpointFilePath(dir, name string) string {
	return filepath.Join(dir, name)
}

// writeCheckpoint creates path, writes checkpoint, and closes the file on all paths.
func writeCheckpoint(path string, eng *engine.Engine, actName string) error {
	w, err := os.Create(path)
	if err != nil {
		return err
	}
	defer w.Close()
	return store.SaveCheckpoint(eng, actName, w)
}

// fullSamplesToIO converts full-vector samples (length NumNodes) to input/output-only using topo.InputNodes and topo.OutputNodes.
func fullSamplesToIO(samples []TrainingSample, topo *engine.Topology) []TrainingSample {
	out := make([]TrainingSample, len(samples))
	for i, s := range samples {
		input := make([]float32, len(topo.InputNodes))
		for j, idx := range topo.InputNodes {
			input[j] = s.Input[idx]
		}
		target := make([]float32, len(topo.OutputNodes))
		for j, idx := range topo.OutputNodes {
			target[j] = s.Target[idx]
		}
		out[i] = TrainingSample{Input: input, Target: target}
	}
	return out
}
