package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"scp/engine"
	"scp/store"
)

func runTrain(args []string) {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	modelPath := fs.String("model", "", "path to topology file (ignored if -checkpoint is set)")
	checkpointPath := fs.String("checkpoint", "", "path to checkpoint file (overrides -model)")
	dataPath := fs.String("data", "", "path to training data: binary file, or directory of MNIST PNGs (e.g. mnist_png/training)")
	infRate := fs.Float64("inference-rate", 0.3, "inference rate (alpha)")
	learnRate := fs.Float64("learning-rate", 0.01, "learning rate (eta)")
	biasLearnRate := fs.Float64("bias-learning-rate", 0.01, "bias learning rate (eta_b)")
	actName := fs.String("activation", "relu", "activation: relu or tanh")
	workers := fs.Int("workers", 1, "number of workers")
	ticks := fs.Int("ticks", 10, "ticks per sample")
	learnEvery := fs.Int("learn-every", 1, "run learning pass every N ticks")
	checkpointEvery := fs.Int("checkpoint-every", 0, "save checkpoint every N samples (0 = disabled)")
	checkpointDir := fs.String("checkpoint-dir", ".", "directory for checkpoints")
	savePath := fs.String("save", "", "path to save final topology (optional)")

	if err := fs.Parse(args); err != nil {
		os.Exit(1)
	}
	if *checkpointPath == "" && *modelPath == "" {
		fmt.Fprintln(os.Stderr, "train: -model or -checkpoint is required")
		fs.PrintDefaults()
		os.Exit(1)
	}

	act := activationFromName(*actName)
	if act == nil {
		fmt.Fprintf(os.Stderr, "train: unknown activation %q (use relu or tanh)\n", *actName)
		os.Exit(1)
	}

	var topo engine.Topology
	var activations []float32
	if *checkpointPath != "" {
		f, err := os.Open(*checkpointPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: open checkpoint: %v\n", err)
			os.Exit(1)
		}
		cp, err := store.LoadCheckpoint(f)
		f.Close()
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
		act = activationFromName(*actName)
	} else {
		f, err := os.Open(*modelPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: open model: %v\n", err)
			os.Exit(1)
		}
		t, err := store.LoadTopology(f)
		f.Close()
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

	if *dataPath != "" {
		var samples []TrainingSample
		var numNodes int32
		var err error
		if info, e := os.Stat(*dataPath); e == nil && info.IsDir() {
			samples, numNodes, err = LoadTrainingDataFromDir(*dataPath)
		} else {
			f, openErr := os.Open(*dataPath)
			if openErr != nil {
				fmt.Fprintf(os.Stderr, "train: open data: %v\n", openErr)
				os.Exit(1)
			}
			samples, numNodes, err = LoadTrainingData(f)
			f.Close()
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: load data: %v\n", err)
			os.Exit(1)
		}
		if numNodes != topo.NumNodes {
			fmt.Fprintf(os.Stderr, "train: data numNodes=%d, topology NumNodes=%d\n", numNodes, topo.NumNodes)
			os.Exit(1)
		}
		for i, s := range samples {
			for t := 0; t < *ticks; t++ {
				if err := eng.Tick(s.Input, s.Target); err != nil {
					fmt.Fprintf(os.Stderr, "train: Tick: %v\n", err)
					os.Exit(1)
				}
				if (t+1)%*learnEvery == 0 {
					if err := eng.Learn(); err != nil {
						fmt.Fprintf(os.Stderr, "train: Learn: %v\n", err)
						os.Exit(1)
					}
				}
			}
			if *checkpointEvery > 0 && (i+1)%*checkpointEvery == 0 {
				path := filepath.Join(*checkpointDir, fmt.Sprintf("checkpoint_%d.bin", i+1))
				w, err := os.Create(path)
				if err != nil {
					fmt.Fprintf(os.Stderr, "train: create checkpoint: %v\n", err)
					continue
				}
				if err := store.SaveCheckpoint(eng, *actName, w); err != nil {
					w.Close()
					fmt.Fprintf(os.Stderr, "train: save checkpoint: %v\n", err)
					continue
				}
				w.Close()
				fmt.Fprintf(os.Stderr, "saved %s\n", path)
			}
		}
	}

	if *savePath != "" {
		w, err := os.Create(*savePath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "train: create save file: %v\n", err)
			os.Exit(1)
		}
		if err := store.SaveTopology(eng.Topology(), w); err != nil {
			w.Close()
			fmt.Fprintf(os.Stderr, "train: save topology: %v\n", err)
			os.Exit(1)
		}
		w.Close()
		fmt.Fprintf(os.Stderr, "wrote %s\n", *savePath)
	}
}
