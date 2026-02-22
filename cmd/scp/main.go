package main

import (
	"fmt"
	"net/http"
	_ "net/http/pprof"
	"os"
)

func main() {
	go func() { _ = http.ListenAndServe("localhost:6060", nil) }()

	if len(os.Args) < 2 {
		usageAndExit(2)
	}
	subcmd := os.Args[1]
	args := os.Args[2:]

	switch subcmd {
	case "build":
		runBuild(args)
	case "train":
		runTrain(args)
	case "infer":
		runInfer(args)
	case "eval":
		runEval(args)
	case "viz":
		runViz(args)
	case "help", "-h", "--help":
		printUsage()
	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q\n", subcmd)
		usageAndExit(2)
	}
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `usage: scp <subcommand> [flags]

Subcommands:
  build   Construct a topology and save to file
  train   Load topology or checkpoint, run training, save model and optional checkpoints
  infer   Load model, run inference, write activations to file
  eval    Load model, run inference on test directory, report accuracy
  viz     Visualize network during train or infer (TUI)

Use scp <subcommand> -h for subcommand flags.
`)
}

func usageAndExit(code int) {
	printUsage()
	os.Exit(code)
}
