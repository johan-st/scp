package main

import (
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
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
	case "help", "-h", "--help":
		printUsage()
	default:
		fmt.Fprintf(os.Stderr, "unknown subcommand %q\n", subcmd)
		printUsage()
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `usage: scp <subcommand> [flags]

Subcommands:
  build   Construct a topology and save to file
  train   Load topology or checkpoint, run training, save model and optional checkpoints
  infer   Load model, run inference, write activations to file

Use scp <subcommand> -h for subcommand flags.
`)
}
