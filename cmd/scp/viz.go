package main

import (
	"fmt"
	"os"
)

func runViz(args []string) {
	if len(args) < 1 {
		fmt.Fprintln(os.Stderr, "viz: expected train or infer")
		printVizUsage()
		os.Exit(1)
	}
	sub := args[0]
	args = args[1:]
	switch sub {
	case "train":
		runVizTrain(args)
	case "infer":
		runVizInfer(args)
	case "help", "-h", "--help":
		printVizUsage()
	default:
		fmt.Fprintf(os.Stderr, "viz: unknown subcommand %q\n", sub)
		printVizUsage()
		os.Exit(1)
	}
}

func printVizUsage() {
	fmt.Fprintf(os.Stderr, `usage: scp viz <train|infer> [flags]

  scp viz train   Run training with TUI visualization
  scp viz infer   Run inference with TUI visualization

Use scp viz train -h or scp viz infer -h for flags.
`)
}
