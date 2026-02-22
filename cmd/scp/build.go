package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"scp/engine"
	"scp/store"
	"scp/topology"
)

func runBuild(args []string) {
	fs := flag.NewFlagSet("build", flag.ExitOnError)
	topoKind := fs.String("topology", "", "topology type: layered or cylinder")
	outPath := fs.String("out", "", "output topology file path")
	// Layered
	layersStr := fs.String("layers", "", "comma-separated layer sizes (e.g. 10,20,5)")
	outputLabelsStr := fs.String("output-labels", "", "comma-separated output neuron labels (must match count of last layer; used to validate training data)")
	fanIn := fs.Int("fan-in", 0, "max incoming edges per node (0 = full)")
	// Cylinder
	nodes := fs.Int("nodes", 0, "number of nodes (cylinder)")
	radius := fs.Float64("radius", 0, "cylinder radius")
	length := fs.Float64("length", 0, "cylinder length")
	dist := fs.Float64("dist", 0, "max edge distance")
	useRCM := fs.Bool("use-rcm", false, "apply RCM reindexing (cylinder)")
	zInputMax := fs.Float64("z-input-max", -1, "nodes with z <= this are input (cylinder)")
	zOutputMin := fs.Float64("z-output-min", -1, "nodes with z >= this are output (cylinder)")
	// Common
	weightInit := fs.String("weight-init", "constant", "constant, uniform, or normal")
	weightA := fs.Float64("weight-a", 0, "weight init A (constant value, uniform min, normal mean)")
	weightB := fs.Float64("weight-b", 0, "weight init B (uniform max, normal std)")
	seed := fs.Int64("seed", 42, "random seed")

	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}
	if *topoKind == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "build: -topology and -out are required. Layered: -layers required. Cylinder: -nodes, -radius, -length, -dist required.")
		fs.PrintDefaults()
		os.Exit(2)
	}

	init := topology.WeightInit{Mode: *weightInit, A: float32(*weightA), B: float32(*weightB)}

	var topo engine.Topology
	var err error
	switch *topoKind {
	case "layered":
		if *layersStr == "" {
			fmt.Fprintln(os.Stderr, "build layered: -layers is required (e.g. 10,20,5)")
			os.Exit(2)
		}
		parts := strings.Split(*layersStr, ",")
		layers := make([]int32, len(parts))
		for i, p := range parts {
			n, e := strconv.ParseInt(strings.TrimSpace(p), 10, 32)
			if e != nil {
				fmt.Fprintf(os.Stderr, "build: invalid layer size %q: %v\n", p, e)
				os.Exit(2)
			}
			layers[i] = int32(n)
		}
		var outputLabels []string
		if *outputLabelsStr != "" {
			for _, p := range strings.Split(*outputLabelsStr, ",") {
				outputLabels = append(outputLabels, strings.TrimSpace(p))
			}
			if len(outputLabels) != int(layers[len(layers)-1]) {
				fmt.Fprintf(os.Stderr, "build: -output-labels has %d labels, last layer size is %d\n", len(outputLabels), layers[len(layers)-1])
				os.Exit(2)
			}
		}
		topo, err = topology.BuildLayered(topology.LayeredConfig{
			Layers:       layers,
			FanIn:        int32(*fanIn),
			OutputLabels: outputLabels,
			WeightInit:   init,
			Seed:         *seed,
		})
	case "cylinder":
		if *nodes <= 0 || *radius <= 0 || *length <= 0 || *dist <= 0 {
			fmt.Fprintln(os.Stderr, "build cylinder: -nodes, -radius, -length, -dist are required and must be > 0")
			os.Exit(2)
		}
		cfg := topology.CylinderConfig{
			N:          int32(*nodes),
			Radius:     *radius,
			Length:     *length,
			Dist:       *dist,
			Seed:       *seed,
			WeightInit: init,
			UseRCM:     *useRCM,
			ZInputMax:  *zInputMax,
			ZOutputMin: *zOutputMin,
		}
		if *zInputMax >= 0 {
			cfg.ZInputMax = *zInputMax
		}
		if *zOutputMin >= 0 {
			cfg.ZOutputMin = *zOutputMin
		}
		topo, err = topology.BuildCylinder(cfg)
	default:
		fmt.Fprintf(os.Stderr, "build: -topology must be layered or cylinder, got %q\n", *topoKind)
		s := strings.ToLower(*topoKind)
		if strings.Contains(s, "layer") {
			fmt.Fprintln(os.Stderr, "Did you mean: layered?")
		} else if strings.Contains(s, "cyl") {
			fmt.Fprintln(os.Stderr, "Did you mean: cylinder?")
		}
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "build: %v\n", err)
		os.Exit(1)
	}

	f, err := os.Create(*outPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "build: create %s: %v\n", *outPath, err)
		os.Exit(1)
	}
	defer f.Close()
	if err := store.SaveTopology(topo, f); err != nil {
		fmt.Fprintf(os.Stderr, "build: save: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "wrote %s (%d nodes, %d edges)\n", *outPath, topo.NumNodes, topo.NumEdges)
	if *topoKind == "layered" && *layersStr != "" {
		fmt.Fprintf(os.Stderr, "  layers: %s  (input %d, output %d)\n", *layersStr, len(topo.InputNodes), len(topo.OutputNodes))
	}
}
