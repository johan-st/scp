// genfixtures writes engine test topology fixtures.
// Run from repo root: go run ./cmd/genfixtures
package main

import (
	"fmt"
	"os"
	"path/filepath"

	"scp/engine"
	"scp/store"
	"scp/topology"
)

const digitsNumInput = 784 // 28×28 MNIST
const digitsNumOutput = 10
const digitsNumNodes = digitsNumInput + digitsNumOutput

func main() {
	outDir := "testdata/.genfixtures"
	if err := os.MkdirAll(outDir, 0755); err != nil {
		fmt.Fprintf(os.Stderr, "mkdir %s: %v\n", outDir, err)
		os.Exit(1)
	}

	writeTopo := func(path string, topo engine.Topology) {
		f, err := os.Create(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "create %s: %v\n", path, err)
			os.Exit(1)
		}
		if err := store.SaveTopology(topo, f); err != nil {
			f.Close()
			fmt.Fprintf(os.Stderr, "save %s: %v\n", path, err)
			os.Exit(1)
		}
		if err := f.Close(); err != nil {
			fmt.Fprintf(os.Stderr, "close %s: %v\n", path, err)
			os.Exit(1)
		}
		fmt.Fprintf(os.Stderr, "wrote %s (%d nodes, %d edges)\n", path, topo.NumNodes, topo.NumEdges)
	}
	write := func(name string, topo engine.Topology) {
		writeTopo(filepath.Join(outDir, name+".topo"), topo)
	}
	writeTo := func(path string, topo engine.Topology) {
		writeTopo(path, topo)
	}

	// valid_2n1e: 2 nodes, 1 edge (for validation test base)
	write("valid_2n1e", engine.Topology{
		NumNodes:    2,
		NumEdges:    1,
		EdgeOffsets: []engine.EdgeIndex{0, 1, 1},
		EdgeSources: []engine.NodeIndex{0},
		Weights:     []float32{0.5},
		Biases:      []float32{0, 0},
	})

	// single_edge: 2 nodes, 1 edge 0->1, weight 1
	write("single_edge", engine.Topology{
		NumNodes:    2,
		NumEdges:    1,
		EdgeOffsets: []engine.EdgeIndex{0, 0, 1},
		EdgeSources: []engine.NodeIndex{0},
		Weights:     []float32{1},
		Biases:      []float32{0, 0},
	})

	// two_nodes_io: 2 nodes, 0 edges, input 0, output 1
	write("two_nodes_io", engine.Topology{
		NumNodes:    2,
		NumEdges:    0,
		EdgeOffsets: []engine.EdgeIndex{0, 0, 0},
		EdgeSources: []engine.NodeIndex{},
		Weights:     []float32{},
		Biases:      []float32{0, 0},
		InputNodes:  []engine.NodeIndex{0},
		OutputNodes: []engine.NodeIndex{1},
	})

	// two_nodes_empty: 2 nodes, 0 edges
	write("two_nodes_empty", engine.Topology{
		NumNodes:    2,
		NumEdges:    0,
		EdgeOffsets: []engine.EdgeIndex{0, 0, 0},
		EdgeSources: []engine.NodeIndex{},
		Weights:     []float32{},
		Biases:      []float32{0, 0},
	})

	// learn: 2 nodes, 1 edge, weight 0
	write("learn", engine.Topology{
		NumNodes:    2,
		NumEdges:    1,
		EdgeOffsets: []engine.EdgeIndex{0, 0, 1},
		EdgeSources: []engine.NodeIndex{0},
		Weights:     []float32{0},
		Biases:      []float32{0, 0},
	})

	// one_node: 1 node
	write("one_node", engine.Topology{
		NumNodes:    1,
		NumEdges:    0,
		EdgeOffsets: []engine.EdgeIndex{0, 0},
		EdgeSources: []engine.NodeIndex{},
		Weights:     []float32{},
		Biases:      []float32{0},
	})

	// chain_10: 10-node chain via layered [1,1,...,1]
	chain10, err := topology.BuildLayered(topology.LayeredConfig{
		Layers:     []int32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
		WeightInit: topology.WeightInit{Mode: "constant", A: 0.1},
		Seed:       1,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "BuildLayered chain_10: %v\n", err)
		os.Exit(1)
	}
	write("chain_10", chain10)

	// three_nodes: 3 nodes, 2 edges via layered [1,2]
	three, err := topology.BuildLayered(topology.LayeredConfig{
		Layers:     []int32{1, 2},
		WeightInit: topology.WeightInit{Mode: "constant", A: 0.5},
		Seed:       1,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "BuildLayered three_nodes: %v\n", err)
		os.Exit(1)
	}
	write("three_nodes", three)

	// Benchmark-scale layered topologies (20 layers × size, FanIn 50), max 100k nodes
	weightInit := topology.WeightInit{Mode: "constant", A: 0.1}
	for _, size := range []struct {
		name   string
		layers []int32
	}{
		{"layered_10000", layersOf(20, 500)},
		{"layered_100000", layersOf(20, 5000)},
	} {
		topo, err := topology.BuildLayered(topology.LayeredConfig{
			Layers:     size.layers,
			FanIn:      50,
			WeightInit: weightInit,
			Seed:       42,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "BuildLayered %s: %v\n", size.name, err)
			os.Exit(1)
		}
		write(size.name, topo)
	}

	// Benchmark-scale cylinder topologies, max 100k nodes
	for _, c := range []struct {
		name                 string
		n                    int32
		radius, length, dist float64
	}{
		{"cylinder_10000", 10_000, 25, 80, 6},
		{"cylinder_100000", 100_000, 60, 200, 10},
	} {
		topo, err := topology.BuildCylinder(topology.CylinderConfig{
			N:          c.n,
			Radius:     c.radius,
			Length:     c.length,
			Dist:       c.dist,
			Seed:       42,
			WeightInit: weightInit,
			ZInputMax:  -1,
			ZOutputMin: 1e9,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "BuildCylinder %s: %v\n", c.name, err)
			os.Exit(1)
		}
		write(c.name, topo)
	}

	// digits_784_10: perceptron for 28×28 MNIST (784 input, 10 output); labels match testing images 0–9
	digitsOutputLabels := make([]string, digitsNumOutput)
	for i := 0; i < digitsNumOutput; i++ {
		digitsOutputLabels[i] = fmt.Sprintf("%d", i)
	}
	digitsTopo, err := topology.BuildLayered(topology.LayeredConfig{
		Layers:       []int32{digitsNumInput, digitsNumOutput},
		OutputLabels: digitsOutputLabels,
		WeightInit:   topology.WeightInit{Mode: "uniform", A: -0.1, B: 0.1},
		Seed:         42,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "BuildLayered digits_784_10: %v\n", err)
		os.Exit(1)
	}
	writeTo("testdata/digits_784_10.topo", digitsTopo)

	// digits_layered: 784→392→196→98→10 (each layer half the previous) for MNIST
	layeredTopo, err := topology.BuildLayered(topology.LayeredConfig{
		Layers:       []int32{784, 392, 196, 98, 10},
		OutputLabels: digitsOutputLabels,
		WeightInit:   topology.WeightInit{Mode: "uniform", A: -0.1, B: 0.1},
		Seed:         42,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "BuildLayered digits_layered: %v\n", err)
		os.Exit(1)
	}
	writeTo("testdata/digits_layered.topo", layeredTopo)
}

func layersOf(count int, size int32) []int32 {
	out := make([]int32, count)
	for i := range out {
		out[i] = size
	}
	return out
}
