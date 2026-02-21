package topology

import "math/rand"

// WeightInit configures deterministic weight initialization.
// Mode: "constant" (A=value), "uniform" (A=min, B=max), "normal" (A=mean, B=std).
type WeightInit struct {
	Mode string
	A, B float32
}

// InitWeights fills weights using the given seed. Length must match len(weights).
func InitWeights(weights []float32, init WeightInit, seed int64) {
	rng := rand.New(rand.NewSource(seed))
	switch init.Mode {
	case "constant":
		v := init.A
		for i := range weights {
			weights[i] = v
		}
	case "uniform":
		lo, hi := float64(init.A), float64(init.B)
		for i := range weights {
			weights[i] = float32(lo + rng.Float64()*(hi-lo))
		}
	case "normal":
		mean, std := float64(init.A), float64(init.B)
		for i := range weights {
			weights[i] = float32(mean + std*rng.NormFloat64())
		}
	default:
		for i := range weights {
			weights[i] = 0
		}
	}
}

// InitBiases fills biases (per-node) using the given seed.
func InitBiases(biases []float32, init WeightInit, seed int64) {
	InitWeights(biases, init, seed+1)
}

// LayerOffsets returns the start index of each layer. len(sizes) layers, last element = total nodes.
func LayerOffsets(sizes []int32) []int32 {
	offsets := make([]int32, len(sizes)+1)
	var n int32
	for i, s := range sizes {
		offsets[i] = n
		n += s
	}
	offsets[len(sizes)] = n
	return offsets
}

