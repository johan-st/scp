package activation

import (
	"fmt"
	"math"

	"scp/engine"
)

// Names lists supported activation names for checkpoint round-trip and CLI.
var Names = []string{"relu", "tanh"}

// ByName returns the activation function for name, or an error listing valid names.
func ByName(name string) (engine.ActivationFn, error) {
	switch name {
	case "relu":
		return ReLU{}, nil
	case "tanh":
		return Tanh{}, nil
	default:
		return nil, fmt.Errorf("activation must be one of: relu, tanh (got %q)", name)
	}
}

// ReLU implements f(x) = max(0, x).
type ReLU struct{}

func (ReLU) Apply(x float32) float32 {
	if x > 0 {
		return x
	}
	return 0
}

// Tanh implements f(x) = tanh(x).
type Tanh struct{}

func (Tanh) Apply(x float32) float32 {
	return float32(math.Tanh(float64(x)))
}
