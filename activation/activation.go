package activation

import "math"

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
