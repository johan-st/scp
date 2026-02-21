package engine

import (
	"sync"

	"scp/errors"
)

// ActivationFn is the nonlinearity applied to source activations.
type ActivationFn interface {
	Apply(x float32) float32
}

// EngineConfig configures inference and learning.
type EngineConfig struct {
	InferenceRate    float32 // alpha
	LearningRate     float32 // eta
	BiasLearningRate float32 // eta_b
	Activation       ActivationFn
	Workers          int // 1 = deterministic single-thread
}

// Engine holds topology, config, and SoA buffers for the predictive coding loop.
type Engine struct {
	topo Topology
	cfg  EngineConfig

	activations     []float32
	nextActivations []float32
	predictions     []float32
	errors          []float32
}

// NewEngine validates topology and allocates buffers. Workers <= 0 is treated as 1.
func NewEngine(t Topology, cfg EngineConfig) (*Engine, error) {
	if err := validateTopology(t); err != nil {
		return nil, err
	}
	if cfg.Activation == nil {
		return nil, errors.ErrInvalidConfig
	}
	if cfg.Workers <= 0 {
		cfg.Workers = 1
	}
	n := int(t.NumNodes)
	e := &Engine{
		topo:            t,
		cfg:             cfg,
		activations:     make([]float32, n),
		nextActivations: make([]float32, n),
		predictions:     make([]float32, n),
		errors:          make([]float32, n),
	}
	return e, nil
}

// Tick runs one inference step: prediction, error, update, then input/output clamps and buffer swap.
// When Workers == 1 runs deterministically single-threaded; when Workers > 1 runs node ranges in parallel.
func (e *Engine) Tick(input []float32, target []float32) error {
	if input != nil && len(input) != int(e.topo.NumNodes) {
		return errors.ErrLengthMismatch
	}
	if target != nil && len(target) != int(e.topo.NumNodes) {
		return errors.ErrLengthMismatch
	}

	act := e.activations
	next := e.nextActivations
	pred := e.predictions
	errv := e.errors
	t := &e.topo
	f := e.cfg.Activation
	alpha := e.cfg.InferenceRate
	n := t.NumNodes

	if e.cfg.Workers <= 1 {
		for i := int32(0); i < n; i++ {
			e.tickNode(t, act, next, pred, errv, f, alpha, i)
		}
	} else {
		workers := e.cfg.Workers
		if workers > int(n) {
			workers = int(n)
		}
		var wg sync.WaitGroup
		chunk := (int(n) + workers - 1) / workers
		for w := 0; w < workers; w++ {
			lo := int32(w * chunk)
			hi := int32((w + 1) * chunk)
			if hi > n {
				hi = n
			}
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func(lo, hi int32) {
				defer wg.Done()
				for i := lo; i < hi; i++ {
					e.tickNode(t, act, next, pred, errv, f, alpha, i)
				}
			}(lo, hi)
		}
		wg.Wait()
	}

	if input != nil {
		for _, idx := range t.InputNodes {
			next[idx] = input[idx]
		}
	}
	if target != nil {
		for _, idx := range t.OutputNodes {
			next[idx] = target[idx]
		}
	}

	e.activations, e.nextActivations = next, act
	return nil
}

func (e *Engine) tickNode(t *Topology, act, next, pred, errv []float32, f ActivationFn, alpha float32, i int32) {
	sum := t.Biases[i]
	start := t.EdgeOffsets[i]
	end := t.EdgeOffsets[i+1]
	for eidx := start; eidx < end; eidx++ {
		j := t.EdgeSources[eidx]
		sum += f.Apply(act[j]) * t.Weights[eidx]
	}
	pred[i] = sum
	errv[i] = act[i] - sum
	next[i] = act[i] - alpha*errv[i]
}

// Learn updates weights and biases from current errors and activations.
// When Workers == 1 runs deterministically; when Workers > 1 runs node ranges in parallel.
func (e *Engine) Learn() error {
	t := &e.topo
	eta := e.cfg.LearningRate
	etaB := e.cfg.BiasLearningRate
	if eta == 0 && etaB == 0 {
		return nil
	}

	act := e.activations
	errv := e.errors
	f := e.cfg.Activation
	n := t.NumNodes

	if e.cfg.Workers <= 1 {
		for i := int32(0); i < n; i++ {
			e.learnNode(t, act, errv, f, eta, etaB, i)
		}
	} else {
		workers := e.cfg.Workers
		if workers > int(n) {
			workers = int(n)
		}
		var wg sync.WaitGroup
		chunk := (int(n) + workers - 1) / workers
		for w := 0; w < workers; w++ {
			lo := int32(w * chunk)
			hi := int32((w + 1) * chunk)
			if hi > n {
				hi = n
			}
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func(lo, hi int32) {
				defer wg.Done()
				for i := lo; i < hi; i++ {
					e.learnNode(t, act, errv, f, eta, etaB, i)
				}
			}(lo, hi)
		}
		wg.Wait()
	}
	return nil
}

func (e *Engine) learnNode(t *Topology, act, errv []float32, f ActivationFn, eta, etaB float32, i int32) {
	if etaB != 0 {
		t.Biases[i] += etaB * errv[i]
	}
	if eta == 0 {
		return
	}
	start := t.EdgeOffsets[i]
	end := t.EdgeOffsets[i+1]
	for eidx := start; eidx < end; eidx++ {
		j := t.EdgeSources[eidx]
		t.Weights[eidx] += eta * errv[i] * f.Apply(act[j])
	}
}

// Topology returns the engine's topology (including current weights and biases).
func (e *Engine) Topology() Topology { return e.topo }

// SetActivations copies a into the engine's activation buffer. Length must match NumNodes.
func (e *Engine) SetActivations(a []float32) error {
	if len(a) != int(e.topo.NumNodes) {
		return errors.ErrLengthMismatch
	}
	copy(e.activations, a)
	return nil
}

// Activations returns the current activation buffer (read-only by convention).
func (e *Engine) Activations() []float32 { return e.activations }

// Predictions returns the current prediction buffer (read-only by convention).
func (e *Engine) Predictions() []float32 { return e.predictions }

// Errors returns the current error buffer (read-only by convention).
func (e *Engine) Errors() []float32 { return e.errors }

// InferenceRate returns the engine's inference rate (alpha).
func (e *Engine) InferenceRate() float32 { return e.cfg.InferenceRate }

// LearningRate returns the engine's learning rate (eta).
func (e *Engine) LearningRate() float32 { return e.cfg.LearningRate }

// BiasLearningRate returns the engine's bias learning rate (eta_b).
func (e *Engine) BiasLearningRate() float32 { return e.cfg.BiasLearningRate }

// Workers returns the engine's worker count.
func (e *Engine) Workers() int { return e.cfg.Workers }
