package engine

import (
	"fmt"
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
	Workers          int // 1 = deterministic single-thread; if > NumNodes, effective workers is NumNodes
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
		return nil, fmt.Errorf("validate topology: %w", err)
	}
	if cfg.Activation == nil {
		return nil, errors.ErrInvalidConfig
	}
	if !isFinite32(cfg.InferenceRate) || !isFinite32(cfg.LearningRate) || !isFinite32(cfg.BiasLearningRate) {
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

// Tick runs one inference step: prediction, error, update, then pins input/output and swaps buffers.
// input (if non-nil) must have length len(InputNodes); values are written to those nodes.
// target (if non-nil) must have length len(OutputNodes); values are written to those nodes (training clamp).
// When Workers == 1 runs deterministically single-threaded; when Workers > 1 runs node ranges in parallel.
func (e *Engine) Tick(input []float32, target []float32) error {
	t := &e.topo
	if input != nil && len(input) != len(t.InputNodes) {
		return fmt.Errorf("tick input: %w", errors.ErrLengthMismatch)
	}
	if target != nil && len(target) != len(t.OutputNodes) {
		return fmt.Errorf("tick target: %w", errors.ErrLengthMismatch)
	}

	act := e.activations
	next := e.nextActivations
	pred := e.predictions
	errv := e.errors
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
		for i, idx := range t.InputNodes {
			next[idx] = input[i]
		}
	}
	if target != nil {
		for i, idx := range t.OutputNodes {
			next[idx] = target[i]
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

// LearnFromContrast performs equilibrium-propagation style weight update using the difference
// between current (nudged) activations and actFree (free-phase activations). Call after
// running free phase (Tick(input, nil)), saving activations, then nudged phase (Tick(input, target)).
// Update: w_ij += eta * (act[i]-actFree[i]) * f(act[j]), b_i += etaB * (act[i]-actFree[i]).
func (e *Engine) LearnFromContrast(actFree []float32) error {
	t := &e.topo
	n := t.NumNodes
	if len(actFree) != int(n) {
		return fmt.Errorf("actFree length %d != NumNodes %d", len(actFree), n)
	}
	eta := e.cfg.LearningRate
	etaB := e.cfg.BiasLearningRate
	if eta == 0 && etaB == 0 {
		return nil
	}
	act := e.activations
	f := e.cfg.Activation
	for i := int32(0); i < n; i++ {
		delta := act[i] - actFree[i]
		if etaB != 0 {
			t.Biases[i] += etaB * delta
		}
		if eta == 0 {
			continue
		}
		start := t.EdgeOffsets[i]
		end := t.EdgeOffsets[i+1]
		for eidx := start; eidx < end; eidx++ {
			j := t.EdgeSources[eidx]
			t.Weights[eidx] += eta * delta * f.Apply(act[j])
		}
	}
	return nil
}

// Topology returns a copy of the engine's topology (including current weights and biases).
// The engine holds an internal copy; mutating the returned struct's slice fields does not affect the engine.
func (e *Engine) Topology() Topology { return e.topo }

// SetActivations copies a into the engine's activation buffer. Length must match NumNodes.
func (e *Engine) SetActivations(a []float32) error {
	if len(a) != int(e.topo.NumNodes) {
		return fmt.Errorf("set activations: %w", errors.ErrLengthMismatch)
	}
	copy(e.activations, a)
	return nil
}

// Activations returns the current activation buffer. Do not mutate; it is internal to the engine.
func (e *Engine) Activations() []float32 { return e.activations }

// OutputActivations returns activations at OutputNodes only (length len(OutputNodes)).
// Allocates a new slice each call. For allocation-free hot paths, use OutputActivationsInto.
func (e *Engine) OutputActivations() []float32 {
	out := make([]float32, len(e.topo.OutputNodes))
	e.outputActivationsInto(out)
	return out
}

// OutputActivationsInto writes activations at OutputNodes into dst. len(dst) must equal len(OutputNodes).
// Use this in hot loops to avoid allocations.
func (e *Engine) OutputActivationsInto(dst []float32) error {
	if len(dst) != len(e.topo.OutputNodes) {
		return fmt.Errorf("output activations: %w", errors.ErrLengthMismatch)
	}
	e.outputActivationsInto(dst)
	return nil
}

func (e *Engine) outputActivationsInto(dst []float32) {
	for i, idx := range e.topo.OutputNodes {
		dst[i] = e.activations[idx]
	}
}

// Predictions returns the current prediction buffer. Do not mutate; it is internal to the engine.
func (e *Engine) Predictions() []float32 { return e.predictions }

// Errors returns the current error buffer. Do not mutate; it is internal to the engine.
func (e *Engine) Errors() []float32 { return e.errors }

// InferenceRate returns the engine's inference rate (alpha).
func (e *Engine) InferenceRate() float32 { return e.cfg.InferenceRate }

// LearningRate returns the engine's learning rate (eta).
func (e *Engine) LearningRate() float32 { return e.cfg.LearningRate }

// SetLearningRate sets the learning rate (eta) for subsequent Learn() calls.
func (e *Engine) SetLearningRate(eta float32) { e.cfg.LearningRate = eta }

// BiasLearningRate returns the engine's bias learning rate (eta_b).
func (e *Engine) BiasLearningRate() float32 { return e.cfg.BiasLearningRate }

// SetBiasLearningRate sets the bias learning rate for subsequent Learn() calls.
func (e *Engine) SetBiasLearningRate(etaB float32) { e.cfg.BiasLearningRate = etaB }

// ApplyMagicLR sets learning rates from base values scaled by mean absolute output error:
// effectiveLR = base * (1 + globalError), clamped to [0.1×base, 3×base]. Use before Learn() for error-adaptive training.
func (e *Engine) ApplyMagicLR(baseEta, baseEtaB float32) {
	out := e.topo.OutputNodes
	if len(out) == 0 {
		return
	}
	errv := e.errors
	var sum float32
	for _, idx := range out {
		ev := errv[idx]
		if ev < 0 {
			ev = -ev
		}
		sum += ev
	}
	globalErr := sum / float32(len(out))
	scale := 1 + globalErr
	if scale < 0.1 {
		scale = 0.1
	}
	if scale > 3 {
		scale = 3
	}
	e.cfg.LearningRate = baseEta * scale
	e.cfg.BiasLearningRate = baseEtaB * scale
}

// Workers returns the engine's worker count.
func (e *Engine) Workers() int { return e.cfg.Workers }
