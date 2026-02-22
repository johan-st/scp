# SPEC: SCP (Stochastic Convergence Protocol)

This document is the normative specification for the SCP engine and topology builder. Code and tests must conform to this spec.

## 1. Goals

- Provide a topology-agnostic predictive coding engine that runs on flat arrays.
- Support layered, spatial cylinder, and arbitrary graphs through a builder.
- Enable parallel throughput; worker count is a runtime choice.
- Keep the hot loop allocation-free and memory-bandwidth efficient.

## 2. Non-goals

- GPU acceleration or automatic differentiation.
- Dynamic graph edits during a tick.
- End-to-end dataset pipelines or training scripts.
- Biophysical realism beyond local prediction-error updates.

## 3. Definitions

- Node: a unit with activation A_i, prediction P_i, error E_i, bias B_i.
- Edge: a directed link from source j to target i with weight W_ij.
- Tick: one inference update over all nodes, weights fixed.
- Learn pass: a weight and bias update using current errors.
- Input node: activation is clamped from external input each tick.
- Output node: activation can be clamped to target during supervised learning.

## 4. Data Model and Invariants

All numeric state uses float32. Indices use int32.

```
type NodeIndex int32
type EdgeIndex int32

type Topology struct {
  NumNodes    int32
  NumEdges    int32
  EdgeOffsets []EdgeIndex // len NumNodes + 1, CSR by target node
  EdgeSources []NodeIndex // len NumEdges
  Weights     []float32   // len NumEdges
  Biases      []float32   // len NumNodes

  InputNodes   []NodeIndex // optional, may be empty
  OutputNodes  []NodeIndex // optional, may be empty
  OutputLabels []string    // optional; if set, len must equal len(OutputNodes)
}
```

Invariants:

- EdgeOffsets length is NumNodes + 1.
- EdgeOffsets is monotonic and EdgeOffsets[NumNodes] == NumEdges.
- EdgeSources length == NumEdges, each entry in [0, NumNodes).
- Weights length == NumEdges, Biases length == NumNodes.

CSR semantics: for node i, incoming edges are in the range
`EdgeOffsets[i] : EdgeOffsets[i+1]`, and each edge references its source in EdgeSources.

## 5. Engine API (Go)

The API is designed for allocation-free hot loops and explicit control.

```
type ActivationFn interface {
  Apply(x float32) float32
}

type EngineConfig struct {
  InferenceRate   float32 // alpha
  LearningRate    float32 // eta
  BiasLearningRate float32 // eta_b
  Activation      ActivationFn
  Workers         int
}

type Engine struct { /* opaque */ }

func NewEngine(topology Topology, cfg EngineConfig) (*Engine, error)

func (e *Engine) Tick(input []float32, target []float32) error
func (e *Engine) Learn() error

func (e *Engine) Activations() []float32
func (e *Engine) OutputActivations() []float32  // activations at OutputNodes only
func (e *Engine) Predictions() []float32
func (e *Engine) Errors() []float32
```

Tick behavior:

- If input is non-nil, it must have length len(InputNodes); value input[i] is pinned to node InputNodes[i].
- If target is non-nil, it must have length len(OutputNodes); value target[i] is pinned to node OutputNodes[i] (training clamp).
- Training: pin input and target, run ticks to steady state, Learn. Inference: pin input only, read OutputActivations().

Learn behavior:

- Uses current Errors and Activations to update Weights and Biases.
- No structural changes to the topology.

## 6. Inference Algorithm (Tick)

For each node i:

```
sum = Biases[i]
for e in EdgeOffsets[i]..EdgeOffsets[i+1):
  j = EdgeSources[e]
  sum += Activation.Apply(Activations[j]) * Weights[e]
Predictions[i] = sum
Errors[i] = Activations[i] - Predictions[i]
NextActivations[i] = Activations[i] - InferenceRate * Errors[i]
```

Then:

- Clamp InputNodes to input values if input slice is provided.
- Clamp OutputNodes to target values if target slice is provided.
- Swap Activations and NextActivations.

## 7. Learning Algorithm (Learn pass)

For each node i and its incoming edges:

```
for e in EdgeOffsets[i]..EdgeOffsets[i+1):
  j = EdgeSources[e]
  Weights[e] += LearningRate * Errors[i] * Activation.Apply(Activations[j])
Biases[i] += BiasLearningRate * Errors[i]
```

Learning is optional. If LearningRate is zero, no weight updates occur.

## 8. Topology Builder

The builder produces a Topology that satisfies the invariants.

Layered builder:

- Input: list of layer sizes from input to output.
- Edges: from higher layers to lower layers (adjacent by default).
- Optional fan-in cap for sparsity and performance.
- InputNodes are all nodes in the first layer; OutputNodes are the last layer.

Spatial cylinder builder:

- Input: N, radius R, length L, distance threshold D, random seed.
- Nodes placed in 3D cylinder coordinates (x, y, z).
- Edges created between nodes with distance <= D.
- Optional Reverse Cuthill-McKee reindexing for locality.
- InputNodes and OutputNodes selected by z-range.

Weight initialization:

- Deterministic with an explicit seed.
- Supported strategies: constant, uniform(min,max), normal(mean,std).

## 9. Concurrency

- Tick can be parallelized by node ranges. Each node writes only to its own indices.
- Learn can be parallelized by node ranges because edges are grouped by target node.
- Workers controls parallelism; floating point order may vary with worker count.
- Workers <= 0 is treated as 1. If Workers > NumNodes, effective workers is NumNodes.
- Tick and Learn are not safe for concurrent invocation; do not call them from multiple goroutines.
- Learn is a no-op when LearningRate and BiasLearningRate are both zero.

## 10. Performance and Memory

- No allocations in Tick or Learn.
- OutputActivations() allocates a new slice each call; use OutputActivationsInto for allocation-free hot path.
- Edge ordering should favor cache locality; optional reindexing is part of the builder.
- Float32 is the default; float64 is out of scope unless explicitly added later.

## 11. Error Handling

NewEngine validates all topology invariants and returns descriptive errors:

- ErrInvalidTopology
- ErrLengthMismatch
- ErrOutOfRangeIndex

Tick and Learn return errors only on invalid inputs (nil allowed, wrong length not allowed).

## 12. Testing and Validation

Minimum test coverage:

- Invariant validation (bad offsets, out-of-range indices).
- Single-edge math correctness (2 nodes, 1 edge).
- Builder output correctness for layered and cylinder configs.
- Learning updates match the specified formula.

## 13. Observability

- Expose activations, predictions, and errors as read-only slices.
- Optional metrics: tick time, mean absolute error, max activation.
- Debug mode may assert invariants at low frequency (not in the hot loop).
