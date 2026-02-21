# Architecture: SCP — Topology-Agnostic Predictive Coding Engine

## 1. Intent

SCP is a recurrent predictive-coding system implemented as a graph. It replaces global backprop with local prediction-error minimization. The engine is topology-agnostic: layered, spatial (cylinder), and arbitrary graphs are all represented by the same flat data layout.

## 2. Core Model

Each node holds a state and predicts its neighbors. For node i:

```
P_i = B_i + sum( f(A_j) * W_ij )
E_i = A_i - P_i
A_i' = A_i - alpha * E_i
```

Where:

- A_i is the current activation.
- P_i is the prediction from incoming neighbors.
- E_i is the local prediction error.
- W_ij is the weight from source j to target i.
- B_i is a bias term.
- f(x) is a non-linear activation (ReLU or tanh).
- alpha is the inference learning rate.

## 3. Data Layout (SoA + CSR)

The engine is fully data-oriented. Nodes are stored in Struct-of-Arrays and edges are stored in CSR, indexed by target node for efficient prediction/error evaluation.

```go
// Types defined for single-precision math to double SIMD throughput.
type NodeIndex int32
type EdgeIndex int32

type EngineState struct {
  NumNodes int32
  NumEdges int32

  // NODE DATA (Aligned slices)
  Activations     []float32 // Current state (inference phase)
  NextActivations []float32 // Buffer for parallel writes
  Predictions     []float32 // Per-node prediction P_i
  Errors          []float32 // Per-node error E_i
  Biases          []float32 // Per-node bias B_i

  // EDGE DATA (CSR by target node)
  EdgeOffsets []EdgeIndex // Length: NumNodes + 1
  EdgeSources []NodeIndex // Length: NumEdges, source index for each edge
  Weights     []float32   // Length: NumEdges, weight W_ij
}
```

CSR invariant: for node i, incoming edges are in the range
`EdgeOffsets[i] : EdgeOffsets[i+1]`. The final offset equals `NumEdges`.

## 4. Tick Processing Pipeline

Each tick runs inference (weights fixed). Learning can be executed less frequently.

### Phase A: Prediction + Error (parallel by node)

```
sum = Biases[i]
for e in EdgeOffsets[i]..EdgeOffsets[i+1):
  j = EdgeSources[e]
  sum += f(Activations[j]) * Weights[e]
Predictions[i] = sum
Errors[i] = Activations[i] - Predictions[i]
```

### Phase B: State Update

```
NextActivations[i] = Activations[i] - alpha * Errors[i]
```

### Phase C: Boundary Clamp + Swap

- Input boundary nodes are clamped to external input values.
- Output boundary nodes can be clamped to targets during supervised training.
- Swap `Activations` and `NextActivations`.

## 5. Learning Pass (separate, slower loop)

After activations settle (multiple ticks), update weights locally:

```
Weights[e] += eta * Errors[i] * f(Activations[j])
Biases[i]  += eta_b * Errors[i]
```

Where eta and eta_b are learning rates. Learning can be disabled entirely for inference-only runs.

## 6. Topology Builder

The builder creates the flat CSR representation used by the engine.

- Layered graphs: nodes partitioned by layer, edges from higher layers to lower layers.
- Spatial cylinder: nodes laid out in (x, y, z), edges created by distance threshold. Optional re-indexing (Reverse Cuthill-McKee) improves locality.

Input/output boundary nodes are defined by index ranges or spatial criteria (for example, z <= z_min for inputs).

## 7. Architectural Considerations

- Memory bandwidth dominates; optimize edge ordering and cache locality.
- Edge list is immutable during ticks; no allocations in the hot loop.
- Parallelism is safe when each node writes only to its own slots.
- Numeric stability is sensitive to alpha/eta; clamps and value bounds are required for long runs.
