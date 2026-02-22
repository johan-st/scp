# SCP — Stochastic Convergence Protocol

A data-oriented predictive coding engine and topology builder for arbitrary graphs. The engine is topology-agnostic: behavior is defined entirely by the graph you build (layered, spatial cylinder, or arbitrary).

Core properties:

- Flat arrays (SoA) + CSR adjacency
- Double-buffered activations, single tick loop
- Local prediction-error minimization with a separate learning pass
- Float32-first for throughput

Status: design/spec complete, implementation pending (Go). A Mojo port remains a future optimization path if the Go engine proves viable.

**MNIST:** For digit training (28×28 perceptron), use `.mnist_png/training/` and `.mnist_png/testing/` (gitignored). Source: [myleott/mnist_png](https://github.com/myleott/mnist_png) (layout `training/<label>/<id>.png`, `testing/<label>/<id>.png`). Raw IDX: [cvdfoundation/mnist](https://github.com/cvdfoundation/mnist). Original: [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist).

Docs:

- `docs/architecture.md` - architecture and algorithm
- `docs/roadmap.md` - delivery phases
- `docs/references.md` - research sources
- `SPEC.md` - normative specification (source of truth)
