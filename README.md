# SCP — Stochastic Convergence Protocol

A data-oriented predictive coding engine and topology builder for arbitrary graphs. The engine is topology-agnostic: behavior is defined entirely by the graph you build (layered, spatial cylinder, or arbitrary).

Core properties:

- Flat arrays (SoA) + CSR adjacency
- Double-buffered activations, single tick loop
- Local prediction-error minimization with a separate learning pass
- Float32-first for throughput

Status: design/spec complete, implementation pending (Go). A Mojo port remains a future optimization path if the Go engine proves viable.

Docs:

- `docs/architecture.md` - architecture and algorithm
- `docs/roadmap.md` - delivery phases
- `docs/references.md` - research sources
- `SPEC.md` - normative specification (source of truth)
