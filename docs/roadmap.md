# Roadmap

Phases 1 to 3 deliver the Go engine and topology builder. Phase 4 is optional.

## Phase 0 - Docs and spec

- Architecture and spec are the source of truth.
- Validate terminology and invariants before coding.

## Phase 1 - Core engine (Go, TDD)

- Full engine: CSR layout, double buffering, inference tick, input clamping.
- Unit tests from minimal graphs (2 nodes, 1 edge) upward.
- Engine is topology-agnostic; no builder yet.

## Phase 2 - Topology builder

- Build graphs that populate the engine CSR:
  1. Layered: partition indices by layer, edges from higher layers to lower.
  2. Spatial cylinder: 3D cylinder (N nodes, radius R, length L), connect by distance threshold, optional RCM for locality.
- Builder outputs the same flat node and edge representation the engine consumes.

## Phase 3 - Throughput and learning (Go)

- Parallel tick (chunk nodes across goroutines).
- Output clamping and weight-update learning pass.
- Engine plus builder is the full PC stack.

## Phase 4 - Optional Mojo port

Only if the project proves viable and performance demands it. Same data layout and algorithm, Mojo for SIMD/vectorization and parallelize. Bandwidth remains the bottleneck; RCM/cache-aware chunking applies.
