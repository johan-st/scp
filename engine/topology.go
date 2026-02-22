package engine

type NodeIndex int32
type EdgeIndex int32

// Topology holds the graph structure: CSR by target node.
// Invariants: EdgeOffsets len == NumNodes+1, monotonic, EdgeOffsets[NumNodes]==NumEdges;
// EdgeSources len == NumEdges, each in [0, NumNodes); Weights len == NumEdges; Biases len == NumNodes.
type Topology struct {
	NumNodes    int32
	NumEdges    int32
	EdgeOffsets []EdgeIndex // length NumNodes + 1
	EdgeSources []NodeIndex // length NumEdges
	Weights     []float32   // length NumEdges
	Biases      []float32   // length NumNodes

	InputNodes   []NodeIndex // optional, may be empty
	OutputNodes  []NodeIndex // optional, may be empty
	OutputLabels []string    // optional; if set, len must equal len(OutputNodes); order matches OutputNodes
}
