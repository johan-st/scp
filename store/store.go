package store

import (
	"encoding/binary"
	"fmt"
	"io"

	"scp/engine"
)

// Checkpoint holds a saved engine state: topology (with weights), config snapshot, and activations.
// Caller builds an engine with NewEngine(c.Topology, cfg) and SetActivations(c.Activations).
type Checkpoint struct {
	Topology         engine.Topology
	InferenceRate    float32
	LearningRate     float32
	BiasLearningRate float32
	ActivationName   string
	Activations      []float32
}

const magic = "PCT1"
const formatVersion byte = 1

// SaveTopology writes a binary topology file. Format: magic, version, NumNodes, NumEdges,
// EdgeOffsets, EdgeSources, Weights, Biases, InputNodes, OutputNodes.
func SaveTopology(t engine.Topology, w io.Writer) error {
	order := binary.LittleEndian
	if _, err := w.Write([]byte(magic)); err != nil {
		return err
	}
	if _, err := w.Write([]byte{formatVersion}); err != nil {
		return err
	}
	if err := binary.Write(w, order, &t.NumNodes); err != nil {
		return err
	}
	if err := binary.Write(w, order, &t.NumEdges); err != nil {
		return err
	}
	// EdgeOffsets: NumNodes+1 int32s
	for i := int32(0); i <= t.NumNodes; i++ {
		v := int32(t.EdgeOffsets[i])
		if err := binary.Write(w, order, &v); err != nil {
			return err
		}
	}
	// EdgeSources: NumEdges int32s
	for i := int32(0); i < t.NumEdges; i++ {
		v := int32(t.EdgeSources[i])
		if err := binary.Write(w, order, &v); err != nil {
			return err
		}
	}
	// Weights, Biases
	if err := binary.Write(w, order, t.Weights); err != nil {
		return err
	}
	if err := binary.Write(w, order, t.Biases); err != nil {
		return err
	}
	// InputNodes, OutputNodes: length then indices
	nIn := int32(len(t.InputNodes))
	if err := binary.Write(w, order, &nIn); err != nil {
		return err
	}
	for _, idx := range t.InputNodes {
		v := int32(idx)
		if err := binary.Write(w, order, &v); err != nil {
			return err
		}
	}
	nOut := int32(len(t.OutputNodes))
	if err := binary.Write(w, order, &nOut); err != nil {
		return err
	}
	for _, idx := range t.OutputNodes {
		v := int32(idx)
		if err := binary.Write(w, order, &v); err != nil {
			return err
		}
	}
	return nil
}

// LoadTopology reads a binary topology file and validates it.
func LoadTopology(r io.Reader) (engine.Topology, error) {
	var t engine.Topology
	order := binary.LittleEndian

	buf := make([]byte, 4)
	if _, err := io.ReadFull(r, buf); err != nil {
		return t, fmt.Errorf("read magic: %w", err)
	}
	if string(buf) != magic {
		return t, fmt.Errorf("invalid magic %q", buf)
	}
	ver := make([]byte, 1)
	if _, err := io.ReadFull(r, ver); err != nil {
		return t, fmt.Errorf("read version: %w", err)
	}
	if ver[0] != formatVersion {
		return t, fmt.Errorf("unsupported version %d", ver[0])
	}

	if err := binary.Read(r, order, &t.NumNodes); err != nil {
		return t, fmt.Errorf("read NumNodes: %w", err)
	}
	if err := binary.Read(r, order, &t.NumEdges); err != nil {
		return t, fmt.Errorf("read NumEdges: %w", err)
	}
	if t.NumNodes < 0 || t.NumEdges < 0 {
		return t, fmt.Errorf("invalid NumNodes=%d or NumEdges=%d", t.NumNodes, t.NumEdges)
	}

	n := t.NumNodes
	e := t.NumEdges
	t.EdgeOffsets = make([]engine.EdgeIndex, n+1)
	for i := int32(0); i <= n; i++ {
		var v int32
		if err := binary.Read(r, order, &v); err != nil {
			return t, fmt.Errorf("read EdgeOffsets: %w", err)
		}
		t.EdgeOffsets[i] = engine.EdgeIndex(v)
	}
	t.EdgeSources = make([]engine.NodeIndex, e)
	for i := int32(0); i < e; i++ {
		var v int32
		if err := binary.Read(r, order, &v); err != nil {
			return t, fmt.Errorf("read EdgeSources: %w", err)
		}
		t.EdgeSources[i] = engine.NodeIndex(v)
	}
	t.Weights = make([]float32, e)
	if err := binary.Read(r, order, t.Weights); err != nil {
		return t, fmt.Errorf("read Weights: %w", err)
	}
	t.Biases = make([]float32, n)
	if err := binary.Read(r, order, t.Biases); err != nil {
		return t, fmt.Errorf("read Biases: %w", err)
	}

	var nIn, nOut int32
	if err := binary.Read(r, order, &nIn); err != nil {
		return t, fmt.Errorf("read InputNodes len: %w", err)
	}
	t.InputNodes = make([]engine.NodeIndex, nIn)
	for i := int32(0); i < nIn; i++ {
		var v int32
		if err := binary.Read(r, order, &v); err != nil {
			return t, fmt.Errorf("read InputNodes: %w", err)
		}
		t.InputNodes[i] = engine.NodeIndex(v)
	}
	if err := binary.Read(r, order, &nOut); err != nil {
		return t, fmt.Errorf("read OutputNodes len: %w", err)
	}
	t.OutputNodes = make([]engine.NodeIndex, nOut)
	for i := int32(0); i < nOut; i++ {
		var v int32
		if err := binary.Read(r, order, &v); err != nil {
			return t, fmt.Errorf("read OutputNodes: %w", err)
		}
		t.OutputNodes[i] = engine.NodeIndex(v)
	}

	if err := engine.ValidateTopology(t); err != nil {
		return t, fmt.Errorf("validate: %w", err)
	}
	return t, nil
}

// SaveCheckpoint writes topology, config snapshot, and activations. activationName is e.g. "relu" or "tanh".
func SaveCheckpoint(e *engine.Engine, activationName string, w io.Writer) error {
	if err := SaveTopology(e.Topology(), w); err != nil {
		return err
	}
	order := binary.LittleEndian
	infRate := e.InferenceRate()
	if err := binary.Write(w, order, &infRate); err != nil {
		return err
	}
	lr := e.LearningRate()
	if err := binary.Write(w, order, &lr); err != nil {
		return err
	}
	blr := e.BiasLearningRate()
	if err := binary.Write(w, order, &blr); err != nil {
		return err
	}
	nameBytes := []byte(activationName)
	nameLen := int32(len(nameBytes))
	if err := binary.Write(w, order, &nameLen); err != nil {
		return err
	}
	if _, err := w.Write(nameBytes); err != nil {
		return err
	}
	act := e.Activations()
	if err := binary.Write(w, order, act); err != nil {
		return err
	}
	return nil
}

// LoadCheckpoint reads a checkpoint. Caller must build engine from c.Topology and c.ActivationName, then SetActivations(c.Activations).
func LoadCheckpoint(r io.Reader) (*Checkpoint, error) {
	t, err := LoadTopology(r)
	if err != nil {
		return nil, err
	}
	order := binary.LittleEndian
	var infRate, lr, blr float32
	if err := binary.Read(r, order, &infRate); err != nil {
		return nil, fmt.Errorf("read inference rate: %w", err)
	}
	if err := binary.Read(r, order, &lr); err != nil {
		return nil, fmt.Errorf("read learning rate: %w", err)
	}
	if err := binary.Read(r, order, &blr); err != nil {
		return nil, fmt.Errorf("read bias learning rate: %w", err)
	}
	var nameLen int32
	if err := binary.Read(r, order, &nameLen); err != nil {
		return nil, fmt.Errorf("read activation name length: %w", err)
	}
	if nameLen < 0 || nameLen > 1<<10 {
		return nil, fmt.Errorf("invalid activation name length %d", nameLen)
	}
	nameBytes := make([]byte, nameLen)
	if _, err := io.ReadFull(r, nameBytes); err != nil {
		return nil, fmt.Errorf("read activation name: %w", err)
	}
	activations := make([]float32, t.NumNodes)
	if err := binary.Read(r, order, activations); err != nil {
		return nil, fmt.Errorf("read activations: %w", err)
	}
	return &Checkpoint{
		Topology:         t,
		InferenceRate:    infRate,
		LearningRate:     lr,
		BiasLearningRate: blr,
		ActivationName:   string(nameBytes),
		Activations:      activations,
	}, nil
}
