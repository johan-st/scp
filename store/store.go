package store

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"scp/engine"
	scperrors "scp/errors"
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
const formatVersionWithOutputLabels byte = 2

// Version compatibility: LoadTopology accepts formatVersion (1) and formatVersionWithOutputLabels (2).
// SaveTopology writes v1 unless OutputLabels are present, in which case it writes v2.

// SaveTopology writes a binary topology file. Format: magic, version, NumNodes, NumEdges,
// EdgeOffsets, EdgeSources, Weights, Biases, InputNodes, OutputNodes [, OutputLabels in v2].
func SaveTopology(t engine.Topology, w io.Writer) error {
	if err := engine.ValidateTopology(t); err != nil {
		return fmt.Errorf("topology: %w", err)
	}
	order := binary.LittleEndian
	ver := formatVersion
	if len(t.OutputLabels) == len(t.OutputNodes) && len(t.OutputNodes) > 0 {
		ver = formatVersionWithOutputLabels
	}
	if _, err := w.Write([]byte(magic)); err != nil {
		return err
	}
	if _, err := w.Write([]byte{ver}); err != nil {
		return err
	}
	if err := binary.Write(w, order, &t.NumNodes); err != nil {
		return err
	}
	if err := binary.Write(w, order, &t.NumEdges); err != nil {
		return err
	}
	// EdgeOffsets: NumNodes+1 int32s (batch)
	offs := make([]int32, len(t.EdgeOffsets))
	for i, v := range t.EdgeOffsets {
		offs[i] = int32(v)
	}
	if err := binary.Write(w, order, offs); err != nil {
		return err
	}
	// EdgeSources: NumEdges int32s (batch)
	srcs := make([]int32, len(t.EdgeSources))
	for i, v := range t.EdgeSources {
		srcs[i] = int32(v)
	}
	if err := binary.Write(w, order, srcs); err != nil {
		return err
	}
	// Weights, Biases
	if err := binary.Write(w, order, t.Weights); err != nil {
		return err
	}
	if err := binary.Write(w, order, t.Biases); err != nil {
		return err
	}
	// InputNodes, OutputNodes: length then indices (batch)
	nIn := int32(len(t.InputNodes))
	if err := binary.Write(w, order, &nIn); err != nil {
		return err
	}
	inIdx := make([]int32, nIn)
	for i, idx := range t.InputNodes {
		inIdx[i] = int32(idx)
	}
	if err := binary.Write(w, order, inIdx); err != nil {
		return err
	}
	nOut := int32(len(t.OutputNodes))
	if err := binary.Write(w, order, &nOut); err != nil {
		return err
	}
	outIdx := make([]int32, len(t.OutputNodes))
	for i, idx := range t.OutputNodes {
		outIdx[i] = int32(idx)
	}
	if err := binary.Write(w, order, outIdx); err != nil {
		return err
	}
	if ver == formatVersionWithOutputLabels {
		for _, s := range t.OutputLabels {
			b := []byte(s)
			n := int32(len(b))
			if err := binary.Write(w, order, &n); err != nil {
				return err
			}
			if _, err := w.Write(b); err != nil {
				return err
			}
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
	if ver[0] != formatVersion && ver[0] != formatVersionWithOutputLabels {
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
	const maxNodes, maxEdges = 1 << 24, 1 << 28
	if t.NumNodes > maxNodes || t.NumEdges > maxEdges {
		return t, fmt.Errorf("NumNodes=%d or NumEdges=%d exceeds sanity limit (max %d nodes, %d edges)", t.NumNodes, t.NumEdges, maxNodes, maxEdges)
	}

	n := t.NumNodes
	e := t.NumEdges
	offs := make([]int32, n+1)
	if err := binary.Read(r, order, offs); err != nil {
		return t, fmt.Errorf("read EdgeOffsets: %w", err)
	}
	t.EdgeOffsets = make([]engine.EdgeIndex, n+1)
	for i, v := range offs {
		t.EdgeOffsets[i] = engine.EdgeIndex(v)
	}
	srcs := make([]int32, e)
	if err := binary.Read(r, order, srcs); err != nil {
		return t, fmt.Errorf("read EdgeSources: %w", err)
	}
	t.EdgeSources = make([]engine.NodeIndex, e)
	for i, v := range srcs {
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
	inIdx := make([]int32, nIn)
	if err := binary.Read(r, order, inIdx); err != nil {
		return t, fmt.Errorf("read InputNodes: %w", err)
	}
	t.InputNodes = make([]engine.NodeIndex, nIn)
	for i, v := range inIdx {
		t.InputNodes[i] = engine.NodeIndex(v)
	}
	if err := binary.Read(r, order, &nOut); err != nil {
		return t, fmt.Errorf("read OutputNodes len: %w", err)
	}
	outIdx := make([]int32, nOut)
	if err := binary.Read(r, order, outIdx); err != nil {
		return t, fmt.Errorf("read OutputNodes: %w", err)
	}
	t.OutputNodes = make([]engine.NodeIndex, nOut)
	for i, v := range outIdx {
		t.OutputNodes[i] = engine.NodeIndex(v)
	}
	if ver[0] == formatVersionWithOutputLabels {
		t.OutputLabels = make([]string, nOut)
		for i := int32(0); i < nOut; i++ {
			var strLen int32
			if err := binary.Read(r, order, &strLen); err != nil {
				return t, fmt.Errorf("read OutputLabels[%d] len: %w", i, err)
			}
			if strLen < 0 || strLen > 1<<20 {
				return t, fmt.Errorf("invalid OutputLabels[%d] length %d", i, strLen)
			}
			b := make([]byte, strLen)
			if _, err := io.ReadFull(r, b); err != nil {
				return t, fmt.Errorf("read OutputLabels[%d]: %w", i, err)
			}
			t.OutputLabels[i] = string(b)
		}
	}

	if err := engine.ValidateTopology(t); err != nil {
		// Preserve sentinels for programmatic handling (errors.Is).
		return t, fmt.Errorf("validate: %w", err)
	}
	return t, nil
}

// IsValidationError returns true if err is or wraps ErrInvalidTopology, ErrLengthMismatch, or ErrOutOfRangeIndex from load/validate.
func IsValidationError(err error) bool {
	return err != nil && (errors.Is(err, scperrors.ErrInvalidTopology) || errors.Is(err, scperrors.ErrLengthMismatch) || errors.Is(err, scperrors.ErrOutOfRangeIndex))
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
