package engine

import "scp/errors"

// ValidateTopology checks Topology invariants. Exported for builders.
func ValidateTopology(t Topology) error {
	return validateTopology(t)
}

func validateTopology(t Topology) error {
	if int32(len(t.EdgeOffsets)) != t.NumNodes+1 {
		return errors.ErrLengthMismatch
	}
	if int32(len(t.EdgeSources)) != t.NumEdges {
		return errors.ErrLengthMismatch
	}
	if int32(len(t.Weights)) != t.NumEdges {
		return errors.ErrLengthMismatch
	}
	if int32(len(t.Biases)) != t.NumNodes {
		return errors.ErrLengthMismatch
	}
	var prev EdgeIndex
	for i, off := range t.EdgeOffsets {
		if i == 0 {
			prev = off
			continue
		}
		if off < prev {
			return errors.ErrInvalidTopology
		}
		prev = off
	}
	if t.NumNodes > 0 && t.EdgeOffsets[t.NumNodes] != EdgeIndex(t.NumEdges) {
		return errors.ErrInvalidTopology
	}
	for _, src := range t.EdgeSources {
		if src < 0 || src >= NodeIndex(t.NumNodes) {
			return errors.ErrOutOfRangeIndex
		}
	}
	return nil
}
