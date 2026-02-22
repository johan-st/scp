package engine

import (
	"fmt"
	"math"

	"scp/errors"
)

func isFinite32(f float32) bool {
	x := float64(f)
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// ValidateTopology checks Topology invariants. Exported for builders.
func ValidateTopology(t Topology) error {
	return validateTopology(t)
}

// ValidationFailureReason returns a short description of the first invariant that fails, or "" if valid.
// For debugging; use ValidateTopology for normal checks.
func ValidationFailureReason(t Topology) string {
	if t.NumNodes < 0 || t.NumEdges < 0 {
		return "NumNodes or NumEdges negative"
	}
	if int32(len(t.EdgeOffsets)) != t.NumNodes+1 {
		return "EdgeOffsets length != NumNodes+1"
	}
	if int32(len(t.EdgeSources)) != t.NumEdges {
		return "EdgeSources length != NumEdges"
	}
	if int32(len(t.Weights)) != t.NumEdges {
		return "Weights length != NumEdges"
	}
	if int32(len(t.Biases)) != t.NumNodes {
		return "Biases length != NumNodes"
	}
	if len(t.EdgeOffsets) > 0 && t.EdgeOffsets[0] != 0 {
		return "EdgeOffsets[0] != 0"
	}
	var prev EdgeIndex
	for i, off := range t.EdgeOffsets {
		if i > 0 && off < prev {
			return "EdgeOffsets not monotonic"
		}
		prev = off
	}
	if t.NumNodes > 0 && t.EdgeOffsets[t.NumNodes] != EdgeIndex(t.NumEdges) {
		return "EdgeOffsets[NumNodes] != NumEdges"
	}
	for _, src := range t.EdgeSources {
		if src < 0 || src >= NodeIndex(t.NumNodes) {
			return "EdgeSources entry out of range [0, NumNodes)"
		}
	}
	for _, n := range t.InputNodes {
		if n < 0 || n >= NodeIndex(t.NumNodes) {
			return "InputNodes entry out of range"
		}
	}
	for _, n := range t.OutputNodes {
		if n < 0 || n >= NodeIndex(t.NumNodes) {
			return "OutputNodes entry out of range"
		}
	}
	if n := len(t.OutputLabels); n != 0 && n != len(t.OutputNodes) {
		return "OutputLabels length != len(OutputNodes)"
	}
	for i, w := range t.Weights {
		if !isFinite32(w) {
			return fmt.Sprintf("Weights[%d] is not finite", i)
		}
	}
	for i, b := range t.Biases {
		if !isFinite32(b) {
			return fmt.Sprintf("Biases[%d] is not finite", i)
		}
	}
	return ""
}

func validateTopology(t Topology) error {
	if t.NumNodes < 0 || t.NumEdges < 0 {
		return errors.ErrInvalidTopology
	}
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
	if len(t.EdgeOffsets) > 0 && t.EdgeOffsets[0] != 0 {
		return errors.ErrInvalidTopology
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
	for _, n := range t.InputNodes {
		if n < 0 || n >= NodeIndex(t.NumNodes) {
			return errors.ErrOutOfRangeIndex
		}
	}
	for _, n := range t.OutputNodes {
		if n < 0 || n >= NodeIndex(t.NumNodes) {
			return errors.ErrOutOfRangeIndex
		}
	}
	if n := len(t.OutputLabels); n != 0 && n != len(t.OutputNodes) {
		return errors.ErrInvalidTopology
	}
	for _, w := range t.Weights {
		if !isFinite32(w) {
			return errors.ErrInvalidTopology
		}
	}
	for _, b := range t.Biases {
		if !isFinite32(b) {
			return errors.ErrInvalidTopology
		}
	}
	return nil
}
