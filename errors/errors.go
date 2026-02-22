// Package errors defines sentinel errors used by engine, store, and topology.
// Use errors.Is(err, errors.ErrX) to match. Returned from: engine (ValidateTopology, NewEngine, Tick, SetActivations),
// store (validation in LoadTopology), topology (BuildLayered, BuildCylinder, ApplyRCM, InitWeights).
package errors

import "errors"

var (
	ErrInvalidTopology = errors.New("invalid topology")
	ErrLengthMismatch  = errors.New("length mismatch")
	ErrOutOfRangeIndex = errors.New("out of range index")
	ErrInvalidConfig   = errors.New("invalid engine config")
)
