package errors

import "errors"

var (
	ErrInvalidTopology  = errors.New("invalid topology")
	ErrLengthMismatch   = errors.New("length mismatch")
	ErrOutOfRangeIndex  = errors.New("out of range index")
	ErrInvalidConfig    = errors.New("invalid engine config")
)
