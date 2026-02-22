package main

import (
	"fmt"
	"sort"
	"strconv"
	"time"

	"scp/engine"
)

// ProgressInterval is the minimum time between progress prints (train/infer).
var ProgressInterval = 2 * time.Second

// ShouldPrintProgress returns true if interval has passed since last.
func ShouldPrintProgress(last time.Time) bool {
	return time.Since(last) >= ProgressInterval
}

// TopOutputEntry is one output in descending order of activation.
type TopOutputEntry struct {
	Label string
	Index int
	Value float32
}

// TopOutputLabels returns the top k output nodes by activation (descending).
// If topo.OutputLabels is set, Label is the label; otherwise Label is the decimal index.
func TopOutputLabels(topo engine.Topology, act []float32, k int) []TopOutputEntry {
	out := topo.OutputNodes
	if len(out) == 0 {
		return nil
	}
	type pair struct {
		idx   int
		value float32
	}
	pairs := make([]pair, len(out))
	for i, nodeIdx := range out {
		pairs[i] = pair{idx: i, value: act[nodeIdx]}
	}
	sort.Slice(pairs, func(i, j int) bool { return pairs[i].value > pairs[j].value })
	if k <= 0 || k > len(pairs) {
		k = len(pairs)
	}
	if k > 3 {
		k = 3
	}
	result := make([]TopOutputEntry, 0, k)
	labels := topo.OutputLabels
	for i := 0; i < k; i++ {
		p := pairs[i]
		label := ""
		if p.idx < len(labels) {
			label = labels[p.idx]
		}
		if label == "" {
			label = strconv.Itoa(p.idx)
		}
		result = append(result, TopOutputEntry{Label: label, Index: p.idx, Value: p.value})
	}
	return result
}

// FormatTopOutputs returns a "top: label (val), ..." string or "no output nodes".
func FormatTopOutputs(topo engine.Topology, act []float32) string {
	top := TopOutputLabels(topo, act, 3)
	if len(top) == 0 {
		return "no output nodes"
	}
	s := "top:"
	for _, e := range top {
		s += fmt.Sprintf(" %s (%.2f),", e.Label, e.Value)
	}
	return s[:len(s)-1] // drop trailing comma
}
