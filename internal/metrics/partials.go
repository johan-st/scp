package metrics

// TickPartials holds per-worker accumulators for one Tick (no locks; each worker writes its slot).
type TickPartials struct {
	SumErr2   []float64 // per worker
	SumDx2    []float64
	SumS      []float64
	NodeCount []int // per worker
}

// NewTickPartials allocates for nworkers.
func NewTickPartials(nworkers int) *TickPartials {
	return &TickPartials{
		SumErr2:   make([]float64, nworkers),
		SumDx2:    make([]float64, nworkers),
		SumS:      make([]float64, nworkers),
		NodeCount: make([]int, nworkers),
	}
}

// LearnPartials holds per-worker accumulators for one Learn.
type LearnPartials struct {
	SumWNorm2 []float64
	SumWUpd2  []float64
	EdgeCount []int
	DeadCount []int
	SatCount  []int
}

// NewLearnPartials allocates for nworkers.
func NewLearnPartials(nworkers int) *LearnPartials {
	return &LearnPartials{
		SumWNorm2: make([]float64, nworkers),
		SumWUpd2:  make([]float64, nworkers),
		EdgeCount: make([]int, nworkers),
		DeadCount: make([]int, nworkers),
		SatCount:  make([]int, nworkers),
	}
}

// ReduceTick sums TickPartials into E_total (0.5*sum err^2), and optionally per-layer E.
// LayerOffsets is nil or length numLayers+1 (layer boundaries in node indices).
func ReduceTick(p *TickPartials, layerOffsets []int32) (eTotal float64, eLayer []float64) {
	var sumErr2 float64
	for i := range p.SumErr2 {
		sumErr2 += p.SumErr2[i]
	}
	var n int
	for i := range p.NodeCount {
		n += p.NodeCount[i]
	}
	if n > 0 {
		eTotal = 0.5 * sumErr2 / float64(n)
	}
	if len(layerOffsets) < 2 {
		return eTotal, nil
	}
	// Per-layer requires node-to-worker mapping; for now we only do global E in reducer.
	// Per-layer E can be filled by caller from a separate pass or from partials if we store per-layer per worker.
	return eTotal, eLayer
}
