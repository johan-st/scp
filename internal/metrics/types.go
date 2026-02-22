package metrics

// Alert is emitted when a controller takes an automatic action.
type Alert struct {
	Step    int64
	Message string
	Action  string // e.g. "dt*=0.5", "LR*=0.5", "early stop"
}

// BatchMetrics is emitted once per batch/step.
type BatchMetrics struct {
	Step     int64
	Phase    string // "train" | "infer"
	BatchMS  float64
	SettleMS float64
	UpdateMS float64

	DT        float64 // inference rate (alpha)
	Damping   float64
	LR        float64
	MaxIters  int
	UsedIters int // actual iters used (after early stop)

	ETotalBefore float64
	ETotalAfter  float64

	// Per-layer aggregates (length = numLayers).
	ELayer    []float64 // E after settle
	StepLayer []float64 // S_l at end
	WNorm2    []float64
	WUpdRel   []float64 // ||dW||/||W||
	FracDead  []float64
	FracSat   []float64

	Alerts []Alert
}

// SettleTrace is emitted occasionally (sampled).
type SettleTrace struct {
	Step int64
	E    []float64 // E_total(t), len = UsedIters+1
}
