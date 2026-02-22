package viz

import (
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"scp/internal/metrics"
)

const (
	metricsChanSize = 256
	ringSize        = 128
	uiRefreshHz     = 10
	refreshInterval = 100 * time.Millisecond // 10 Hz
	alertsKeep      = 10
)

// Model holds state for the metrics dashboard TUI.
type Model struct {
	// Metrics bus: receive-only; trainer sends BatchMetrics/SettleTrace.
	metricsCh <-chan any

	// Ring buffers (last N steps)
	EHistory       []float64
	ItersHistory   []int
	BatchMSHistory []float64
	head           int
	len            int

	// Latest metrics (for header and table)
	Last *metrics.BatchMetrics
	// Last settling trace (sampled)
	Settle *metrics.SettleTrace
	// Recent alerts
	Alerts []metrics.Alert

	Done   bool
	styles *styles
}

type styles struct {
	title lipgloss.Style
	key   lipgloss.Style
	value lipgloss.Style
	table lipgloss.Style
	help  lipgloss.Style
	alert lipgloss.Style
}

func defaultStyles() *styles {
	return &styles{
		title: lipgloss.NewStyle().Bold(true),
		key:   lipgloss.NewStyle().Foreground(lipgloss.Color("241")),
		value: lipgloss.NewStyle(),
		table: lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).Padding(0, 1),
		help:  lipgloss.NewStyle().Foreground(lipgloss.Color("241")).MarginTop(1),
		alert: lipgloss.NewStyle().Foreground(lipgloss.Color("11")),
	}
}

// Opts configure the viz runner (training/inference params and metrics).
type Opts struct {
	Ticks       int
	LearnEvery  int
	Epochs      int
	LayerSizes  []int32
	LayerHidden []bool

	SampleEvery int // emit SettleTrace every N steps (0 = off)
	EarlyStop   bool
	Tau         float64
	Patience    int
	AdaptDt     bool
	AdaptLR     bool
	MinDt       float64
	MaxDt       float64
	LRuMax      float64

	CheckpointEvery       int
	CheckpointEveryTicks  int
	CheckpointEveryEpochs int
	CheckpointDir         string
	SavePath              string
	ActivationName        string

	Magic             bool    // adjust learning rate by global error
	BaseLearningRate  float64 // base eta when Magic is true
	BaseBiasLearnRate float64 // base eta_b when Magic is true
}

// NewModel returns a dashboard model that consumes from metricsCh.
func NewModel(metricsCh <-chan any) Model {
	return Model{
		metricsCh:      metricsCh,
		EHistory:       make([]float64, ringSize),
		ItersHistory:   make([]int, ringSize),
		BatchMSHistory: make([]float64, ringSize),
		Alerts:         make([]metrics.Alert, 0, alertsKeep),
		styles:         defaultStyles(),
	}
}

// pushRing appends to the ring buffer.
func (m *Model) pushRing(e float64, iters int, batchMS float64) {
	if ringSize == 0 {
		return
	}
	if m.len < ringSize {
		m.EHistory[m.len] = e
		m.ItersHistory[m.len] = iters
		m.BatchMSHistory[m.len] = batchMS
		m.len++
		return
	}
	m.EHistory[m.head] = e
	m.ItersHistory[m.head] = iters
	m.BatchMSHistory[m.head] = batchMS
	m.head = (m.head + 1) % ringSize
}

// drainMetrics reads all available messages from metricsCh and updates model.
func (m *Model) drainMetrics() {
	for {
		select {
		case v := <-m.metricsCh:
			switch msg := v.(type) {
			case *metrics.BatchMetrics:
				m.Last = msg
				m.pushRing(msg.ETotalAfter, msg.UsedIters, msg.BatchMS)
				for _, a := range msg.Alerts {
					m.Alerts = append(m.Alerts, a)
					if len(m.Alerts) > alertsKeep {
						m.Alerts = m.Alerts[1:]
					}
				}
			case *metrics.SettleTrace:
				m.Settle = msg
			case doneMsg:
				m.Done = true
			}
		default:
			return
		}
	}
}

// doneMsg signals that training/inference has finished.
type doneMsg struct{}

// Init starts the 10 Hz refresh timer.
func (m Model) Init() tea.Cmd {
	return tea.Tick(refreshInterval, func(t time.Time) tea.Msg {
		return tickMsg(t)
	})
}

type tickMsg time.Time
