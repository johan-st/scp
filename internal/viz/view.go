package viz

import (
	"fmt"
	"strconv"
	"strings"

	"scp/internal/metrics"

	"github.com/charmbracelet/lipgloss"
)

const sparkWidth = 24

// View implements tea.Model and renders the metrics dashboard.
func (m Model) View() string {
	var b strings.Builder
	s := m.styles

	b.WriteString(s.title.Render("scp viz — metrics") + "\n\n")

	if m.Last == nil {
		b.WriteString(s.key.Render("waiting for metrics..."))
		b.WriteString("\n\n")
		b.WriteString(s.help.Render("q: quit"))
		return b.String()
	}

	last := m.Last

	// 1) Header
	b.WriteString(s.key.Render("step: ") + s.value.Render(strconv.FormatInt(last.Step, 10)) + "  ")
	b.WriteString(s.key.Render("phase: ") + s.value.Render(last.Phase) + "  ")
	b.WriteString(s.key.Render("batch ms: ") + s.value.Render(fmt.Sprintf("%.1f", last.BatchMS)) + "  ")
	b.WriteString(s.key.Render("settle ms: ") + s.value.Render(fmt.Sprintf("%.1f", last.SettleMS)) + "  ")
	b.WriteString(s.key.Render("update ms: ") + s.value.Render(fmt.Sprintf("%.1f", last.UpdateMS)) + "\n")
	b.WriteString(s.key.Render("dt: ") + s.value.Render(fmt.Sprintf("%.4f", last.DT)) + "  ")
	b.WriteString(s.key.Render("LR: ") + s.value.Render(fmt.Sprintf("%.4f", last.LR)) + "  ")
	b.WriteString(s.key.Render("iters: ") + s.value.Render(fmt.Sprintf("%d/%d", last.UsedIters, last.MaxIters)) + "  ")
	b.WriteString(s.key.Render("E before: ") + s.value.Render(fmt.Sprintf("%.4f", last.ETotalBefore)) + "  ")
	b.WriteString(s.key.Render("E after: ") + s.value.Render(fmt.Sprintf("%.4f", last.ETotalAfter)) + "\n\n")

	// 2) Sparklines
	b.WriteString(s.key.Render("E after: ") + sparkline(m.EHistory, m.len, m.head) + "\n")
	b.WriteString(s.key.Render("used iters: ") + sparklineInt(m.ItersHistory, m.len, m.head) + "\n")
	b.WriteString(s.key.Render("batch ms: ") + sparkline(m.BatchMSHistory, m.len, m.head) + "\n\n")

	// 3) Per-layer table
	if len(last.ELayer) > 0 {
		b.WriteString(s.key.Render("per-layer:") + "\n")
		b.WriteString(layerTable(last))
		b.WriteString("\n")
	}

	// 4) Settling trace
	if m.Settle != nil && len(m.Settle.E) > 0 {
		b.WriteString(s.key.Render("settle E(t): ") + settlingPlot(m.Settle.E) + "\n\n")
	}

	// 5) Alerts
	if len(m.Alerts) > 0 {
		b.WriteString(s.key.Render("alerts:") + "\n")
		for _, a := range m.Alerts {
			b.WriteString(s.alert.Render(fmt.Sprintf("  [%d] %s — %s", a.Step, a.Action, a.Message)) + "\n")
		}
		b.WriteString("\n")
	}

	if m.Done {
		b.WriteString(s.key.Render(" [DONE] ") + "\n")
	}
	b.WriteString(s.help.Render("q: quit"))
	return b.String()
}

func sparkline(vals []float64, n, head int) string {
	if n == 0 {
		return "—"
	}
	width := sparkWidth
	if n < width {
		width = n
	}
	// Last 'width' indices: when n < cap we use 0..n-1; when full we use head..head+width-1 (mod len)
	idxAt := func(i int) int {
		if n < len(vals) {
			return n - width + i
		}
		return (head + i) % len(vals)
	}
	min, max := vals[idxAt(0)], vals[idxAt(0)]
	for i := 0; i < width; i++ {
		v := vals[idxAt(i)]
		if v < min {
			min = v
		}
		if v > max {
			max = v
		}
	}
	if max <= min {
		max = min + 1
	}
	chars := " .:-=+#"
	out := make([]byte, width)
	for i := 0; i < width; i++ {
		v := vals[idxAt(i)]
		j := int((v - min) / (max - min) * float64(len(chars)-1))
		if j < 0 {
			j = 0
		}
		if j >= len(chars) {
			j = len(chars) - 1
		}
		out[i] = chars[j]
	}
	return string(out)
}

func sparklineInt(vals []int, n, head int) string {
	if n == 0 {
		return "—"
	}
	f := make([]float64, len(vals))
	for i := range vals {
		f[i] = float64(vals[i])
	}
	return sparkline(f, n, head)
}

func layerTable(m *metrics.BatchMetrics) string {
	rows := []string{}
	cols := []string{"L", "E", "S", "dead", "sat", "|W|", "updRel"}
	if len(m.ELayer) == 0 {
		return ""
	}
	header := strings.Join(cols, " | ")
	rows = append(rows, header)
	rows = append(rows, strings.Repeat("-", len(header)))
	for i := 0; i < len(m.ELayer); i++ {
		e := fmt.Sprintf("%.3f", m.ELayer[i])
		s := "—"
		if i < len(m.StepLayer) {
			s = fmt.Sprintf("%.3f", m.StepLayer[i])
		}
		dead := "—"
		if i < len(m.FracDead) {
			dead = fmt.Sprintf("%.2f", m.FracDead[i])
		}
		sat := "—"
		if i < len(m.FracSat) {
			sat = fmt.Sprintf("%.2f", m.FracSat[i])
		}
		w := "—"
		if i < len(m.WNorm2) {
			w = fmt.Sprintf("%.3f", m.WNorm2[i])
		}
		u := "—"
		if i < len(m.WUpdRel) {
			u = fmt.Sprintf("%.3f", m.WUpdRel[i])
		}
		rows = append(rows, fmt.Sprintf("%d | %s | %s | %s | %s | %s | %s", i, e, s, dead, sat, w, u))
	}
	return lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).Padding(0, 1).Render(strings.Join(rows, "\n")) + "\n"
}

func settlingPlot(E []float64) string {
	if len(E) == 0 {
		return "—"
	}
	width := 30
	if len(E) < width {
		width = len(E)
	}
	min, max := E[0], E[0]
	for _, v := range E {
		if v < min {
			min = v
		}
		if v > max {
			max = v
		}
	}
	if max <= min {
		max = min + 1
	}
	chars := " .:-=+#"
	out := make([]byte, width)
	step := float64(len(E)-1) / float64(width)
	for i := 0; i < width; i++ {
		idx := int(float64(i) * step)
		if idx >= len(E) {
			idx = len(E) - 1
		}
		v := E[idx]
		j := int((v - min) / (max - min) * float64(len(chars)-1))
		if j < 0 {
			j = 0
		}
		if j >= len(chars) {
			j = len(chars) - 1
		}
		out[i] = chars[j]
	}
	return fmt.Sprintf("[%s] min=%.3f max=%.3f", string(out), min, max)
}
