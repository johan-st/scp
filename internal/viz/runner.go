package viz

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"scp/engine"
	"scp/internal/metrics"
	"scp/store"
)

// Sample is one input/target pair for training.
type Sample struct {
	Input  []float32
	Target []float32
}

// sendMetrics sends to the metrics channel without blocking.
func sendMetrics(ch chan<- any, msg any) {
	if ch == nil {
		return
	}
	select {
	case ch <- msg:
	default:
		// drop if UI can't keep up
	}
}

// RunTrainViz runs the training loop and sends BatchMetrics each step (and SettleTrace when sampled).
// metricsCh: non-blocking send; use make(chan any, 256).
func RunTrainViz(eng *engine.Engine, samples []Sample, opts Opts, metricsCh chan<- any) {
	go func() {
		ticksPer := opts.Ticks
		learnEvery := opts.LearnEvery
		if learnEvery < 1 {
			learnEvery = 1
		}
		epochs := opts.Epochs
		if epochs < 1 {
			epochs = 1
		}
		dt := float64(eng.InferenceRate())
		totalTicks := 0
		var step int64

		for epoch := 0; epoch < epochs; epoch++ {
			for i, s := range samples {
				batchStart := time.Now()
				// E before settling (current error state)
				errv := eng.Errors()
				var eBefore float64
				for _, e := range errv {
					eBefore += float64(e) * float64(e)
				}
				eBefore = 0.5 * eBefore / float64(len(errv))

				settleStart := time.Now()
				usedIters := ticksPer
				for t := 0; t < ticksPer; t++ {
					if err := eng.Tick(s.Input, s.Target); err != nil {
						sendMetrics(metricsCh, doneMsg{})
						return
					}
				}
				settleMS := time.Since(settleStart).Seconds() * 1000
				errv = eng.Errors()
				var eAfter float64
				for _, e := range errv {
					eAfter += float64(e) * float64(e)
				}
				eAfter = 0.5 * eAfter / float64(len(errv))

				updateStart := time.Now()
				if opts.Magic {
					eng.ApplyMagicLR(float32(opts.BaseLearningRate), float32(opts.BaseBiasLearnRate))
				}
				if err := eng.Learn(); err != nil {
					sendMetrics(metricsCh, doneMsg{})
					return
				}
				updateMS := time.Since(updateStart).Seconds() * 1000
				batchMS := time.Since(batchStart).Seconds() * 1000

				totalTicks += ticksPer
				step++

				sendMetrics(metricsCh, &metrics.BatchMetrics{
					Step:         step,
					Phase:        "train",
					BatchMS:      batchMS,
					SettleMS:     settleMS,
					UpdateMS:     updateMS,
					DT:           dt,
					LR:           float64(eng.LearningRate()), // current rate (magic-adjusted if opts.Magic)
					MaxIters:     ticksPer,
					UsedIters:    usedIters,
					ETotalBefore: eBefore,
					ETotalAfter:  eAfter,
					ELayer:       nil, // filled when we have partials
				})

				if opts.CheckpointEveryTicks > 0 && totalTicks%opts.CheckpointEveryTicks == 0 {
					path := filepath.Join(opts.CheckpointDir, fmt.Sprintf("checkpoint_%d_ticks.bin", totalTicks))
					w, err := os.Create(path)
					if err == nil {
						_ = store.SaveCheckpoint(eng, opts.ActivationName, w)
						w.Close()
					}
				}
				if opts.CheckpointEvery > 0 && (i+1)%opts.CheckpointEvery == 0 {
					path := filepath.Join(opts.CheckpointDir, fmt.Sprintf("checkpoint_%d.bin", i+1))
					w, err := os.Create(path)
					if err == nil {
						_ = store.SaveCheckpoint(eng, opts.ActivationName, w)
						w.Close()
					}
				}
			}
			if opts.CheckpointEveryEpochs > 0 && (epoch+1)%opts.CheckpointEveryEpochs == 0 {
				path := filepath.Join(opts.CheckpointDir, fmt.Sprintf("checkpoint_epoch_%d.bin", epoch+1))
				w, err := os.Create(path)
				if err == nil {
					_ = store.SaveCheckpoint(eng, opts.ActivationName, w)
					w.Close()
				}
			}
		}
		if opts.SavePath != "" {
			w, err := os.Create(opts.SavePath)
			if err == nil {
				_ = store.SaveTopology(eng.Topology(), w)
				w.Close()
			}
		}
		sendMetrics(metricsCh, doneMsg{})
	}()
}

// RunInferViz runs the inference loop and sends one BatchMetrics after all ticks (and a SettleTrace for E over ticks).
func RunInferViz(eng *engine.Engine, input []float32, ticks int, opts Opts, metricsCh chan<- any) {
	go func() {
		dt := float64(eng.InferenceRate())
		batchStart := time.Now()
		eTrace := make([]float64, 0, ticks)
		for i := 0; i < ticks; i++ {
			if err := eng.Tick(input, nil); err != nil {
				sendMetrics(metricsCh, doneMsg{})
				return
			}
			errv := eng.Errors()
			var eAfter float64
			for _, e := range errv {
				eAfter += float64(e) * float64(e)
			}
			eAfter = 0.5 * eAfter / float64(len(errv))
			eTrace = append(eTrace, eAfter)
		}
		batchMS := time.Since(batchStart).Seconds() * 1000
		var eAfter float64
		if len(eTrace) > 0 {
			eAfter = eTrace[len(eTrace)-1]
		}
		sendMetrics(metricsCh, &metrics.BatchMetrics{
			Step:         1,
			Phase:        "infer",
			BatchMS:      batchMS,
			SettleMS:     batchMS,
			UpdateMS:     0,
			DT:           dt,
			LR:           0,
			MaxIters:     ticks,
			UsedIters:    ticks,
			ETotalBefore: 0,
			ETotalAfter:  eAfter,
			ELayer:       nil,
		})
		sendMetrics(metricsCh, &metrics.SettleTrace{Step: 1, E: eTrace})
		sendMetrics(metricsCh, doneMsg{})
	}()
}
