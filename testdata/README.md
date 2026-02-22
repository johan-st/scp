# Testdata

**Workflow:** clone → `go run ./cmd/genfixtures` → `go test ./...` (runs tests and benchmarks).

`genfixtures` creates all topology fixtures under `testdata/.genfixtures/` plus `testdata/digits_784_10.topo` for the digit perceptron (28×28 MNIST). No image or training data is generated; digit data comes from the MNIST set only.

## Prepping MNIST data

1. Get [myleott/mnist_png](https://github.com/myleott/mnist_png) (MNIST as PNGs). Download and unpack so you have:

- `.mnist_png/training/` — training images
- `.mnist_png/testing/` — test images

1. Layout must be:

- `.mnist_png/training/<label>/<id>.png` (e.g. `.mnist_png/training/7/42.png`)
- `.mnist_png/testing/<label>/<id>.png`
  Labels are 0–9. Images must be 28×28.

No conversion step: you can run directly against these directories.

## Digit perceptron (28×28 → 0–9)

784 input nodes (28×28), 10 output nodes. Digit tests and benchmarks load from `.mnist_png/training/` and skip if not present.

### Train (directly on images)

Point `-data` at the **training** directory; the loader reads PNGs from `<dir>/<0-9>/*.png`:

```bash
go run ./cmd/genfixtures   # once: creates testdata/digits_784_10.topo and testdata/digits_layered.topo
# Single-layer perceptron (784→10):
scp train -progress -model testdata/digits_784_10.topo -data testdata/.mnist_png/training -save testdata/digits_trained.topo -learning-rate 0.01 -ticks 10
# Layered (784→392→196→98→10); for better accuracy use more ticks, learn once per sample, magic LR, LR decay, more epochs:
scp train -progress -model testdata/digits_layered.topo -data testdata/.mnist_png/training -save testdata/digits_layered_trained.topo -learning-rate 0.002 -bias-learning-rate 0.002 -ticks 20 -learn-every 20 -lr-decay 0.92 -magic -epochs 10
# For highest accuracy (aiming 95%+): two-phase (equilibrium propagation) training. Use same -ticks at eval.
scp train -progress -model testdata/digits_784_10.topo -data testdata/.mnist_png/training -save testdata/digits_784_10_ep.topo -epochs 20 -ticks 20 -two-phase -learning-rate 0.01 -bias-learning-rate 0.01 -lr-decay 0.95 -magic
```

Use `-max-samples N` for a quick smoke test (e.g. `-max-samples 500`). For **two-phase** mode, inference uses the same number of ticks as each phase (e.g. `-ticks 20` when training with `-ticks 20`). You can also pass a **binary** training file (same format as `cmd/scp/data.go`) if you already have one.

### Infer

Run inference with a trained topology. **-input** can be:

- **Path to an image (PNG or JPEG)** — converted to grayscale and flattened to a single slice of numbers (row by row). The image must have exactly as many pixels as the model has input nodes (e.g. 784 for the digit topology); otherwise inference fails:
  ```bash
  scp infer -progress -model testdata/digits_trained.topo -input testdata/.mnist_png/testing/7/6666.png -out activations.csv -ticks 10
  ```
- **Path to a text file** — one line of comma-separated floats (length must match model input count).
- **Inline** — comma-separated values as a single argument.

The output CSV has one value per node; for the digit model the **last 10** are the class scores (argmax = predicted digit 0–9). `-activation` must match training (default `relu`).

### Eval (test set accuracy)

Run inference on the full test directory and report accuracy:

```bash
scp eval -model testdata/digits_layered_trained.topo -data testdata/.mnist_png/testing -ticks 10 -progress
```

### Viz (metrics dashboard)

Training and inference can be run with a **live TUI dashboard** that shows metrics over a non-blocking bus (no slowdown of the training loop). Same inputs as `train` and `infer`; the UI refreshes at 10 Hz.

**Viz train** — same flags as `train` (model, data, ticks, learn-every, checkpoint/save, etc.):

```bash
go run ./cmd/genfixtures
scp viz train -model testdata/digits_784_10.topo -data testdata/.mnist_png/training -save testdata/digits_trained.topo -ticks 10 -epochs 1
```

**Viz infer** — same flags as `infer` (model, input, out, ticks):

```bash
scp viz infer -model testdata/digits_trained.topo -input testdata/.mnist_png/testing/7/6666.png -out activations.csv -ticks 10
```

**Dashboard:** header (step, phase, batch/settle/update ms, dt, LR, iters, E before/after), sparklines for E after / used iters / batch ms, optional per-layer table and settling trace when available, and an alerts log. Press **q** to quit. After viz infer, the output CSV is written when you quit.

### Benchmarks

```bash
go test ./engine -bench=. -benchmem
```

Includes `BenchmarkTrain_Digits` and `BenchmarkInfer_Digits` (both load from `.mnist_png/training/` and skip if absent).
