# Testdata

**Workflow:** clone → `go run ./cmd/genfixtures` → `go test ./...` (runs tests and benchmarks).

`genfixtures` creates all topology fixtures under `testdata/genfixtures/` plus `testdata/digits_784_10.topo` for the digit perceptron (28×28 MNIST). No image or training data is generated; digit data comes from the MNIST set only.

## Prepping MNIST data

1. Get [myleott/mnist_png](https://github.com/myleott/mnist_png) (MNIST as PNGs). Download and unpack so you have:

- `mnist_png/training/` — training images
- `mnist_png/testing/` — test images

2. Layout must be:

- `mnist_png/training/<label>/<id>.png` (e.g. `mnist_png/training/7/42.png`)
- `mnist_png/testing/<label>/<id>.png`
  Labels are 0–9. Images must be 28×28.

No conversion step: you can run directly against these directories.

## Digit perceptron (28×28 → 0–9)

784 input nodes (28×28), 10 output nodes. Digit tests and benchmarks load from `mnist_png/training/` and skip if not present.

### Train (directly on images)

Point `-data` at the **training** directory; the loader reads PNGs from `<dir>/<0-9>/*.png`:

```bash
go run ./cmd/genfixtures   # once: creates testdata/digits_784_10.topo
scp train -model testdata/digits_784_10.topo -data testdata/mnist_png/training -save testdata/digits_trained.topo -learning-rate 0.01 -ticks 10
```

You can also pass a **binary** training file (same format as `cmd/scp/data.go`) if you already have one.

### Infer

Run inference with a trained topology. **-input** can be:

- **Path to an image (PNG or JPEG)** — converted to grayscale and flattened to a single slice of numbers (row by row). The image must have exactly as many pixels as the model has input nodes (e.g. 784 for the digit topology); otherwise inference fails:
  ```bash
  scp infer -model testdata/digits_trained.topo -input testdatamnist_png/testing/7/42.png -out activations.csv -ticks 10
  ```
- **Path to a text file** — one line of comma-separated floats (length must match model input count).
- **Inline** — comma-separated values as a single argument.

The output CSV has one value per node; for the digit model the **last 10** are the class scores (argmax = predicted digit 0–9). `-activation` must match training (default `relu`).

### Benchmarks

```bash
go test ./engine -bench=. -benchmem
```

Includes `BenchmarkTrain_Digits` and `BenchmarkInfer_Digits` (both load from `mnist_png/training/` and skip if absent).
