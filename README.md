# Flower CNN Inference API

HTTP API that classifies an image as `daisy` or `dandelion`, using an
EfficientNet-B0 model exported to ONNX and run on CPU with ONNX Runtime.
It serves predictions only: training is out of scope.

**Status:** early development. The package skeleton is in place; the API is not
implemented yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.13 if needed.

```bash
git clone https://github.com/baketti/flower-cnn-inference-api.git
cd flower-cnn-inference-api
uv sync --locked
```

## Development

```bash
uv run pre-commit install  # run lint, format and type checks on every commit
./scripts/check.sh         # run all checks, as CI does
```

## Model limitations

- The model knows only two classes. Any image, even one without a flower, is
  classified as `daisy` or `dandelion`.
- Probabilities are not calibrated. Do not use them as a confidence threshold.
