import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from flower_inference.classifier import ModelLoadError, load_classifier

CONFIG: dict[str, Any] = {
    "input_size": [3, 8, 8],
    "mean": [0.0, 0.0, 0.0],
    "std": [1.0, 1.0, 1.0],
    "labels": ["daisy", "dandelion"],
    "num_classes": 2,
}


def tiny_model(
    *,
    input_name: str = "input",
    input_shape: Sequence[str | int] = ("batch", 3, 8, 8),
    input_type: int = TensorProto.FLOAT,
    output_name: str = "logits",
    output_type: int = TensorProto.FLOAT,
    classes: int = 2,
) -> onnx.ModelProto:
    """Build a model whose logit for class i is the mean of input channel i."""
    channels = int(input_shape[1])
    weights = np.eye(channels, classes, dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Cast", [input_name], ["x"], to=TensorProto.FLOAT),
            helper.make_node("GlobalAveragePool", ["x"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["features"]),
            helper.make_node("MatMul", ["features", "weights"], ["scores"]),
            helper.make_node("Cast", ["scores"], [output_name], to=output_type),
        ],
        "tiny",
        [helper.make_tensor_value_info(input_name, input_type, input_shape)],
        [
            helper.make_tensor_value_info(
                output_name, output_type, [input_shape[0], classes]
            )
        ],
        [onnx.numpy_helper.from_array(weights, "weights")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    """Directory with a consistent model and configuration."""
    onnx.save(tiny_model(), tmp_path / "best_model.onnx")
    write_config(tmp_path, CONFIG)
    return tmp_path


def write_config(directory: Path, config: dict[str, Any]) -> None:
    path = directory / "serving_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")


# Prediction


@pytest.mark.parametrize(
    ("bright_channel", "label", "probabilities"),
    [
        (0, "daisy", {"daisy": 0.75, "dandelion": 0.25}),
        (1, "dandelion", {"daisy": 0.25, "dandelion": 0.75}),
    ],
)
def test_predict_returns_label_and_probabilities(
    model_dir: Path, bright_channel: int, label: str, probabilities: dict[str, float]
) -> None:
    tensor = np.zeros((1, 3, 8, 8), dtype=np.float32)
    tensor[0, bright_channel] = np.log(3)

    prediction = load_classifier(model_dir).predict(tensor)

    assert prediction.label == label
    assert prediction.probabilities == pytest.approx(probabilities)


def test_classifier_exposes_its_configuration(model_dir: Path) -> None:
    classifier = load_classifier(model_dir)

    assert classifier.config.input_size == (3, 8, 8)
    assert classifier.config.labels == ("daisy", "dandelion")


# Model and configuration that do not match


@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param({"input_name": "image"}, "input.*'image'", id="input-name"),
        pytest.param({"output_name": "probs"}, "output.*'probs'", id="output-name"),
        pytest.param(
            {"input_type": TensorProto.DOUBLE}, r"input.*double", id="input-type"
        ),
        pytest.param(
            {"output_type": TensorProto.DOUBLE}, r"output.*double", id="output-type"
        ),
        pytest.param(
            {"input_shape": ("batch", 3, 16, 16)}, "input.*16, 16", id="input-size"
        ),
        pytest.param(
            {"input_shape": ("batch", 8, 8, 3)}, "input.*8, 8, 3", id="channels-last"
        ),
        pytest.param(
            {"input_shape": (4, 3, 8, 8)}, "input.*4, 3, 8, 8", id="fixed-batch-of-4"
        ),
        pytest.param({"classes": 3}, "output.*3", id="class-count"),
    ],
)
def test_load_rejects_model_that_does_not_match_config(
    model_dir: Path, options: dict[str, Any], message: str
) -> None:
    onnx.save(tiny_model(**options), model_dir / "best_model.onnx")

    with pytest.raises(ModelLoadError, match=message):
        load_classifier(model_dir)


def test_load_rejects_model_with_two_outputs(model_dir: Path) -> None:
    model = tiny_model()
    model.graph.output.append(
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 3])
    )
    onnx.save(model, model_dir / "best_model.onnx")

    with pytest.raises(ModelLoadError, match="output.*'logits'.*'features'"):
        load_classifier(model_dir)


def test_load_rejects_model_with_scalar_output(model_dir: Path) -> None:
    model = tiny_model()
    model.graph.node[-1].output[0] = "result"
    model.graph.node.append(
        helper.make_node("ReduceMax", ["result"], ["logits"], keepdims=0)
    )
    del model.graph.output[:]
    model.graph.output.append(
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, [])
    )
    onnx.save(model, model_dir / "best_model.onnx")

    with pytest.raises(ModelLoadError, match=r"output.*\[\]"):
        load_classifier(model_dir)


def test_load_accepts_model_with_fixed_batch_of_one(model_dir: Path) -> None:
    model = tiny_model(input_shape=(1, 3, 8, 8))
    onnx.save(model, model_dir / "best_model.onnx")

    load_classifier(model_dir)


# Missing or damaged files


@pytest.mark.parametrize("name", ["best_model.onnx", "serving_config.json"])
def test_load_rejects_missing_file(model_dir: Path, name: str) -> None:
    (model_dir / name).unlink()

    with pytest.raises(ModelLoadError, match=name):
        load_classifier(model_dir)


@pytest.mark.parametrize("name", ["best_model.onnx", "serving_config.json"])
def test_load_rejects_corrupt_file(model_dir: Path, name: str) -> None:
    (model_dir / name).write_bytes(b"\xff not valid")

    with pytest.raises(ModelLoadError, match=name):
        load_classifier(model_dir)


def test_load_reports_the_invalid_config_field(model_dir: Path) -> None:
    write_config(model_dir, CONFIG | {"std": [1.0, 0.0, 1.0]})

    with pytest.raises(ModelLoadError, match=r"serving_config\.json[\s\S]*std"):
        load_classifier(model_dir)


def test_load_rejects_model_without_its_external_weights(model_dir: Path) -> None:
    # PyTorch exports can keep the weights in a separate file, easily left behind.
    onnx.save(
        tiny_model(),
        model_dir / "best_model.onnx",
        save_as_external_data=True,
        location="best_model.onnx.data",
        size_threshold=0,
    )
    load_classifier(model_dir)
    (model_dir / "best_model.onnx.data").unlink()

    with pytest.raises(ModelLoadError, match=r"best_model\.onnx"):
        load_classifier(model_dir)
