"""Flower classifier backed by an ONNX Runtime session."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)

MODEL_FILE = "best_model.onnx"
CONFIG_FILE = "serving_config.json"
INPUT_NAME = "input"
OUTPUT_NAME = "logits"

type PositiveFiniteFloat = Annotated[FiniteFloat, Field(gt=0)]
type Label = Annotated[str, Field(min_length=1)]


class ModelLoadError(Exception):
    """The model files are missing, damaged or inconsistent with each other."""


class ServingConfig(BaseModel):
    """Content of `serving_config.json`, exported together with the model."""

    model_config = ConfigDict(strict=True, frozen=True)

    input_size: tuple[Literal[3], PositiveInt, PositiveInt]  # channels, height, width
    mean: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    std: tuple[PositiveFiniteFloat, PositiveFiniteFloat, PositiveFiniteFloat]
    labels: tuple[Label, ...]
    num_classes: PositiveInt

    @model_validator(mode="after")
    def _check_labels(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"labels contains duplicates: {list(self.labels)}")
        if len(self.labels) != self.num_classes:
            raise ValueError(
                f"num_classes is {self.num_classes}, "
                f"but labels has {len(self.labels)} entries"
            )
        return self


@dataclass(frozen=True)
class Prediction:
    """Predicted label and probability of every label."""

    label: str
    probabilities: dict[str, float]


class Classifier:
    """Runs the model on preprocessed images.

    Use `load_classifier` to create one: it checks that session and
    configuration match.
    """

    def __init__(self, session: ort.InferenceSession, config: ServingConfig) -> None:
        self._session = session
        self.config = config

    def predict(self, tensor: NDArray[np.float32]) -> Prediction:
        """Classify one image.

        Args:
            tensor: Model input of shape (1, 3, height, width).

        Returns:
            The most likely label and the probability of every label.
        """
        (logits,) = self._session.run([OUTPUT_NAME], {INPUT_NAME: tensor})
        probabilities = softmax(logits[0])
        return Prediction(
            label=self.config.labels[int(probabilities.argmax())],
            probabilities=dict(
                zip(self.config.labels, probabilities.tolist(), strict=True)
            ),
        )


def load_classifier(model_dir: Path) -> Classifier:
    """Load the model and check it against its configuration.

    The order of the labels cannot be checked: the model file does not contain
    the class names.

    Args:
        model_dir: Directory with `best_model.onnx` and `serving_config.json`.

    Returns:
        A classifier ready to predict.

    Raises:
        ModelLoadError: If a file is missing or invalid, or if the model does
            not have the input and output that the configuration describes.
    """
    config = _load_config(model_dir / CONFIG_FILE)
    session = _load_session(model_dir / MODEL_FILE)
    _check_tensor("input", session.get_inputs(), INPUT_NAME, config.input_size)
    _check_tensor("output", session.get_outputs(), OUTPUT_NAME, (config.num_classes,))
    return Classifier(session, config)


def softmax(logits: NDArray[np.float32]) -> NDArray[np.float64]:
    """Convert the logits of one image to probabilities.

    Args:
        logits: One-dimensional array, one value per class.

    Returns:
        Probabilities in the same order, with sum 1.
    """
    # Subtracting the maximum leaves the result unchanged and avoids overflow.
    shifted = logits.astype(np.float64) - logits.max()
    exponentials = np.exp(shifted)
    probabilities: NDArray[np.float64] = exponentials / exponentials.sum()
    return probabilities


def _load_config(path: Path) -> ServingConfig:
    try:
        return ServingConfig.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise ModelLoadError(f"cannot load {path}: {error}") from error


def _load_session(path: Path) -> ort.InferenceSession:
    try:
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as error:  # ONNX Runtime errors share no narrower base class
        raise ModelLoadError(f"cannot load {path}: {error}") from error


def _check_tensor(
    kind: str, tensors: Sequence[Any], name: str, shape: tuple[int, ...]
) -> None:
    """Check that the model has one float32 tensor, with this name and shape.

    `shape` excludes the batch dimension, which must accept a single image.
    """
    if len(tensors) == 1:
        (tensor,) = tensors
        if (
            tensor.name == name
            and tensor.type == "tensor(float)"
            and len(tensor.shape) == len(shape) + 1
            and tuple(tensor.shape[1:]) == shape
            # A dimension that is not an integer accepts any size.
            and (tensor.shape[0] == 1 or not isinstance(tensor.shape[0], int))
        ):
            return

    expected = f"'{name}' tensor(float) {['batch', *shape]}"
    found = ", ".join(f"'{t.name}' {t.type} {t.shape}" for t in tensors)
    raise ModelLoadError(f"model {kind} mismatch: expected {expected}, found {found}")
