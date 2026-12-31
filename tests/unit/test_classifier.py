import json
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from flower_inference.classifier import ServingConfig, softmax

VALID_CONFIG: dict[str, Any] = {
    "input_size": [3, 224, 224],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "labels": ["daisy", "dandelion"],
    "num_classes": 2,
}


def parse(config: dict[str, Any]) -> ServingConfig:
    return ServingConfig.model_validate_json(json.dumps(config))


# softmax


def test_softmax_matches_hand_computed_values() -> None:
    # exp(ln 3) = 3 and exp(0) = 1, so the probabilities are 3/4 and 1/4.
    logits = np.array([np.log(3), 0.0], dtype=np.float32)

    np.testing.assert_allclose(softmax(logits), [0.75, 0.25], rtol=1e-6)


@pytest.mark.parametrize(
    ("logits", "expected"),
    [
        ([1000.0, 0.0], [1.0, 0.0]),
        ([-1000.0, -1000.0], [0.5, 0.5]),
    ],
)
def test_softmax_is_stable_with_extreme_logits(
    logits: list[float], expected: list[float]
) -> None:
    # A direct exp() would overflow to infinity or divide zero by zero.
    probabilities = softmax(np.array(logits, dtype=np.float32))

    np.testing.assert_allclose(probabilities, expected, atol=1e-12)


# ServingConfig


def test_config_accepts_valid_values() -> None:
    config = parse(VALID_CONFIG)

    assert config.input_size == (3, 224, 224)
    assert config.mean == (0.485, 0.456, 0.406)
    assert config.std == (0.229, 0.224, 0.225)
    assert config.labels == ("daisy", "dandelion")


@pytest.mark.parametrize("field", list(VALID_CONFIG))
def test_config_rejects_missing_field(field: str) -> None:
    config = {key: value for key, value in VALID_CONFIG.items() if key != field}

    with pytest.raises(ValidationError, match=field):
        parse(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("input_size", [224, 224, 3], id="channels-last"),
        pytest.param("input_size", [3, 0, 224], id="zero-height"),
        pytest.param("input_size", [3, 224], id="missing-dimension"),
        pytest.param("mean", [0.5, 0.5], id="two-means"),
        pytest.param("mean", ["0.5", 0.5, 0.5], id="text-mean"),
        pytest.param("mean", [float("nan"), 0.5, 0.5], id="nan-mean"),
        pytest.param("std", [0.2, 0.0, 0.2], id="zero-std"),
        pytest.param("std", [0.2, float("inf"), 0.2], id="infinite-std"),
        pytest.param("labels", ["daisy", ""], id="empty-label"),
        pytest.param("labels", ["daisy", "daisy"], id="duplicate-labels"),
        pytest.param("labels", "daisy", id="labels-not-a-list"),
        pytest.param("num_classes", 3, id="fewer-labels-than-classes"),
    ],
)
def test_config_rejects_invalid_value(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        parse(VALID_CONFIG | {field: value})
