import json
import re
from pathlib import Path
from typing import Any

MANIFEST_PATH = Path(__file__).parents[2] / "model" / "manifest.json"


def load_manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return manifest


def test_manifest_lists_exactly_the_artifact_files() -> None:
    names = [entry["name"] for entry in load_manifest()["files"]]

    assert sorted(names) == [
        "best_model.onnx",
        "onnx_report.json",
        "serving_config.json",
    ]


def test_manifest_files_have_size_and_sha256() -> None:
    for entry in load_manifest()["files"]:
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry["name"]
        assert entry["size_bytes"] > 0, entry["name"]


def test_manifest_declares_model_version_and_opset() -> None:
    manifest = load_manifest()

    assert re.fullmatch(r"\d+\.\d+\.\d+", manifest["model_version"])
    assert isinstance(manifest["onnx_opset"], int)
