#!/usr/bin/env bash
# Runs every quality check. CI runs this same script.
set -euo pipefail

cd "$(dirname "$0")/.."

uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest --cov --cov-fail-under=80
