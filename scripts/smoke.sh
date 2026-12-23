#!/usr/bin/env bash
# Run the synthetic public index -> motion-baseline artifact path on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
python -m pytest -q tests/test_cli_artifact_integration.py::test_index_to_baseline_artifacts tests/test_b1_regression.py::test_cpu_frozen_fixture
