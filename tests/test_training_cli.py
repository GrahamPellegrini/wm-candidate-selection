"""Check public training commands pass recipe arguments to real training APIs."""

import sys
from pathlib import Path

import pytest

from wm_candidate_selection.cli import policy_train_act, policy_train_diffusion


@pytest.mark.parametrize(
    "module, function",
    [(policy_train_act, "train_act_policy"), (policy_train_diffusion, "train_diffusion")],
)
def test_policy_training_dispatch(module, function, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(module, function, lambda config: seen.append(config) or tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--windows-pkl",
            str(tmp_path / "index.pkl"),
            "--output-root",
            str(tmp_path),
            "--seed",
            "44",
            "--max-train-batches",
            "7",
            "--device",
            "cpu",
        ],
    )
    module.main()
    config = seen[0]
    assert Path(config.windows_pkl) == tmp_path / "index.pkl"
    assert config.seed == 44
    assert config.max_train_batches == 7
    assert config.device == "cpu"
    assert Path(config.output_root) == tmp_path
