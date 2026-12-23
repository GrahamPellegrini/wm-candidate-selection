"""Exercise model CLI forwarding without model construction or data access."""

import importlib
import inspect
import sys

import pytest


@pytest.mark.parametrize(
    "command,module,function",
    [
        ("world_model_train_ac", "vjepa2_ac.trainer", "train_action_conditioned_model"),
        ("world_model_train_no_ac", "vjepa2_no_ac.trainer", "run_vjepa2_no_ac_ablation"),
        ("evaluate_action_degradation", "pointworld.trainer", "run_action_degradation_evaluation"),
    ],
)
def test_model_training_dispatch(command, module, function, monkeypatch, tmp_path):
    runtime = importlib.import_module("wm_candidate_selection.world_model." + module)
    handler = importlib.import_module("wm_candidate_selection.cli." + command)
    signature = inspect.signature(getattr(runtime, function))
    seen = []

    def capture(**kwargs):
        signature.bind(**kwargs)
        seen.append(kwargs)

    monkeypatch.setattr(runtime, function, capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            command,
            "--windows_pkl",
            str(tmp_path / "index.pkl"),
            "--output_root",
            str(tmp_path),
            "--seed",
            "43",
            "--max_pairs",
            "896",
            "--device",
            "cpu",
        ],
    )
    handler.main()
    assert seen[0]["seed"] == 43
    assert seen[0]["max_pairs"] == 896
    assert seen[0]["device"] == "cpu"
    assert seen[0]["windows_pkl"] == tmp_path / "index.pkl"
    assert seen[0]["output_root"] == tmp_path


def test_action_head_legacy_and_hyphen_flags_match(monkeypatch):
    from wm_candidate_selection.cli.world_model_train_ac import parse_args

    monkeypatch.setattr("sys.argv", ["train", "--split-name", "test", "--max-pairs", "7"])
    public = vars(parse_args())
    monkeypatch.setattr("sys.argv", ["train", "--split_name", "test", "--max_pairs", "7"])
    assert vars(parse_args()) == public
    assert public["split_name"] == "test"
    assert public["max_pairs"] == 7
