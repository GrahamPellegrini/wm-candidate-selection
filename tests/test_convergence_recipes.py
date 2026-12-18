"""Retained study arithmetic and portable CPU route remain explicit."""

from pathlib import Path

import pytest

from wm_candidate_selection.convergence.recipes import build_recipe


def test_dexwm_larger_scales_use_four_processes():
    inputs = dict(repo_dir="upstream", egodex_train_dir="raw", extracted_train_dir="features")
    recipe = build_recipe("dexwm", "100k", inputs, Path("out"))
    assert recipe["historical_plan"]["world_size"] == 4
    assert recipe["historical_plan"]["optimizer_steps_requested"] == 6250
    assert recipe["historical_plan"]["effective_train_items"] == 100000
    assert "--do-compile" in recipe["command"]
    with pytest.raises(ValueError, match="seed42"):
        build_recipe("dexwm", "1k", inputs, Path("out"), seed=43)


def test_lewm_cpu_keeps_historical_and_execution_counts_separate():
    recipe = build_recipe("lewm", "1k", {"lewm_config": {}}, Path("out"), seed=44, device="cpu")
    assert recipe["historical_plan"]["world_size"] == 2
    assert recipe["generated_configs"]["lewm_config.json"]["train_devices"] == 1
    assert recipe["actual_consumed_items"] is None
    assert "repeat labels" in recipe["note"]


def test_act_uses_distributed_step_cap():
    recipe = build_recipe("act", "1k", {"windows_pkl": "index.pkl"}, Path("out"), device="cpu")
    assert "torch.distributed.run" in recipe["command"]
    assert recipe["historical_plan"]["effective_train_items"] == 960
    assert recipe["command"][-2:] == ["--ddp-backend", "gloo"]
