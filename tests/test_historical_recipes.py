"""Historical recipes retain effective batch, initialization and explicit parents."""

from pathlib import Path

import pytest
import yaml

from wm_candidate_selection.cli.run_recipe import build_command


def test_progressive_parent_and_exposure():
    recipes = yaml.safe_load(Path("config/benchmark.yaml").read_text())["recipes"]
    recipe = recipes["dexwm_progressive_se3_train_part1_2"]
    values = dict(repo_dir="upstream", raw_view="raw", features_dir="features", output_root="out")
    with pytest.raises(KeyError, match="stage1_checkpoint"):
        build_command(recipe, values)
    command = build_command(recipe, dict(values, stage1_checkpoint="pinned-stage1.pt"))
    assert "--reset-training-state" in command
    assert command[command.index("--resume") + 1] == "pinned-stage1.pt"
    assert recipe["planned_item_opportunities"] == 150000


def test_diffusion_historical_rerun_is_three_processes():
    recipes = yaml.safe_load(Path("config/benchmark.yaml").read_text())["recipes"]
    recipe = recipes["diffusion_strategy1_rerun"]
    command = build_command(
        recipe, dict(split="train_part1", windows_pkl="index.pkl", output_root="out")
    )
    assert command[command.index("--nproc_per_node") + 1] == "3"
    assert recipe["planned_item_opportunities"] == 100032
