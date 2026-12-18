import json
import sys
from dataclasses import replace

from wm_candidate_selection.cli.lewm_train_pilot import (
    LeWMTrainingConfig,
    build_lewm_command,
    run_lewm_training,
)


def test_exact_cpu_command_and_provenance(tmp_path):
    config = LeWMTrainingConfig(
        export_dir=tmp_path / "export",
        output_root=tmp_path / "out",
        stable_repo_dir=tmp_path / "stable",
        repo_dir=tmp_path / "lewm",
        stable_pretraining_repo_dir=tmp_path / "pretraining",
        action_dim=18,
        max_steps=2,
    )
    command = build_lewm_command(config)
    assert command == [
        sys.executable,
        str(tmp_path / "stable/scripts/train/lewm.py"),
        "data.dataset.name=episodes",
        f"+data.dataset.cache_dir={tmp_path / 'export'}",
        "data.dataset.frameskip=1",
        "data.dataset.num_steps=17",
        "data.dataset.keys_to_load=[pixels,action]",
        "data.dataset.keys_to_cache=[action]",
        "+wm.action_dim=18",
        "wm.history_size=16",
        "wm.num_preds=1",
        "trainer.max_epochs=9999",
        "trainer.accelerator=cpu",
        "trainer.devices=1",
        "trainer.precision=32",
        "loader.batch_size=4",
        "loader.num_workers=0",
        "loader.persistent_workers=false",
        "loader.pin_memory=false",
        "optimizer.lr=1.56e-06",
        "img_size=96",
        "wandb.enabled=false",
        "subdir=lewm_fit",
        "loader.prefetch_factor=null",
        "+trainer.max_steps=2",
    ]
    directory = run_lewm_training(config)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["upstream_command"] == command
    assert manifest["config"]["train_accelerator"] == "cpu"
    assert manifest["config"]["train_devices"] == 1
    assert manifest["stable_rev"] is None and manifest["prepare_only"] is True
    uncapped = build_lewm_command(
        replace(
            config,
            max_steps=0,
            max_epochs=3,
            num_workers=2,
            train_accelerator="gpu",
            batch_size=128,
        )
    )
    assert "trainer.max_epochs=3" in uncapped
    assert "optimizer.lr=5.00e-05" in uncapped
    assert "loader.pin_memory=true" in uncapped
    assert not any("prefetch_factor" in arg or "max_steps" in arg for arg in uncapped)
