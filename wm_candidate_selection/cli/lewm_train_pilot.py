"""Bounded LeWM upstream command wrapper, extracted from source 8496263.

Training stays in the separately installed upstream repositories. This module
only constructs the scientific overrides, workspace and execution provenance.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from wm_candidate_selection.world_model.training import (
    base_manifest,
    create_training_workspace,
    prepend_pythonpath,
    run_logged_subprocess,
    write_json,
)


@dataclass(frozen=True)
class LeWMTrainingConfig:
    export_dir: Path
    output_root: Path
    stable_repo_dir: Path
    repo_dir: Path
    stable_pretraining_repo_dir: Path
    action_dim: int
    split_name: str = "train_part1"
    run_name: str = "lewm_pilot"
    context_len: int = 16
    max_steps: int = 0
    max_epochs: int = 1
    batch_size: int = 4
    num_workers: int = 0
    img_size: int = 96
    train_accelerator: str = "cpu"
    train_devices: int = 1


def build_lewm_command(config: LeWMTrainingConfig) -> list[str]:
    """Preserve the pilot's exact override order, LR scaling and step cap."""
    effective_epochs = 9999 if int(config.max_steps) > 0 else int(config.max_epochs)
    scaled_lr = 5e-5 * (int(config.batch_size) / 128)
    on_gpu = str(config.train_accelerator).lower() == "gpu"
    command = [
        sys.executable,
        str(config.stable_repo_dir / "scripts" / "train" / "lewm.py"),
        "data.dataset.name=episodes",
        f"+data.dataset.cache_dir={config.export_dir}",
        "data.dataset.frameskip=1",
        f"data.dataset.num_steps={int(config.context_len) + 1}",
        "data.dataset.keys_to_load=[pixels,action]",
        "data.dataset.keys_to_cache=[action]",
        f"+wm.action_dim={int(config.action_dim)}",
        f"wm.history_size={int(config.context_len)}",
        "wm.num_preds=1",
        f"trainer.max_epochs={effective_epochs}",
        f"trainer.accelerator={config.train_accelerator}",
        f"trainer.devices={int(config.train_devices)}",
        "trainer.precision=32",
        f"loader.batch_size={int(config.batch_size)}",
        f"loader.num_workers={int(config.num_workers)}",
        "loader.persistent_workers=false",
        f"loader.pin_memory={'true' if on_gpu else 'false'}",
        f"optimizer.lr={scaled_lr:.2e}",
        f"img_size={int(config.img_size)}",
        "wandb.enabled=false",
        "subdir=lewm_fit",
    ]
    if int(config.num_workers) == 0:
        command.append("loader.prefetch_factor=null")
    if int(config.max_steps) > 0:
        command.append(f"+trainer.max_steps={int(config.max_steps)}")
    return command


def run_lewm_training(config: LeWMTrainingConfig, *, prepare_only: bool = True) -> Path:
    """Record argv and upstream revisions; optionally execute the installed trainer."""
    workspace = create_training_workspace(
        output_root=config.output_root,
        split_name=config.split_name,
        run_name=config.run_name,
    )
    command = build_lewm_command(config)
    manifest = base_manifest(
        schema_version="wm_candidate_selection.lewm_training.v1",
        split_name=config.split_name,
        run_name=config.run_name,
        run_dir=workspace.run_dir,
        repo_dirs={
            "lewm": config.repo_dir,
            "stable": config.stable_repo_dir,
            "stable_pretraining": config.stable_pretraining_repo_dir,
        },
    )
    manifest.update(
        config={k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
        upstream_command=command,
        prepare_only=prepare_only,
    )
    write_json(workspace.run_dir / "manifest.json", manifest)
    if not prepare_only:
        env = prepend_pythonpath(
            os.environ,
            [config.stable_pretraining_repo_dir, config.stable_repo_dir, config.repo_dir],
        )
        home = workspace.run_dir / "stablewm_home"
        home.mkdir()
        env["STABLEWM_HOME"] = str(home)
        run_logged_subprocess(
            command,
            cwd=config.stable_repo_dir,
            env=env,
            log_path=workspace.run_dir / "upstream_train.log",
        )
    return workspace.run_dir
