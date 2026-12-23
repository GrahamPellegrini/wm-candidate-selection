from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wm_candidate_selection.world_model.dexwm.artifacts import validate_dexwm_features
from wm_candidate_selection.world_model.training import (
    base_manifest,
    build_sitecustomize_bootstrap,
    create_training_workspace,
    find_checkpoints,
    prepend_pythonpath,
    run_logged_subprocess,
    write_json,
    write_summary,
)


@dataclass(frozen=True)
class DexWMTrainingConfig:
    """DexWM training configuration.

    Note on num_workers: Reduced from 12 to 8 for better cluster compatibility.
    With batch_size=4 and num_workers=8, memory usage is ~128MB per worker process.
    On shared clusters, 8 workers reduces resource contention while maintaining throughput.
    Adjust down to 4 if cluster CPU/memory is limited.
    """

    split_name: str
    output_root: Path
    run_name: str
    repo_dir: Path
    egodex_train_dir: Path
    egodex_val_dir: Path | None = None
    droid_root_dir: Path | None = None
    dataset_mode: str = "egodex"
    prepare_only: bool = False
    force: bool = False
    devices: int = 1
    max_context_len: int = 120
    num_context: int = 8
    image_size: int = 224
    batch_size: int = 4
    num_workers: int = 8
    epochs: int = 1
    eval_freq: int = 100
    do_eval: bool = False
    learning_rate: float = 1e-4
    max_lr: float = 1e-5
    weight_decay: float = 1e-5
    kp_weight: float = 100.0
    action_dim: int = 132
    # When True, actions are flat (B, T, action_dim) SE3 vectors passed directly
    # to CDiT conditioning without the curr/next split prepare_actions normally does.
    # Set True with action_dim=18 for wrist_se3 format.
    action_diff: bool = False
    # keys value written to upstream YAML (ignored for Phase 3 extracted training,
    # kept for documentation and non-extracted fallback).
    keys: str = "all"
    hidden_dim: int = 1024
    depth: int = 32
    num_heads: int = 16
    mlp_ratio: float = 2.0
    do_compile: bool = False
    use_fsdp: bool = False
    global_seed: int = 0
    fixed_exposure_items: int | None = None
    expected_selection_sha256: str | None = None
    protocol_plan_path: Path | None = None
    pretrain_validation_report: Path | None = None
    resume: Path | None = None
    # When True, load only model weights from --resume checkpoint; reset epoch and step
    # counters to zero. Required for inter-stage progressive training where the previous
    # stage's checkpoint has train_steps near the dataset size.
    reset_training_state: bool = False
    max_train_batches: int | None = None
    # Pre-extraction fast path: point at a dir produced by wm_extraction.run_wm_extraction()
    # When set, train_wm.py uses ExtractedWMDataset instead of EgoDexDataset, eliminating
    # per-batch MP4 decode (~3-4x batch speedup; allows larger batch_size).
    extracted_train_dir: Path | None = None
    extracted_val_dir: Path | None = None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_protocol_contract(
    config: DexWMTrainingConfig,
    *,
    planned_steps: int,
    planned_effective_items: int,
    extraction_manifest: dict[str, Any],
) -> dict[str, Any]:
    assert config.protocol_plan_path is not None
    plan = _read_json(config.protocol_plan_path)
    if plan.get("protocol") != "independent_fixed_exposure":
        raise ValueError("protocol plan is not independent_fixed_exposure")
    target = int(config.fixed_exposure_items or 0)
    if target == 100 and config.split_name == "train_part1_2_3":
        scope = dict(plan.get("canary") or {})
    else:
        if int(plan.get("target_selected_windows_per_scale", -1)) != target:
            raise ValueError("protocol target does not match fixed-exposure items")
        scope = dict((plan.get("scales") or {}).get(config.split_name) or {})
    if not scope:
        raise ValueError(f"protocol plan lacks scope for {config.split_name}")
    expected_selection = str(config.expected_selection_sha256 or "")
    if scope.get("selection_sha256") != expected_selection:
        raise ValueError("protocol scope selection hash does not match requested hash")
    if int(scope.get("selected_windows", -1)) != target:
        raise ValueError("protocol scope window count does not match requested exposure")

    training = dict(plan.get("training") or {})
    expected_world_size = int(scope.get("world_size", training.get("world_size", -1)))
    expected_batch = int(
        scope.get("per_device_batch_size", training.get("per_device_batch_size", -1))
    )
    expected_steps = int(scope.get("optimizer_steps", training.get("optimizer_steps", -1)))
    expected_items = int(
        scope.get("planned_effective_items", training.get("planned_effective_items", -1))
    )
    observed = (
        int(config.devices),
        int(config.batch_size),
        int(planned_steps),
        int(planned_effective_items),
    )
    expected = (expected_world_size, expected_batch, expected_steps, expected_items)
    if observed != expected:
        raise ValueError(f"training contract {observed} != frozen protocol {expected}")

    sampling = dict(plan.get("sampling") or {})
    if int(extraction_manifest.get("phase2_selection_seed", -1)) != int(
        sampling.get("selection_seed", -2)
    ):
        raise ValueError("feature extraction selection seed differs from protocol")
    if int(extraction_manifest.get("phase2_temporal_seed", -1)) != int(
        sampling.get("temporal_seed", -2)
    ):
        raise ValueError("feature extraction temporal seed differs from protocol")

    augmentation_seed = int(extraction_manifest.get("augmentation_seed", -1))
    replication = dict(plan.get("replication") or {})
    if target == 100:
        allowed_seed_pairs = {(0, 0)}
    elif config.split_name == "train_part1_2_3":
        train_seeds = {
            int(value) for value in replication.get("largest_scale_additional_training_seeds", [])
        }
        train_seeds.add(int(replication.get("base_matrix_training_seed", 0)))
        augmentation_seeds = {
            int(value) for value in replication.get("largest_scale_augmentation_seeds", [])
        }
        allowed_seed_pairs = {(seed, seed) for seed in train_seeds & augmentation_seeds}
    else:
        base_seed = int(replication.get("base_matrix_training_seed", 0))
        allowed_seed_pairs = {(base_seed, base_seed)}
    if (int(config.global_seed), augmentation_seed) not in allowed_seed_pairs:
        raise ValueError("training/augmentation seed pair is not allowed by the frozen protocol")
    return {
        "scope_selection_sha256": scope["selection_sha256"],
        "world_size": expected_world_size,
        "per_device_batch_size": expected_batch,
        "optimizer_steps": expected_steps,
        "effective_items": expected_items,
        "training_seed": int(config.global_seed),
        "augmentation_seed": augmentation_seed,
    }


def _validate_pretrain_receipt(
    report_path: Path,
    extraction_validation: dict[str, Any],
    *,
    expected_rows: int,
) -> dict[str, Any]:
    report = _read_json(report_path)
    if report.get("status") != "valid":
        raise ValueError("pre-train validation report is not valid")
    for field in ("selection_sha256", "phase2_generation_id", "patch_tokens_stat"):
        if report.get(field) != extraction_validation.get(field):
            raise ValueError(f"pre-train validation receipt changed at field {field}")
    if int(report.get("token_rows_scanned", -1)) != int(expected_rows):
        raise ValueError("pre-train validation did not scan every token row")
    return report


def run_dexwm_training(config: DexWMTrainingConfig) -> Path:
    if config.dataset_mode not in {"egodex", "egodex_and_droid"}:
        raise ValueError(f"Unsupported DexWM dataset_mode: {config.dataset_mode}")
    if config.dataset_mode == "egodex_and_droid" and config.droid_root_dir is None:
        raise ValueError("droid_root_dir is required for dataset_mode=egodex_and_droid")
    if not config.repo_dir.exists():
        raise FileNotFoundError(f"DexWM repo_dir does not exist: {config.repo_dir}")
    _assert_convergence_patch(config.repo_dir)
    if not config.egodex_train_dir.exists():
        raise FileNotFoundError(
            f"EgoDex training directory does not exist: {config.egodex_train_dir}"
        )
    if config.do_eval and config.egodex_val_dir is None:
        raise ValueError(
            "DexWM evaluation requires --egodex-val-dir; "
            "refusing to validate on the full training split"
        )
    exposure_plan: dict[str, int] | None = None
    extraction_validation: dict[str, Any] | None = None
    pretrain_validation_receipt: dict[str, Any] | None = None
    protocol_validation: dict[str, Any] | None = None
    if config.fixed_exposure_items is not None:
        if config.resume is not None or config.reset_training_state:
            raise ValueError("independent fixed-exposure DexWM must start from scratch")
        if int(config.epochs) != 1:
            raise ValueError("independent fixed-exposure DexWM requires exactly one epoch")
        if config.extracted_train_dir is None:
            raise ValueError(
                "independent fixed-exposure DexWM requires a validated feature extraction"
            )
        if int(config.action_dim) != 18 or not config.action_diff or config.keys != "wrist_se3":
            raise ValueError(
                "canonical fixed-exposure DexWM requires action_dim=18, "
                "action_diff=true, keys=wrist_se3"
            )
        if config.expected_selection_sha256 is None:
            raise ValueError("fixed-exposure DexWM requires the frozen selection SHA-256")
        if config.protocol_plan_path is None or not config.protocol_plan_path.is_file():
            raise ValueError("fixed-exposure DexWM requires an existing protocol plan")
        if (
            config.pretrain_validation_report is None
            or not config.pretrain_validation_report.is_file()
        ):
            raise ValueError("fixed-exposure DexWM requires a full pre-train validation report")
        extraction_validation = validate_dexwm_features(
            config.extracted_train_dir,
            expected_windows=int(config.fixed_exposure_items),
            require_wrist_se3=bool(config.action_diff and int(config.action_dim) == 18),
            require_native_augmentation=True,
            expected_selection_sha256=config.expected_selection_sha256,
            full_token_scan=False,
        )
        pretrain_validation_receipt = _validate_pretrain_receipt(
            config.pretrain_validation_report,
            extraction_validation,
            expected_rows=int(config.fixed_exposure_items),
        )
        per_rank_samples = math.ceil(int(config.fixed_exposure_items) / int(config.devices))
        available_steps = per_rank_samples // int(config.batch_size)
        requested_cap = (
            available_steps if config.max_train_batches is None else int(config.max_train_batches)
        )
        completed_steps = min(available_steps, requested_cap)
        effective_items = completed_steps * int(config.batch_size) * int(config.devices)
        tolerance = int(config.batch_size) * int(config.devices)
        if abs(effective_items - int(config.fixed_exposure_items)) >= tolerance:
            raise ValueError(
                f"DexWM exposure plan yields {effective_items} items, target is "
                f"{config.fixed_exposure_items}, tolerance is one global batch ({tolerance})"
            )
        exposure_plan = {
            "target_items": int(config.fixed_exposure_items),
            "available_steps": int(available_steps),
            "requested_step_cap": int(requested_cap),
            "planned_optimizer_steps": int(completed_steps),
            "planned_effective_items": int(effective_items),
            "global_batch_size": int(config.batch_size) * int(config.devices),
        }
        extraction_manifest = _read_json(config.extracted_train_dir / "manifest.json")
        protocol_validation = _validate_protocol_contract(
            config,
            planned_steps=int(completed_steps),
            planned_effective_items=int(effective_items),
            extraction_manifest=extraction_manifest,
        )

    workspace = create_training_workspace(
        output_root=config.output_root,
        split_name=config.split_name,
        run_name=config.run_name,
        force=config.force,
    )
    run_dir = workspace.run_dir
    dataset_root = run_dir / "dataset_view" / "egodex"
    # Upstream DexWM always constructs a validation dataset, even when
    # do_eval=false. Keep a test symlink present, but never run validation on
    # the train split unless the caller explicitly supplied a val directory.
    dataset_val_dir = config.egodex_val_dir or config.egodex_train_dir
    _prepare_egodex_view(
        dataset_root=dataset_root,
        train_dir=config.egodex_train_dir,
        val_dir=dataset_val_dir,
    )

    upstream_job_dir = run_dir / "upstream_job"
    upstream_job_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = upstream_job_dir / "checkpoints"
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise RuntimeError(
            f"independent training requires an empty checkpoint directory: {checkpoint_dir}"
        )
    upstream_config_path = run_dir / "dexwm_config.yaml"
    _write_upstream_config(config, upstream_config_path, dataset_root)

    command = _build_train_command(config, upstream_config_path, upstream_job_dir)
    manifest = base_manifest(
        schema_version="wm_candidate_selection.dexwm_train_manifest.v1",
        split_name=config.split_name,
        run_name=config.run_name,
        run_dir=run_dir,
        repo_dirs={
            "dexwm_repo": config.repo_dir,
            "benchmark_repo": Path(__file__).resolve().parents[3],
        },
    )
    manifest.update(
        {
            "dataset_mode": config.dataset_mode,
            "egodex_train_dir": str(config.egodex_train_dir),
            "egodex_val_dir": None if config.egodex_val_dir is None else str(config.egodex_val_dir),
            "droid_root_dir": None if config.droid_root_dir is None else str(config.droid_root_dir),
            "dataset_root": str(dataset_root),
            "upstream_config": str(upstream_config_path),
            "upstream_job_dir": str(upstream_job_dir),
            "upstream_command": [str(part) for part in command],
            "prepare_only": bool(config.prepare_only),
            "devices": int(config.devices),
            "epochs": int(config.epochs),
            "batch_size": int(config.batch_size),
            "num_workers": int(config.num_workers),
            "do_eval": bool(config.do_eval),
            "eval_freq": int(config.eval_freq),
            "max_train_batches": config.max_train_batches,
            "global_seed": int(config.global_seed),
            "fixed_exposure_items": config.fixed_exposure_items,
            "exposure_plan": exposure_plan,
            "extraction_validation": extraction_validation,
            "pretrain_validation_report": (
                None
                if config.pretrain_validation_report is None
                else str(config.pretrain_validation_report)
            ),
            "pretrain_validation_report_sha256": (
                None
                if config.pretrain_validation_report is None
                else _file_sha256(config.pretrain_validation_report)
            ),
            "pretrain_validation_receipt": pretrain_validation_receipt,
            "protocol_validation": protocol_validation,
            "expected_selection_sha256": config.expected_selection_sha256,
            "protocol_plan_path": (
                None if config.protocol_plan_path is None else str(config.protocol_plan_path)
            ),
            "protocol_plan_sha256": (
                None
                if config.protocol_plan_path is None
                else _file_sha256(config.protocol_plan_path)
            ),
            "dexwm_train_wm_sha256": _file_sha256(config.repo_dir / "train_wm.py"),
            "dexwm_model_sha256": _file_sha256(config.repo_dir / "models" / "model.py"),
            "do_compile": bool(config.do_compile),
            "extracted_train_dir": None
            if config.extracted_train_dir is None
            else str(config.extracted_train_dir),
            "extracted_val_dir": None
            if config.extracted_val_dir is None
            else str(config.extracted_val_dir),
        }
    )
    summary_lines = [
        "# DexWM Training Workspace",
        "",
        f"- split_name: `{config.split_name}`",
        f"- dataset_mode: `{config.dataset_mode}`",
        f"- egodex_train_dir: `{config.egodex_train_dir}`",
        f"- egodex_val_dir: `{config.egodex_val_dir}`",
        f"- repo_dir: `{config.repo_dir}`",
        f"- prepare_only: `{bool(config.prepare_only)}`",
        f"- devices: `{int(config.devices)}`",
        f"- epochs: `{int(config.epochs)}`",
        f"- num_workers: `{int(config.num_workers)}`",
        f"- do_eval: `{bool(config.do_eval)}`",
        f"- do_compile: `{bool(config.do_compile)}`",
        f"- extracted_train_dir: `{config.extracted_train_dir}`",
        f"- extracted_val_dir: `{config.extracted_val_dir}`",
    ]

    write_json(run_dir / "manifest.json", manifest)
    write_summary(run_dir / "summary.md", summary_lines)
    if config.prepare_only:
        return run_dir

    log_path = run_dir / "upstream_train.log"
    env = os.environ.copy()
    bootstrap_root = build_sitecustomize_bootstrap(
        run_dir / "pythonpath_bootstrap",
        pythonpath_entries=[config.repo_dir],
    )
    env = prepend_pythonpath(env, [bootstrap_root, config.repo_dir])
    run_logged_subprocess(
        command,
        log_path=log_path,
        cwd=config.repo_dir,
        env=env,
        preamble=("Running upstream DexWM training through the benchmark wrapper.",),
    )
    checkpoints = find_checkpoints(upstream_job_dir)
    if not checkpoints:
        raise RuntimeError("DexWM training completed without a checkpoint")
    if exposure_plan is not None and int(config.devices) > 1:
        log_text = log_path.read_text(encoding="utf-8", errors="ignore")
        if "rank_sync_check=passed" not in log_text:
            raise RuntimeError(
                "DexWM training log lacks 'rank_sync_check=passed'; cannot "
                "prove DDP gradient synchronization held for this run"
            )
        manifest["rank_sync_check"] = "passed"
    if exposure_plan is not None:
        import torch

        checkpoint = torch.load(checkpoints[-1], map_location="cpu")
        completed_steps = int(checkpoint.get("train_steps", -1)) + 1
        if completed_steps != int(exposure_plan["planned_optimizer_steps"]):
            raise RuntimeError(
                f"DexWM final checkpoint contains {completed_steps} optimizer steps; "
                f"expected {exposure_plan['planned_optimizer_steps']}"
            )
        manifest["completed_optimizer_steps"] = completed_steps
        manifest["completed_effective_items"] = (
            completed_steps * int(config.batch_size) * int(config.devices)
        )
        manifest["latest_checkpoint_sha256"] = _file_sha256(checkpoints[-1])
        from wm_candidate_selection.world_model.dexwm.upstream_runtime import UpstreamDexWMRuntime

        runtime = UpstreamDexWMRuntime(
            checkpoint_path=checkpoints[-1],
            repo_dir=config.repo_dir,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        manifest["checkpoint_load_validation"] = {
            "status": "valid",
            "strict_state_dict_load": True,
            "action_dim": int(runtime.info.action_dim),
            "depth": int(runtime.info.depth),
            "state_dict_keys": int(runtime.info.state_dict_keys),
        }
        del runtime
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    manifest["prepare_only"] = False
    manifest["upstream_status"] = "completed"
    manifest["upstream_log"] = str(log_path)
    manifest["checkpoints"] = [str(path) for path in checkpoints]
    manifest["latest_checkpoint"] = str(checkpoints[-1]) if checkpoints else None
    summary_lines.extend(
        [
            f"- upstream_job_dir: `{upstream_job_dir}`",
            f"- checkpoints: `{len(checkpoints)}`",
            "",
            "This directory contains a split-controlled DexWM training run.",
        ]
    )
    write_json(run_dir / "manifest.json", manifest)
    write_summary(run_dir / "summary.md", summary_lines)
    return run_dir


def _prepare_egodex_view(*, dataset_root: Path, train_dir: Path, val_dir: Path) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    _replace_symlink(dataset_root / "train", train_dir)
    _replace_symlink(dataset_root / "test", val_dir)


def _assert_convergence_patch(repo_dir: Path) -> None:
    train_wm = repo_dir / "train_wm.py"
    if not train_wm.exists():
        raise FileNotFoundError(f"DexWM train_wm.py not found: {train_wm}")
    text = train_wm.read_text(encoding="utf-8", errors="ignore")
    model_py = repo_dir / "models" / "model.py"
    if not model_py.exists():
        raise FileNotFoundError(f"DexWM model.py not found: {model_py}")
    model_text = model_py.read_text(encoding="utf-8", errors="ignore")
    required = (
        "max_train_batches",
        "total=num_steps",
        "final_emb_loss=",
        "final_kp_loss=",
        "final_loss=",
        "extracted_train_dir",  # benchmark Phase 2/3 fast-path
        "ExtractedWMDataset",  # benchmark extracted dataset patch
        "action_diff",  # benchmark 18D SE3 wrist action patch
        "Always persist the final incorporated optimizer update",
        "wact_extracted_dispatch",  # upstream compatibility marker for extracted-feature routing
        "rank_sync_check=",
    )  # cross-rank parameter divergence guard
    missing = [marker for marker in required if marker not in text]
    if "model.module.forward_from_emb" in text:
        raise RuntimeError(
            "DexWM upstream train_wm.py still contains the DDP-bypassing "
            "model.module.forward_from_emb call; the extracted path must go "
            f"through the wrapped forward. Patch {train_wm} before launching."
        )
    if "def forward_from_emb" not in model_text:
        missing.append("models/model.py:def forward_from_emb")
    if "def forward_from_emb" not in model_text or "action_diff=False" not in model_text:
        missing.append("models/model.py:action_diff param in forward_from_emb")
    if "wact_extracted_dispatch" not in model_text:
        missing.append("models/model.py:wact_extracted_dispatch forward routing")
    if missing:
        raise RuntimeError(
            "DexWM upstream checkout is missing the benchmark convergence-limit patch "
            f"({', '.join(missing)}). Patch {train_wm} before launching."
        )


def _replace_symlink(link_path: Path, target: Path) -> None:
    if link_path.exists() or link_path.is_symlink():
        if link_path.is_symlink():
            link_path.unlink()
        else:
            raise FileExistsError(f"Refusing to replace non-symlink dataset view path: {link_path}")
    link_path.symlink_to(Path(target), target_is_directory=True)


def _write_upstream_config(config: DexWMTrainingConfig, path: Path, egodex_root: Path) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to write DexWM upstream configs") from exc

    payload: dict[str, Any] = {
        "dataset": config.dataset_mode,
        "model": {
            "backbone_name": "dinov2",
            "hidden_dim": int(config.hidden_dim),
            "action_dim": int(config.action_dim),
            "action_diff": bool(config.action_diff),
            "depth": int(config.depth),
            "num_heads": int(config.num_heads),
            "mlp_ratio": float(config.mlp_ratio),
            "do_compile": bool(config.do_compile),
        },
        "data": {
            "max_context_len": int(config.max_context_len),
            "num_context": int(config.num_context),
            "img_size": int(config.image_size),
            "aug": True,
            "keys": str(config.keys),
            "var_time": True,
        },
        "train": {
            "global_seed": int(config.global_seed),
            "batch_size": int(config.batch_size),
            "num_workers": int(config.num_workers),
            "epochs": int(config.epochs),
            "optim": {
                "lr": float(config.learning_rate),
                "lr_decoder": 1e-4,
                "weight_decay": float(config.weight_decay),
            },
            "scheduler": {
                "final_div_factor": 1e3,
                "max_lr": float(config.max_lr),
                "decoder_final_div_factor": 1e3,
                "decoder_max_lr": 1e-4,
            },
            "do_eval": bool(config.do_eval),
            "eval_freq": int(config.eval_freq),
            "kp_weight": float(config.kp_weight),
            "resume": None if config.resume is None else str(config.resume),
            "reset_training_state": bool(config.reset_training_state),
            "max_train_batches": config.max_train_batches,
            "save_name": str(config.run_name),
        },
        "wandb": {
            "do_wandb": False,
            "project": "dexwm",
            "entity": "dexwm",
            "name": str(config.run_name),
        },
    }
    if config.dataset_mode == "egodex":
        payload["data"]["root_folder"] = str(egodex_root)
    else:
        payload["data"]["egodex_root_folder"] = str(egodex_root)
        payload["data"]["droid_root_folder"] = str(config.droid_root_dir)

    # Pre-extraction fast path: if extracted dirs are provided, pass them to train_wm.py
    # so it can substitute ExtractedWMDataset for EgoDexDataset (eliminates MP4 decode).
    if config.extracted_train_dir is not None:
        payload["data"]["extracted_train_dir"] = str(config.extracted_train_dir)
    if config.extracted_val_dir is not None:
        payload["data"]["extracted_val_dir"] = str(config.extracted_val_dir)

    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _build_train_command(
    config: DexWMTrainingConfig, config_path: Path, job_dir: Path
) -> list[str]:
    if int(config.devices) > 1:
        return [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={int(config.devices)}",
            "train_wm.py",
            "--config",
            str(config_path),
            "--job_dir",
            str(job_dir),
        ]
    command = [
        sys.executable,
        "train_wm.py",
        "--config",
        str(config_path),
        "--job_dir",
        str(job_dir),
    ]
    if config.use_fsdp:
        raise ValueError("DexWM FSDP mode requires torchrun with devices > 1")
    return command
