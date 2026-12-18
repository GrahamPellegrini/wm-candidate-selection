from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from wm_candidate_selection.policy.act.act import (
    build_act_policy_runtime,
    load_act_policy_runtime,
    stats_device_dict,
)
from wm_candidate_selection.policy.act.teacher import TeacherFilterConfig, load_teacher_action_map
from wm_candidate_selection.policy.guard.chunk_metrics import (
    aggregate_chunk_metrics,
    chunk_metrics_for_checkpoint_selection,
    differentiable_chunk_shape_losses,
    per_sample_chunk_metrics,
)
from wm_candidate_selection.policy.shared.common import (
    count_parameters,
    json_ready,
    parameter_mib,
    seed_everything,
)
from wm_candidate_selection.policy.shared.constants import (
    DEFAULT_ACTION_KEYS,
    DEFAULT_OBSERVATION_KEYS,
    DEFAULT_POLICY_RUN_NAME,
)
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    IndexedPolicyDataset,
    build_policy_data_bundle,
    policy_collate,
    resolve_device,
)
from wm_candidate_selection.policy.shared.normalization import NormalizationStats
from wm_candidate_selection.policy.shared.transforms import se3_regression_metrics
from wm_candidate_selection.utils.paths import BenchmarkPaths


@dataclass(frozen=True)
class ActTrainConfig:
    """ACT policy training configuration.

    Note on num_workers and pin_memory: With num_workers=4 and pin_memory=True,
    approximately 256MB of GPU memory is pinned for prefetching. Batch size 16
    requires 8GB+ GPU VRAM. For GPUs with <8GB, reduce num_workers to 0 or 2.
    For multi-GPU (DDP), each rank runs its own data loader independently.
    """

    windows_pkl: str
    split: str = "train_part1"
    observation_keys: tuple[str, ...] = DEFAULT_OBSERVATION_KEYS
    action_keys: tuple[str, ...] = DEFAULT_ACTION_KEYS
    obs_len: int = 16
    pred_len: int = 16
    image_size: int = 96
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    eval_ratio: float = 0.1
    stats_samples: int = 512
    num_workers: int = 4
    pin_memory: bool = True
    task_balanced: bool = True
    episode_split_manifest: str | None = None
    epoch_samples: int | None = None
    sampler_seed: int = 0
    seed: int = 42
    pretrained_backbone: bool = True
    act_chunk_size: int = 16
    # kl_weight: static KL weight when cyclical annealing is disabled (kl_cycle_batches=0).
    # v1=10 and v2=100 both collapsed; v3 uses cyclical annealing + obs_dropout instead.
    kl_weight: float = 10.0
    # Cyclical KL annealing (Fu et al. 2019, arXiv:1903.10145).
    # kl_cycle_batches: length of one full cycle (ramp-up + plateau). 0 = disabled.
    # kl_cycle_ramp_frac: fraction of the cycle spent ramping from 0 to kl_weight (rest is plateau).
    # With kl_cycle_batches=200, kl_cycle_ramp_frac=0.5: 100 batches ramp 0→kl_weight, 100 plateau.
    kl_cycle_batches: int = 0
    kl_cycle_ramp_frac: float = 0.5
    # Observation dropout (image masking). Randomly zero the image with this probability
    # to force the decoder to use z when the visual context is unavailable.
    obs_image_dropout: float = 0.0
    device: str = "auto"
    output_root: str | None = None
    run_name: str = DEFAULT_POLICY_RUN_NAME
    run_id: str | None = None
    resume_checkpoint: str | None = None
    resume_in_place: bool = False
    resume_epochs_are_additional: bool = False
    teacher_decisions: str | None = None
    teacher_selection_config: str | None = None
    teacher_mix_ratio: float = 0.0
    teacher_override_margin: float = 0.0
    teacher_uncertainty_threshold: float | None = None
    teacher_require_immediate_non_worse: bool = True
    teacher_comparison_csv: str | None = None
    teacher_require_shape_non_worse: bool = False
    force: bool = False
    max_train_batches: int | None = None
    max_eval_batches: int | None = 200
    log_interval_batches: int = 50
    checkpoint_selection_mode: str = "eval_loss"
    shape_velocity_loss_weight: float = 0.0
    shape_acceleration_loss_weight: float = 0.0
    shape_path_loss_weight: float = 0.0
    shape_oversmoothing_loss_weight: float = 0.0
    shape_rotation_velocity_loss_weight: float = 0.0
    distributed: bool = False
    ddp_backend: str = "nccl"

    def to_data_config(self) -> IndexedPolicyDataConfig:
        return IndexedPolicyDataConfig(
            windows_pkl=self.windows_pkl,
            split=self.split,
            observation_keys=tuple(self.observation_keys),
            action_keys=tuple(self.action_keys),
            obs_len=int(self.obs_len),
            pred_len=int(self.pred_len),
            image_size=int(self.image_size),
            batch_size=int(self.batch_size),
            eval_ratio=float(self.eval_ratio),
            stats_samples=int(self.stats_samples),
            num_workers=int(self.num_workers),
            pin_memory=bool(self.pin_memory),
            task_balanced=bool(self.task_balanced),
            episode_split_manifest=(
                None if self.episode_split_manifest is None else str(self.episode_split_manifest)
            ),
            epoch_samples=self.epoch_samples,
            sampler_seed=int(self.sampler_seed),
            seed=int(self.seed),
        )


def _metrics_path(output_dir: Path) -> Path:
    return output_dir / "metrics.jsonl"


def _dist_is_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _reduce_mean_dict(stats: dict[str, float], device: torch.device) -> dict[str, float]:
    if not _dist_is_ready():
        return stats
    keys = sorted(stats.keys())
    values = torch.tensor([float(stats[key]) for key in keys], dtype=torch.float32, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= float(dist.get_world_size())
    return {key: float(values[idx].item()) for idx, key in enumerate(keys)}


def _dist_barrier(local_rank: int | None = None) -> None:
    if not _dist_is_ready():
        return
    if torch.cuda.is_available() and local_rank is not None:
        try:
            dist.barrier(device_ids=[int(local_rank)])
            return
        except TypeError:
            pass
    dist.barrier()


def _resolve_output_dir(config: ActTrainConfig) -> Path:
    if config.resume_checkpoint and bool(config.resume_in_place):
        return Path(str(config.resume_checkpoint)).resolve().parent
    output_root = Path(
        config.output_root or (BenchmarkPaths.from_env().runs_root / "egodex" / "policy")
    )
    run_id = str(config.run_id or time.strftime("%Y%m%d-%H%M%S"))
    return output_root / str(config.split) / str(config.run_name) / run_id


def _checkpoint_payload(
    *,
    runtime: Any,
    optimizer: torch.optim.Optimizer | None,
    config: ActTrainConfig,
    bundle_info: Mapping[str, Any],
    stats: NormalizationStats,
    epoch: int,
    best_eval_loss: float,
) -> dict[str, Any]:
    return {
        "schema_version": "wm_candidate_selection.policy_act_checkpoint.v1",
        "epoch": int(epoch),
        "best_eval_loss": float(best_eval_loss),
        "config": json_ready(asdict(config)),
        "policy_config": {
            "state_dim": int(bundle_info["state_dim"]),
            "action_dim": int(bundle_info["action_dim"]),
            "image_size": int(config.image_size),
            "pred_len": int(config.pred_len),
            "chunk_size": int(config.act_chunk_size),
            "pretrained_backbone": bool(config.pretrained_backbone),
            "kl_weight": float(config.kl_weight),
            "kl_cycle_batches": int(config.kl_cycle_batches),
            "kl_cycle_ramp_frac": float(config.kl_cycle_ramp_frac),
            "obs_image_dropout": float(config.obs_image_dropout),
            "observation_keys": list(config.observation_keys),
            "action_keys": list(config.action_keys),
        },
        "normalization_stats": stats.to_report(),
        "bundle_info": json_ready(dict(bundle_info)),
        "model_state_dict": runtime.policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "lerobot_version": runtime.lerobot_version,
        "backbone_weights": runtime.backbone_weights,
    }


def _save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), path)


def _evaluate_epoch(
    runtime: Any,
    loader: torch.utils.data.DataLoader,
    *,
    stats: Mapping[str, torch.Tensor],
    device: torch.device,
    action_keys: tuple[str, ...],
    max_eval_batches: int | None,
) -> tuple[dict[str, float], float]:
    runtime.policy.eval()
    rows: list[dict[str, float]] = []
    eval_start = time.perf_counter()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_eval_batches is not None and batch_idx >= int(max_eval_batches):
                break
            pred_action = runtime.predict_action_chunk(batch, stats=stats, device=device)
            tgt_tf = batch["tgt_tf"].to(device, non_blocking=True).float()
            row = se3_regression_metrics(pred_action, tgt_tf, action_keys=action_keys)
            chunk_metrics = aggregate_chunk_metrics(
                per_sample_chunk_metrics(pred_action, tgt_tf, action_keys=action_keys)
            )
            for key in (
                "velocity_l2",
                "acceleration_l2",
                "path_length_error",
                "straightness_error",
                "oversmoothing_gap",
                "turning_point_error",
                "turning_point_missing",
            ):
                row[key] = float(chunk_metrics[key])
            rows.append(row)
    elapsed = time.perf_counter() - eval_start
    if not rows:
        raise RuntimeError("Evaluation produced no rows")
    summary: dict[str, float] = {}
    for key in rows[0].keys():
        summary[key] = float(np.mean([row[key] for row in rows]))
    summary["eval_batches_per_s"] = float(len(rows) / max(elapsed, 1e-6))
    return _reduce_mean_dict(summary, device), elapsed


def _write_manifest(
    output_dir: Path,
    *,
    config: ActTrainConfig,
    bundle_info: Mapping[str, Any],
    best_epoch: int,
    best_eval_loss: float,
    total_train_wall_seconds: float | None = None,
) -> None:
    teacher_cfg = None
    if config.teacher_decisions:
        teacher_cfg = {
            "teacher_decisions": str(config.teacher_decisions),
            "teacher_selection_config": (
                str(config.teacher_selection_config) if config.teacher_selection_config else None
            ),
            "teacher_mix_ratio": float(config.teacher_mix_ratio),
            "teacher_override_margin": float(config.teacher_override_margin),
            "teacher_uncertainty_threshold": (
                None
                if config.teacher_uncertainty_threshold is None
                else float(config.teacher_uncertainty_threshold)
            ),
            "teacher_require_immediate_non_worse": bool(config.teacher_require_immediate_non_worse),
            "teacher_comparison_csv": (
                str(config.teacher_comparison_csv) if config.teacher_comparison_csv else None
            ),
            "teacher_require_shape_non_worse": bool(config.teacher_require_shape_non_worse),
        }
    manifest = {
        "schema_version": "wm_candidate_selection.policy_train_act_manifest.v1",
        "policy_family": "act",
        "policy_variant": str(config.run_name),
        "split": str(config.split),
        "windows_pkl": str(config.windows_pkl),
        "observation_keys": list(config.observation_keys),
        "action_keys": list(config.action_keys),
        "obs_history_steps": 1,
        "pred_len": int(config.pred_len),
        "image_size": int(config.image_size),
        "best_checkpoint": str(output_dir / "best.pt"),
        "last_checkpoint": str(output_dir / "last.pt"),
        "metrics_path": str(_metrics_path(output_dir)),
        "normalization_stats_path": str(output_dir / "normalization_stats.json"),
        "config_path": str(output_dir / "config.json"),
        "best_epoch": int(best_epoch),
        "best_eval_loss": float(best_eval_loss),
        "checkpoint_selection_mode": str(config.checkpoint_selection_mode),
        "episode_split_manifest": (
            None if config.episode_split_manifest is None else str(config.episode_split_manifest)
        ),
        "bundle_info": json_ready(dict(bundle_info)),
        "v1_contract": {
            "required_inputs": ["index_windows_pkl", "episode_mp4", "episode_hdf5"],
            "requires_semantic": False,
            "requires_ope": False,
            "requires_world_model": False,
            "observation_history": 1,
            "bimanual_output": True,
        },
        "teacher_config": teacher_cfg,
        "total_train_wall_seconds": float(total_train_wall_seconds)
        if total_train_wall_seconds is not None
        else None,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _resolve_teacher_filter(
    config: ActTrainConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    if not config.teacher_decisions or float(config.teacher_mix_ratio) <= 0.0:
        return {}, None
    override_margin = float(config.teacher_override_margin)
    uncertainty_threshold = config.teacher_uncertainty_threshold
    if config.teacher_selection_config:
        payload = json.loads(Path(str(config.teacher_selection_config)).read_text(encoding="utf-8"))
        override_margin = float(payload.get("override_margin", override_margin))
        raw_threshold = payload.get("uncertainty_threshold", uncertainty_threshold)
        uncertainty_threshold = None if raw_threshold is None else float(raw_threshold)
    teacher_actions, summary = load_teacher_action_map(
        TeacherFilterConfig(
            decisions_path=Path(str(config.teacher_decisions)),
            mix_ratio=float(config.teacher_mix_ratio),
            override_margin=float(override_margin),
            uncertainty_threshold=(
                None if uncertainty_threshold is None else float(uncertainty_threshold)
            ),
            require_immediate_non_worse=bool(config.teacher_require_immediate_non_worse),
            comparison_csv=(
                None
                if config.teacher_comparison_csv is None
                else Path(str(config.teacher_comparison_csv))
            ),
            require_shape_non_worse=bool(config.teacher_require_shape_non_worse),
            seed=int(config.seed),
        )
    )
    summary["teacher_selection_config"] = (
        str(config.teacher_selection_config) if config.teacher_selection_config else None
    )
    return teacher_actions, summary


def _checkpoint_metrics_from_epoch(epoch_row: Mapping[str, Any]) -> dict[str, float]:
    return {
        "translation_l2": float(epoch_row["eval_translation_l2"]),
        "rotation_deg_mean": float(epoch_row["eval_rotation_deg_mean"]),
        "velocity_l2": float(epoch_row.get("eval_velocity_l2", 0.0)),
        "acceleration_l2": float(epoch_row.get("eval_acceleration_l2", 0.0)),
        "straightness_error": float(epoch_row.get("eval_straightness_error", 0.0)),
        "path_length_error": float(epoch_row.get("eval_path_length_error", 0.0)),
        "turning_point_error": float(epoch_row.get("eval_turning_point_error", 0.0)),
        "loss_total": float(epoch_row["eval_loss_total"]),
    }


def _checkpoint_is_better(
    *,
    mode: str,
    epoch_row: Mapping[str, Any],
    current_best_eval_loss: float,
    current_best_chunk_tuple: tuple[float, ...] | None,
) -> tuple[bool, tuple[float, ...] | None]:
    if str(mode) != "chunk_fidelity":
        return float(epoch_row["eval_loss_total"]) < float(
            current_best_eval_loss
        ), current_best_chunk_tuple
    candidate_tuple = chunk_metrics_for_checkpoint_selection(
        _checkpoint_metrics_from_epoch(epoch_row)
    )
    if current_best_chunk_tuple is None or tuple(candidate_tuple) < tuple(current_best_chunk_tuple):
        return True, tuple(candidate_tuple)
    return False, current_best_chunk_tuple


def train_act_policy(config: ActTrainConfig) -> Path:
    if str(config.checkpoint_selection_mode) not in {"eval_loss", "chunk_fidelity"}:
        raise ValueError(
            f"Unsupported checkpoint_selection_mode={config.checkpoint_selection_mode}; expected eval_loss|chunk_fidelity"  # noqa: E501
        )
    seed_everything(int(config.seed))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_distributed = bool(config.distributed) or world_size > 1
    if use_distributed and world_size <= 1:
        use_distributed = False
        world_size = 1
        rank = 0
        local_rank = 0
    if use_distributed and torch.cuda.is_available():
        torch.cuda.set_device(int(local_rank))
    if use_distributed and not _dist_is_ready():
        backend = str(config.ddp_backend).strip().lower() or "nccl"
        init_kwargs: dict[str, Any] = {"backend": backend}
        if torch.cuda.is_available():
            init_kwargs["device_id"] = int(
                local_rank
            )  # Pin NCCL rank-to-device mapping to avoid startup hangs/warnings.
        try:
            dist.init_process_group(**init_kwargs)
        except TypeError:
            init_kwargs.pop("device_id", None)  # Older torch builds may not accept device_id.
            dist.init_process_group(**init_kwargs)
    is_rank0 = rank == 0

    device = resolve_device(config.device)
    if use_distributed and torch.cuda.is_available():
        device = torch.device(f"cuda:{int(local_rank)}")

    data_config = config.to_data_config()
    if use_distributed and data_config.task_balanced:
        data_config = IndexedPolicyDataConfig(
            windows_pkl=data_config.windows_pkl,
            split=data_config.split,
            observation_keys=data_config.observation_keys,
            action_keys=data_config.action_keys,
            obs_len=data_config.obs_len,
            pred_len=data_config.pred_len,
            image_size=data_config.image_size,
            batch_size=data_config.batch_size,
            eval_ratio=data_config.eval_ratio,
            stats_samples=data_config.stats_samples,
            num_workers=data_config.num_workers,
            pin_memory=data_config.pin_memory,
            task_balanced=False,
            epoch_samples=data_config.epoch_samples,
            sampler_seed=data_config.sampler_seed,
            seed=data_config.seed,
        )
    bundle = build_policy_data_bundle(data_config)
    teacher_actions, teacher_summary = _resolve_teacher_filter(config)

    output_dir = _resolve_output_dir(config)
    if is_rank0:
        if output_dir.exists() and not config.resume_checkpoint and not config.force:
            raise FileExistsError(f"Policy output dir already exists: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        if config.resume_checkpoint and not config.resume_in_place:
            seeded_best = output_dir / "best.pt"
            if not seeded_best.exists():
                shutil.copy2(str(config.resume_checkpoint), seeded_best)
    if use_distributed:
        _dist_barrier(local_rank)

    stats = bundle.stats
    runtime = build_act_policy_runtime(
        state_dim=int(bundle.info["state_dim"]),
        action_dim=int(bundle.info["action_dim"]),
        image_size=int(config.image_size),
        pred_len=int(config.pred_len),
        device=device,
        pretrained_backbone=bool(config.pretrained_backbone),
        chunk_size=int(config.act_chunk_size),
        kl_weight=float(config.kl_weight),
    )
    model_core = runtime.policy
    train_model: torch.nn.Module = model_core
    if use_distributed:
        train_model = DDP(
            model_core,
            device_ids=[int(local_rank)] if torch.cuda.is_available() else None,
            output_device=int(local_rank) if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )
    optimizer = runtime.optimizer
    assert optimizer is not None
    for group in optimizer.param_groups:
        group["lr"] = float(config.learning_rate)
        group["weight_decay"] = float(config.weight_decay)

    start_epoch = 1
    best_eval_loss = float("inf")
    best_chunk_tuple: tuple[float, ...] | None = None
    if config.resume_checkpoint:
        checkpoint = torch.load(str(config.resume_checkpoint), map_location="cpu")
        runtime, stats = load_act_policy_runtime(checkpoint, device=device)
        model_core = runtime.policy
        train_model = model_core
        if use_distributed:
            train_model = DDP(
                model_core,
                device_ids=[int(local_rank)] if torch.cuda.is_available() else None,
                output_device=int(local_rank) if torch.cuda.is_available() else None,
                find_unused_parameters=False,
            )
        optimizer = runtime.optimizer
        assert optimizer is not None
        opt_state = checkpoint.get("optimizer_state_dict")
        if opt_state:
            optimizer.load_state_dict(opt_state)
        for group in optimizer.param_groups:
            group["lr"] = float(config.learning_rate)
            group["weight_decay"] = float(config.weight_decay)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_eval_loss = float(checkpoint.get("best_eval_loss", float("inf")))

    train_dataset = IndexedPolicyDataset(
        bundle.train_windows,
        data_config,
        teacher_action_by_window_id=teacher_actions,
    )
    eval_windows = bundle.eval_windows if bundle.eval_windows else bundle.train_windows
    if not eval_windows or (
        eval_windows is bundle.train_windows and len(eval_windows) == len(bundle.train_windows)
    ):
        if config.eval_ratio == 0.0:
            if is_rank0:
                print(
                    f"[act] Note: eval_ratio={config.eval_ratio}, using train set for evaluation (no generalization test)",  # noqa: E501
                    flush=True,
                )
        else:
            raise ValueError(
                f"No eval windows found. Expected ~{config.eval_ratio * 100:.1f}% of episodes as eval set. "  # noqa: E501
                "Check episode split logic or set eval_ratio=0 if intentional."
            )
    eval_dataset = IndexedPolicyDataset(eval_windows, data_config)
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        if use_distributed
        else None
    )
    eval_sampler = (
        DistributedSampler(
            eval_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        if use_distributed
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config.batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        drop_last=True,
        collate_fn=policy_collate,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=int(config.batch_size),
        shuffle=False,
        sampler=eval_sampler,
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        drop_last=False,
        collate_fn=policy_collate,
    )

    if is_rank0:
        (output_dir / "config.json").write_text(
            json.dumps(json_ready(asdict(config)), indent=2), encoding="utf-8"
        )
        (output_dir / "normalization_stats.json").write_text(
            json.dumps(stats.to_report(), indent=2), encoding="utf-8"
        )
        if teacher_summary is not None:
            (output_dir / "teacher_summary.json").write_text(
                json.dumps(json_ready(teacher_summary), indent=2), encoding="utf-8"
            )
    if use_distributed:
        _dist_barrier(local_rank)

    metrics_path = _metrics_path(output_dir)
    final_epoch = int(config.epochs)
    if config.resume_checkpoint and bool(config.resume_epochs_are_additional):
        final_epoch = int(start_epoch) + int(config.epochs) - 1
    best_epoch = start_epoch - 1
    stats_device = stats_device_dict(stats, device)

    train_wall_start = time.perf_counter()
    failed = False
    try:
        for epoch in range(start_epoch, int(final_epoch) + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(int(epoch))
            if eval_sampler is not None:
                eval_sampler.set_epoch(int(epoch))

            model_core.train()
            train_rows: list[dict[str, float]] = []
            train_start = time.perf_counter()
            aux_weights = {
                "velocity": float(config.shape_velocity_loss_weight),
                "acceleration": float(config.shape_acceleration_loss_weight),
                "path_length": float(config.shape_path_loss_weight),
                "oversmoothing": float(config.shape_oversmoothing_loss_weight),
                "rotation_velocity": float(config.shape_rotation_velocity_loss_weight),
            }
            for batch_idx, batch in enumerate(train_loader):
                if config.max_train_batches is not None and batch_idx >= int(
                    config.max_train_batches
                ):
                    break

                # Cyclical KL annealing (Fu et al. 2019): cycle β between 0 and kl_weight.
                if config.kl_cycle_batches > 0:
                    pos_in_cycle = batch_idx % int(config.kl_cycle_batches)
                    ramp_end = int(config.kl_cycle_batches * config.kl_cycle_ramp_frac)
                    if pos_in_cycle < ramp_end:
                        cyclic_kl = float(config.kl_weight) * (pos_in_cycle / max(ramp_end, 1))
                    else:
                        cyclic_kl = float(config.kl_weight)
                    # Update the live model config so lerobot uses the current cyclic weight.
                    _core = model_core.module if hasattr(model_core, "module") else model_core
                    _core.config.kl_weight = cyclic_kl

                # Observation dropout: randomly zero the image to force reliance on z.
                if (
                    config.obs_image_dropout > 0.0
                    and torch.rand(1).item() < config.obs_image_dropout
                ):
                    from wm_candidate_selection.policy.shared.constants import IMAGE_FEATURE_KEY

                    if IMAGE_FEATURE_KEY in batch:
                        batch = dict(batch)
                        batch[IMAGE_FEATURE_KEY] = torch.zeros_like(batch[IMAGE_FEATURE_KEY])

                norm_batch = runtime.normalize_batch(
                    batch, stats=stats_device, device=device, include_action=True
                )
                native_loss, info = train_model(norm_batch)
                tgt_tf = batch["tgt_tf"].to(device, non_blocking=True).float()
                pred_action = runtime.predict_action_chunk_live(norm_batch, stats=stats_device)
                aux_losses = differentiable_chunk_shape_losses(
                    pred_action,
                    tgt_tf,
                    action_keys=tuple(config.action_keys),
                )
                aux_valid = all(torch.isfinite(value).all().item() for value in aux_losses.values())
                loss = native_loss
                if aux_valid:
                    for key, weight in aux_weights.items():
                        if float(weight) > 0.0:
                            loss = loss + aux_losses[key] * float(weight)
                elif is_rank0:
                    print(
                        f"[act][epoch {epoch:02d}] batch {batch_idx + 1}: non-finite auxiliary shape loss detected; "  # noqa: E501
                        "falling back to native ACT loss for this batch",
                        flush=True,
                    )
                if not torch.isfinite(loss).item():
                    if torch.isfinite(native_loss).item():
                        if is_rank0:
                            print(
                                f"[act][epoch {epoch:02d}] batch {batch_idx + 1}: non-finite objective detected; "  # noqa: E501
                                "falling back to native ACT loss for this batch",
                                flush=True,
                            )
                        loss = native_loss
                    else:
                        if use_distributed:
                            loss_is_valid = torch.tensor(
                                1.0 if torch.isfinite(native_loss) else 0.0,
                                device=device,
                                dtype=torch.float32,
                            )
                            dist.all_reduce(loss_is_valid, op=dist.ReduceOp.MIN)
                            if loss_is_valid.item() < 1.0:
                                raise RuntimeError(
                                    f"Non-finite native ACT loss detected on some rank at epoch={epoch} batch={batch_idx}"  # noqa: E501
                                )
                        else:
                            raise RuntimeError(
                                f"Non-finite ACT loss at epoch={epoch} batch={batch_idx}"
                            )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                should_skip_step = False
                if runtime.grad_clip_norm > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model_core.parameters(), max_norm=runtime.grad_clip_norm
                    )
                    if not torch.isfinite(torch.tensor(grad_norm, device=device)).item():
                        should_skip_step = True
                        if is_rank0:
                            print(
                                f"[act][epoch {epoch:02d}] batch {batch_idx + 1}: non-finite gradient norm {grad_norm}; skipping update",  # noqa: E501
                                flush=True,
                            )
                if use_distributed:
                    skip_tensor = torch.tensor(
                        1.0 if should_skip_step else 0.0, device=device, dtype=torch.float32
                    )
                    dist.all_reduce(skip_tensor, op=dist.ReduceOp.MAX)
                    if skip_tensor.item() > 0.0:
                        optimizer.zero_grad(set_to_none=True)
                        continue
                elif should_skip_step:
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.step()

                row = se3_regression_metrics(
                    pred_action.detach(), tgt_tf, action_keys=tuple(config.action_keys)
                )
                row["native_loss_total"] = float(native_loss.detach().item())
                row["objective_loss_total"] = float(loss.detach().item())
                if info:
                    for key, value in info.items():
                        row[f"train_{key}"] = float(value)
                for key, value in aux_losses.items():
                    row[f"aux_{key}_loss"] = float(value.detach().item())
                train_rows.append(row)
                if (
                    is_rank0
                    and int(config.log_interval_batches) > 0
                    and ((batch_idx + 1) % int(config.log_interval_batches) == 0)
                ):
                    elapsed = time.perf_counter() - train_start
                    mean_native = float(
                        np.mean([entry["native_loss_total"] for entry in train_rows])
                    )
                    mean_objective = float(
                        np.mean([entry["objective_loss_total"] for entry in train_rows])
                    )
                    mean_l2 = float(np.mean([entry["translation_l2"] for entry in train_rows]))
                    print(
                        f"[act][epoch {epoch:02d}] batch {batch_idx + 1}/{len(train_loader)} "
                        f"loss={mean_native:.4f} objective={mean_objective:.4f} translation_l2={mean_l2:.4f} "  # noqa: E501
                        f"batches_per_s={len(train_rows) / max(elapsed, 1e-6):.3f}",
                        flush=True,
                    )

            train_elapsed = time.perf_counter() - train_start
            if not train_rows:
                raise RuntimeError("Training produced no batches")

            train_summary = {
                "train_native_loss": float(
                    np.mean([row["native_loss_total"] for row in train_rows])
                ),
                "train_objective_loss": float(
                    np.mean([row["objective_loss_total"] for row in train_rows])
                ),
                "train_loss_total": float(np.mean([row["loss_total"] for row in train_rows])),
                "train_translation_l2": float(
                    np.mean([row["translation_l2"] for row in train_rows])
                ),
                "train_rotation_deg_mean": float(
                    np.mean([row["rotation_deg_mean"] for row in train_rows])
                ),
            }
            for key in (
                "aux_velocity_loss",
                "aux_acceleration_loss",
                "aux_path_length_loss",
                "aux_oversmoothing_loss",
                "aux_rotation_velocity_loss",
            ):
                if all(key in row for row in train_rows):
                    train_summary[f"train_{key}"] = float(np.mean([row[key] for row in train_rows]))
            train_summary = _reduce_mean_dict(train_summary, device)

            eval_summary, eval_elapsed = _evaluate_epoch(
                runtime,
                eval_loader,
                stats=stats_device,
                device=device,
                action_keys=tuple(config.action_keys),
                max_eval_batches=config.max_eval_batches,
            )

            _gpu_peak_mb = (
                (torch.cuda.max_memory_allocated() / (1024**2))
                if torch.cuda.is_available()
                else None
            )
            epoch_row = {
                "epoch": int(epoch),
                "train_native_loss": float(train_summary["train_native_loss"]),
                "train_objective_loss": float(train_summary["train_objective_loss"]),
                "train_loss_total": float(train_summary["train_loss_total"]),
                "train_translation_l2": float(train_summary["train_translation_l2"]),
                "train_rotation_deg_mean": float(train_summary["train_rotation_deg_mean"]),
                "train_batches_per_s": float(len(train_rows) / max(train_elapsed, 1e-6)),
                "eval_loss_total": float(eval_summary["loss_total"]),
                "eval_translation_l2": float(eval_summary["translation_l2"]),
                "eval_rotation_deg_mean": float(eval_summary["rotation_deg_mean"]),
                "eval_rotation_deg_median": float(eval_summary["rotation_deg_median"]),
                "eval_batches_per_s": float(eval_summary["eval_batches_per_s"]),
                "params_m": round(count_parameters(model_core) / 1_000_000.0, 4),
                "params_mib": round(parameter_mib(model_core), 2),
                "lerobot_version": runtime.lerobot_version,
                "backbone_weights": runtime.backbone_weights,
                "distributed": bool(use_distributed),
                "world_size": int(world_size),
                "checkpoint_selection_mode": str(config.checkpoint_selection_mode),
                "train_epoch_elapsed_s": round(float(train_elapsed), 3),
                "gpu_peak_memory_mb": round(float(_gpu_peak_mb), 1)
                if _gpu_peak_mb is not None
                else None,
            }
            for key in (
                "train_aux_velocity_loss",
                "train_aux_acceleration_loss",
                "train_aux_path_length_loss",
                "train_aux_oversmoothing_loss",
                "train_aux_rotation_velocity_loss",
            ):
                if key in train_summary:
                    epoch_row[key] = float(train_summary[key])
            for key, value in eval_summary.items():
                if key not in {
                    "loss_total",
                    "translation_l2",
                    "rotation_deg_mean",
                    "rotation_deg_median",
                    "eval_batches_per_s",
                }:
                    epoch_row[f"eval_{key}"] = float(value)

            if is_rank0:
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(epoch_row) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())

            checkpoint_payload = _checkpoint_payload(
                runtime=runtime,
                optimizer=optimizer,
                config=config,
                bundle_info=bundle.info,
                stats=stats,
                epoch=epoch,
                best_eval_loss=min(best_eval_loss, epoch_row["eval_loss_total"]),
            )
            if is_rank0:
                _save_checkpoint(output_dir / "last.pt", checkpoint_payload)

            should_promote, candidate_best_tuple = _checkpoint_is_better(
                mode=str(config.checkpoint_selection_mode),
                epoch_row=epoch_row,
                current_best_eval_loss=best_eval_loss,
                current_best_chunk_tuple=best_chunk_tuple,
            )
            if should_promote:
                best_eval_loss = float(epoch_row["eval_loss_total"])
                best_chunk_tuple = candidate_best_tuple
                best_epoch = int(epoch)
                if is_rank0:
                    checkpoint_payload = _checkpoint_payload(
                        runtime=runtime,
                        optimizer=optimizer,
                        config=config,
                        bundle_info=bundle.info,
                        stats=stats,
                        epoch=epoch,
                        best_eval_loss=best_eval_loss,
                    )
                    _save_checkpoint(output_dir / "best.pt", checkpoint_payload)
    except RuntimeError:
        failed = True
        raise
    finally:
        if use_distributed and _dist_is_ready():
            if not failed:
                try:
                    _dist_barrier(local_rank)
                except Exception:
                    pass
            dist.destroy_process_group()

    if is_rank0:
        _write_manifest(
            output_dir,
            config=config,
            bundle_info=bundle.info,
            best_epoch=best_epoch,
            best_eval_loss=best_eval_loss,
            total_train_wall_seconds=round(time.perf_counter() - train_wall_start, 3),
        )
    return output_dir
