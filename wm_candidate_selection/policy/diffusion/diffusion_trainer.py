"""Training loop for Diffusion Policy with Transformer backbone (DP-T).

Mirrors the structure of trainer.py (ACT) but uses DiffusionPolicyRuntime
and DDPM training loss (predict noise epsilon at random timestep).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from wm_candidate_selection.policy.diffusion.diffusion import (
    DiffusionPolicyRuntime,
    build_diffusion_runtime,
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
from wm_candidate_selection.policy.shared.normalization import NormalizationStats, stats_to_device
from wm_candidate_selection.utils.paths import BenchmarkPaths


@dataclass(frozen=True)
class DiffusionTrainConfig:
    """Diffusion Policy training configuration.

    Note on num_workers and pin_memory: With num_workers=4 and pin_memory=True,
    approximately 256MB of GPU memory is pinned for data prefetching. Batch size 16
    requires 8GB+ GPU VRAM. For GPUs with <8GB, reduce num_workers to 0 or 2.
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
    learning_rate: float = 1e-4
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
    distributed: bool = False
    device: str = "auto"
    output_root: str | None = None
    run_name: str = DEFAULT_POLICY_RUN_NAME
    run_id: str | None = None
    resume_checkpoint: str | None = None
    resume_in_place: bool = False
    resume_epochs_are_additional: bool = False
    force: bool = False
    max_train_batches: int | None = None
    max_eval_batches: int | None = 200
    log_interval_batches: int = 50
    # Noise model hyper-parameters
    obs_feat_dim: int = 512
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 6
    d_cond: int = 256
    dropout: float = 0.1
    num_train_timesteps: int = 100
    num_inference_steps: int = 10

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


def _resolve_output_dir(config: DiffusionTrainConfig) -> Path:
    if config.resume_checkpoint and bool(config.resume_in_place):
        return Path(str(config.resume_checkpoint)).resolve().parent
    output_root = Path(
        config.output_root
        or (BenchmarkPaths.from_env().runs_root / "policies" / "diffusion" / "training")
    )
    run_id = str(config.run_id or time.strftime("%Y%m%d-%H%M%S"))
    return output_root / str(config.split) / str(config.run_name) / run_id


def _unwrap_module(m: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module, unwrapping DDP if needed."""
    return m.module if isinstance(m, DDP) else m


def _checkpoint_payload(
    *,
    runtime: DiffusionPolicyRuntime,
    config: DiffusionTrainConfig,
    bundle_info: Mapping[str, Any],
    stats: NormalizationStats,
    epoch: int,
    best_eval_loss: float,
) -> dict[str, Any]:
    return {
        "schema_version": "wm_candidate_selection.policy_diffusion_checkpoint.v1",
        "epoch": int(epoch),
        "best_eval_loss": float(best_eval_loss),
        "config": json_ready(asdict(config)),
        "policy_config": {
            "state_dim": int(bundle_info["state_dim"]),
            "action_dim": int(bundle_info["action_dim"]),
            "image_size": int(config.image_size),
            "pred_len": int(config.pred_len),
            "obs_feat_dim": int(config.obs_feat_dim),
            "d_model": int(config.d_model),
            "n_heads": int(config.n_heads),
            "n_layers": int(config.n_layers),
            "d_cond": int(config.d_cond),
            "dropout": float(config.dropout),
            "num_train_timesteps": int(config.num_train_timesteps),
            "num_inference_steps": int(config.num_inference_steps),
            "pretrained_backbone": bool(config.pretrained_backbone),
            "observation_keys": list(config.observation_keys),
            "action_keys": list(config.action_keys),
        },
        "normalization_stats": stats.to_report(),
        "bundle_info": json_ready(dict(bundle_info)),
        # Unwrap DDP so checkpoint is loadable on any world_size (including single GPU)
        "obs_encoder_state_dict": _unwrap_module(runtime.obs_encoder).state_dict(),
        "noise_model_state_dict": _unwrap_module(runtime.noise_model).state_dict(),
        "optimizer_state_dict": runtime.optimizer.state_dict()
        if runtime.optimizer is not None
        else None,
    }


def _evaluate_epoch(
    runtime: DiffusionPolicyRuntime,
    loader: DataLoader,
    *,
    stats: Mapping[str, torch.Tensor],
    device: torch.device,
    max_eval_batches: int | None,
) -> float:
    runtime.obs_encoder.eval()
    runtime.noise_model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_eval_batches is not None and batch_idx >= int(max_eval_batches):
                break
            norm_obs = runtime.normalize_batch(
                batch, stats=stats, device=device, include_action=True
            )
            loss = runtime.compute_loss(norm_obs, device=device)
            total_loss += float(loss.item())
            n_batches += 1
    if n_batches == 0:
        raise RuntimeError(
            "Evaluation produced no batches (empty eval loader or max_eval_batches=0)"
        )
    return total_loss / float(n_batches)


def _dist_is_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _dist_barrier(local_rank: int | None = None) -> None:
    if not _dist_is_ready():
        return
    if torch.cuda.is_available() and local_rank is not None:
        dist.barrier(device_ids=[int(local_rank)])
    else:
        dist.barrier()


def train_diffusion(config: DiffusionTrainConfig) -> Path:
    """Run the full DP-T training loop; returns the output directory."""
    seed_everything(config.seed)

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
        import datetime

        init_kwargs: dict[str, Any] = {
            "backend": "nccl" if torch.cuda.is_available() else "gloo",
            # Rank-0 runs eval while non-rank-0 waits at barrier; default 600s timeout
            # is too short for large eval sets. 2-hour timeout covers any realistic eval.
            "timeout": datetime.timedelta(hours=2),
        }
        if torch.cuda.is_available():
            init_kwargs["device_id"] = torch.device(f"cuda:{int(local_rank)}")
        dist.init_process_group(**init_kwargs)
    is_rank0 = rank == 0

    device: torch.device
    if use_distributed and torch.cuda.is_available():
        device = torch.device(f"cuda:{int(local_rank)}")
    else:
        device = resolve_device(config.device)

    # Data. build bundle for stats and windows, then create our own loaders with DistributedSampler
    bundle = build_policy_data_bundle(config.to_data_config())
    stats = bundle.stats
    stats_device = stats_to_device(stats, device)
    bundle_info: dict[str, Any] = bundle.info

    train_dataset = IndexedPolicyDataset(bundle.train_windows, config.to_data_config())
    eval_windows = bundle.eval_windows if bundle.eval_windows else bundle.train_windows
    eval_dataset = IndexedPolicyDataset(eval_windows, config.to_data_config())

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

    _use_persistent = int(config.num_workers) > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config.batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        persistent_workers=_use_persistent,
        prefetch_factor=4 if _use_persistent else None,
        drop_last=True,
        collate_fn=policy_collate,
    )
    # Eval always runs on the full set from rank 0 only. no DistributedSampler so
    # the loss is representative of the whole eval split, not just rank 0's shard.
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=int(config.batch_size),
        shuffle=False,
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        persistent_workers=_use_persistent,
        prefetch_factor=4 if _use_persistent else None,
        drop_last=False,
        collate_fn=policy_collate,
    )

    output_dir = _resolve_output_dir(config)
    if is_rank0:
        if (
            output_dir.exists()
            and any(output_dir.iterdir())
            and not config.force
            and not config.resume_checkpoint
        ):
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Use --force to overwrite."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
    if use_distributed:
        _dist_barrier(local_rank)

    # Build runtime
    runtime = build_diffusion_runtime(
        state_dim=int(bundle_info["state_dim"]),
        action_dim=int(bundle_info["action_dim"]),
        image_size=int(config.image_size),
        pred_len=int(config.pred_len),
        device=device,
        obs_feat_dim=int(config.obs_feat_dim),
        d_model=int(config.d_model),
        n_heads=int(config.n_heads),
        n_layers=int(config.n_layers),
        d_cond=int(config.d_cond),
        dropout=float(config.dropout),
        num_train_timesteps=int(config.num_train_timesteps),
        num_inference_steps=int(config.num_inference_steps),
        learning_rate=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
        pretrained_backbone=bool(config.pretrained_backbone),
    )

    start_epoch = 0
    best_eval_loss = float("inf")

    # Resume before DDP wrapping so state_dict keys match the raw module (no "module." prefix).
    if config.resume_checkpoint:
        ckpt = torch.load(config.resume_checkpoint, map_location="cpu")
        runtime.obs_encoder.load_state_dict(ckpt["obs_encoder_state_dict"])
        runtime.noise_model.load_state_dict(ckpt["noise_model_state_dict"])
        if ckpt.get("optimizer_state_dict") and runtime.optimizer is not None:
            runtime.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_eval_loss = float(ckpt.get("best_eval_loss", float("inf")))
        if is_rank0:
            print(
                f"[diffusion] Resuming from epoch {start_epoch}, best_eval_loss={best_eval_loss:.6f}"  # noqa: E501
            )

    # Wrap both sub-models in DDP so compute_loss forward calls sync gradients.
    # Reassigning runtime attributes routes runtime.compute_loss() through DDP.
    # _checkpoint_payload uses _unwrap_module() to save clean state dicts.
    if use_distributed:
        runtime.obs_encoder = DDP(
            runtime.obs_encoder,
            device_ids=[int(local_rank)] if torch.cuda.is_available() else None,
            output_device=int(local_rank) if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )
        runtime.noise_model = DDP(
            runtime.noise_model,
            device_ids=[int(local_rank)] if torch.cuda.is_available() else None,
            output_device=int(local_rank) if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )

    metrics_path = output_dir / "metrics.jsonl"
    train_wall_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if is_rank0:
        enc_params = count_parameters(runtime.obs_encoder)
        mdl_params = count_parameters(runtime.noise_model)
        print(
            f"[diffusion] obs_encoder={enc_params:,} params ({parameter_mib(runtime.obs_encoder):.1f} MiB)  "  # noqa: E501
            f"noise_model={mdl_params:,} params ({parameter_mib(runtime.noise_model):.1f} MiB)"
        )
        if use_distributed:
            print(
                f"[diffusion] DDP enabled: world_size={world_size}, rank={rank}, local_rank={local_rank}"  # noqa: E501
            )

    final_epoch = int(config.epochs)
    if config.resume_checkpoint and bool(config.resume_epochs_are_additional):
        final_epoch = int(start_epoch) + int(config.epochs)

    for epoch in range(start_epoch, final_epoch):
        if train_sampler is not None:
            train_sampler.set_epoch(int(epoch))

        runtime.obs_encoder.train()
        runtime.noise_model.train()
        epoch_loss = 0.0
        n_train = 0
        epoch_start = time.perf_counter()

        for batch_idx, batch in enumerate(train_loader):
            if config.max_train_batches is not None and batch_idx >= int(config.max_train_batches):
                break
            norm_obs = runtime.normalize_batch(
                batch, stats=stats_device, device=device, include_action=True
            )
            # compute_loss uses runtime.obs_encoder / runtime.noise_model internally;
            # with DDP wrappers those forward calls go through DDP for gradient sync.
            loss = runtime.compute_loss(norm_obs, device=device)
            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch} batch {batch_idx}: {float(loss.item())}"
                )
            assert runtime.optimizer is not None
            runtime.optimizer.zero_grad()
            loss.backward()
            all_params = list(_unwrap_module(runtime.obs_encoder).parameters()) + list(
                _unwrap_module(runtime.noise_model).parameters()
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(all_params, runtime.grad_clip_norm)
            if not torch.isfinite(torch.tensor(grad_norm)).item():
                raise RuntimeError(
                    f"Non-finite gradient norm at epoch {epoch} batch {batch_idx}: {grad_norm}"
                )
            runtime.optimizer.step()
            epoch_loss += float(loss.item())
            n_train += 1

            if is_rank0 and (batch_idx + 1) % config.log_interval_batches == 0:
                elapsed = time.perf_counter() - epoch_start
                bps = (batch_idx + 1) / max(elapsed, 1e-6)
                print(
                    f"  [epoch {epoch + 1}/{config.epochs} batch {batch_idx + 1}] "
                    f"loss={epoch_loss / n_train:.5f}  {bps:.1f} batch/s"
                )

        train_loss = epoch_loss / max(n_train, 1)

        # Sync train loss across ranks so rank-0 log is the global mean
        if use_distributed:
            loss_tensor = torch.tensor(train_loss, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            train_loss = float(loss_tensor.item()) / world_size

        epoch_elapsed = time.perf_counter() - epoch_start

        # Eval runs only on rank 0 against the full eval set (no shard splitting).
        # Non-rank-0 processes wait at the barrier below.
        if is_rank0:
            eval_loss = _evaluate_epoch(
                runtime,
                eval_loader,
                stats=stats_device,
                device=device,
                max_eval_batches=config.max_eval_batches,
            )
            row: dict[str, Any] = {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "eval_loss": float(eval_loss),
                "train_epoch_elapsed_s": float(epoch_elapsed),
            }
            if torch.cuda.is_available():
                row["gpu_peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1024**2

            with metrics_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")

            print(
                f"[epoch {epoch + 1}/{config.epochs}] train_loss={train_loss:.5f}  "
                f"eval_loss={eval_loss:.5f}  elapsed={epoch_elapsed:.1f}s"
            )

            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                ckpt = _checkpoint_payload(
                    runtime=runtime,
                    config=config,
                    bundle_info=bundle_info,
                    stats=stats,
                    epoch=epoch,
                    best_eval_loss=best_eval_loss,
                )
                torch.save(ckpt, output_dir / "checkpoint_best.pt")
                print(f"  ↑ new best eval_loss={best_eval_loss:.6f}")
            else:
                ckpt = _checkpoint_payload(
                    runtime=runtime,
                    config=config,
                    bundle_info=bundle_info,
                    stats=stats,
                    epoch=epoch,
                    best_eval_loss=best_eval_loss,
                )

            torch.save(ckpt, output_dir / "checkpoint_latest.pt")

        # All ranks must reach this barrier before advancing to the next epoch
        # or teardown. Without it, non-rank-0 would exit the epoch loop and call
        # destroy_process_group while rank-0 is still in its eval pass.
        if use_distributed:
            _dist_barrier(local_rank)

    if use_distributed:
        dist.destroy_process_group()

    total_wall = time.perf_counter() - train_wall_start
    if is_rank0:
        manifest = {
            "schema_version": "wm_candidate_selection.diffusion_trainer_manifest.v1",
            "split": config.split,
            "run_name": config.run_name,
            "epochs": config.epochs,
            "best_eval_loss": float(best_eval_loss),
            "total_train_wall_seconds": float(total_wall),
            "output_dir": str(output_dir),
        }
        if torch.cuda.is_available():
            manifest["gpu_peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1024**2
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    return output_dir
