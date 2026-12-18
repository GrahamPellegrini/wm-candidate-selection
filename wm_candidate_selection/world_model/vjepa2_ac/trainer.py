from __future__ import annotations

import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from tqdm.auto import tqdm

from wm_candidate_selection.world_model.evaluation_contract import file_sha256
from wm_candidate_selection.world_model.vjepa2_ac.ac_model import (
    ActionConditionedTransition,
    transition_loss,
)
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import ActionConditioningSpec
from wm_candidate_selection.world_model.vjepa2_ac.common import slugify
from wm_candidate_selection.world_model.vjepa2_ac.training_io import (
    TransitionBundle,
    TransitionPair,
    load_transition_bundle,
)


class TransitionDataset(Dataset):
    def __init__(self, *, embeddings: np.memmap, pairs: list[TransitionPair]) -> None:
        self._embeddings = embeddings
        self._pairs = pairs

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        pair = self._pairs[int(idx)]
        z_curr = np.array(self._embeddings[int(pair.idx_curr)], dtype=np.float32, copy=True)
        z_next = np.array(self._embeddings[int(pair.idx_next)], dtype=np.float32, copy=True)
        return {
            "z_curr": torch.from_numpy(z_curr),
            "action": torch.from_numpy(np.asarray(pair.action_vec, dtype=np.float32)),
            "mask": torch.from_numpy(np.asarray(pair.mask_vec, dtype=np.float32)),
            "z_next": torch.from_numpy(z_next),
        }


class DeterministicExposureSampler(Sampler[int]):
    """Emit an exact, deterministic global exposure stream partitioned by rank."""

    def __init__(
        self,
        *,
        dataset_size: int,
        global_items: int,
        seed: int,
        rank: int,
        world_size: int,
    ) -> None:
        if int(dataset_size) <= 0:
            raise ValueError("dataset_size must be positive")
        if int(global_items) <= 0:
            raise ValueError("global_items must be positive")
        if int(global_items) % int(world_size) != 0:
            raise ValueError(
                f"stage_exposure_items={global_items} must be divisible by world_size={world_size}"
            )
        rng = np.random.default_rng(int(seed))
        stream: list[int] = []
        while len(stream) < int(global_items):
            stream.extend(int(item) for item in rng.permutation(int(dataset_size)))
        self._indices = stream[: int(global_items)][int(rank) :: int(world_size)]

    def __iter__(self):
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cosine_weight: float,
    epoch: int,
    total_epochs: int,
    optimizer: AdamW | None,
    show_progress: bool,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)
    phase = "train" if is_train else "val  "
    total_loss = 0.0
    total_mse = 0.0
    total_cos = 0.0
    steps = 0
    items = 0
    progress = tqdm(
        loader,
        desc=f"{phase} {epoch}/{total_epochs}",
        leave=False,
        disable=(not bool(show_progress)),
    )
    with torch.set_grad_enabled(is_train):
        for batch in progress:
            z_curr = batch["z_curr"].to(device, non_blocking=True)
            action = batch["action"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            z_next = batch["z_next"].to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
            pred = model(z_curr, action, mask)
            loss, mse, cos = transition_loss(pred, z_next, cosine_weight=float(cosine_weight))
            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.detach().item())
            total_mse += float(mse.item())
            total_cos += float(cos.item())
            steps += 1
            items += int(z_curr.shape[0])
            progress.set_postfix(loss=f"{(total_loss / max(1, steps)):.4f}")
    progress.close()
    denom = float(max(1, steps))
    return {
        "loss": total_loss / denom,
        "mse": total_mse / denom,
        "cos": total_cos / denom,
        "items": int(items),
        "steps": int(steps),
    }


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


def _reduce_sum_int(value: int, device: torch.device) -> int:
    if not _dist_is_ready():
        return int(value)
    tensor = torch.tensor([int(value)], dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return int(tensor.item())


def _checkpoint_payload(
    *,
    epoch: int,
    model: nn.Module,
    optimizer: AdamW,
    best_val_loss: float,
    latent_dim: int,
    action_dim: int,
    mask_dim: int,
    hidden_dim: int,
    dropout: float,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": float(best_val_loss),
        "provenance": dict(provenance),
        "config": {
            "latent_dim": int(latent_dim),
            "action_dim": int(action_dim),
            "mask_dim": int(mask_dim),
            "hidden_dim": int(hidden_dim),
            "dropout": float(dropout),
        },
    }


def _adapter_payload(
    *,
    checkpoint: Path,
    member_checkpoints: list[Path],
    latent_dim: int,
    action_dim: int,
    mask_dim: int,
    action_spec: ActionConditioningSpec,
) -> dict[str, Any]:
    is_ensemble = len(member_checkpoints) > 1
    return {
        "schema_version": "wm_candidate_selection.vjepa2_ac_adapter.v2",
        "mode": ("ensemble" if is_ensemble else "single"),
        "checkpoint": str(checkpoint),
        "member_checkpoints": [str(path) for path in member_checkpoints],
        "uncertainty_method": ("ensemble_l2_disagreement" if is_ensemble else "none"),
        "latent_dim": int(latent_dim),
        "action_dim": int(action_dim),
        "mask_dim": int(mask_dim),
        "action_repr": str(action_spec.action_repr),
        "action_keys": list(action_spec.action_keys),
        "obs_len": int(action_spec.obs_len),
        "pred_len": int(action_spec.pred_len),
        "policy_context_layout": [
            "latent_t",
            "predicted_latent_t_plus_1",
            "delta_pred_minus_current",
        ],
    }


def _resolve_training_output_dir(
    *,
    output_root: Path,
    split_name: str,
    source_manifest: dict[str, Any],
    run_name: str | None,
) -> Path:
    source_build = str(source_manifest.get("build_id", "unknown"))
    pipeline_id = slugify(run_name, fallback="vjepa2_ac_head") if run_name else "vjepa2_ac_head"
    return Path(output_root) / str(split_name) / pipeline_id / source_build


def _bootstrap_pairs(
    pairs: list[TransitionPair], *, fraction: float, seed: int
) -> list[TransitionPair]:
    if not pairs:
        return []
    if float(fraction) >= 0.999:
        return list(pairs)
    count = max(1, int(round(len(pairs) * max(0.0, float(fraction)))))
    rng = np.random.default_rng(int(seed))
    indices = rng.choice(len(pairs), size=count, replace=True)
    return [pairs[int(idx)] for idx in indices]


def _train_member(
    *,
    embeddings: np.memmap,
    train_pairs: list[TransitionPair],
    val_pairs: list[TransitionPair],
    latent_dim: int,
    action_dim: int,
    mask_dim: int,
    hidden_dim: int,
    dropout: float,
    batch_size: int,
    num_workers: int,
    learning_rate: float,
    weight_decay: float,
    cosine_weight: float,
    epochs: int,
    patience: int,
    min_delta: float,
    train_device: torch.device,
    out_dir: Path,
    rank: int,
    local_rank: int,
    world_size: int,
    use_distributed: bool,
    resume_checkpoint: Path | None,
    seed: int,
    stage_exposure_items: int | None,
    curriculum_condition: str | None,
    curriculum_stage: int | None,
    source_world_model_dir: Path,
    episode_split_manifest: Path | None,
    train_episode_allowlist: Path | None,
) -> dict[str, Any]:
    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"
    metrics_path = out_dir / "metrics.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    pin_memory = torch.cuda.is_available()
    train_dataset = TransitionDataset(embeddings=embeddings, pairs=train_pairs)
    val_dataset = TransitionDataset(embeddings=embeddings, pairs=val_pairs)
    fixed_exposure_sampler = None
    if stage_exposure_items is not None:
        fixed_exposure_sampler = DeterministicExposureSampler(
            dataset_size=len(train_dataset),
            global_items=int(stage_exposure_items),
            seed=int(seed),
            rank=int(rank),
            world_size=int(world_size),
        )
    train_sampler = fixed_exposure_sampler
    if train_sampler is None and use_distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )
    val_sampler = (
        DistributedSampler(
            val_dataset,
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
        batch_size=int(batch_size),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(batch_size),
        shuffle=False,
        sampler=val_sampler,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
        drop_last=False,
    )

    model_core = ActionConditionedTransition(
        latent_dim=int(latent_dim),
        action_dim=int(action_dim),
        mask_dim=int(mask_dim),
        hidden_dim=int(hidden_dim),
        dropout=float(dropout),
    ).to(train_device)
    model: nn.Module = model_core
    if use_distributed:
        model = DDP(
            model_core,
            device_ids=[int(local_rank)] if torch.cuda.is_available() else None,
            output_device=int(local_rank) if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )
    optimizer = AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    resumed_from: str | None = None
    parent_checkpoint_sha256: str | None = None
    parent_lifetime_items = 0
    if resume_checkpoint is not None:
        checkpoint = torch.load(str(resume_checkpoint), map_location=train_device)
        model_core.load_state_dict(checkpoint["model_state_dict"])
        opt_state = checkpoint.get("optimizer_state_dict")
        if opt_state is not None:
            optimizer.load_state_dict(opt_state)
        resumed_from = str(resume_checkpoint)
        parent_checkpoint_sha256 = file_sha256(Path(resume_checkpoint))
        parent_provenance = checkpoint.get("provenance", {})
        parent_lifetime_items = int(parent_provenance.get("train_items_consumed_lifetime", 0))
    is_rank0 = rank == 0

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    epochs_completed = 0
    stage_items_consumed = 0
    optimizer_steps_completed = 0
    effective_epochs = 1 if stage_exposure_items is not None else int(epochs)
    for epoch in range(1, int(effective_epochs) + 1):
        epochs_completed = int(epoch)
        if isinstance(train_sampler, DistributedSampler):
            train_sampler.set_epoch(int(epoch))
        if val_sampler is not None:
            val_sampler.set_epoch(int(epoch))

        train_stats = _run_epoch(
            model=model,
            loader=train_loader,
            device=train_device,
            cosine_weight=float(cosine_weight),
            epoch=int(epoch),
            total_epochs=int(effective_epochs),
            optimizer=optimizer,
            show_progress=is_rank0,
        )
        val_stats = _run_epoch(
            model=model,
            loader=val_loader,
            device=train_device,
            cosine_weight=float(cosine_weight),
            epoch=int(epoch),
            total_epochs=int(effective_epochs),
            optimizer=None,
            show_progress=is_rank0,
        )
        local_train_items = int(train_stats.pop("items"))
        local_train_steps = int(train_stats.pop("steps"))
        train_stats = _reduce_mean_dict(train_stats, train_device)
        val_stats.pop("items")
        val_stats.pop("steps")
        val_stats = _reduce_mean_dict(val_stats, train_device)
        epoch_train_items = _reduce_sum_int(local_train_items, train_device)
        stage_items_consumed += int(epoch_train_items)
        optimizer_steps_completed += int(local_train_steps)
        provenance = {
            "schema_version": "wm_candidate_selection.vjepa2_ac_checkpoint_provenance.v1",
            "curriculum_condition": curriculum_condition,
            "curriculum_stage": curriculum_stage,
            "seed": int(seed),
            "stage_exposure_items_requested": stage_exposure_items,
            "train_items_consumed_stage": int(stage_items_consumed),
            "train_items_consumed_lifetime": int(parent_lifetime_items + stage_items_consumed),
            "optimizer_steps_completed_stage": int(optimizer_steps_completed),
            "parent_checkpoint": resumed_from,
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "source_world_model_dir": str(source_world_model_dir),
            "episode_split_manifest": (
                None if episode_split_manifest is None else str(episode_split_manifest)
            ),
            "episode_split_manifest_sha256": (
                None if episode_split_manifest is None else file_sha256(episode_split_manifest)
            ),
            "train_episode_allowlist": (
                None if train_episode_allowlist is None else str(train_episode_allowlist)
            ),
            "train_episode_allowlist_sha256": (
                None if train_episode_allowlist is None else file_sha256(train_episode_allowlist)
            ),
        }
        row = {
            "epoch": int(epoch),
            "train_loss": float(train_stats["loss"]),
            "train_mse": float(train_stats["mse"]),
            "train_cos": float(train_stats["cos"]),
            "val_loss": float(val_stats["loss"]),
            "val_mse": float(val_stats["mse"]),
            "val_cos": float(val_stats["cos"]),
            "train_items_consumed_epoch": int(epoch_train_items),
            "train_items_consumed_stage": int(stage_items_consumed),
            "train_items_consumed_lifetime": int(parent_lifetime_items + stage_items_consumed),
            "optimizer_steps_completed_stage": int(optimizer_steps_completed),
        }
        if is_rank0:
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

        improved = (best_val - float(val_stats["loss"])) > float(min_delta)
        if improved:
            best_val = float(val_stats["loss"])
            best_epoch = int(epoch)
            bad_epochs = 0
            if is_rank0:
                torch.save(
                    _checkpoint_payload(
                        epoch=int(epoch),
                        model=model.module if isinstance(model, DDP) else model,
                        optimizer=optimizer,
                        best_val_loss=float(best_val),
                        latent_dim=int(latent_dim),
                        action_dim=int(action_dim),
                        mask_dim=int(mask_dim),
                        hidden_dim=int(hidden_dim),
                        dropout=float(dropout),
                        provenance=provenance,
                    ),
                    best_ckpt,
                )
        else:
            bad_epochs += 1

        if is_rank0:
            torch.save(
                _checkpoint_payload(
                    epoch=int(epoch),
                    model=model.module if isinstance(model, DDP) else model,
                    optimizer=optimizer,
                    best_val_loss=float(best_val),
                    latent_dim=int(latent_dim),
                    action_dim=int(action_dim),
                    mask_dim=int(mask_dim),
                    hidden_dim=int(hidden_dim),
                    dropout=float(dropout),
                    provenance=provenance,
                ),
                last_ckpt,
            )
            print(
                f"epoch {epoch:03d} | train={train_stats['loss']:.6f} | "
                f"val={val_stats['loss']:.6f} | "
                f"best={best_val:.6f} (e{best_epoch}) | bad_epochs={bad_epochs}/{patience}",
                flush=True,
            )
            if stage_exposure_items is None and bad_epochs >= int(patience):
                print(
                    f"Early stop triggered at epoch {epoch} "
                    f"(patience={patience}, min_delta={min_delta})",
                    flush=True,
                )
        if stage_exposure_items is None and bad_epochs >= int(patience):
            break
    if use_distributed and _dist_is_ready():
        dist.barrier()
    return {
        "best_ckpt": best_ckpt,
        "last_ckpt": last_ckpt,
        "metrics_path": metrics_path,
        "best_val": float(best_val),
        "best_epoch": int(best_epoch),
        "epochs_completed": int(epochs_completed),
        "train_pairs": int(len(train_pairs)),
        "val_pairs": int(len(val_pairs)),
        "resumed_from": resumed_from,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "train_items_consumed_stage": int(stage_items_consumed),
        "train_items_consumed_lifetime": int(parent_lifetime_items + stage_items_consumed),
        "optimizer_steps_completed_stage": int(optimizer_steps_completed),
    }


def train_action_conditioned_model(
    *,
    split_name: str,
    world_model_dir: Path | None,
    windows_pkl: Path | None,
    output_root: Path,
    action_repr: str,
    action_keys: tuple[str, ...],
    obs_len: int,
    pred_len: int,
    val_ratio: float,
    max_pairs: int | None,
    seed: int,
    episode_split_manifest: Path | None,
    train_episode_allowlist: Path | None,
    transition_pairs_cache: Path | None,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    hidden_dim: int,
    dropout: float,
    patience: int,
    min_delta: float,
    cosine_weight: float,
    device: str,
    num_workers: int,
    run_name: str | None,
    resume_checkpoint: Path | None,
    stage_exposure_items: int | None,
    curriculum_condition: str | None,
    curriculum_stage: int | None,
    force: bool,
    distributed: bool,
    ddp_backend: str,
    ensemble_size: int,
    bootstrap_fraction: float,
    member_seed_stride: int,
) -> Path:
    _seed_everything(int(seed))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_distributed = bool(distributed) or world_size > 1
    if use_distributed and world_size <= 1:
        world_size = 1
        rank = 0
        local_rank = 0
        use_distributed = False
    if use_distributed and (not _dist_is_ready()):
        backend = str(ddp_backend).strip().lower() or "nccl"
        dist.init_process_group(backend=backend)

    bundle: TransitionBundle = load_transition_bundle(
        split_name=str(split_name),
        world_model_dir=world_model_dir,
        windows_pkl=windows_pkl,
        action_repr=str(action_repr),
        action_keys=tuple(str(key) for key in action_keys),
        obs_len=int(obs_len),
        pred_len=int(pred_len),
        val_ratio=float(val_ratio),
        max_pairs=max_pairs,
        seed=int(seed),
        episode_split_manifest=episode_split_manifest,
        train_episode_allowlist=train_episode_allowlist,
        transition_pairs_cache=transition_pairs_cache,
    )
    action_spec = ActionConditioningSpec(
        action_repr=str(action_repr),
        action_keys=tuple(str(key) for key in action_keys),
        obs_len=int(obs_len),
        pred_len=int(pred_len),
    )
    action_spec.validate()

    out_dir = _resolve_training_output_dir(
        output_root=Path(output_root),
        split_name=str(split_name),
        source_manifest=bundle.manifest,
        run_name=run_name,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"
    metrics_path = out_dir / "metrics.jsonl"
    adapter_path = out_dir / "act_adapter.json"
    manifest_path = out_dir / "manifest.json"
    members_root = out_dir / "members"

    if force and rank == 0:
        for path in (best_ckpt, last_ckpt, metrics_path, adapter_path, manifest_path):
            if path.exists():
                path.unlink()
        if members_root.exists():
            shutil.rmtree(members_root)

    if use_distributed:
        dist.barrier()

    train_device = torch.device(str(device) if torch.cuda.is_available() else "cpu")
    if use_distributed and torch.cuda.is_available():
        torch.cuda.set_device(int(local_rank))
        train_device = torch.device(f"cuda:{int(local_rank)}")
    is_rank0 = rank == 0

    if is_rank0:
        print("======================================")
        print("V-JEPA2-AC Action-Conditioned Training")
        print("======================================")
        print(f"source_world_model_dir: {bundle.world_model_dir}")
        print(f"source_build_id:        {bundle.manifest.get('build_id')}")
        print(f"train_pairs:            {len(bundle.train_pairs)}")
        print(f"val_pairs:              {len(bundle.val_pairs)}")
        print(f"latent_dim:             {bundle.latent_dim}")
        print(f"action_dim:             {bundle.action_dim}")
        print(f"action_repr:            {action_spec.action_repr}")
        print(f"action_keys:            {','.join(action_spec.action_keys)}")
        print(f"mask_dim:               {bundle.mask_dim}")
        print(f"pred_len:               {int(action_spec.pred_len)}")
        print(f"device:                 {train_device}")
        print(f"distributed:            {use_distributed} (world_size={world_size}, rank={rank})")
        print(f"ensemble_size:          {int(ensemble_size)}")
        print(f"bootstrap_fraction:     {float(bootstrap_fraction):.3f}")
        print(f"output_dir:             {out_dir}")
        print("======================================")

    started_at = time.time()
    try:
        import torch as _torch

        if _torch.cuda.is_available():
            _torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    failed = False
    member_summaries: list[dict[str, Any]] = []
    member_best_paths: list[Path] = []
    try:
        for member_idx in range(max(1, int(ensemble_size))):
            member_name = f"member_{member_idx:02d}"
            member_seed = int(seed) + (member_idx * int(member_seed_stride))
            member_train_pairs = (
                list(bundle.train_pairs)
                if int(ensemble_size) <= 1
                else _bootstrap_pairs(
                    bundle.train_pairs, fraction=float(bootstrap_fraction), seed=int(member_seed)
                )
            )
            member_dir = out_dir if int(ensemble_size) <= 1 else (members_root / member_name)
            member_resume = resume_checkpoint if int(ensemble_size) <= 1 else None
            if is_rank0:
                print(
                    f"--- training {member_name} | seed={member_seed} | "
                    f"train_pairs={len(member_train_pairs)} ---",
                    flush=True,
                )
                if member_resume is not None:
                    print(f"--- resuming {member_name} from {member_resume} ---", flush=True)
            summary = _train_member(
                embeddings=bundle.embeddings,
                train_pairs=member_train_pairs,
                val_pairs=bundle.val_pairs,
                latent_dim=int(bundle.latent_dim),
                action_dim=int(bundle.action_dim),
                mask_dim=int(bundle.mask_dim),
                hidden_dim=int(hidden_dim),
                dropout=float(dropout),
                batch_size=int(batch_size),
                num_workers=int(num_workers),
                learning_rate=float(learning_rate),
                weight_decay=float(weight_decay),
                cosine_weight=float(cosine_weight),
                epochs=int(epochs),
                patience=int(patience),
                min_delta=float(min_delta),
                train_device=train_device,
                out_dir=member_dir,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                use_distributed=use_distributed,
                resume_checkpoint=member_resume,
                seed=int(member_seed),
                stage_exposure_items=stage_exposure_items,
                curriculum_condition=curriculum_condition,
                curriculum_stage=curriculum_stage,
                source_world_model_dir=bundle.world_model_dir,
                episode_split_manifest=episode_split_manifest,
                train_episode_allowlist=train_episode_allowlist,
            )
            summary["member_index"] = int(member_idx)
            summary["member_name"] = member_name
            summary["seed"] = int(member_seed)
            member_summaries.append(summary)
            member_best_paths.append(Path(summary["best_ckpt"]))
    except RuntimeError as exc:
        failed = True
        text = str(exc).lower()
        if ("out of memory" in text or "outofmemoryerror" in text) and is_rank0:
            print("")
            print("DDP training failed due to OOM.")
            print("Action: rerun with fewer GPUs, smaller --batch-size, or lower --hidden-dim.")
        raise

    run_seconds = float(time.time() - started_at)
    if not member_summaries:
        raise RuntimeError("No transition members were trained")
    representative = member_summaries[
        int(np.argmin([float(item["best_val"]) for item in member_summaries]))
    ]
    best_val = float(representative["best_val"])
    best_epoch = int(representative["best_epoch"])
    epochs_completed = int(max(item["epochs_completed"] for item in member_summaries))
    if is_rank0:
        if int(ensemble_size) > 1:
            representative_best = Path(str(representative["best_ckpt"]))
            representative_last = Path(str(representative["last_ckpt"]))
            torch.save(torch.load(representative_best, map_location="cpu"), best_ckpt)
            torch.save(torch.load(representative_last, map_location="cpu"), last_ckpt)
            with metrics_path.open("w", encoding="utf-8") as handle:
                for item in member_summaries:
                    handle.write(json.dumps(json.loads(json.dumps(item, default=str))) + "\n")
        adapter_path.write_text(
            json.dumps(
                _adapter_payload(
                    checkpoint=best_ckpt
                    if int(ensemble_size) > 1
                    else Path(str(member_summaries[0]["best_ckpt"])),
                    member_checkpoints=member_best_paths,
                    latent_dim=int(bundle.latent_dim),
                    action_dim=int(bundle.action_dim),
                    mask_dim=int(bundle.mask_dim),
                    action_spec=action_spec,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

    manifest = {
        "schema_version": "wm_candidate_selection.vjepa2_ac_train_manifest.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split_name": str(split_name),
        "source_world_model_dir": str(bundle.world_model_dir),
        "source_world_model_build_id": bundle.manifest.get("build_id"),
        "source_model_id": bundle.manifest.get("model_id"),
        "windows_pkl": str(bundle.windows_pkl),
        "action_repr": str(action_spec.action_repr),
        "action_keys": list(action_spec.action_keys),
        "obs_len": int(action_spec.obs_len),
        "pred_len": int(action_spec.pred_len),
        "latent_dim": int(bundle.latent_dim),
        "action_dim": int(bundle.action_dim),
        "mask_dim": int(bundle.mask_dim),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "epochs_requested": int(epochs),
        "epochs_completed": int(epochs_completed),
        "patience": int(patience),
        "min_delta": float(min_delta),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "cosine_weight": float(cosine_weight),
        "batch_size": int(batch_size),
        "train_pairs": int(len(bundle.train_pairs)),
        "val_pairs": int(len(bundle.val_pairs)),
        "episode_split_manifest": bundle.split_info.get("episode_split_manifest"),
        "num_train_episodes": int(bundle.split_info.get("num_train_episodes", 0)),
        "num_eval_episodes": int(bundle.split_info.get("num_eval_episodes", 0)),
        "pair_split_source": str(bundle.split_info.get("split_source", "unknown")),
        "ensemble_size": int(ensemble_size),
        "bootstrap_fraction": float(bootstrap_fraction),
        "member_seed_stride": int(member_seed_stride),
        "resume_checkpoint": (None if resume_checkpoint is None else str(resume_checkpoint)),
        "curriculum_condition": curriculum_condition,
        "curriculum_stage": curriculum_stage,
        "stage_exposure_items_requested": stage_exposure_items,
        "train_items_consumed_stage": int(representative["train_items_consumed_stage"]),
        "train_items_consumed_lifetime": int(representative["train_items_consumed_lifetime"]),
        "optimizer_steps_completed_stage": int(representative["optimizer_steps_completed_stage"]),
        "parent_checkpoint_sha256": representative["parent_checkpoint_sha256"],
        "train_episode_allowlist": (
            None if train_episode_allowlist is None else str(train_episode_allowlist)
        ),
        "train_episode_allowlist_sha256": (
            None if train_episode_allowlist is None else file_sha256(train_episode_allowlist)
        ),
        "transition_pairs_cache": (
            None if transition_pairs_cache is None else str(transition_pairs_cache)
        ),
        "episode_split_manifest_sha256": (
            None if episode_split_manifest is None else file_sha256(episode_split_manifest)
        ),
        "member_summaries": json.loads(json.dumps(member_summaries, default=str)),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "run_seconds": float(run_seconds),
        "gpu_peak_memory_mb": round(float(_torch.cuda.max_memory_allocated()) / (1024**2), 1)
        if (_torch.cuda.is_available())
        else None,
        "device": str(train_device),
        "checkpoint_best": str(best_ckpt),
        "checkpoint_last": str(last_ckpt),
        "act_adapter_json": str(adapter_path),
    }
    if is_rank0:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("")
        print("✓ V-JEPA2-AC training complete")
        print(f"  Best checkpoint: {best_ckpt}")
        print(f"  Adapter contract: {adapter_path}")
        print(f"  Manifest: {manifest_path}")
        print(f"  Runtime: {run_seconds:.1f}s")
    if use_distributed and _dist_is_ready():
        if not failed:
            try:
                dist.barrier()
            except Exception:
                pass
        dist.destroy_process_group()
    return out_dir
