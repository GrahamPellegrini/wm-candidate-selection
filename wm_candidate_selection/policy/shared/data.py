from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from wm_candidate_selection.data.hdf5_io import read_window
from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.data.pipeline import load_windows
from wm_candidate_selection.data.sampler import make_task_balanced_sampler
from wm_candidate_selection.data.video import extract_frames_opencv
from wm_candidate_selection.evaluation.run_io import (
    load_episode_split_manifest,
    split_windows_with_manifest,
)
from wm_candidate_selection.policy.shared.constants import (
    ACTION_IS_PAD_KEY,
    ACTION_KEY,
    IMAGE_FEATURE_KEY,
    OBS_STATE_KEY,
)
from wm_candidate_selection.policy.shared.normalization import NormalizationStats
from wm_candidate_selection.policy.shared.transforms import (
    stack_policy_state_targets,
    stack_transform_targets,
    tf_to_policy_state_np,
)


@dataclass(frozen=True)
class IndexedPolicyDataConfig:
    windows_pkl: str
    split: str = "train_part1"
    observation_keys: tuple[str, ...] = ()
    action_keys: tuple[str, ...] = ()
    obs_len: int = 16
    pred_len: int = 16
    image_size: int = 96
    batch_size: int = 8
    eval_ratio: float = 0.1
    stats_samples: int = 512
    num_workers: int = 4
    pin_memory: bool = True
    task_balanced: bool = True
    epoch_samples: int | None = None
    sampler_seed: int = 0
    seed: int = 0
    episode_split_manifest: str | None = None
    adapter_id: str = "egodex"


def window_id_of(window: WindowRef) -> str:
    return f"{window.task}/{window.episode_id}/{int(window.t0)}"


def filter_windows_by_ids(
    windows: Sequence[WindowRef],
    window_ids: Sequence[str],
) -> list[WindowRef]:
    wanted = [str(window_id).strip() for window_id in window_ids if str(window_id).strip()]
    if not wanted:
        return []
    by_id = {window_id_of(window): window for window in windows}
    missing = [window_id for window_id in wanted if window_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = " ..." if len(missing) > 5 else ""
        raise KeyError(
            f"{len(missing)} window ids were not found in the selected split: {preview}{suffix}"
        )
    return [by_id[window_id] for window_id in wanted]


def resolve_device(device: str) -> torch.device:
    if str(device) != "auto":
        return torch.device(str(device))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_windows_by_episode(
    windows: Sequence[WindowRef],
    *,
    eval_ratio: float,
    seed: int,
) -> tuple[list[WindowRef], list[WindowRef], dict[str, Any]]:
    if not 0.0 <= float(eval_ratio) < 1.0:
        raise ValueError(f"eval_ratio must be in [0, 1), got {eval_ratio}")

    episode_to_windows: dict[tuple[str, str], list[WindowRef]] = defaultdict(list)
    for window in windows:
        episode_to_windows[(str(window.task), str(window.episode_id))].append(window)

    episode_keys = sorted(episode_to_windows.keys())
    rng = random.Random(seed)
    rng.shuffle(episode_keys)
    num_eval_episodes = int(len(episode_keys) * eval_ratio)
    if eval_ratio > 0.0 and num_eval_episodes == 0 and len(episode_keys) > 1:
        num_eval_episodes = 1

    eval_keys = set(episode_keys[:num_eval_episodes])
    train_windows = [
        window for window in windows if (str(window.task), str(window.episode_id)) not in eval_keys
    ]
    eval_windows = [
        window for window in windows if (str(window.task), str(window.episode_id)) in eval_keys
    ]
    if not train_windows:
        raise ValueError("Episode split produced an empty train set")

    return (
        train_windows,
        eval_windows,
        {
            "num_total_windows": len(windows),
            "num_train_windows": len(train_windows),
            "num_eval_windows": len(eval_windows),
            "num_total_episodes": len(episode_keys),
            "num_train_episodes": len(episode_keys) - len(eval_keys),
            "num_eval_episodes": len(eval_keys),
        },
    )


def extract_policy_image(mp4_path: Path, frame_index: int, image_size: int) -> np.ndarray:
    frame = extract_frames_opencv(
        mp4_path=mp4_path, frame_indices=[int(frame_index)], target_shape=(image_size, image_size)
    )[0]
    return np.transpose(frame, (2, 0, 1)).astype(np.float32, copy=False) / 255.0


def current_state_from_window(window: WindowRef, config: IndexedPolicyDataConfig) -> np.ndarray:
    current_index = int(window.t0 + config.obs_len - 1)
    parts: list[np.ndarray] = []
    for key in config.observation_keys:
        tf = read_window(window.hdf5_path, str(key), current_index, 1, dtype=np.float32)[0]
        parts.append(tf_to_policy_state_np(tf))
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def future_action_chunk_from_window(
    window: WindowRef, config: IndexedPolicyDataConfig
) -> tuple[np.ndarray, np.ndarray]:
    tf_by_key = [
        read_window(
            window.hdf5_path,
            str(key),
            int(window.t0 + config.obs_len),
            config.pred_len,
            dtype=np.float32,
        )
        for key in config.action_keys
    ]
    tgt_tf = stack_transform_targets(tf_by_key)
    action_chunk = stack_policy_state_targets(tf_by_key)
    return action_chunk.astype(np.float32, copy=False), tgt_tf.astype(np.float32, copy=False)


def compute_normalization_stats(
    windows: Sequence[WindowRef], config: IndexedPolicyDataConfig
) -> NormalizationStats:
    if not windows:
        raise ValueError("Expected at least one train window for normalization statistics")

    rng = random.Random(config.seed)
    sample_windows = list(windows)
    rng.shuffle(sample_windows)
    sample_windows = sample_windows[: max(1, min(len(sample_windows), int(config.stats_samples)))]

    image_sum = np.zeros((3,), dtype=np.float64)
    image_sumsq = np.zeros((3,), dtype=np.float64)
    image_pixels = 0

    state_sum: np.ndarray | None = None
    state_sumsq: np.ndarray | None = None
    state_min: np.ndarray | None = None
    state_max: np.ndarray | None = None
    state_count = 0

    action_sum: np.ndarray | None = None
    action_sumsq: np.ndarray | None = None
    action_min: np.ndarray | None = None
    action_max: np.ndarray | None = None
    action_count = 0

    for window in sample_windows:
        current_index = int(window.t0 + config.obs_len - 1)
        image = extract_policy_image(window.mp4_path, current_index, config.image_size)
        image_flat = image.reshape(3, -1)
        image_sum += image_flat.sum(axis=1)
        image_sumsq += np.square(image_flat).sum(axis=1)
        image_pixels += image_flat.shape[1]

        state = current_state_from_window(window, config).reshape(1, -1)
        if state_sum is None:
            state_sum = state.sum(axis=0)
            state_sumsq = np.square(state).sum(axis=0)
            state_min = state.min(axis=0)
            state_max = state.max(axis=0)
        else:
            state_sum += state.sum(axis=0)
            state_sumsq += np.square(state).sum(axis=0)
            state_min = np.minimum(state_min, state.min(axis=0))
            state_max = np.maximum(state_max, state.max(axis=0))
        state_count += state.shape[0]

        action_chunk, _ = future_action_chunk_from_window(window, config)
        action = action_chunk.reshape(-1, action_chunk.shape[-1])
        if action_sum is None:
            action_sum = action.sum(axis=0)
            action_sumsq = np.square(action).sum(axis=0)
            action_min = action.min(axis=0)
            action_max = action.max(axis=0)
        else:
            action_sum += action.sum(axis=0)
            action_sumsq += np.square(action).sum(axis=0)
            action_min = np.minimum(action_min, action.min(axis=0))
            action_max = np.maximum(action_max, action.max(axis=0))
        action_count += action.shape[0]

    assert (
        state_sum is not None
        and state_sumsq is not None
        and state_min is not None
        and state_max is not None
    )
    assert (
        action_sum is not None
        and action_sumsq is not None
        and action_min is not None
        and action_max is not None
    )

    image_mean = image_sum / max(1, image_pixels)
    image_var = np.maximum(image_sumsq / max(1, image_pixels) - np.square(image_mean), 1e-8)
    state_mean = state_sum / max(1, state_count)
    state_var = np.maximum(state_sumsq / max(1, state_count) - np.square(state_mean), 1e-8)
    action_mean = action_sum / max(1, action_count)
    action_var = np.maximum(action_sumsq / max(1, action_count) - np.square(action_mean), 1e-8)

    return NormalizationStats(
        image_mean=image_mean.astype(np.float32),
        image_std=np.sqrt(image_var).astype(np.float32),
        state_mean=state_mean.astype(np.float32),
        state_std=np.sqrt(state_var).astype(np.float32),
        state_min=state_min.astype(np.float32),
        state_max=state_max.astype(np.float32),
        action_mean=action_mean.astype(np.float32),
        action_std=np.sqrt(action_var).astype(np.float32),
        action_min=action_min.astype(np.float32),
        action_max=action_max.astype(np.float32),
        sample_count=len(sample_windows),
    )


class IndexedPolicyDataset(Dataset):
    def __init__(
        self,
        windows: Sequence[WindowRef],
        config: IndexedPolicyDataConfig,
        *,
        teacher_action_by_window_id: Mapping[str, np.ndarray] | None = None,
    ):
        self.windows = list(windows)
        self.config = config
        self.teacher_action_by_window_id = dict(teacher_action_by_window_id or {})

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        window = self.windows[idx]
        window_id = window_id_of(window)
        current_index = int(window.t0 + self.config.obs_len - 1)
        image = extract_policy_image(window.mp4_path, current_index, self.config.image_size)
        obs_state = current_state_from_window(window, self.config)
        action_chunk, tgt_tf = future_action_chunk_from_window(window, self.config)
        target_source = "expert"
        teacher_action = self.teacher_action_by_window_id.get(window_id)
        if teacher_action is not None:
            teacher_arr = np.asarray(teacher_action, dtype=np.float32)
            if teacher_arr.shape == action_chunk.shape:
                action_chunk = teacher_arr.astype(np.float32, copy=False)
                target_source = "teacher"
        return {
            IMAGE_FEATURE_KEY: torch.from_numpy(image),
            OBS_STATE_KEY: torch.from_numpy(obs_state),
            ACTION_KEY: torch.from_numpy(action_chunk),
            ACTION_IS_PAD_KEY: torch.zeros(self.config.pred_len, dtype=torch.bool),
            "tgt_tf": torch.from_numpy(tgt_tf),
            "meta": {
                "task": window.task,
                "episode_id": window.episode_id,
                "t0": int(window.t0),
                "T": int(window.T),
                "current_index": current_index,
                "hdf5_path": str(window.hdf5_path),
                "mp4_path": str(window.mp4_path),
                "observation_keys": list(self.config.observation_keys),
                "action_keys": list(self.config.action_keys),
                "window_id": window_id,
                "training_target_source": target_source,
            },
        }


class IndexedPolicyGuardDataset(Dataset):
    """Target/state-only dataset for frozen-candidate guards; never decodes RGB."""

    def __init__(self, windows: Sequence[WindowRef], config: IndexedPolicyDataConfig):
        self.windows = list(windows)
        self.config = config

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        window = self.windows[idx]
        current_index = int(window.t0 + self.config.obs_len - 1)
        future_start = int(window.t0 + self.config.obs_len)
        with h5py.File(window.hdf5_path, "r") as handle:
            obs_parts = [
                tf_to_policy_state_np(np.asarray(handle[str(key)][current_index], dtype=np.float32))
                for key in self.config.observation_keys
            ]
            tf_by_key = [
                np.asarray(
                    handle[str(key)][future_start : future_start + int(self.config.pred_len)],
                    dtype=np.float32,
                )
                for key in self.config.action_keys
            ]
        return {
            OBS_STATE_KEY: torch.from_numpy(
                np.concatenate(obs_parts, axis=0).astype(np.float32, copy=False)
            ),
            "tgt_tf": torch.from_numpy(
                stack_transform_targets(tf_by_key).astype(np.float32, copy=False)
            ),
            "meta": {
                "task": window.task,
                "episode_id": window.episode_id,
                "t0": int(window.t0),
                "T": int(window.T),
                "current_index": current_index,
                "hdf5_path": str(window.hdf5_path),
                "mp4_path": str(window.mp4_path),
                "observation_keys": list(self.config.observation_keys),
                "action_keys": list(self.config.action_keys),
                "window_id": window_id_of(window),
            },
        }


def policy_guard_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        OBS_STATE_KEY: torch.stack([row[OBS_STATE_KEY] for row in batch], dim=0),
        "tgt_tf": torch.stack([row["tgt_tf"] for row in batch], dim=0),
        "meta": [row["meta"] for row in batch],
    }


def policy_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        IMAGE_FEATURE_KEY: torch.stack([row[IMAGE_FEATURE_KEY] for row in batch], dim=0),
        OBS_STATE_KEY: torch.stack([row[OBS_STATE_KEY] for row in batch], dim=0),
        ACTION_KEY: torch.stack([row[ACTION_KEY] for row in batch], dim=0),
        ACTION_IS_PAD_KEY: torch.stack([row[ACTION_IS_PAD_KEY] for row in batch], dim=0),
        "tgt_tf": torch.stack([row["tgt_tf"] for row in batch], dim=0),
        "meta": [row["meta"] for row in batch],
    }


@dataclass(frozen=True)
class PolicyDataBundle:
    train_loader: DataLoader
    eval_loader: DataLoader
    stats: NormalizationStats
    info: dict[str, Any]
    train_windows: list[WindowRef]
    eval_windows: list[WindowRef]


def build_policy_data_bundle(config: IndexedPolicyDataConfig) -> PolicyDataBundle:
    windows = load_windows(config.windows_pkl)
    if config.episode_split_manifest is not None:
        split_manifest = load_episode_split_manifest(config.episode_split_manifest)
        split_manifest["_path"] = str(config.episode_split_manifest)
        train_windows, eval_windows, split_info = split_windows_with_manifest(
            windows, manifest=split_manifest
        )
    else:
        train_windows, eval_windows, split_info = split_windows_by_episode(
            windows, eval_ratio=config.eval_ratio, seed=config.seed
        )
    stats = compute_normalization_stats(train_windows, config)

    train_dataset = IndexedPolicyDataset(train_windows, config)
    eval_dataset = IndexedPolicyDataset(eval_windows if eval_windows else train_windows, config)

    sampler = None
    task_counts = None
    if config.task_balanced:
        sampler, task_counts = make_task_balanced_sampler(
            train_windows,
            num_samples=config.epoch_samples,
            replacement=True,
            seed=config.sampler_seed,
        )

    _use_persistent = int(config.num_workers) > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config.batch_size),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=int(config.num_workers),
        pin_memory=bool(config.pin_memory),
        persistent_workers=_use_persistent,
        prefetch_factor=4 if _use_persistent else None,
        drop_last=True,
        collate_fn=policy_collate,
    )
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

    sample_row = train_dataset[0]
    info = {
        "windows_pkl": str(Path(config.windows_pkl)),
        "num_windows": int(len(windows)),
        "num_train_windows": int(len(train_windows)),
        "num_eval_windows": int(len(eval_windows)),
        "num_train_episodes": int(split_info["num_train_episodes"]),
        "num_eval_episodes": int(split_info["num_eval_episodes"]),
        "batch_size": int(config.batch_size),
        "obs_len": int(config.obs_len),
        "pred_len": int(config.pred_len),
        "image_size": int(config.image_size),
        "observation_keys": list(config.observation_keys),
        "action_keys": list(config.action_keys),
        "task_balanced": bool(config.task_balanced),
        "epoch_samples": int(config.epoch_samples) if config.epoch_samples is not None else None,
        "task_counts": task_counts,
        "episode_split_manifest": (
            None if config.episode_split_manifest is None else str(config.episode_split_manifest)
        ),
        "state_dim": int(sample_row[OBS_STATE_KEY].numel()),
        "action_dim": int(sample_row[ACTION_KEY].shape[-1]),
        "action_dim_total": int(sample_row[ACTION_KEY].shape[-1]),
        "num_action_keys": int(len(config.action_keys)),
        "num_observation_keys": int(len(config.observation_keys)),
        "stats_sample_count": int(stats.sample_count),
    }
    return PolicyDataBundle(
        train_loader=train_loader,
        eval_loader=eval_loader,
        stats=stats,
        info=info,
        train_windows=list(train_windows),
        eval_windows=list(eval_windows),
    )
