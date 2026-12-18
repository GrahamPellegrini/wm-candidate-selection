from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from wm_candidate_selection.policy.shared.transforms import action_state_to_tf

_EPS = 1e-6
_ACOS_CLAMP_EPS = 1e-4


@dataclass(frozen=True)
class ChunkMetricConfig:
    action_keys: tuple[str, ...]
    turning_point_eps: float = 1e-4

    @property
    def num_keys(self) -> int:
        return len(tuple(self.action_keys))


def _as_action_tensor(
    action_chunk: torch.Tensor | np.ndarray, *, detach: bool = True
) -> torch.Tensor:
    if isinstance(action_chunk, torch.Tensor):
        tensor = action_chunk.detach().float() if detach else action_chunk.float()
    else:
        tensor = torch.from_numpy(np.asarray(action_chunk, dtype=np.float32))
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3:
        raise ValueError(
            f"Expected action chunk with shape [B,T,D] or [T,D], got {tuple(tensor.shape)}"
        )
    return tensor


def _as_tf_tensor(tgt_tf: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(tgt_tf, torch.Tensor):
        tensor = tgt_tf.detach().float()
    else:
        tensor = torch.from_numpy(np.asarray(tgt_tf, dtype=np.float32))
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 5:
        raise ValueError(
            f"Expected target tf with shape [B,T,K,4,4] or [T,K,4,4], got {tuple(tensor.shape)}"
        )
    return tensor


def action_chunk_to_tf(
    action_chunk: torch.Tensor | np.ndarray,
    *,
    action_keys: Sequence[str],
    detach: bool = True,
) -> torch.Tensor:
    action = _as_action_tensor(action_chunk, detach=detach)
    return action_state_to_tf(action, num_keys=len(tuple(action_keys)))


def translation_tracks_from_action(
    action_chunk: torch.Tensor | np.ndarray, *, action_keys: Sequence[str]
) -> np.ndarray:
    tf = action_chunk_to_tf(action_chunk, action_keys=action_keys)
    return tf[..., :3, 3].detach().cpu().numpy().astype(np.float32, copy=False)


def translation_tracks_from_tf(tf: torch.Tensor | np.ndarray) -> np.ndarray:
    tensor = _as_tf_tensor(tf)
    return tensor[..., :3, 3].detach().cpu().numpy().astype(np.float32, copy=False)


def rotation_angle_tracks_from_action(
    action_chunk: torch.Tensor | np.ndarray, *, action_keys: Sequence[str]
) -> np.ndarray:
    pred_tf = action_chunk_to_tf(action_chunk, action_keys=action_keys)
    return rotation_angle_tracks_from_tf(pred_tf)


def rotation_angle_tracks_from_tf(tf: torch.Tensor | np.ndarray) -> np.ndarray:
    tensor = _as_tf_tensor(tf)
    rot = tensor[..., :3, :3]
    identity = torch.eye(3, device=rot.device, dtype=rot.dtype).reshape(1, 1, 1, 3, 3)
    rel = identity.transpose(-1, -2) @ rot
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
    angles = torch.rad2deg(torch.acos(cos_theta))
    return angles.detach().cpu().numpy().astype(np.float32, copy=False)


def _rotation_deg_per_step(pred_rot: torch.Tensor, tgt_rot: torch.Tensor) -> torch.Tensor:
    rel = pred_rot.transpose(-1, -2) @ tgt_rot
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0 + _ACOS_CLAMP_EPS, 1.0 - _ACOS_CLAMP_EPS)
    return torch.rad2deg(torch.acos(cos_theta))


def _translation_rmse_per_axis_per_step(pred_xyz: np.ndarray, tgt_xyz: np.ndarray) -> np.ndarray:
    """Root-mean-square error *per axis*, i.e. the Euclidean distance divided by sqrt(3).

    This is the historic ``translation_l2`` convention and is kept as the primary series so
    every existing ratio, percentage and headroom figure stays comparable. It is *not* a
    distance: anything quoted in metres must use :func:`_translation_euclidean_per_step`.
    """
    return np.sqrt(np.mean(np.square(pred_xyz - tgt_xyz), axis=-1, dtype=np.float32)).astype(
        np.float32, copy=False
    )


def _translation_euclidean_per_step(pred_xyz: np.ndarray, tgt_xyz: np.ndarray) -> np.ndarray:
    """True Euclidean distance ||pred - tgt|| per step, in metres."""
    return np.sqrt(np.sum(np.square(pred_xyz - tgt_xyz), axis=-1, dtype=np.float32)).astype(
        np.float32, copy=False
    )


#: The two conventions differ by exactly this constant.
TRANSLATION_EUCLIDEAN_OVER_RMSE = float(np.sqrt(3.0))


# Backwards-compatible alias for the historic name.
_translation_l2_per_step = _translation_rmse_per_axis_per_step


def _segment_lengths(xyz: np.ndarray) -> np.ndarray:
    if xyz.shape[1] <= 1:
        return np.zeros(xyz.shape[:2], dtype=np.float32)
    diffs = np.diff(xyz, axis=1)
    return np.linalg.norm(diffs, axis=-1).astype(np.float32, copy=False)


def _path_length(xyz: np.ndarray) -> np.ndarray:
    seg = _segment_lengths(xyz)
    return seg.sum(axis=1).astype(np.float32, copy=False)


def _straightness_ratio(xyz: np.ndarray) -> np.ndarray:
    if xyz.shape[1] <= 1:
        return np.ones(xyz.shape[:2], dtype=np.float32)
    displacement = np.linalg.norm(xyz[:, -1] - xyz[:, 0], axis=-1).astype(np.float32, copy=False)
    return (_path_length(xyz) / np.maximum(displacement, _EPS)).astype(np.float32, copy=False)


def _velocity(xyz: np.ndarray) -> np.ndarray:
    if xyz.shape[1] <= 1:
        shape = (xyz.shape[0], 0, xyz.shape[2], xyz.shape[3])
        return np.zeros(shape, dtype=np.float32)
    return np.diff(xyz, axis=1).astype(np.float32, copy=False)


def _acceleration(xyz: np.ndarray) -> np.ndarray:
    vel = _velocity(xyz)
    if vel.shape[1] <= 1:
        shape = (xyz.shape[0], 0, xyz.shape[2], xyz.shape[3])
        return np.zeros(shape, dtype=np.float32)
    return np.diff(vel, axis=1).astype(np.float32, copy=False)


def _velocity_torch(xyz: torch.Tensor) -> torch.Tensor:
    if xyz.shape[1] <= 1:
        return xyz[:, :0]
    return xyz[:, 1:] - xyz[:, :-1]


def _acceleration_torch(xyz: torch.Tensor) -> torch.Tensor:
    vel = _velocity_torch(xyz)
    if vel.shape[1] <= 1:
        return vel[:, :0]
    return vel[:, 1:] - vel[:, :-1]


def _path_length_torch(xyz: torch.Tensor) -> torch.Tensor:
    vel = _velocity_torch(xyz)
    if vel.shape[1] <= 0:
        return torch.zeros((xyz.shape[0], xyz.shape[2]), dtype=xyz.dtype, device=xyz.device)
    return torch.linalg.norm(vel, dim=-1).sum(dim=1)


def _straightness_ratio_torch(xyz: torch.Tensor) -> torch.Tensor:
    path = _path_length_torch(xyz)
    disp = torch.linalg.norm(xyz[:, -1] - xyz[:, 0], dim=-1).clamp_min(_EPS)
    return path / disp


def _rotation_step_delta_deg_torch(rot: torch.Tensor) -> torch.Tensor:
    if rot.shape[1] <= 1:
        return rot.new_zeros((rot.shape[0], 0, rot.shape[2]))
    rel = rot[:, :-1].transpose(-1, -2) @ rot[:, 1:]
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0 + _ACOS_CLAMP_EPS, 1.0 - _ACOS_CLAMP_EPS)
    return torch.rad2deg(torch.acos(cos_theta))


def _local_turn_count_1d(values: np.ndarray, *, eps: float) -> np.ndarray:
    if values.shape[1] <= 2:
        return np.zeros(values.shape[0], dtype=np.float32)
    delta = np.diff(values, axis=1)
    sign = np.sign(delta)
    sign[np.abs(delta) <= float(eps)] = 0.0
    left = sign[:, :-1]
    right = sign[:, 1:]
    changed = (left != 0.0) & (right != 0.0) & (left != right)
    return changed.sum(axis=1).astype(np.float32, copy=False)


def _turning_point_count(xyz: np.ndarray, *, eps: float) -> np.ndarray:
    # Sum local extrema across axes for each hand, then average across hands.
    counts: list[np.ndarray] = []
    for key_idx in range(xyz.shape[2]):
        axis_counts = []
        for axis_idx in range(xyz.shape[3]):
            axis_counts.append(_local_turn_count_1d(xyz[:, :, key_idx, axis_idx], eps=float(eps)))
        counts.append(np.stack(axis_counts, axis=1).sum(axis=1))
    return np.stack(counts, axis=1).mean(axis=1).astype(np.float32, copy=False)


def per_sample_chunk_metrics(
    pred_action: torch.Tensor | np.ndarray,
    tgt_tf: torch.Tensor | np.ndarray,
    *,
    action_keys: Sequence[str],
    turning_point_eps: float = 1e-4,
) -> dict[str, np.ndarray]:
    pred_tf = action_chunk_to_tf(pred_action, action_keys=action_keys)
    tgt_tf_tensor = _as_tf_tensor(tgt_tf)
    if tuple(pred_tf.shape) != tuple(tgt_tf_tensor.shape):
        raise ValueError(
            f"Prediction/target shape mismatch: pred={tuple(pred_tf.shape)} tgt={tuple(tgt_tf_tensor.shape)}"  # noqa: E501
        )

    pred_xyz = pred_tf[..., :3, 3].detach().cpu().numpy().astype(np.float32, copy=False)
    tgt_xyz = tgt_tf_tensor[..., :3, 3].detach().cpu().numpy().astype(np.float32, copy=False)
    pred_rot = pred_tf[..., :3, :3]
    tgt_rot = tgt_tf_tensor[..., :3, :3]

    translation_step = _translation_rmse_per_axis_per_step(pred_xyz, tgt_xyz)
    translation_euclidean_step = _translation_euclidean_per_step(pred_xyz, tgt_xyz)
    rotation_step = (
        _rotation_deg_per_step(pred_rot, tgt_rot)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
    )

    pred_vel = _velocity(pred_xyz)
    tgt_vel = _velocity(tgt_xyz)
    pred_acc = _acceleration(pred_xyz)
    tgt_acc = _acceleration(tgt_xyz)

    velocity_l2 = (
        np.sqrt(np.mean(np.square(pred_vel - tgt_vel), axis=-1, dtype=np.float32)).mean(axis=(1, 2))
        if pred_vel.size
        else np.zeros((pred_xyz.shape[0],), dtype=np.float32)
    )
    acceleration_l2 = (
        np.sqrt(np.mean(np.square(pred_acc - tgt_acc), axis=-1, dtype=np.float32)).mean(axis=(1, 2))
        if pred_acc.size
        else np.zeros((pred_xyz.shape[0],), dtype=np.float32)
    )

    pred_path_length = _path_length(pred_xyz)
    tgt_path_length = _path_length(tgt_xyz)
    pred_straightness = _straightness_ratio(pred_xyz)
    tgt_straightness = _straightness_ratio(tgt_xyz)
    pred_turns = _turning_point_count(pred_xyz, eps=float(turning_point_eps))
    tgt_turns = _turning_point_count(tgt_xyz, eps=float(turning_point_eps))

    path_length_error = (
        np.abs(pred_path_length - tgt_path_length).mean(axis=1).astype(np.float32, copy=False)
    )
    straightness_signed = (
        (pred_straightness - tgt_straightness).mean(axis=1).astype(np.float32, copy=False)
    )
    oversmoothing_gap = (
        np.maximum(0.0, tgt_straightness - pred_straightness)
        .mean(axis=1)
        .astype(np.float32, copy=False)
    )

    T = translation_step.shape[1]
    endpoint_steps = max(1, T // 4)  # last quarter of chunk (4 steps for T=16)
    endpoint_translation_l2 = (
        translation_step[:, -endpoint_steps:, :].mean(axis=(1, 2)).astype(np.float32, copy=False)
    )

    return {
        "translation_l2": translation_step.mean(axis=(1, 2)).astype(np.float32, copy=False),
        "endpoint_translation_l2": endpoint_translation_l2,
        # True distances in metres. translation_l2 above is RMS-per-axis and is smaller by
        # exactly sqrt(3); report these wherever a figure is stated as a length.
        "translation_l2_euclidean": translation_euclidean_step.mean(axis=(1, 2)).astype(
            np.float32, copy=False
        ),
        "endpoint_translation_l2_euclidean": translation_euclidean_step[:, -endpoint_steps:, :]
        .mean(axis=(1, 2))
        .astype(np.float32, copy=False),
        "rotation_deg_mean": rotation_step.mean(axis=(1, 2)).astype(np.float32, copy=False),
        "velocity_l2": velocity_l2.astype(np.float32, copy=False),
        "acceleration_l2": acceleration_l2.astype(np.float32, copy=False),
        "path_length_error": path_length_error.astype(np.float32, copy=False),
        "straightness_error": np.abs(straightness_signed).astype(np.float32, copy=False),
        "straightness_signed": straightness_signed.astype(np.float32, copy=False),
        "oversmoothing_gap": oversmoothing_gap.astype(np.float32, copy=False),
        "turning_point_error": np.abs(pred_turns - tgt_turns).astype(np.float32, copy=False),
        "turning_point_missing": np.maximum(0.0, tgt_turns - pred_turns).astype(
            np.float32, copy=False
        ),
    }


def differentiable_chunk_shape_losses(
    pred_action: torch.Tensor,
    tgt_tf: torch.Tensor | np.ndarray,
    *,
    action_keys: Sequence[str],
) -> dict[str, torch.Tensor]:
    pred_tf = action_chunk_to_tf(pred_action, action_keys=action_keys, detach=False)
    tgt_tf_tensor = _as_tf_tensor(tgt_tf).to(device=pred_tf.device, dtype=pred_tf.dtype)

    pred_xyz = pred_tf[..., :3, 3]
    tgt_xyz = tgt_tf_tensor[..., :3, 3]
    pred_rot = pred_tf[..., :3, :3]
    tgt_rot = tgt_tf_tensor[..., :3, :3]

    zero = pred_xyz.new_zeros(())
    pred_vel = _velocity_torch(pred_xyz)
    tgt_vel = _velocity_torch(tgt_xyz)
    pred_acc = _acceleration_torch(pred_xyz)
    tgt_acc = _acceleration_torch(tgt_xyz)

    losses: dict[str, torch.Tensor] = {
        "velocity": F.smooth_l1_loss(pred_vel, tgt_vel) if pred_vel.numel() else zero,
        "acceleration": F.smooth_l1_loss(pred_acc, tgt_acc) if pred_acc.numel() else zero,
    }

    pred_path = _path_length_torch(pred_xyz)
    tgt_path = _path_length_torch(tgt_xyz)
    pred_straight = _straightness_ratio_torch(pred_xyz)
    tgt_straight = _straightness_ratio_torch(tgt_xyz)
    losses["path_length"] = F.smooth_l1_loss(pred_path, tgt_path)
    losses["oversmoothing"] = torch.relu(tgt_straight - pred_straight).mean()

    pred_rot_delta = _rotation_step_delta_deg_torch(pred_rot)
    tgt_rot_delta = _rotation_step_delta_deg_torch(tgt_rot)
    losses["rotation_velocity"] = (
        F.smooth_l1_loss(pred_rot_delta, tgt_rot_delta) if pred_rot_delta.numel() else zero
    )
    return losses


def aggregate_chunk_metrics(sample_metrics: Mapping[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, values in sample_metrics.items():
        vec = np.asarray(values, dtype=np.float32).reshape(-1)
        out[str(key)] = float(vec.mean()) if vec.size else 0.0
    return out


def chunk_metrics_for_checkpoint_selection(metrics: Mapping[str, float]) -> tuple[float, ...]:
    return (
        float(metrics.get("translation_l2", np.inf)),
        float(metrics.get("rotation_deg_mean", np.inf)),
        float(metrics.get("velocity_l2", np.inf)),
        float(metrics.get("acceleration_l2", np.inf)),
        float(metrics.get("straightness_error", np.inf)),
        float(metrics.get("path_length_error", np.inf)),
        float(metrics.get("turning_point_error", np.inf)),
        float(metrics.get("loss_total", np.inf)),
    )


def flatten_metric_row(prefix: str, metrics: Mapping[str, Any]) -> dict[str, float]:
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}
