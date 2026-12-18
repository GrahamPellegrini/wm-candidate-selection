from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from wm_candidate_selection.policy.shared.se3_metrics import (
    mse_translation,
    rotation_error_deg,
    translation_l2,
)

STATE_DIM_PER_TRANSFORM = 9


def matrix_to_rot6d(rot_mats: torch.Tensor) -> torch.Tensor:
    return torch.cat([rot_mats[..., :, 0], rot_mats[..., :, 1]], dim=-1)


def rot6d_to_matrix(x6: torch.Tensor) -> torch.Tensor:
    a1 = x6[..., 0:3]
    a2 = x6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def tf_to_policy_state(tf_seq: torch.Tensor) -> torch.Tensor:
    rot6 = matrix_to_rot6d(tf_seq[..., :3, :3])
    xyz = tf_seq[..., :3, 3]
    return torch.cat([rot6, xyz], dim=-1)


def tf_to_policy_state_np(tf_seq: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(tf_seq, dtype=np.float32))
    return tf_to_policy_state(tensor).cpu().numpy().astype(np.float32, copy=False)


def stack_transform_targets(tf_by_key: Sequence[np.ndarray]) -> np.ndarray:
    arrays = [np.asarray(item, dtype=np.float32) for item in tf_by_key]
    if not arrays:
        raise ValueError("Expected at least one transform sequence")
    return np.stack(arrays, axis=1).astype(np.float32, copy=False)


def stack_policy_state_targets(tf_by_key: Sequence[np.ndarray]) -> np.ndarray:
    parts = [tf_to_policy_state_np(item) for item in tf_by_key]
    return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)


def split_action_state(action_state: torch.Tensor, *, num_keys: int) -> list[torch.Tensor]:
    if action_state.shape[-1] != int(num_keys) * STATE_DIM_PER_TRANSFORM:
        raise ValueError(
            f"Action width mismatch: expected {int(num_keys) * STATE_DIM_PER_TRANSFORM}, got {action_state.shape[-1]}"  # noqa: E501
        )
    return list(torch.split(action_state, STATE_DIM_PER_TRANSFORM, dim=-1))


def policy_state_to_tf(state: torch.Tensor) -> torch.Tensor:
    rot = rot6d_to_matrix(state[..., :6])
    xyz = state[..., 6:9]
    out = torch.zeros((*state.shape[:-1], 4, 4), device=state.device, dtype=state.dtype)
    out[..., :3, :3] = rot
    out[..., :3, 3] = xyz
    out[..., 3, 3] = 1.0
    return out


def action_state_to_tf(action_state: torch.Tensor, *, num_keys: int) -> torch.Tensor:
    parts = [
        policy_state_to_tf(chunk) for chunk in split_action_state(action_state, num_keys=num_keys)
    ]
    return torch.stack(parts, dim=-3)


def se3_regression_loss_tensors(
    pred_tf: torch.Tensor, tgt_tf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    loss_r = torch.mean((pred_tf[..., :3, :3] - tgt_tf[..., :3, :3]) ** 2)
    loss_t = mse_translation(pred_tf, tgt_tf)
    return loss_r, loss_t


def metric_key_name(transform_key: str) -> str:
    return Path(transform_key).name.replace(".", "_")


def per_transform_metrics(pred_tf: torch.Tensor, tgt_tf: torch.Tensor) -> dict[str, float]:
    loss_r, loss_t = se3_regression_loss_tensors(pred_tf, tgt_tf)
    mean_deg, median_deg, _ = rotation_error_deg(pred_tf, tgt_tf, project_pred=False)
    t_l2 = translation_l2(pred_tf, tgt_tf)
    return {
        "loss_r": float(loss_r.item()),
        "loss_t": float(loss_t.item()),
        "loss_total": float((loss_r + loss_t).item()),
        "rotation_deg_mean": float(mean_deg),
        "rotation_deg_median": float(median_deg),
        "translation_l2": float(t_l2.item()),
    }


def se3_regression_metrics(
    pred_action: torch.Tensor,
    tgt_tf: torch.Tensor,
    *,
    action_keys: Sequence[str],
) -> dict[str, float]:
    num_keys = len(tuple(action_keys))
    pred_tf = action_state_to_tf(pred_action, num_keys=num_keys)
    if pred_tf.shape != tgt_tf.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: pred={tuple(pred_tf.shape)} tgt={tuple(tgt_tf.shape)}"  # noqa: E501
        )

    per_key_rows: list[dict[str, float]] = []
    out: dict[str, float] = {}
    for idx, key in enumerate(action_keys):
        metrics = per_transform_metrics(pred_tf[..., idx, :, :], tgt_tf[..., idx, :, :])
        per_key_rows.append(metrics)
        name = metric_key_name(str(key))
        out[f"{name}_loss_total"] = metrics["loss_total"]
        out[f"{name}_translation_l2"] = metrics["translation_l2"]
        out[f"{name}_rotation_deg_mean"] = metrics["rotation_deg_mean"]
        out[f"{name}_rotation_deg_median"] = metrics["rotation_deg_median"]

    out["loss_r"] = float(np.mean([row["loss_r"] for row in per_key_rows]))
    out["loss_t"] = float(np.mean([row["loss_t"] for row in per_key_rows]))
    out["loss_total"] = float(np.mean([row["loss_total"] for row in per_key_rows]))
    out["rotation_deg_mean"] = float(np.mean([row["rotation_deg_mean"] for row in per_key_rows]))
    out["rotation_deg_median"] = float(
        np.mean([row["rotation_deg_median"] for row in per_key_rows])
    )
    out["translation_l2"] = float(np.mean([row["translation_l2"] for row in per_key_rows]))
    return out
