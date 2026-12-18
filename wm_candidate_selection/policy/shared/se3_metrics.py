from __future__ import annotations

import math

import torch


def project_to_so3(rotations: torch.Tensor) -> torch.Tensor:
    u_mat, _, v_t = torch.linalg.svd(rotations)
    projected = u_mat @ v_t
    det = torch.det(projected)
    if torch.any(det < 0):
        u_fix = u_mat.clone()
        u_fix[..., :, -1] *= torch.sign(det).unsqueeze(-1)
        projected = u_fix @ v_t
    return projected


def rotation_error_deg(
    pred_tf: torch.Tensor,
    tgt_tf: torch.Tensor,
    project_pred: bool = False,
) -> tuple[float, float, torch.Tensor]:
    pred_rot = pred_tf[..., :3, :3]
    tgt_rot = tgt_tf[..., :3, :3]
    if project_pred:
        pred_rot = project_to_so3(pred_rot)
    delta = pred_rot @ tgt_rot.transpose(-2, -1)
    trace_vals = torch.diagonal(delta, dim1=-2, dim2=-1).sum(dim=-1)
    cos_angle = torch.clamp((trace_vals - 1.0) / 2.0, -1.0, 1.0)
    angles_deg = torch.acos(cos_angle) * (180.0 / math.pi)
    flat = angles_deg.flatten()
    return float(flat.mean().item()), float(flat.median().item()), angles_deg


def mse_translation(pred_tf: torch.Tensor, tgt_tf: torch.Tensor) -> torch.Tensor:
    pred_t = pred_tf[..., :3, 3]
    tgt_t = tgt_tf[..., :3, 3]
    return torch.mean((pred_t - tgt_t) ** 2)


def translation_l2(pred_tf: torch.Tensor, tgt_tf: torch.Tensor) -> torch.Tensor:
    pred_t = pred_tf[..., :3, 3]
    tgt_t = tgt_tf[..., :3, 3]
    return torch.mean(torch.linalg.norm(pred_t - tgt_t, dim=-1))
