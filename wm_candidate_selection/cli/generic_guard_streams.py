"""Helpers for the retained generic policy guard CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from wm_candidate_selection.policy.guard.guard_runner import (
    WindowContext,
)


def _build_window_stream(
    *,
    runtime: Any,
    stats_device: dict,
    loader: Any,
    device: Any,
    limit_windows: int | None,
    latents: np.ndarray | None,
    ids_map: dict[str, int] | None,
    support_latents: np.ndarray,
    action_keys: tuple[str, ...],
    num_policy_candidates: int,
    obs_len: int = 16,
    pred_len: int = 16,
):
    import time as _time

    import torch

    n_yielded = 0
    for batch_idx, batch in enumerate(loader):
        if limit_windows is not None and n_yielded >= limit_windows:
            break
        t0 = _time.perf_counter()
        with torch.no_grad():
            if hasattr(runtime, "predict_action_candidates") and (
                int(num_policy_candidates) > 1
                or getattr(runtime, "policy_family", lambda: "")() == "diffusion_transformer"
            ):
                action_chunks = runtime.predict_action_candidates(
                    batch,
                    stats=stats_device,
                    device=device,
                    num_candidates=int(num_policy_candidates),
                    **(
                        {"window_ids": [str(row["window_id"]) for row in batch["meta"]]}
                        if getattr(runtime, "policy_family", lambda: "")()
                        == "diffusion_transformer"
                        else {}
                    ),
                )
            else:
                action_chunks = runtime.predict_action_chunk(
                    batch, stats=stats_device, device=device
                ).unsqueeze(0)
        policy_ms = (_time.perf_counter() - t0) * 1000
        num_candidates = int(action_chunks.shape[0])
        B = int(action_chunks.shape[1])
        policy_family = runtime.policy_family() if hasattr(runtime, "policy_family") else "policy"
        for i in range(B):
            if limit_windows is not None and n_yielded >= limit_windows:
                return
            meta_rows = batch.get("meta", [])
            meta_row = meta_rows[i] if isinstance(meta_rows, list) and i < len(meta_rows) else {}
            wid = str(meta_row.get("window_id", f"b{batch_idx}s{i}"))
            candidates = [
                (
                    "act"
                    if policy_family == "act" and candidate_idx == 0
                    else f"act_prior_{candidate_idx}"
                    if policy_family == "act"
                    else f"{policy_family}_{candidate_idx}",
                    None,
                    action_chunks[candidate_idx, i].cpu().numpy().astype(np.float32),
                )
                for candidate_idx in range(num_candidates)
            ]
            tgt_tf = None
            if "tgt_tf" in batch:
                tgt_tf = batch["tgt_tf"][i].cpu().numpy()
            current_latent = np.zeros(
                support_latents.shape[-1] if support_latents.ndim > 1 else 1, dtype=np.float32
            )
            if latents is not None and ids_map is not None and (wid in ids_map):
                current_latent = latents[ids_map[wid]]
            meta: dict[str, Any] = {
                "episode_id": str(meta_row.get("episode_id", wid)),
                "task": str(meta_row.get("task", "")),
                "t0": int(meta_row.get("t0", 0)),
            }
            obs_state_key = "observation.state"
            if obs_state_key in batch and i < len(batch[obs_state_key]):
                current_state = batch[obs_state_key][i].cpu().numpy().astype(np.float32).reshape(-1)
            else:
                current_state = np.zeros(1, dtype=np.float32)
            yield WindowContext(
                window_id=wid,
                meta=meta,
                candidates=candidates,
                tgt_tf=tgt_tf,
                policy_inference_ms=float(policy_ms / B),
                t0=int(meta_row.get("t0", 0)),
                obs_len=obs_len,
                pred_len=pred_len,
                current_latent=current_latent,
                support_latents=support_latents,
                current_state=current_state,
                current_mask=np.zeros(1, dtype=np.float32),
                goal_latent=None,
            )
            n_yielded += 1


def _build_window_stream_from_candidates(
    *,
    candidates_jsonl: Path,
    loader: Any,
    latents: np.ndarray | None,
    ids_map: dict[str, int] | None,
    support_latents: np.ndarray,
    limit_windows: int | None,
    obs_len: int = 16,
    pred_len: int = 16,
):
    """Yield WindowContexts loading candidate chunks from a B1 candidates.jsonl.

    The DataLoader is still iterated for tgt_tf and latent lookup; policy
    inference is skipped because the frozen candidate pool comes from B1.
    """
    candidate_pool: dict[str, list[tuple[str, None, np.ndarray]]] = {}
    with candidates_jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            wid = str(row["window_id"])
            candidate_pool[wid] = [
                (str(c["source"]), None, np.asarray(c["chunk"], dtype=np.float32))
                for c in row["candidates"]
            ]
    latent_dim = support_latents.shape[-1] if support_latents.ndim > 1 else 1
    n_yielded = 0
    for batch_idx, batch in enumerate(loader):
        if limit_windows is not None and n_yielded >= limit_windows:
            break
        meta_rows = batch.get("meta", [])
        B = len(meta_rows) if meta_rows else 1
        for i in range(B):
            if limit_windows is not None and n_yielded >= limit_windows:
                return
            meta_row = meta_rows[i] if isinstance(meta_rows, list) and i < len(meta_rows) else {}
            wid = str(meta_row.get("window_id", f"b{batch_idx}s{i}"))
            if wid not in candidate_pool:
                raise ValueError(f"Window missing from frozen pool: {wid}")
            candidates = candidate_pool[wid]
            tgt_tf = None
            if "tgt_tf" in batch:
                tgt_tf = batch["tgt_tf"][i].cpu().numpy()
            current_latent = np.zeros(latent_dim, dtype=np.float32)
            if latents is not None and ids_map is not None and (wid in ids_map):
                current_latent = latents[ids_map[wid]]
            meta = {
                "episode_id": str(meta_row.get("episode_id", wid)),
                "task": str(meta_row.get("task", "")),
                "t0": int(meta_row.get("t0", 0)),
            }
            obs_state_key = "observation.state"
            if obs_state_key in batch and i < len(batch[obs_state_key]):
                current_state = batch[obs_state_key][i].cpu().numpy().astype(np.float32).reshape(-1)
            else:
                current_state = np.zeros(1, dtype=np.float32)
            yield WindowContext(
                window_id=wid,
                meta=meta,
                candidates=candidates,
                tgt_tf=tgt_tf,
                policy_inference_ms=0.0,
                t0=int(meta_row.get("t0", 0)),
                obs_len=obs_len,
                pred_len=pred_len,
                current_latent=current_latent,
                support_latents=support_latents,
                current_state=current_state,
                current_mask=np.zeros(1, dtype=np.float32),
                goal_latent=None,
            )
            n_yielded += 1
