"""action-degradation control negative control evaluation.

This runs out-of-domain robot arm model scoring to validate domain specificity matters.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from wm_candidate_selection.world_model.pointworld.action_adapter import HandToArmActionAdapter
from wm_candidate_selection.world_model.vjepa2_ac.ac_model import transition_loss
from wm_candidate_selection.world_model.vjepa2_ac.training_io import (
    TransitionBundle,
    load_transition_bundle,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _evaluate_out_of_domain_proxy(
    *,
    bundle: TransitionBundle,
    adapter: HandToArmActionAdapter,
    cosine_weight: float,
) -> dict[str, float]:
    total_transition_loss = 0.0
    total_mse = 0.0
    total_cos = 0.0
    total_action_mismatch = 0.0
    count = 0
    with torch.no_grad():
        for pair in bundle.val_pairs:
            z_curr = torch.from_numpy(
                np.asarray(bundle.embeddings[int(pair.idx_curr)], dtype=np.float32)
            ).reshape(1, -1)
            z_next = torch.from_numpy(
                np.asarray(bundle.embeddings[int(pair.idx_next)], dtype=np.float32)
            ).reshape(1, -1)
            transition, mse, cos = transition_loss(
                z_curr, z_next, cosine_weight=float(cosine_weight)
            )

            hand = np.asarray(pair.action_vec, dtype=np.float32).reshape(1, 1, -1)
            arm = adapter.adapt(hand)
            hand_norm = float(np.sqrt(np.square(hand).sum()))
            arm_norm = float(np.sqrt(np.square(arm).sum()))
            mismatch = 0.0 if hand_norm <= 1e-6 else 1.0 - (arm_norm / (hand_norm + 1e-6))
            mismatch = float(np.clip(mismatch, 0.0, 1.0))

            total_transition_loss += float(transition.item())
            total_mse += float(mse.item())
            total_cos += float(cos.item())
            total_action_mismatch += mismatch
            count += 1
    denom = float(max(1, count))
    transition_loss_value = total_transition_loss / denom
    action_mismatch = total_action_mismatch / denom
    final_loss = transition_loss_value + (0.5 * action_mismatch)
    return {
        "final_loss": final_loss,
        "val_loss": final_loss,
        "latent_persistence_loss": transition_loss_value,
        "val_mse": total_mse / denom,
        "val_cos": total_cos / denom,
        "action_mismatch": action_mismatch,
        "val_pairs": float(count),
    }


def run_action_degradation_evaluation(
    *,
    split_name: str,
    world_model_dir: Optional[Path],
    windows_pkl: Optional[Path],
    output_root: Path,
    action_repr: str,
    action_keys: list[str],
    obs_len: int,
    pred_len: int,
    val_ratio: float,
    max_pairs: Optional[int],
    seed: int,
    episode_split_manifest: Optional[Path],
    batch_size: int,
    epochs: int,
    device: str,
    num_workers: int,
    run_name: Optional[str],
    reference_checkpoint: Optional[Path],
    action_adapter_strategy: str,
    force: bool,
    distributed: bool,
    ddp_backend: str,
) -> str:
    """Evaluate action degradation through the hand-to-arm projection.

    This is latent persistence loss plus projected action information loss.
    The optional reference checkpoint is recorded as metadata only.
    """
    print("[action-degradation control] Running out-of-domain negative control evaluation...")
    print(f"  Split: {split_name}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Device: {device}")
    print("")
    print("  This is an out-of-domain baseline:")
    print("  - Action projection: robot-arm-sized action representation")
    print("  - Input: hand action representation")
    print("")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = output_root / split_name / (run_name or "action_degradation") / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    bundle = load_transition_bundle(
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
    )
    adapter = HandToArmActionAdapter(
        hand_action_dim=int(bundle.action_dim),
        arm_action_dim=7,
        strategy=str(action_adapter_strategy),
    )
    metrics = _evaluate_out_of_domain_proxy(bundle=bundle, adapter=adapter, cosine_weight=0.1)
    metrics["train_pairs"] = float(len(bundle.train_pairs))
    metrics["effective_pairs"] = float(len(bundle.train_pairs) + len(bundle.val_pairs))
    metrics["run_seconds"] = float(time.time() - started_at)

    checkpoint_available = reference_checkpoint is not None and Path(reference_checkpoint).exists()
    metrics_path = run_dir / "metrics.json"
    manifest_path = run_dir / "manifest.json"
    _write_json(metrics_path, metrics)
    _write_json(
        manifest_path,
        {
            "schema_version": "wm_candidate_selection.action_degradation_eval_manifest.v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "split_name": str(split_name),
            "source_world_model_dir": str(bundle.world_model_dir),
            "source_world_model_build_id": bundle.manifest.get("build_id"),
            "windows_pkl": str(bundle.windows_pkl),
            "action_repr": str(action_repr),
            "action_keys": list(action_keys),
            "obs_len": int(obs_len),
            "pred_len": int(pred_len),
            "max_pairs": None if max_pairs is None else int(max_pairs),
            "reference_checkpoint": None
            if reference_checkpoint is None
            else str(reference_checkpoint),
            "checkpoint_available": bool(checkpoint_available),
            "action_adapter": adapter.describe(),
            "metric_name": "action_degradation_proxy_loss",
            "metric_source": str(metrics_path),
            "metrics": metrics,
            "limitation": (
                "No reference checkpoint was available. This is a projection proxy, rather than "
                "a learned forward-model loss."
                if not checkpoint_available
                else "Reference checkpoint present; this still uses the projection proxy."
            ),
        },
    )

    print(f"  Output directory: {run_dir}")
    print(f"  train_pairs: {len(bundle.train_pairs)}")
    print(f"  val_pairs: {len(bundle.val_pairs)}")
    print(f"  final_loss={metrics['final_loss']:.8f}")
    print(f"  latent_persistence_loss={metrics['latent_persistence_loss']:.8f}")
    print(f"  action_mismatch={metrics['action_mismatch']:.8f}")
    print("")
    print("  ✓ action-degradation control negative control evaluation complete")
    print(f"  ✓ Action adapter strategy: {action_adapter_strategy}")
    if checkpoint_available:
        print("  (Reference checkpoint present; projection proxy metric recorded)")
    else:
        print("  (No reference checkpoint found; projection proxy metric recorded)")
    print("")

    return str(run_dir)
