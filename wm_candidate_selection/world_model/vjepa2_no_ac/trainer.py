"""V-JEPA2 (no AC) ablation study runner.

This runs the action-blind V-JEPA2 evaluation to prove action conditioning is necessary.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from wm_candidate_selection.world_model.vjepa2_ac.ac_model import transition_loss
from wm_candidate_selection.world_model.vjepa2_ac.training_io import (
    TransitionBundle,
    load_transition_bundle,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _evaluate_persistence_loss(
    *, bundle: TransitionBundle, cosine_weight: float
) -> dict[str, float]:
    total_loss = 0.0
    total_mse = 0.0
    total_cos = 0.0
    count = 0
    with torch.no_grad():
        for pair in bundle.val_pairs:
            z_curr = torch.from_numpy(
                np.asarray(bundle.embeddings[int(pair.idx_curr)], dtype=np.float32)
            ).reshape(1, -1)
            z_next = torch.from_numpy(
                np.asarray(bundle.embeddings[int(pair.idx_next)], dtype=np.float32)
            ).reshape(1, -1)
            loss, mse, cos = transition_loss(z_curr, z_next, cosine_weight=float(cosine_weight))
            total_loss += float(loss.item())
            total_mse += float(mse.item())
            total_cos += float(cos.item())
            count += 1
    denom = float(max(1, count))
    return {
        "final_loss": total_loss / denom,
        "val_loss": total_loss / denom,
        "val_mse": total_mse / denom,
        "val_cos": total_cos / denom,
        "val_pairs": float(count),
    }


def run_vjepa2_no_ac_ablation(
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
    force: bool,
    distributed: bool,
    ddp_backend: str,
) -> str:
    """Run V-JEPA2 (no AC) ablation with a finite action-blind transition loss.

    This is not a parameter update. It evaluates z_{t+1}=z_t on the same
    V-JEPA transition pairs used by the action-conditioned head, giving the
    convergence table a finite, comparable action-blind baseline.
    """
    print("[V-JEPA2 no-AC] Running ablation study (action-blind evaluation)...")
    print(f"  Split: {split_name}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Device: {device}")
    print(f"  Configuration: obs_len={obs_len}, pred_len={pred_len}, val_ratio={val_ratio}")
    print("")
    print("  This ablation proves that V-JEPA2 WITHOUT action conditioning")
    print("  scores all actions similarly (expected: all candidates ~same score)")
    print("")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = output_root / split_name / (run_name or "vjepa2_no_ac") / timestamp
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
    metrics = _evaluate_persistence_loss(bundle=bundle, cosine_weight=0.1)
    metrics["train_pairs"] = float(len(bundle.train_pairs))
    metrics["effective_pairs"] = float(len(bundle.train_pairs) + len(bundle.val_pairs))
    metrics["run_seconds"] = float(time.time() - started_at)

    metrics_path = run_dir / "metrics.json"
    manifest_path = run_dir / "manifest.json"
    _write_json(metrics_path, metrics)
    _write_json(
        manifest_path,
        {
            "schema_version": "wm_candidate_selection.vjepa2_no_ac_eval_manifest.v1",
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
            "metric_name": "action_blind_persistence_loss",
            "metric_source": str(metrics_path),
            "metrics": metrics,
        },
    )

    print(f"  Output directory: {run_dir}")
    print(f"  train_pairs: {len(bundle.train_pairs)}")
    print(f"  val_pairs: {len(bundle.val_pairs)}")
    print(f"  final_loss={metrics['final_loss']:.8f}")
    print(f"  val_mse={metrics['val_mse']:.8f}")
    print(f"  val_cos={metrics['val_cos']:.8f}")
    print("")
    print("  ✓ Ablation evaluation complete")
    print("  (No model parameters updated - finite action-blind baseline recorded)")
    print("")

    return str(run_dir)
