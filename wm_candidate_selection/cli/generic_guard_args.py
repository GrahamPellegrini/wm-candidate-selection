"""Helpers for the retained generic policy guard CLI."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generic benchmark guard runner")
    p.add_argument("--policy", type=str, default="act", choices=["act", "diffusion_transformer"])
    p.add_argument(
        "--scorer",
        type=str,
        default="vjepa2_ac",
        choices=[
            "vjepa2_ac",
            "lewm",
            "lewm_causal",
            "vjepa2_no_ac",
            "action_degradation",
            "dexwm",
            "none",
        ],
    )
    p.add_argument("--checkpoint-path", type=Path, required=True)
    p.add_argument("--split", type=str, default="train_part1")
    p.add_argument("--windows-pkl", type=Path, required=True)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-ratio", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--limit-windows", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-policy-candidates", type=int, default=5)
    p.add_argument(
        "--load-candidates-from",
        type=Path,
        default=None,
        help=(
            "B1 output dir containing candidates.jsonl; skip policy inference and load frozen pool"
        ),
    )
    p.add_argument("--episode-split-manifest", type=Path, default=None)
    p.add_argument("--window-ids-file", type=Path, default=None)
    p.add_argument("--require-window-ids-file", action="store_true")
    p.add_argument("--validation-only", action="store_true")
    p.add_argument("--training-diagnostic", action="store_true")
    p.add_argument("--adapter-json", type=Path, default=None)
    p.add_argument("--world-model-dir", type=Path, default=None)
    p.add_argument(
        "--extract-dir",
        type=Path,
        default=None,
        help="Dir with embeddings.npy + window_ids.txt for test-split current_latent lookup",
    )
    p.add_argument(
        "--support-extract-dir",
        type=Path,
        default=None,
        help="Dir with embeddings.npy + window_ids.txt for training support_latents",
    )
    p.add_argument(
        "--lewm-pilot-dir",
        type=Path,
        default=None,
        help="LeWM pilot dir (contains manifest.json + lewm_weights.ckpt)",
    )
    p.add_argument(
        "--lewm-export-dir",
        type=Path,
        default=None,
        help="LeWM export dir (contains episode_index.jsonl + episodes.h5)",
    )
    p.add_argument("--lewm-action-stats", type=Path, default=None)
    p.add_argument("--lewm-support-bank", type=Path, default=None)
    p.add_argument("--support-episode-ids-file", type=Path, default=None)
    p.add_argument("--dexwm-extract-dir", type=Path, default=None)
    p.add_argument("--dexwm-weights", type=Path, default=None)
    p.add_argument("--allow-dexwm-fallback", action="store_true")
    p.add_argument("--selection-mode", type=str, default="best_score")
    p.add_argument("--eligible-candidate-indices", type=str, default=None)
    p.add_argument("--override-margin", type=float, default=0.0)
    p.add_argument("--max-policy-deviation", type=float, default=0.35)
    p.add_argument("--goal-weight", type=float, default=1.0)
    p.add_argument("--support-weight", type=float, default=0.25)
    p.add_argument("--action-ood-weight", type=float, default=0.1)
    p.add_argument("--policy-deviation-weight", type=float, default=0.05)
    p.add_argument("--force", action="store_true")
    return p.parse_args()
