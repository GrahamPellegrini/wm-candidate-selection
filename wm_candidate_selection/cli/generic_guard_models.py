"""Helpers for the retained generic policy guard CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_policy(args: argparse.Namespace, device: Any) -> Any:
    import torch

    ckpt = torch.load(str(args.checkpoint_path), map_location=device)
    if args.policy == "act":
        from wm_candidate_selection.policy.act.act import load_act_policy_runtime

        runtime, stats = load_act_policy_runtime(ckpt, device=device)
    elif args.policy == "diffusion_transformer":
        from wm_candidate_selection.policy.diffusion.diffusion import load_diffusion_runtime

        runtime, stats = load_diffusion_runtime(
            ckpt, device=device, candidate_noise_seed=int(args.seed)
        )
    else:
        raise ValueError(f"Unknown policy family: {args.policy}")
    return (runtime, stats)


def _load_scorer(args: argparse.Namespace, device: Any, bundle_info: dict) -> Any:
    if args.scorer == "none":
        return _NullScorer()
    if args.scorer == "vjepa2_ac":
        from wm_candidate_selection.world_model.vjepa2_ac.act_adapter import (
            ActWorldModelAdapter,
            load_adapter_config,
        )
        from wm_candidate_selection.world_model.vjepa2_ac.action_repr import (
            ActionConditioningSpec,
            expected_action_dim,
        )
        from wm_candidate_selection.world_model.vjepa2_ac.scorer import Vjepa2ActionHeadScorer

        if args.adapter_json is None:
            raise ValueError("--adapter-json required for vjepa2_ac scorer")
        adapter_cfg = load_adapter_config(args.adapter_json)
        adapter = ActWorldModelAdapter(config=adapter_cfg, device=str(device))
        action_spec = ActionConditioningSpec(
            action_repr=str(adapter_cfg.action_repr),
            action_keys=tuple(adapter_cfg.action_keys) or tuple(bundle_info.get("action_keys", [])),
            obs_len=int(adapter_cfg.obs_len),
            pred_len=int(adapter_cfg.pred_len),
        )
        summary_dim = expected_action_dim(action_spec)
        summary_mean = np.zeros(summary_dim, dtype=np.float32)
        summary_std = np.ones(summary_dim, dtype=np.float32)
        if args.world_model_dir:
            stats_path = Path(args.world_model_dir) / "action_stats.json"
            if stats_path.exists():
                s = json.loads(stats_path.read_text())
                summary_mean = np.asarray(s["mean"], dtype=np.float32)
                summary_std = np.asarray(s["std"], dtype=np.float32)
        return Vjepa2ActionHeadScorer(
            adapter=adapter,
            action_spec=action_spec,
            summary_mean=summary_mean,
            summary_std=summary_std,
        )
    if args.scorer == "lewm":
        from wm_candidate_selection.world_model.lewm.runtime import load_lewm_runtime
        from wm_candidate_selection.world_model.lewm.scorer import LewmRolloutScorer

        if args.lewm_pilot_dir is None or args.lewm_export_dir is None:
            raise ValueError("--lewm-pilot-dir and --lewm-export-dir required for lewm scorer")
        lewm_rt = load_lewm_runtime(
            pilot_dir=Path(args.lewm_pilot_dir), export_dir=Path(args.lewm_export_dir)
        )
        return LewmRolloutScorer(lewm_rt)
    if args.scorer == "lewm_causal":
        from wm_candidate_selection.world_model.lewm.runtime import load_causal_lewm_runtime
        from wm_candidate_selection.world_model.lewm.scorer import CausalLewmRolloutScorer

        required = {
            "--lewm-pilot-dir": args.lewm_pilot_dir,
            "--lewm-export-dir": args.lewm_export_dir,
            "--lewm-action-stats": args.lewm_action_stats,
            "--lewm-support-bank": args.lewm_support_bank,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"lewm_causal requires: {', '.join(missing)}")
        lewm_rt = load_causal_lewm_runtime(
            pilot_dir=Path(args.lewm_pilot_dir),
            export_dir=Path(args.lewm_export_dir),
            action_stats_path=Path(args.lewm_action_stats),
        )
        support_latents = np.load(Path(args.lewm_support_bank) / "support_latents.npy")
        return CausalLewmRolloutScorer(lewm_rt, support_latents)
    if args.scorer == "vjepa2_no_ac":
        from wm_candidate_selection.world_model.vjepa2_no_ac.model_loader import (
            load_vjepa2_no_ac_scorer,
        )

        if args.adapter_json is None:
            raise ValueError("--adapter-json required for vjepa2_no_ac scorer")
        return load_vjepa2_no_ac_scorer(adapter_json_path=args.adapter_json, device=str(device))
    if args.scorer == "action_degradation":
        from wm_candidate_selection.world_model.pointworld.action_adapter import (
            HandToArmActionAdapter,
        )
        from wm_candidate_selection.world_model.pointworld.scorer import ActionDegradationScorer
        from wm_candidate_selection.world_model.vjepa2_ac.act_adapter import ActWorldModelAdapter

        if args.adapter_json is None:
            raise ValueError("--adapter-json required for action-degradation scorer")
        pw_adapter = ActWorldModelAdapter.from_adapter_json(
            Path(args.adapter_json), device=str(device)
        )
        return ActionDegradationScorer(
            adapter=pw_adapter,
            action_adapter=HandToArmActionAdapter(hand_action_dim=18, arm_action_dim=7),
        )
    if args.scorer == "dexwm":
        raise RuntimeError(
            (
                "DexWM is blocked in policy_guard_generic because this path is not"
                " a valid implementation of benchmark-trained DexWM. The checkpoin"
                "t is an upstream models.model.DexWM with DINOv2 patch-token input"
                " and 8x88x3 hand/camera pose actions; generic ACT/Diffusion polic"
                "ies only provide wrist SE(3) action chunks. Run `python3 -m cli.d"
                "exwm_audit` to validate checkpoints/extractions, and use a native"
                " DexWM guard once the retrieval/action-space adapter is implement"
                "ed."
            )
        )
    raise ValueError(f"Unknown scorer family: {args.scorer}")


class _NullScorer:
    def information_access(self):
        from wm_candidate_selection.world_model.scorer_base import CAUSAL_ACCESS

        return CAUSAL_ACCESS

    def wm_family(self) -> str:
        return "none"

    def score_candidates(self, **kwargs: Any) -> dict:
        n = len(kwargs.get("candidates", []))
        return {"scores": np.zeros(n, dtype=np.float32)}
