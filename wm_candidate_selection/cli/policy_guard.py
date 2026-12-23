"""Score and select frozen policy candidates with V-JEPA2."""

from __future__ import annotations

import argparse
from pathlib import Path

from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.vjepa2_ac.artifact_guard import (
    run_policy_guard_from_artifacts as run_policy_guard,
)
from wm_candidate_selection.world_model.vjepa2_ac.guard_config import PolicyGuardConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run benchmark Lookahead: ACT proposal selection with V-JEPA2-AC latent lookahead"
        )
    )
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--adapter-json", type=Path, default=None)
    parser.add_argument("--world-model-dir", type=Path, default=None)
    parser.add_argument(
        "--support-world-model-dir",
        type=Path,
        default=None,
        help="Training-only embeddings used as the support bank",
    )
    parser.add_argument(
        "--support-windows-pkl",
        type=Path,
        default=None,
        help="Training windows aligned with --support-world-model-dir",
    )
    parser.add_argument("--split", type=str, default="train_part1")
    parser.add_argument("--windows-pkl", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval-ratio", type=float, default=None)
    parser.add_argument("--sampler-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=200)
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--single-window-index", type=int, default=None)
    parser.add_argument("--window-ids-file", type=Path, default=None)
    parser.add_argument("--require-window-ids-file", action="store_true")
    parser.add_argument("--episode-split-manifest", type=Path, default=None)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--retrieval-topk", type=int, default=4)
    parser.add_argument("--bank-windows-per-task", type=int, default=256)
    parser.add_argument("--goal-weight", type=float, default=1.0)
    parser.add_argument("--goal-source", type=str, default="oracle_terminal")
    parser.add_argument("--rollout-steps", type=int, default=1)
    parser.add_argument("--rollout-discount", type=float, default=0.75)
    parser.add_argument("--support-weight", type=float, default=0.25)
    parser.add_argument("--action-ood-weight", type=float, default=0.1)
    parser.add_argument("--policy-deviation-weight", type=float, default=0.05)
    parser.add_argument("--action-repr", type=str, default="policy_state_delta")
    parser.add_argument("--candidate-source", type=str, default="retrieval")
    parser.add_argument("--candidate-manifest-run-dir", type=Path, default=None)
    parser.add_argument("--planner-parameterization", type=str, default="basis_groups")
    parser.add_argument("--planner-num-samples", type=int, default=64)
    parser.add_argument("--planner-iterations", type=int, default=3)
    parser.add_argument("--planner-elite-fraction", type=float, default=0.25)
    parser.add_argument("--planner-return-topk", type=int, default=4)
    parser.add_argument("--planner-noise-scale", type=float, default=0.05)
    parser.add_argument("--planner-min-std-scale", type=float, default=0.02)
    parser.add_argument("--planner-std-decay", type=float, default=0.7)
    parser.add_argument("--planner-basis-rank", type=int, default=4)
    parser.add_argument("--planner-seed", type=int, default=None)
    parser.add_argument(
        "--selection-mode",
        type=str,
        default="best_score",
        help=(
            "Selection mode: best_score, act_first_veto, act_first_constrained, or world_model_only"
        ),
    )
    parser.add_argument("--selection-config", type=Path, default=None)
    parser.add_argument("--override-margin", type=float, default=0.0)
    parser.add_argument("--max-policy-deviation", type=float, default=0.35)
    parser.add_argument("--min-progress-gain-over-act", type=float, default=0.0)
    parser.add_argument("--max-support-increase-over-act", type=float, default=None)
    parser.add_argument("--max-action-ood-increase-over-act", type=float, default=None)
    parser.add_argument("--max-uncertainty-increase-over-act", type=float, default=None)
    parser.add_argument("--retrieval-metric", type=str, default="latent")
    parser.add_argument("--retrieval-scope", type=str, default="task", choices=["task", "global"])
    parser.add_argument("--retrieval-bank-cache", type=Path, default=None)
    parser.add_argument("--uncertainty-weight", type=float, default=0.0)
    parser.add_argument("--uncertainty-threshold", type=float, default=None)
    parser.add_argument("--require-explicit-artifacts", action="store_true")
    parser.add_argument(
        "--scorer-family",
        type=str,
        default="vjepa2_ac",
        choices=["vjepa2_ac", "vjepa2_no_ac", "pointworld_proxy", "dexwm"],
    )
    parser.add_argument(
        "--dexwm-checkpoint-path", type=Path, default=None, help="CDiT checkpoint for dexwm scorer"
    )
    parser.add_argument(
        "--dexwm-bank-dir",
        type=Path,
        default=None,
        help="DINOv2 training-bank embeddings dir for dexwm scorer",
    )
    parser.add_argument(
        "--diffusion-candidates-run-dir",
        type=Path,
        default=None,
        help=(
            "candidate_source=diffusion_frozen: directory containing candidate"
            "s.jsonl from a DP B1 run"
        ),
    )
    parser.add_argument(
        "--frozen-policy-candidates-run-dir",
        type=Path,
        default=None,
        help=(
            "candidate_source=policy_frozen: directory containing a frozen fiv"
            "e-candidate policy pool"
        ),
    )
    parser.add_argument(
        "--b3-eligibility",
        choices=["exclude_policy_baseline", "all_candidates"],
        default="exclude_policy_baseline",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = BenchmarkPaths.from_env()
    output_root = args.output_root or paths.runs_root / "egodex" / "policy_guard"
    config = PolicyGuardConfig(
        b3_eligibility=args.b3_eligibility,
        checkpoint_path=str(args.checkpoint_path) if args.checkpoint_path is not None else None,
        adapter_json=str(args.adapter_json) if args.adapter_json is not None else None,
        world_model_dir=str(args.world_model_dir) if args.world_model_dir is not None else None,
        support_world_model_dir=str(args.support_world_model_dir)
        if args.support_world_model_dir is not None
        else None,
        support_windows_pkl=str(args.support_windows_pkl)
        if args.support_windows_pkl is not None
        else None,
        split=str(args.split),
        windows_pkl=str(args.windows_pkl) if args.windows_pkl is not None else None,
        output_root=str(output_root),
        batch_size=args.batch_size,
        num_workers=int(args.num_workers),
        device=str(args.device),
        eval_ratio=args.eval_ratio,
        sampler_seed=args.sampler_seed,
        seed=args.seed,
        max_eval_batches=args.max_eval_batches,
        limit_windows=args.limit_windows,
        single_window_index=args.single_window_index,
        window_ids_file=str(args.window_ids_file) if args.window_ids_file is not None else None,
        require_window_ids_file=bool(args.require_window_ids_file),
        episode_split_manifest=str(args.episode_split_manifest)
        if args.episode_split_manifest is not None
        else None,
        validation_only=bool(args.validation_only),
        retrieval_topk=int(args.retrieval_topk),
        bank_windows_per_task=int(args.bank_windows_per_task),
        goal_weight=float(args.goal_weight),
        goal_source=str(args.goal_source),
        rollout_steps=int(args.rollout_steps),
        rollout_discount=float(args.rollout_discount),
        support_weight=float(args.support_weight),
        action_ood_weight=float(args.action_ood_weight),
        policy_deviation_weight=float(args.policy_deviation_weight),
        action_repr=str(args.action_repr),
        candidate_source=str(args.candidate_source),
        candidate_manifest_run_dir=str(args.candidate_manifest_run_dir)
        if args.candidate_manifest_run_dir is not None
        else None,
        planner_parameterization=str(args.planner_parameterization),
        planner_num_samples=int(args.planner_num_samples),
        planner_iterations=int(args.planner_iterations),
        planner_elite_fraction=float(args.planner_elite_fraction),
        planner_return_topk=int(args.planner_return_topk),
        planner_noise_scale=float(args.planner_noise_scale),
        planner_min_std_scale=float(args.planner_min_std_scale),
        planner_std_decay=float(args.planner_std_decay),
        planner_basis_rank=int(args.planner_basis_rank),
        planner_seed=args.planner_seed,
        selection_mode=str(args.selection_mode),
        selection_config=str(args.selection_config) if args.selection_config is not None else None,
        override_margin=float(args.override_margin),
        max_policy_deviation=float(args.max_policy_deviation),
        min_progress_gain_over_act=float(args.min_progress_gain_over_act),
        max_support_increase_over_act=None
        if args.max_support_increase_over_act is None
        else float(args.max_support_increase_over_act),
        max_action_ood_increase_over_act=None
        if args.max_action_ood_increase_over_act is None
        else float(args.max_action_ood_increase_over_act),
        max_uncertainty_increase_over_act=None
        if args.max_uncertainty_increase_over_act is None
        else float(args.max_uncertainty_increase_over_act),
        retrieval_metric=str(args.retrieval_metric),
        retrieval_scope=str(args.retrieval_scope),
        retrieval_bank_cache=str(args.retrieval_bank_cache)
        if args.retrieval_bank_cache is not None
        else None,
        uncertainty_weight=float(args.uncertainty_weight),
        uncertainty_threshold=None
        if args.uncertainty_threshold is None
        else float(args.uncertainty_threshold),
        require_explicit_artifacts=bool(args.require_explicit_artifacts),
        scorer_family=str(args.scorer_family),
        dexwm_checkpoint_path=str(args.dexwm_checkpoint_path)
        if args.dexwm_checkpoint_path is not None
        else None,
        dexwm_bank_dir=str(args.dexwm_bank_dir) if args.dexwm_bank_dir is not None else None,
        diffusion_candidates_run_dir=str(args.diffusion_candidates_run_dir)
        if args.diffusion_candidates_run_dir is not None
        else None,
        frozen_policy_candidates_run_dir=str(args.frozen_policy_candidates_run_dir)
        if args.frozen_policy_candidates_run_dir is not None
        else None,
    )
    out_dir = run_policy_guard(config)
    print(out_dir)


if __name__ == "__main__":
    main()
