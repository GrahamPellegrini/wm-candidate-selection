"""Helpers for the retained generic policy guard CLI."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from wm_candidate_selection.cli.generic_guard_args import parse_args
from wm_candidate_selection.cli.generic_guard_models import _load_policy, _load_scorer
from wm_candidate_selection.cli.generic_guard_streams import (
    _build_window_stream,
    _build_window_stream_from_candidates,
)
from wm_candidate_selection.policy.guard.guard_runner import (
    GuardRunConfig,
    run_guard,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    from wm_candidate_selection.policy.shared.common import seed_everything
    from wm_candidate_selection.policy.shared.data import (
        IndexedPolicyDataset,
        build_policy_data_bundle,
        filter_windows_by_ids,
        load_windows,
        policy_collate,
        resolve_device,
    )
    from wm_candidate_selection.policy.shared.normalization import stats_to_device
    from wm_candidate_selection.world_model.evaluation_contract import file_sha256
    from wm_candidate_selection.world_model.vjepa2_ac.validation_scope import (
        assert_exact_validation_ids,
        assert_training_derived_windows,
        assert_validation_output_root,
    )

    args = parse_args()
    if args.num_policy_candidates < 1:
        raise ValueError("Candidate count must be positive")
    if args.validation_only and args.training_diagnostic:
        raise ValueError("--validation-only and --training-diagnostic are mutually exclusive")
    if args.require_window_ids_file and args.window_ids_file is None:
        raise ValueError("This run requires an explicit --window-ids-file")
    if args.validation_only:
        if args.episode_split_manifest is None or args.window_ids_file is None:
            raise ValueError(
                "Validation-only runs require --episode-split-manifest and --window-ids-file"
            )
        if str(args.split).lower() == "test":
            raise ValueError("Validation-only runs cannot use split=test")
        assert_validation_output_root(args.output_root)
    if args.training_diagnostic:
        if args.episode_split_manifest is None or args.window_ids_file is None:
            raise ValueError(
                "Training diagnostic requires --episode-split-manifest and --window-ids-file"
            )
        if args.load_candidates_from is None:
            raise ValueError("Training diagnostic requires a frozen candidate artifact")
        if args.scorer != "lewm_causal":
            raise ValueError("Training diagnostic is restricted to lewm_causal")
        if args.support_episode_ids_file is None:
            raise ValueError("Training diagnostic requires --support-episode-ids-file")
        if str(args.split).lower() == "test":
            raise ValueError("Training diagnostic cannot use split=test")
    seed_everything(args.seed)
    paths = BenchmarkPaths.from_env()
    device = resolve_device(args.device)
    windows_pkl = str(args.windows_pkl)
    if args.load_candidates_from is None:
        runtime, norm_stats = _load_policy(args, device)
        stats_device = stats_to_device(norm_stats, device)
    else:
        runtime = None
        stats_device = {}
    from wm_candidate_selection.policy.shared.constants import (
        DEFAULT_ACTION_KEYS,
        DEFAULT_OBSERVATION_KEYS,
    )
    from wm_candidate_selection.policy.shared.data import IndexedPolicyDataConfig

    ckpt_cfg = torch.load(str(args.checkpoint_path), map_location="cpu", weights_only=False).get(
        "policy_config", {}
    )
    data_cfg = IndexedPolicyDataConfig(
        windows_pkl=windows_pkl,
        split=args.split,
        observation_keys=tuple(ckpt_cfg.get("observation_keys", DEFAULT_OBSERVATION_KEYS)),
        action_keys=tuple(ckpt_cfg.get("action_keys", DEFAULT_ACTION_KEYS)),
        obs_len=int(ckpt_cfg.get("obs_len", 16)),
        pred_len=int(ckpt_cfg.get("pred_len", 16)),
        image_size=int(ckpt_cfg.get("image_size", 96)),
        batch_size=int(args.batch_size or 8),
        eval_ratio=float(args.eval_ratio),
        stats_samples=512,
        num_workers=int(args.num_workers),
        episode_split_manifest=None
        if args.episode_split_manifest is None
        else str(args.episode_split_manifest),
    )
    selected_ids: list[str] | None = None
    if args.window_ids_file is not None:
        selected_ids = [
            line.strip()
            for line in args.window_ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        selected_windows = filter_windows_by_ids(load_windows(windows_pkl), selected_ids)
        if args.validation_only:
            assert_exact_validation_ids(
                selected_ids=selected_ids, episode_split_manifest=args.episode_split_manifest
            )
            assert_training_derived_windows(selected_windows)
        if args.training_diagnostic:
            assert_training_derived_windows(selected_windows)
            split_payload = json.loads(args.episode_split_manifest.read_text(encoding="utf-8"))
            allowed_eval_episodes = set((str(value) for value in split_payload["eval_episode_ids"]))
            diagnostic_episodes = {
                f"{window.task}/{window.episode_id}" for window in selected_windows
            }
            if not diagnostic_episodes.issubset(allowed_eval_episodes):
                raise ValueError(
                    "Training diagnostic contains windows outside the frozen validation episodes"
                )
            support_episodes = {
                line.strip()
                for line in args.support_episode_ids_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            overlap = diagnostic_episodes.intersection(support_episodes)
            if overlap:
                raise ValueError(
                    f"Training diagnostic/support episode overlap: {sorted(overlap)[:5]}"
                )
        loader = DataLoader(
            IndexedPolicyDataset(selected_windows, data_cfg),
            batch_size=int(data_cfg.batch_size),
            shuffle=False,
            num_workers=int(data_cfg.num_workers),
            pin_memory=bool(data_cfg.pin_memory),
            drop_last=False,
            collate_fn=policy_collate,
        )
        bundle_info: dict = {
            "num_eval_windows": int(len(selected_windows)),
            "episode_split_manifest": data_cfg.episode_split_manifest,
        }
    else:
        bundle = build_policy_data_bundle(data_cfg)
        loader = bundle.eval_loader
        bundle_info = dict(bundle.info)
    bundle_info["action_keys"] = list(data_cfg.action_keys)
    bundle_info["obs_len"] = data_cfg.obs_len
    bundle_info["pred_len"] = data_cfg.pred_len
    latents: np.ndarray | None = None
    ids_map: dict[str, int] | None = None
    support_latents = np.zeros((0, 1), dtype=np.float32)

    def _load_embeddings(embed_dir: Path) -> tuple[np.ndarray, dict[str, int]]:
        emb = np.load(str(embed_dir / "embeddings.npy"))
        with (embed_dir / "window_ids.txt").open() as fh:
            wids = [line.strip() for line in fh if line.strip()]
        return (emb, {wid: idx for idx, wid in enumerate(wids)})

    if (
        args.scorer in {"vjepa2_ac", "vjepa2_no_ac", "action_degradation"}
        and args.extract_dir is not None
    ):
        latents, ids_map = _load_embeddings(Path(args.extract_dir))
        if args.support_extract_dir is not None:
            support_latents, _ = _load_embeddings(Path(args.support_extract_dir))
        else:
            support_latents = latents
    elif args.scorer == "dexwm" and args.dexwm_extract_dir:
        emb_path = Path(args.dexwm_extract_dir) / "emb.npy"
        ids_path = Path(args.dexwm_extract_dir) / "ids.jsonl"
        if emb_path.exists():
            latents = np.load(str(emb_path))
            support_latents = latents
            if ids_path.exists():
                ids_map = {}
                with ids_path.open() as fh:
                    for line in fh:
                        row = json.loads(line)
                        ids_map[str(row["window_id"])] = int(row["row"])
    scorer = _load_scorer(args, device, bundle_info)
    output_root = args.output_root or paths.runs_root / "egodex" / "policy_guard_generic"
    run_id = time.strftime("%Y%m%d-%H%M%S")
    output_dir = Path(output_root) / args.split / f"{args.policy}_{args.scorer}" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    eligible_indices = (
        None
        if args.eligible_candidate_indices is None
        else tuple(
            (
                int(value.strip())
                for value in args.eligible_candidate_indices.split(",")
                if value.strip()
            )
        )
    )
    if eligible_indices is None and args.selection_mode == "world_model_only":
        if args.load_candidates_from is not None:
            from wm_candidate_selection.world_model.evaluation_contract import (
                resolve_candidate_pool_k,
            )

            rows = [
                json.loads(line)
                for line in (args.load_candidates_from / "candidates.jsonl")
                .read_text()
                .splitlines()
                if line.strip()
            ]
            k = resolve_candidate_pool_k(rows, source=str(args.load_candidates_from))
        else:
            k = args.num_policy_candidates
        eligible_indices = tuple(range(1, k))
        if not eligible_indices:
            raise ValueError("B3 requires at least two candidates")
    from wm_candidate_selection.world_model.scorer_base import scorer_information_access

    access = scorer_information_access(scorer)
    guard_config = GuardRunConfig(
        selection_mode=args.selection_mode,
        eligible_candidate_indices=eligible_indices,
        override_margin=args.override_margin,
        max_policy_deviation=args.max_policy_deviation,
        goal_weight=float(args.goal_weight),
        support_weight=float(args.support_weight),
        action_ood_weight=float(args.action_ood_weight),
        policy_deviation_weight=float(args.policy_deviation_weight),
        policy_family=args.policy,
        wm_family=scorer.wm_family(),
        pipeline_name=f"benchmark Generic Guard ({args.policy}+{args.scorer})",
    )
    if args.load_candidates_from is not None:
        candidates_jsonl = Path(args.load_candidates_from) / "candidates.jsonl"
        if not candidates_jsonl.exists():
            raise FileNotFoundError(f"candidates.jsonl not found in {args.load_candidates_from}")
        window_stream = _build_window_stream_from_candidates(
            candidates_jsonl=candidates_jsonl,
            loader=loader,
            latents=latents,
            ids_map=ids_map,
            support_latents=support_latents,
            limit_windows=args.limit_windows,
            obs_len=data_cfg.obs_len,
            pred_len=data_cfg.pred_len,
        )
    else:
        window_stream = _build_window_stream(
            runtime=runtime,
            stats_device=stats_device,
            loader=loader,
            device=device,
            limit_windows=args.limit_windows,
            latents=latents,
            ids_map=ids_map,
            support_latents=support_latents,
            action_keys=tuple(data_cfg.action_keys),
            num_policy_candidates=int(args.num_policy_candidates),
            obs_len=data_cfg.obs_len,
            pred_len=data_cfg.pred_len,
        )
    result = run_guard(
        window_stream=window_stream,
        scorer=scorer,
        config=guard_config,
        output_dir=output_dir,
        action_keys=tuple(data_cfg.action_keys),
        manifest_extra={
            "policy": args.policy,
            "scorer": args.scorer,
            "checkpoint_path": str(args.checkpoint_path),
            "checkpoint_sha256": file_sha256(args.checkpoint_path),
            "windows_pkl": str(windows_pkl),
            "windows_pkl_sha256": file_sha256(Path(windows_pkl)),
            "seed": int(args.seed),
            "num_policy_candidates": int(args.num_policy_candidates),
            "candidate_source": "policy_generated_seeded"
            if args.load_candidates_from is None
            else "frozen_artifact",
            "wm_family": scorer.wm_family(),
            "evaluation_role": "training_validation"
            if args.validation_only
            else "training_split_diagnostic"
            if args.training_diagnostic
            else "unspecified",
            "validation_only": bool(args.validation_only),
            "training_diagnostic": bool(args.training_diagnostic),
            "episode_split_manifest": None
            if args.episode_split_manifest is None
            else str(args.episode_split_manifest),
            "episode_split_manifest_sha256": None
            if args.episode_split_manifest is None
            else file_sha256(args.episode_split_manifest),
            "window_ids_file": None if args.window_ids_file is None else str(args.window_ids_file),
            "window_ids_file_sha256": None
            if args.window_ids_file is None
            else file_sha256(args.window_ids_file),
            "candidate_selection_uses_future_frames": access.uses_future_frames,
            "candidate_selection_uses_target_actions": access.uses_target_actions,
            "frozen_candidates_sha256": None
            if args.load_candidates_from is None
            else file_sha256(Path(args.load_candidates_from) / "candidates.jsonl"),
            "support_split_role": "training_only" if args.scorer == "lewm_causal" else None,
            "support_evaluation_episode_overlap_count": 0 if args.training_diagnostic else None,
            "lewm_pilot_manifest_sha256": None
            if args.lewm_pilot_dir is None
            else file_sha256(Path(args.lewm_pilot_dir) / "manifest.json"),
            "lewm_export_manifest_sha256": None
            if args.lewm_export_dir is None
            else file_sha256(Path(args.lewm_export_dir) / "manifest.json"),
            "lewm_action_stats_sha256": None
            if args.lewm_action_stats is None
            else file_sha256(args.lewm_action_stats),
            "lewm_support_manifest_sha256": None
            if args.lewm_support_bank is None
            else file_sha256(Path(args.lewm_support_bank) / "manifest.json"),
            "metric_units": {
                "translation_l2": "metres_per_axis_rmse",
                "rotation_deg_mean": "degrees_clamped",
            },
            "goal_source": access.goal_source,
            "task_label_used_for_retrieval": False,
            "goal_weight": float(args.goal_weight),
            "support_weight": float(args.support_weight),
            "action_ood_weight": float(args.action_ood_weight),
            "policy_deviation_weight": float(args.policy_deviation_weight),
            "lewm_support_latents_sha256": None
            if args.lewm_support_bank is None
            else file_sha256(Path(args.lewm_support_bank) / "support_latents.npy"),
        },
    )
    print(f"[policy_guard_generic] done: {result.output_dir}")
    print(f"  decisions: {result.num_windows} windows")


if __name__ == "__main__":
    main()
