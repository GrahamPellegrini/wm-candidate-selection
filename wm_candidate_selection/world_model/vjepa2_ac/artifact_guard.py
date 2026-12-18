from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from wm_candidate_selection.evaluation.run_io import (
    load_episode_split_manifest,
    split_windows_with_manifest,
)
from wm_candidate_selection.policy.act.act import load_act_policy_runtime, stats_device_dict
from wm_candidate_selection.policy.guard.guard_runner import (
    GuardRunConfig,
    WindowContext,
    run_guard,
)
from wm_candidate_selection.policy.guard.planner import (
    cem_planner_action_chunks,
    planner_search_config_from_values,
)
from wm_candidate_selection.policy.shared.common import (
    apply_index_selection,
    json_ready,
    load_ordered_ids,
)
from wm_candidate_selection.policy.shared.constants import OBS_STATE_KEY
from wm_candidate_selection.policy.shared.data import (
    IndexedPolicyDataConfig,
    IndexedPolicyDataset,
    IndexedPolicyGuardDataset,
    build_policy_data_bundle,
    filter_windows_by_ids,
    load_windows,
    policy_collate,
    policy_guard_collate,
    resolve_device,
    window_id_of,
)
from wm_candidate_selection.utils.paths import BenchmarkPaths
from wm_candidate_selection.world_model.dexwm.model import DexWMConfig, DexWMWrapper
from wm_candidate_selection.world_model.dexwm.pooled_scorer import DexWMPooledScorer
from wm_candidate_selection.world_model.evaluation_contract import (
    assert_disjoint_episode_sources,
    file_sha256,
    frame_causality_fields,
    run_provenance,
)
from wm_candidate_selection.world_model.pointworld.action_adapter import HandToArmActionAdapter
from wm_candidate_selection.world_model.pointworld.scorer import ActionDegradationScorer
from wm_candidate_selection.world_model.scorer_base import InformationAccess
from wm_candidate_selection.world_model.support_bank import ExactGlobalLatentRetriever
from wm_candidate_selection.world_model.vjepa2_ac.act_adapter import (
    ActWorldModelAdapter,
    load_adapter_config,
)
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import (
    ActionConditioningSpec,
    expected_action_dim,
)
from wm_candidate_selection.world_model.vjepa2_ac.guard_config import PolicyGuardConfig
from wm_candidate_selection.world_model.vjepa2_ac.guard_utils import (
    apply_selection_config,
    build_retrieval_bank,
    candidate_rows_from_manifest_decision,
    compute_term_calibration,
    frozen_candidate_pool_k,
    load_decisions_by_window,
    load_frozen_candidate_pool,
    load_training_config,
    load_world_model_runtime,
    select_retrieval_candidates,
    window_id_from_row,
)
from wm_candidate_selection.world_model.vjepa2_ac.io import load_manifest
from wm_candidate_selection.world_model.vjepa2_ac.scorer import Vjepa2ActionHeadScorer
from wm_candidate_selection.world_model.vjepa2_ac.training_io import resolve_world_model_dir
from wm_candidate_selection.world_model.vjepa2_ac.validation_scope import (
    assert_exact_validation_ids,
    assert_training_derived_windows,
    assert_validation_output_root,
)
from wm_candidate_selection.world_model.vjepa2_no_ac.scorer import Vjepa2NoAcScorer


def _resolve_eligible_candidate_indices(
    *,
    selection_mode: str,
    is_frozen: bool,
    pool_k: int | None,
    b3_eligibility: str,
) -> tuple[int, ...] | None:
    """Resolve explicit frozen-pool eligibility for any candidate count.

    The thesis convention excludes candidate zero. An explicit all_candidates
    configuration is a different comparison and is recorded in the manifest.
    """
    if selection_mode != "world_model_only" or not is_frozen:
        return None
    if b3_eligibility in (None, "all_candidates"):
        return None
    if b3_eligibility != "exclude_policy_baseline":
        raise ValueError(
            f"Unknown b3_eligibility: {b3_eligibility!r} "
            "(expected 'all_candidates' or 'exclude_policy_baseline')"
        )
    if pool_k is None:
        raise ValueError(
            "b3_eligibility='exclude_policy_baseline' requires a verified frozen pool size"
        )
    if int(pool_k) < 2:
        raise ValueError(
            f"b3_eligibility='exclude_policy_baseline' needs K>=2 candidates, got K={pool_k}"
        )
    return tuple(range(1, int(pool_k)))


def resolve_extraction_frame_causality(
    extraction_manifest: dict[str, Any],
    *,
    obs_len: int,
    pred_len: int,
) -> tuple[bool | None, int | None]:
    """Return (frames_include_prediction_horizon, max_frame_offset) for an extraction.

    Manifests written after issue #44 record both directly. Older ones record only
    ``k_frames`` and ``frame_sampling``, which is enough to recompute the frame offsets
    exactly -- so existing extracts can be proven causal without re-extraction.
    """
    recorded = extraction_manifest.get("frames_include_prediction_horizon")
    recorded_offset = extraction_manifest.get("max_frame_offset")
    if recorded is not None and recorded_offset is not None:
        return bool(recorded), int(recorded_offset)

    k_frames = extraction_manifest.get("k_frames")
    frame_sampling = extraction_manifest.get("frame_sampling")
    if k_frames is None or frame_sampling is None:
        return None, None
    # The offsets must be recomputed against the extraction's own window geometry. Using
    # the policy checkpoint's obs_len/pred_len is only sound when they agree; if the
    # extraction was built with a different geometry the recomputed causality verdict
    # would be silently wrong.
    extraction_obs_len = extraction_manifest.get("obs_len")
    extraction_pred_len = extraction_manifest.get("pred_len")
    if extraction_obs_len is not None and int(extraction_obs_len) != int(obs_len):
        raise ValueError(
            f"Extraction manifest obs_len={extraction_obs_len} disagrees with the policy "
            f"obs_len={obs_len}; frame causality cannot be recomputed safely."
        )
    if extraction_pred_len is not None and int(extraction_pred_len) != int(pred_len):
        raise ValueError(
            f"Extraction manifest pred_len={extraction_pred_len} disagrees with the policy "
            f"pred_len={pred_len}; frame causality cannot be recomputed safely."
        )
    if str(frame_sampling) not in {"obs_only", "even", "last_obs", "mixed"}:
        raise ValueError(
            f"Extraction manifest records an unknown frame_sampling={frame_sampling!r}; "
            "frame causality cannot be determined."
        )

    from wm_candidate_selection.data.video import get_frame_indices

    offsets = get_frame_indices(
        t0=0,
        obs_len=int(obs_len),
        pred_len=int(pred_len),
        k_frames=int(k_frames),
        sampling=str(frame_sampling),
        allow_noncausal_frames=True,
    )
    if not offsets:
        return None, None
    max_offset = int(max(offsets))
    return bool(max_offset > int(obs_len) - 1), max_offset


def _load_dexwm_embeddings(dexwm_dir: Path) -> tuple[np.ndarray, dict[str, int]]:
    """Load DINOv2 embeddings from DexWM extraction directory (emb.npy + ids.jsonl)."""
    import json as _json

    emb = np.load(dexwm_dir / "emb.npy", mmap_mode="r")
    id_to_idx: dict[str, int] = {}
    with open(dexwm_dir / "ids.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = _json.loads(line)
            id_to_idx[str(rec["window_id"])] = int(rec["row"])
    return emb, id_to_idx


def _build_dexwm_support_latents(
    bank_embeddings: np.ndarray,
    bank_id_to_idx: dict[str, int],
    task: str,
    per_task_limit: int,
) -> np.ndarray:
    """Sample up to per_task_limit DINOv2 bank embeddings for a given task."""
    prefix = f"{task}/"
    ids = [wid for wid in bank_id_to_idx if wid.startswith(prefix)]
    if not ids:
        return np.zeros((0, bank_embeddings.shape[1]), dtype=np.float32)
    sample = ids[:per_task_limit]
    return np.stack([bank_embeddings[bank_id_to_idx[wid]] for wid in sample], axis=0).astype(
        np.float32
    )


def _assert_candidate_source_matches_artifacts(resolved: PolicyGuardConfig) -> None:
    """Refuse a frozen pool that candidate_source would cause us to ignore.

    Passing --diffusion-candidates-run-dir without --candidate-source diffusion_frozen
    silently generated candidates from the policy instead, running a different
    experiment than the one asked for with nothing in the manifest to show it.
    """
    if str(resolved.candidate_source) in {"diffusion_frozen", "policy_frozen"}:
        return
    for field_name, value in (
        ("--diffusion-candidates-run-dir", resolved.diffusion_candidates_run_dir),
        ("--frozen-policy-candidates-run-dir", resolved.frozen_policy_candidates_run_dir),
        ("--expected-candidate-count", resolved.expected_candidate_count),
    ):
        if value is not None:
            raise ValueError(
                f"{field_name} was given but candidate_source is "
                f"{resolved.candidate_source!r}, so the frozen pool would be ignored and "
                "candidates generated from the policy instead. Pass "
                "--candidate-source diffusion_frozen (or policy_frozen)."
            )


def run_policy_guard_from_artifacts(config: PolicyGuardConfig) -> Path:
    from dataclasses import replace

    resolved = apply_selection_config(config)
    _assert_candidate_source_matches_artifacts(resolved)
    if bool(resolved.require_window_ids_file) and resolved.window_ids_file is None:
        raise ValueError("This benchmark requires an explicit --window-ids-file")
    if bool(resolved.validation_only):
        if resolved.window_ids_file is None or resolved.episode_split_manifest is None:
            raise ValueError(
                "Validation-only guard requires --window-ids-file and --episode-split-manifest"
            )
        if resolved.support_world_model_dir is None or resolved.support_windows_pkl is None:
            raise ValueError(
                "Validation-only guard requires explicit training-only support artifacts"
            )
        if str(resolved.goal_source) != "none":
            raise ValueError("Validation-only guard requires --goal-source none")
        if str(resolved.candidate_source) not in {"diffusion_frozen", "policy_frozen"}:
            raise ValueError("Validation-only guard requires frozen policy candidates")
        if str(resolved.split).lower() == "test":
            raise ValueError("Validation-only guard cannot use split=test")
        assert_validation_output_root(Path(str(resolved.output_root)))
    if str(resolved.goal_source) not in {"oracle_terminal", "none"}:
        raise ValueError(f"Unsupported goal_source: {resolved.goal_source}")
    if str(resolved.selection_mode) not in {
        "best_score",
        "act_first_veto",
        "act_first_constrained",
        "world_model_only",
    }:
        raise ValueError(f"Unsupported selection_mode: {resolved.selection_mode}")
    if str(resolved.selection_mode) == "world_model_only" and str(
        resolved.candidate_source
    ) not in {"planner", "retrieval", "frozen_manifest", "diffusion_frozen", "policy_frozen"}:
        raise ValueError("selection_mode=world_model_only requires an eligible candidate source")
    if bool(resolved.require_explicit_artifacts):
        if resolved.checkpoint_path is None:
            raise ValueError("This benchmark requires an explicit --checkpoint-path")
        if resolved.adapter_json is None:
            raise ValueError("This benchmark requires an explicit --adapter-json")
        if resolved.world_model_dir is None:
            raise ValueError("This benchmark requires an explicit --world-model-dir")
    if (
        str(resolved.candidate_source) == "frozen_manifest"
        and resolved.candidate_manifest_run_dir is None
    ):
        raise ValueError("candidate_source=frozen_manifest requires --candidate-manifest-run-dir")
    if (
        str(resolved.candidate_source) == "diffusion_frozen"
        and resolved.diffusion_candidates_run_dir is None
    ):
        raise ValueError(
            "candidate_source=diffusion_frozen requires --diffusion-candidates-run-dir"
        )
    if (
        str(resolved.candidate_source) == "policy_frozen"
        and resolved.frozen_policy_candidates_run_dir is None
    ):
        raise ValueError(
            "candidate_source=policy_frozen requires --frozen-policy-candidates-run-dir"
        )
    if (resolved.support_world_model_dir is None) != (resolved.support_windows_pkl is None):
        raise ValueError(
            "--support-world-model-dir and --support-windows-pkl must be provided together"
        )
    if (
        str(resolved.candidate_source) in {"diffusion_frozen", "policy_frozen"}
        and bool(resolved.require_explicit_artifacts)
        and resolved.expected_candidate_count is None
    ):
        raise ValueError(
            "This benchmark requires an explicit --expected-candidate-count so the pool "
            "size K is pinned rather than inferred from whichever file is on disk"
        )
    if (
        str(resolved.selection_mode) == "world_model_only"
        and str(resolved.candidate_source) in {"diffusion_frozen", "policy_frozen"}
        and resolved.b3_eligibility is None
    ):
        raise ValueError(
            "B3 requires explicit eligibility; use exclude_policy_baseline "
            "for the thesis protocol (candidate 0 excluded)."
        )
    if str(resolved.scorer_family) == "dexwm":
        # scorer_family=dexwm cannot produce a real result through this generic runner and
        # never has: DexWMScorer.score_candidates() hard-fails unconditionally below because
        # this runner only ever supplies mean-pooled (D,) latents, while DexWM's real model
        # needs full patch-level (T, P, D) embeddings plus raw video frames to do a genuine
        # per-candidate rollout. There is no plumbing here to supply that. Fixing it properly
        # means re-plumbing patch-level embeddings through the generic runner for this one
        # scorer family - a real feature, not a bug fix - nobody has done that work.
        #
        # Every real DexWM result on disk (DP row and ACT row alike) was produced by
        # world_model.dexwm.native_eval / UpstreamDexWMRuntime instead, via
        # cli/dexwm_native_eval.py --diffusion-candidates-run-dir (works with any frozen
        # candidate pool, not just DP's). Use that. Failing fast here instead of after
        # loading DINOv2 avoids the misleading appearance that this is an installation/
        # import-path problem rather than an architectural one.
        raise ValueError(
            "scorer_family=dexwm is not implemented in this generic guard runner and cannot "
            "be made to work without re-plumbing patch-level embeddings through it - see the "
            "comment above this raise. Use cli.dexwm_native_eval instead "
            "(world_model.dexwm.native_eval.run_dexwm_native_eval), which loads the real "
            "upstream DexWM model directly and accepts any frozen candidate pool via "
            "--diffusion-candidates-run-dir, including non-DP pools."
        )
    checkpoint_path = (
        Path(resolved.checkpoint_path) if resolved.checkpoint_path is not None else None
    )
    if checkpoint_path is None:
        root = (
            BenchmarkPaths.from_env().runs_root
            / "egodex"
            / "policy"
            / str(resolved.split)
            / "act_bimanual_rgbstate"
        )
        candidates = [path for path in root.glob("*/best.pt") if path.is_file()]
        if not candidates:
            raise FileNotFoundError(f"No ACT checkpoints found under: {root}")
        checkpoint_path = max(candidates, key=lambda path: path.stat().st_mtime)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    train_cfg = load_training_config(checkpoint)
    action_spec = ActionConditioningSpec(
        action_repr=str(resolved.action_repr),
        action_keys=tuple(str(key) for key in train_cfg["action_keys"]),
        obs_len=int(train_cfg["obs_len"]),
        pred_len=int(train_cfg["pred_len"]),
    )
    action_spec.validate()
    adapter_json = Path(resolved.adapter_json) if resolved.adapter_json is not None else None
    if adapter_json is None:
        root = (
            BenchmarkPaths.from_env().runs_root
            / "egodex"
            / "world_model_train"
            / str(resolved.split)
        )
        candidates_list: list[Path] = []
        for manifest_path in root.glob("*/*/manifest.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(manifest.get("action_repr", "")) != str(action_spec.action_repr):
                continue
            keys = tuple(str(key) for key in manifest.get("action_keys", ()))
            if keys != tuple(action_spec.action_keys):
                continue
            adapter = manifest_path.parent / "act_adapter.json"
            if adapter.exists():
                candidates_list.append(adapter)
        if not candidates_list:
            raise FileNotFoundError(
                "No compatible V-JEPA2 + action head transition adapter found under "
                f"{root} for action_repr={action_spec.action_repr} "
                f"action_keys={action_spec.action_keys}"
            )
        adapter_json = max(candidates_list, key=lambda path: path.stat().st_mtime)
    adapter_cfg = load_adapter_config(adapter_json)
    if int(adapter_cfg.action_dim) != int(expected_action_dim(action_spec)):
        raise ValueError(
            "Adapter action_dim "
            f"{adapter_cfg.action_dim} is incompatible with "
            f"action_repr={action_spec.action_repr} action_keys={action_spec.action_keys}; "
            "retrain world_model_train with the same action_repr"
        )

    scorer_family = str(resolved.scorer_family)
    if scorer_family == "dexwm":
        # DexWM uses DINOv2 embeddings (emb.npy + ids.jsonl), not V-JEPA2 format.
        # Load from --world-model-dir which should point to dexwm_test_extract.
        dexwm_dir = Path(resolved.world_model_dir) if resolved.world_model_dir is not None else None
        if dexwm_dir is None:
            raise ValueError(
                "--world-model-dir must point to dexwm_test_extract when scorer-family=dexwm"
            )
        embeddings, id_to_idx = _load_dexwm_embeddings(dexwm_dir)
        mask_by_id: dict = {}
        goal_by_episode: dict = {}
        # Load training bank embeddings for support_latents
        dexwm_bank_dir = (
            Path(resolved.dexwm_bank_dir) if resolved.dexwm_bank_dir is not None else None
        )
        if dexwm_bank_dir is None:
            raise ValueError(
                "--dexwm-bank-dir must point to dexwm_train_bank_extract when scorer-family=dexwm"
            )
        bank_embeddings, bank_id_to_idx = _load_dexwm_embeddings(dexwm_bank_dir)
        # Bound unconditionally: manifest_extra references it on every path, and leaving it
        # unbound here raised NameError for scorer_family=dexwm.
        world_model_dir = dexwm_dir
        extraction_manifest: dict[str, Any] = {}
    else:
        world_model_dir = resolve_world_model_dir(
            resolved.split,
            Path(resolved.world_model_dir) if resolved.world_model_dir is not None else None,
        )
        embeddings, _, id_to_idx, mask_by_id, goal_by_episode = load_world_model_runtime(
            world_model_dir
        )
        extraction_manifest = load_manifest(world_model_dir / "manifest.json")
        bank_embeddings, bank_id_to_idx = None, None

    device = resolve_device(resolved.device)
    _is_diffusion_frozen = str(resolved.candidate_source) == "diffusion_frozen"
    _is_policy_frozen = str(resolved.candidate_source) == "policy_frozen"
    _is_frozen_candidates = _is_diffusion_frozen or _is_policy_frozen
    if _is_frozen_candidates:
        # Frozen candidates are pre-loaded; skip policy instantiation entirely.
        runtime = None
        stats = None
        stats_device = None
        frozen_candidate_run_dir = Path(
            str(
                resolved.diffusion_candidates_run_dir
                if _is_diffusion_frozen
                else resolved.frozen_policy_candidates_run_dir
            )
        )
        frozen_candidates_by_window = load_frozen_candidate_pool(
            frozen_candidate_run_dir,
            expected_k=(
                None
                if resolved.expected_candidate_count is None
                else int(resolved.expected_candidate_count)
            ),
        )
        frozen_pool_k = frozen_candidate_pool_k(frozen_candidates_by_window)
    else:
        runtime, stats = load_act_policy_runtime(checkpoint, device=device)
        stats_device = stats_device_dict(stats, device)
        frozen_candidate_run_dir = None
        frozen_candidates_by_window: dict = {}
        frozen_pool_k = None
    adapter = ActWorldModelAdapter.from_adapter_json(adapter_json, device=str(device))

    windows_pkl = str(resolved.windows_pkl or train_cfg["windows_pkl"])
    batch_size = int(resolved.batch_size or train_cfg["batch_size"])
    eval_ratio = float(
        resolved.eval_ratio if resolved.eval_ratio is not None else train_cfg["eval_ratio"]
    )
    seed = int(resolved.seed if resolved.seed is not None else train_cfg["seed"])
    sampler_seed = int(
        resolved.sampler_seed
        if resolved.sampler_seed is not None
        else train_cfg.get("sampler_seed", seed)
    )
    data_cfg = IndexedPolicyDataConfig(
        windows_pkl=windows_pkl,
        split=str(resolved.split),
        observation_keys=tuple(train_cfg["observation_keys"]),
        action_keys=tuple(train_cfg["action_keys"]),
        obs_len=int(train_cfg["obs_len"]),
        pred_len=int(train_cfg["pred_len"]),
        image_size=int(train_cfg["image_size"]),
        batch_size=batch_size,
        eval_ratio=eval_ratio,
        stats_samples=int(train_cfg["stats_samples"]),
        num_workers=int(resolved.num_workers),
        pin_memory=bool(resolved.pin_memory),
        task_balanced=False,
        epoch_samples=None,
        sampler_seed=sampler_seed,
        seed=seed,
        episode_split_manifest=resolved.episode_split_manifest,
    )
    if _is_frozen_candidates and resolved.episode_split_manifest is not None:
        all_data_windows = load_windows(windows_pkl)
        split_manifest = load_episode_split_manifest(resolved.episode_split_manifest)
        split_manifest["_path"] = str(resolved.episode_split_manifest)
        train_windows, eval_windows, _ = split_windows_with_manifest(
            all_data_windows,
            manifest=split_manifest,
        )
        bundle = SimpleNamespace(
            train_windows=train_windows,
            eval_windows=eval_windows,
        )
    else:
        bundle = build_policy_data_bundle(data_cfg)
    windows_by_id = {
        window_id_of(window): window for window in bundle.train_windows + bundle.eval_windows
    }
    support_world_model_dir: Path | None = None
    support_windows_pkl: Path | None = None
    support_embeddings = embeddings
    support_id_to_idx = id_to_idx
    support_mask_by_id = mask_by_id
    support_windows = bundle.train_windows
    support_data_cfg = data_cfg
    _has_explicit_support = (
        resolved.support_world_model_dir is not None and resolved.support_windows_pkl is not None
    )
    # Fail closed. Without explicit support artifacts the bank is built from
    # bundle.train_windows, which at eval_ratio=0.0 on the test split is the *entire
    # evaluation set* - every query then finds its own latent at distance 0. That is the
    # transductive configuration of the June-3 canonical runs (98.49% self-in-bank) and it
    # must never be reachable by omission.
    if bool(resolved.require_training_only_support) and not _has_explicit_support:
        raise ValueError(
            "require_training_only_support=True but support artifacts are missing; "
            "pass both --support-world-model-dir and --support-windows-pkl"
        )
    if (
        scorer_family != "dexwm"
        and not _has_explicit_support
        and str(resolved.split) == "test"
        and not bool(resolved.allow_transductive_support)
    ):
        raise ValueError(
            "Refusing to build a support bank from the evaluation split. On split='test' "
            "with no --support-world-model-dir/--support-windows-pkl the support set is the "
            "evaluation set itself (transductive; each query's own latent is in its own bank). "
            "Pass explicit support artifacts, or --allow-transductive-support to run this "
            "deliberately as an exploratory run."
        )
    if scorer_family != "dexwm" and _has_explicit_support:
        support_world_model_dir = Path(resolved.support_world_model_dir)
        support_windows_pkl = Path(str(resolved.support_windows_pkl))
        support_embeddings, _, support_id_to_idx, support_mask_by_id, _ = load_world_model_runtime(
            support_world_model_dir
        )
        support_windows = load_windows(str(support_windows_pkl))
        support_episode_overlap_count = None
        support_data_cfg = replace(data_cfg, windows_pkl=str(support_windows_pkl), split="")
        support_split_role = "training_only"
    else:
        support_episode_overlap_count = None
        support_split_role = "evaluation_transductive"
    retrieval_cache_path = (
        None if resolved.retrieval_bank_cache is None else Path(resolved.retrieval_bank_cache)
    )
    retrieval_cache_contract = {
        # v2: keyed on support role and the evaluation split too. Under v1 both hash fields
        # are None in the transductive configuration, so a transductive bank and an
        # inductive-without-artifacts bank collided on the same cache key.
        "schema_version": "wm_candidate_selection.vjepa2_ac_retrieval_bank_cache.v2",
        "support_split_role": str(support_split_role),
        "eval_split": str(resolved.split),
        "eval_windows_pkl_sha256": file_sha256(Path(windows_pkl)),
        "support_windows_pkl_sha256": (
            None if support_windows_pkl is None else file_sha256(support_windows_pkl)
        ),
        "support_world_model_manifest_sha256": (
            None
            if support_world_model_dir is None
            else file_sha256(support_world_model_dir / "manifest.json")
        ),
        "action_repr": str(action_spec.action_repr),
        "action_keys": list(action_spec.action_keys),
        "obs_len": int(action_spec.obs_len),
        "pred_len": int(action_spec.pred_len),
        "per_task_limit": int(resolved.bank_windows_per_task),
        "seed": int(seed),
    }
    if retrieval_cache_path is not None and retrieval_cache_path.is_file():
        with retrieval_cache_path.open("rb") as handle:
            retrieval_cache = pickle.load(handle)
        if retrieval_cache.get("contract") != retrieval_cache_contract:
            raise ValueError(f"Retrieval-bank cache contract mismatch: {retrieval_cache_path}")
        retrieval_bank = retrieval_cache["bank"]
    else:
        retrieval_bank = build_retrieval_bank(
            windows=support_windows,
            data_cfg=support_data_cfg,
            embeddings=support_embeddings,
            id_to_idx=support_id_to_idx,
            mask_by_id=support_mask_by_id,
            spec=action_spec,
            per_task_limit=int(resolved.bank_windows_per_task),
        )
        if retrieval_cache_path is not None:
            retrieval_cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = retrieval_cache_path.with_suffix(retrieval_cache_path.suffix + ".tmp")
            with temporary.open("wb") as handle:
                pickle.dump(
                    {"contract": retrieval_cache_contract, "bank": retrieval_bank},
                    handle,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            temporary.replace(retrieval_cache_path)
    retrieval_entries, retrieval_by_task, summary_mean, summary_std, chunk_mean, chunk_std = (
        retrieval_bank
    )
    global_latent_retriever = (
        ExactGlobalLatentRetriever(retrieval_entries, device=device)
        if str(resolved.retrieval_scope) == "global" and str(resolved.retrieval_metric) == "latent"
        else None
    )
    if resolved.window_ids_file is not None:
        selected_ids = load_ordered_ids(resolved.window_ids_file)
        all_windows = load_windows(windows_pkl)
        eval_rows = filter_windows_by_ids(all_windows, selected_ids)
        eval_rows = apply_index_selection(
            eval_rows,
            limit_windows=resolved.limit_windows,
            single_window_index=resolved.single_window_index,
            item_label="single_window",
        )
    else:
        eval_rows = bundle.eval_windows if bundle.eval_windows else bundle.train_windows
        eval_rows = apply_index_selection(
            eval_rows,
            limit_windows=resolved.limit_windows,
            single_window_index=resolved.single_window_index,
            item_label="single_window",
        )
    if bool(resolved.validation_only):
        selected_ids = load_ordered_ids(resolved.window_ids_file)
        assert_exact_validation_ids(
            selected_ids=selected_ids,
            episode_split_manifest=Path(str(resolved.episode_split_manifest)),
        )
        assert_training_derived_windows(eval_rows)
    if support_world_model_dir is not None:
        support_episode_overlap_count = assert_disjoint_episode_sources(
            eval_rows,
            support_windows,
        )

    dataset = (
        IndexedPolicyGuardDataset(eval_rows, data_cfg)
        if _is_frozen_candidates
        else IndexedPolicyDataset(eval_rows, data_cfg)
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(resolved.num_workers),
        pin_memory=bool(resolved.pin_memory),
        drop_last=False,
        collate_fn=(policy_guard_collate if _is_frozen_candidates else policy_collate),
    )

    output_root = Path(
        resolved.output_root or (BenchmarkPaths.from_env().runs_root / "egodex" / "policy_guard")
    )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = output_root / str(resolved.split) / "candidate_lookahead" / stamp
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_source = str(resolved.candidate_source)
    if candidate_source not in {
        "retrieval",
        "planner",
        "frozen_manifest",
        "diffusion_frozen",
        "policy_frozen",
    }:
        raise ValueError(f"Unsupported candidate_source: {candidate_source}")
    manifest_decisions_by_window: dict[str, dict[str, Any]] = {}
    if candidate_source == "frozen_manifest":
        manifest_decisions_by_window = load_decisions_by_window(
            Path(str(resolved.candidate_manifest_run_dir))
        )
    planner_cfg = planner_search_config_from_values(
        parameterization=str(resolved.planner_parameterization),
        num_samples=int(resolved.planner_num_samples),
        iterations=int(resolved.planner_iterations),
        elite_fraction=float(resolved.planner_elite_fraction),
        return_topk=int(resolved.planner_return_topk),
        noise_scale=float(resolved.planner_noise_scale),
        min_std_scale=float(resolved.planner_min_std_scale),
        std_decay=float(resolved.planner_std_decay),
        basis_rank=int(resolved.planner_basis_rank),
        seed=int(resolved.planner_seed if resolved.planner_seed is not None else seed),
    )
    _uncertainty_available = (
        len(getattr(adapter, "_models", [])) > 1 or str(adapter_cfg.uncertainty_method) != "none"
    )
    print(
        "candidate_source="
        f"{candidate_source} planner_parameterization={planner_cfg.parameterization} "
        "planner_num_samples="
        f"{planner_cfg.num_samples} planner_return_topk={planner_cfg.return_topk} "
        f"planner_noise_scale={planner_cfg.noise_scale}"
    )

    # Windows dropped inside the stream used to vanish silently, so a partial extract or a
    # short candidate pool would quietly shrink the evaluation set instead of failing.
    skip_counts: dict[str, int] = {
        "missing_latent": 0,
        "missing_goal_latent": 0,
        "missing_frozen_candidates": 0,
        "missing_manifest_decision": 0,
    }

    def _yield_windows():
        for batch_idx, batch in enumerate(loader):
            if resolved.max_eval_batches is not None and batch_idx >= int(
                resolved.max_eval_batches
            ):
                break
            _policy_t0 = time.perf_counter()
            if _is_frozen_candidates:
                base_chunk_np: np.ndarray | None = None
                _policy_elapsed_ms = 0.0
            else:
                base_chunk_np = (
                    runtime.predict_action_chunk(batch, stats=stats_device, device=device)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
                _policy_elapsed_ms = (time.perf_counter() - _policy_t0) * 1000.0
            _batch_size = float(max(1, len(batch["meta"])))
            _policy_ms_per_sample = _policy_elapsed_ms / _batch_size
            obs_state = batch[OBS_STATE_KEY].detach().cpu().numpy().astype(np.float32, copy=False)
            tgt_tf_arr = batch["tgt_tf"].cpu().float().numpy()
            batch_window_ids = [window_id_from_row(meta) for meta in batch["meta"]]
            valid_sample_indices = [
                sample_idx
                for sample_idx, window_id in enumerate(batch_window_ids)
                if window_id in id_to_idx
            ]
            global_support_by_sample: dict[int, list[Any]] = {}
            if global_latent_retriever is not None and valid_sample_indices:
                query_latents = np.stack(
                    [
                        np.asarray(
                            embeddings[int(id_to_idx[batch_window_ids[sample_idx]])],
                            dtype=np.float32,
                        )
                        for sample_idx in valid_sample_indices
                    ],
                    axis=0,
                )
                selected_support = global_latent_retriever.select_batch(
                    query_latents,
                    topk=int(resolved.retrieval_topk),
                )
                global_support_by_sample = dict(zip(valid_sample_indices, selected_support))
            for sample_idx, meta in enumerate(batch["meta"]):
                window_id = batch_window_ids[sample_idx]
                wm_idx = id_to_idx.get(window_id)
                if wm_idx is None:
                    skip_counts["missing_latent"] += 1
                    continue
                current_latent = np.array(embeddings[int(wm_idx)], dtype=np.float32, copy=True)
                goal_latent: np.ndarray | None = None
                if str(resolved.goal_source) == "oracle_terminal":
                    goal_id = goal_by_episode.get((str(meta["task"]), str(meta["episode_id"])))
                    if goal_id is None:
                        skip_counts["missing_goal_latent"] += 1
                        continue
                    goal_latent = np.array(
                        embeddings[int(id_to_idx[goal_id])], dtype=np.float32, copy=True
                    )
                mask_vec = np.asarray(
                    mask_by_id.get(window_id, np.zeros(adapter_cfg.mask_dim, dtype=np.float32)),
                    dtype=np.float32,
                ).reshape(-1)
                base_candidate = (
                    np.array(base_chunk_np[sample_idx], dtype=np.float32, copy=True)
                    if base_chunk_np is not None
                    else np.zeros_like(next(iter(frozen_candidates_by_window.values()))[0][2])
                )
                support_candidates = global_support_by_sample.get(sample_idx)
                if support_candidates is None:
                    support_candidates = select_retrieval_candidates(
                        current_latent=current_latent,
                        current_state=obs_state[sample_idx],
                        current_mask=mask_vec,
                        task=str(meta["task"]),
                        entries=retrieval_entries,
                        task_to_indices=retrieval_by_task,
                        topk=int(resolved.retrieval_topk),
                        retrieval_metric=str(resolved.retrieval_metric),
                        retrieval_scope=str(resolved.retrieval_scope),
                    )
                if scorer_family == "dexwm" and bank_embeddings is not None:
                    # DexWM uses DINOv2 bank embeddings for support, not V-JEPA2 retrieval
                    support_latents = _build_dexwm_support_latents(
                        bank_embeddings,
                        bank_id_to_idx,
                        task=str(meta["task"]),
                        per_task_limit=int(resolved.bank_windows_per_task),
                    )
                else:
                    support_latents = (
                        np.stack([entry.latent for entry in support_candidates], axis=0).astype(
                            np.float32, copy=False
                        )
                        if support_candidates
                        else np.zeros((0, current_latent.shape[0]), dtype=np.float32)
                    )
                if candidate_source == "retrieval":
                    candidates: list[tuple[str, str | None, np.ndarray]] = [
                        ("act", None, base_candidate)
                    ]
                    for rank, entry in enumerate(support_candidates):
                        candidates.append(
                            (f"retrieval_{rank}", entry.window_id, entry.action_chunk)
                        )
                elif candidate_source in {"diffusion_frozen", "policy_frozen"}:
                    frozen_candidates = frozen_candidates_by_window.get(window_id)
                    if not frozen_candidates:
                        skip_counts["missing_frozen_candidates"] += 1
                        continue
                    # Always score the same complete frozen pool.  B3 authority is
                    # restricted by GuardRunConfig.eligible_candidate_indices, while index 0
                    # remains the policy baseline for paired metrics.
                    candidates = frozen_candidates
                    # Support latents from retrieval bank (same as planner path)
                    support_latents = (
                        np.stack([entry.latent for entry in support_candidates], axis=0).astype(
                            np.float32, copy=False
                        )
                        if support_candidates
                        else np.zeros((0, current_latent.shape[0]), dtype=np.float32)
                    )
                elif candidate_source == "frozen_manifest":
                    manifest_payload = manifest_decisions_by_window.get(window_id)
                    if manifest_payload is None:
                        skip_counts["missing_manifest_decision"] += 1
                        continue
                    candidates = candidate_rows_from_manifest_decision(
                        window_id=window_id,
                        manifest_payload=manifest_payload,
                        current_act_chunk=base_candidate,
                        windows_by_id=windows_by_id,
                        data_cfg=data_cfg,
                    )
                    support_window_ids = [
                        ref
                        for source, ref, _ in candidates
                        if source != "act" and ref is not None and ref in id_to_idx
                    ]
                    support_latents = (
                        np.stack(
                            [
                                np.array(
                                    embeddings[int(id_to_idx[ref])], dtype=np.float32, copy=True
                                )
                                for ref in support_window_ids
                            ],
                            axis=0,
                        )
                        if support_window_ids
                        else np.zeros((0, current_latent.shape[0]), dtype=np.float32)
                    )
                else:
                    # CEMP always perturbs the real ACT B1 output, for both B2 and B3 - same
                    # generation process either way (Ch5's spec: "64 SE(3) perturbations of the
                    # ACT B1 output" applies to both branches, not just B2). B3 previously zeroed
                    # this base and searched broadly over dataset-wide action statistics instead,
                    # which was a materially different search space and never matched Ch5's text;
                    # confirmed with Graham this was wrong, not a documented design choice. B3's
                    # distinction from B2 is entirely in eligibility (index 0/"act" excluded from
                    # selection below), not in how the pool is generated.
                    _wm_only = str(resolved.selection_mode) == "world_model_only"
                    planner_base = np.array(base_candidate, dtype=np.float32, copy=True)
                    planner_cfg_w = planner_cfg
                    _sl = support_latents
                    _os = obs_state[sample_idx]
                    _mv = mask_vec
                    _gl = goal_latent
                    _bc = base_candidate

                    def _score_planner_batch(candidate_chunks: np.ndarray) -> np.ndarray:
                        # CEMP's internal refinement must be guided by the same scorer that
                        # will do the final B2/B3 selection, not a hardcoded vjepa2_ac adapter
                        # (score_candidate_pool below) - otherwise vjepa2_no_ac/pointworld_proxy
                        # would search a candidate pool shaped by vjepa2_ac's preferences, not
                        # their own. `scorer` is the same object instantiated per scorer_family
                        # further down in this function; captured here by closure (safe: this
                        # generator body only runs once run_guard iterates it, by which point
                        # `scorer` already exists in the enclosing scope).
                        _pool = [
                            (f"planner_sample_{i}", None, candidate_chunks[i])
                            for i in range(len(candidate_chunks))
                        ]
                        _sr = (
                            replace(resolved, policy_deviation_weight=0.0) if _wm_only else resolved
                        )
                        _sd = scorer.score_candidates(
                            current_latent=current_latent,
                            current_state=_os,
                            current_mask=_mv,
                            goal_latent=_gl,
                            candidates=[("act", None, _bc)] + _pool,
                            support_latents=_sl,
                            config=_sr,
                        )
                        return np.asarray(_sd["scores"], dtype=np.float32)[1:]

                    anchor_chunks = None
                    if str(planner_cfg_w.parameterization) == "support_mix" and support_candidates:
                        anchor_chunks = np.stack(
                            [e.action_chunk for e in support_candidates], axis=0
                        ).astype(np.float32, copy=False)
                    planner_chunks, _, _ = cem_planner_action_chunks(
                        planner_base,
                        config=planner_cfg_w,
                        score_batch_fn=_score_planner_batch,
                        anchor_chunks=anchor_chunks,
                        window_id=window_id,
                    )
                    candidates = [("act", None, base_candidate)] + [
                        (f"planner_{i}", None, planner_chunks[i])
                        for i in range(len(planner_chunks))
                    ]

                yield WindowContext(
                    window_id=window_id,
                    meta=meta,
                    candidates=candidates,
                    tgt_tf=tgt_tf_arr[sample_idx],
                    policy_inference_ms=_policy_ms_per_sample,
                    current_latent=current_latent,
                    support_latents=support_latents,
                    current_state=obs_state[sample_idx],
                    current_mask=mask_vec,
                    goal_latent=goal_latent,
                )

    if scorer_family == "vjepa2_ac":
        scorer = Vjepa2ActionHeadScorer(
            adapter=adapter,
            action_spec=action_spec,
            summary_mean=summary_mean,
            summary_std=summary_std,
        )
    elif scorer_family == "vjepa2_no_ac":
        scorer = Vjepa2NoAcScorer(adapter=adapter)
    elif scorer_family == "action_degradation":
        scorer = ActionDegradationScorer(
            adapter=adapter,
            action_adapter=HandToArmActionAdapter(
                hand_action_dim=int(expected_action_dim(action_spec)), arm_action_dim=7
            ),
        )
    elif scorer_family == "dexwm":
        if resolved.dexwm_checkpoint_path is None:
            raise ValueError("--dexwm-checkpoint-path required for scorer-family=dexwm")
        _dexwm_cfg = DexWMConfig(
            weights_path=str(resolved.dexwm_checkpoint_path),
            load_cdit=True,
            action_dim=int(expected_action_dim(action_spec)),
            pred_len=int(adapter_cfg.pred_len) if hasattr(adapter_cfg, "pred_len") else 16,
            device=str(device),
        )
        _dexwm_model = DexWMWrapper(_dexwm_cfg)
        _dexwm_model.load()
        scorer = DexWMPooledScorer(model=_dexwm_model, allow_fallback=False)
    else:
        raise ValueError(f"Unsupported scorer_family: {scorer_family}")
    guard_config = GuardRunConfig(
        selection_mode=str(resolved.selection_mode),
        eligible_candidate_indices=(
            # CEMP (candidate_source=planner): index 0 is always "act" (the real ACT B1
            # output, included as scoring context - see _score_planner_batch/planner_base
            # above). B2 keeps it eligible (5-candidate pool: act + 4 CEMP). B3 must never
            # select it - the pool is act + 4 CEMP candidates generated exactly the same
            # way as B2, but B3's argmax authority is restricted to the 4 CEMP candidates
            # only, mirroring the frozen-pool exclude_policy_baseline convention. This is
            # unconditional for planner sources (not behind --b3-eligibility) since there is
            # no alternative "all_candidates" convention for CEMP the way there is for a
            # frozen pool - B3 excluding the policy baseline is the only definition Ch5
            # specifies for CEMP.
            tuple(range(1, int(planner_cfg.return_topk) + 1))
            if candidate_source == "planner" and str(resolved.selection_mode) == "world_model_only"
            else _resolve_eligible_candidate_indices(
                selection_mode=str(resolved.selection_mode),
                is_frozen=_is_frozen_candidates,
                pool_k=frozen_pool_k,
                b3_eligibility=(
                    None if resolved.b3_eligibility is None else str(resolved.b3_eligibility)
                ),
            )
        ),
        override_margin=float(resolved.override_margin),
        max_policy_deviation=float(resolved.max_policy_deviation),
        uncertainty_threshold=resolved.uncertainty_threshold,
        goal_weight=float(resolved.goal_weight),
        support_weight=float(resolved.support_weight),
        action_ood_weight=float(resolved.action_ood_weight),
        policy_deviation_weight=float(resolved.policy_deviation_weight),
        uncertainty_weight=float(resolved.uncertainty_weight),
        rollout_steps=int(resolved.rollout_steps),
        rollout_discount=float(resolved.rollout_discount),
        term_calibration=resolved.term_calibration,
        progress_every=100,
        policy_family=(
            "diffusion_transformer"
            if _is_diffusion_frozen
            else "act"
            if _is_policy_frozen
            else runtime.policy_family()
        ),
        wm_family=scorer.wm_family(),
        pipeline_name="benchmark Lookahead",
        schema_version="wm_candidate_selection.policy_guard_manifest.v3",
    )
    _frames_include_horizon, _max_frame_offset = resolve_extraction_frame_causality(
        extraction_manifest,
        obs_len=int(action_spec.obs_len),
        pred_len=int(action_spec.pred_len),
    )

    def _guarded_stream():
        yield from _yield_windows()
        total_skipped = sum(skip_counts.values())
        if total_skipped and not bool(resolved.allow_missing_latents):
            detail = ", ".join(
                f"{key}={value}" for key, value in sorted(skip_counts.items()) if value
            )
            raise RuntimeError(
                f"Guard skipped {total_skipped} window(s) silently ({detail}). The evaluation "
                "set is smaller than the index implies. Fix the missing artifacts, or pass "
                "--allow-missing-latents to accept a reduced set (recorded in the manifest)."
            )

    result = run_guard(
        window_stream=_guarded_stream(),
        scorer=scorer,
        config=guard_config,
        output_dir=output_dir,
        action_keys=tuple(train_cfg["action_keys"]),
        manifest_extra={
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "adapter_json": str(adapter_json),
            "adapter_json_sha256": file_sha256(adapter_json),
            "world_model_dir": str(world_model_dir),
            "world_model_manifest_sha256": file_sha256(world_model_dir / "manifest.json"),
            "support_world_model_dir": (
                None if support_world_model_dir is None else str(support_world_model_dir)
            ),
            "support_world_model_manifest_sha256": (
                None
                if support_world_model_dir is None
                else file_sha256(support_world_model_dir / "manifest.json")
            ),
            "support_windows_pkl": (
                None if support_windows_pkl is None else str(support_windows_pkl)
            ),
            "support_windows_pkl_sha256": (
                None if support_windows_pkl is None else file_sha256(support_windows_pkl)
            ),
            "support_split_role": str(support_split_role),
            "support_evaluation_episode_overlap_count": support_episode_overlap_count,
            "windows_pkl": windows_pkl,
            "window_ids_file": (
                None if resolved.window_ids_file is None else str(resolved.window_ids_file)
            ),
            "window_ids_file_sha256": (
                None
                if resolved.window_ids_file is None
                else file_sha256(Path(resolved.window_ids_file))
            ),
            "require_window_ids_file": bool(resolved.require_window_ids_file),
            "episode_split_manifest": resolved.episode_split_manifest,
            "episode_split_manifest_sha256": (
                None
                if resolved.episode_split_manifest is None
                else file_sha256(Path(resolved.episode_split_manifest))
            ),
            "evaluation_role": (
                "training_validation" if resolved.validation_only else "canonical_or_exploratory"
            ),
            "validation_only": bool(resolved.validation_only),
            "split": str(resolved.split),
            "observation_keys": list(train_cfg["observation_keys"]),
            "action_repr": str(action_spec.action_repr),
            "obs_history_steps": 1,
            "goal_mode": (
                "terminal_episode_latent"
                if str(resolved.goal_source) == "oracle_terminal"
                else "none"
            ),
            "candidate_source": str(candidate_source),
            "eligible_candidate_indices": (
                list(guard_config.eligible_candidate_indices)
                if guard_config.eligible_candidate_indices is not None
                else list(range(int(frozen_pool_k)))
                if _is_frozen_candidates
                else None
            ),
            "k": (None if frozen_pool_k is None else int(frozen_pool_k)),
            "b3_eligibility": str(resolved.b3_eligibility),
            "diffusion_candidates_sha256": (
                file_sha256(Path(resolved.diffusion_candidates_run_dir) / "candidates.jsonl")
                if candidate_source == "diffusion_frozen"
                and resolved.diffusion_candidates_run_dir is not None
                else None
            ),
            "frozen_candidates_sha256": (
                file_sha256(frozen_candidate_run_dir / "candidates.jsonl")
                if frozen_candidate_run_dir is not None
                else None
            ),
            # Shared with the generic and DexWM runners so the causality rules cannot
            # differ between them. This runner does supply goals, so goal_source drives
            # the declaration rather than being assumed causal.
            **frame_causality_fields(
                access=InformationAccess(
                    goal_source=str(resolved.goal_source),
                    uses_future_frames=str(resolved.goal_source) == "oracle_terminal",
                ),
                obs_len=int(action_spec.obs_len),
                pred_len=int(action_spec.pred_len),
                max_frame_offset=_max_frame_offset,
                frames_include_prediction_horizon=_frames_include_horizon,
            ),
            "extraction_k_frames": extraction_manifest.get("k_frames"),
            "extraction_frame_sampling": extraction_manifest.get("frame_sampling"),
            "windows_skipped": {key: int(value) for key, value in sorted(skip_counts.items())},
            "windows_skipped_total": int(sum(skip_counts.values())),
            "candidate_pool_run_dir": (
                None if frozen_candidate_run_dir is None else str(frozen_candidate_run_dir)
            ),
            "retrieval_topk": int(resolved.retrieval_topk),
            "bank_windows_per_task": int(resolved.bank_windows_per_task),
            **run_provenance(
                runner_family="wm_candidate_selection.policy_guard.localized_support",
                seed=int(seed),
            ),
            "candidate_manifest_run_dir": (
                None
                if resolved.candidate_manifest_run_dir is None
                else str(resolved.candidate_manifest_run_dir)
            ),
            "planner_parameterization": str(planner_cfg.parameterization),
            "planner_num_samples": int(planner_cfg.num_samples),
            "planner_iterations": int(planner_cfg.iterations),
            "planner_elite_fraction": float(planner_cfg.elite_fraction),
            "planner_return_topk": int(planner_cfg.return_topk),
            "planner_noise_scale": float(planner_cfg.noise_scale),
            "planner_min_std_scale": float(planner_cfg.min_std_scale),
            "planner_std_decay": float(planner_cfg.std_decay),
            "planner_basis_rank": int(planner_cfg.basis_rank),
            "override_margin": float(resolved.override_margin),
            "max_policy_deviation": float(resolved.max_policy_deviation),
            "goal_weight": float(resolved.goal_weight),
            "support_weight": float(resolved.support_weight),
            "action_ood_weight": float(resolved.action_ood_weight),
            "policy_deviation_weight": float(resolved.policy_deviation_weight),
            "uncertainty_weight": float(resolved.uncertainty_weight),
            "scorer_family": scorer_family,
            "retrieval_scope": str(resolved.retrieval_scope),
            "task_label_used_for_retrieval": bool(str(resolved.retrieval_scope) != "global"),
            "retrieval_bank_cache": (
                None if retrieval_cache_path is None else str(retrieval_cache_path)
            ),
            "retrieval_bank_cache_sha256": (
                None
                if retrieval_cache_path is None or not retrieval_cache_path.is_file()
                else file_sha256(retrieval_cache_path)
            ),
            "uncertainty_available": (
                len(getattr(adapter, "_models", [])) > 1
                or str(adapter_cfg.uncertainty_method) != "none"
            ),
        },
    )
    calibration = compute_term_calibration(scorer.get_term_accumulator())
    (output_dir / "config.json").write_text(
        json.dumps(json_ready(asdict(resolved)), indent=2), encoding="utf-8"
    )
    (output_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
    return result.output_dir
