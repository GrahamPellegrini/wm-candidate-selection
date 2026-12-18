from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PolicyGuardConfig:
    checkpoint_path: str | None = None
    adapter_json: str | None = None
    world_model_dir: str | None = None
    support_world_model_dir: str | None = None
    support_windows_pkl: str | None = None
    split: str = "train_part1"
    windows_pkl: str | None = None
    output_root: str | None = None
    batch_size: int | None = None
    num_workers: int = 4
    pin_memory: bool = True
    device: str = "auto"
    eval_ratio: float | None = None
    sampler_seed: int | None = None
    seed: int | None = None
    max_eval_batches: int | None = 200
    limit_windows: int | None = None
    single_window_index: int | None = None
    window_ids_file: str | None = None
    require_window_ids_file: bool = False
    episode_split_manifest: str | None = None
    validation_only: bool = False
    retrieval_topk: int = 4
    bank_windows_per_task: int = 256
    goal_weight: float = 1.0
    goal_source: str = "oracle_terminal"
    rollout_steps: int = 1
    rollout_discount: float = 0.75
    support_weight: float = 0.25
    action_ood_weight: float = 0.1
    policy_deviation_weight: float = 0.05
    action_repr: str = "policy_state_delta"
    candidate_source: str = "retrieval"
    candidate_manifest_run_dir: str | None = None
    planner_parameterization: str = "basis_groups"
    planner_num_samples: int = 64
    planner_iterations: int = 3
    planner_elite_fraction: float = 0.25
    planner_return_topk: int = 4
    planner_noise_scale: float = 0.05
    planner_min_std_scale: float = 0.02
    planner_std_decay: float = 0.7
    planner_basis_rank: int = 4
    planner_seed: int | None = None
    selection_mode: str = "best_score"
    selection_config: str | None = None
    override_margin: float = 0.0
    max_policy_deviation: float = 0.35
    min_progress_gain_over_act: float = 0.0
    max_support_increase_over_act: float | None = None
    max_action_ood_increase_over_act: float | None = None
    max_uncertainty_increase_over_act: float | None = None
    retrieval_metric: str = "latent"
    retrieval_scope: str = "task"
    retrieval_bank_cache: str | None = None
    uncertainty_weight: float = 0.0
    uncertainty_threshold: float | None = None
    term_calibration: dict[str, dict[str, float]] | None = None
    require_explicit_artifacts: bool = False
    scorer_family: str = "vjepa2_ac"
    dexwm_checkpoint_path: str | None = None
    dexwm_bank_dir: str | None = None
    # candidate_source="diffusion_frozen": load pre-computed DP B1 candidates from this run dir
    diffusion_candidates_run_dir: str | None = None
    # candidate_source="policy_frozen": load a frozen policy-only pool of any size K.
    frozen_policy_candidates_run_dir: str | None = None
    # Pin the frozen pool size. Required for frozen candidate sources so a run configured
    # for K=8 cannot silently consume a K=5 pool.
    expected_candidate_count: int | None = None
    # Thesis B3 excludes the original policy candidate by default.
    b3_eligibility: str | None = "exclude_policy_baseline"
    # Support policy. Fail closed rather than silently scoring against the evaluation split.
    require_training_only_support: bool = False
    allow_transductive_support: bool = False
    allow_missing_latents: bool = False


@dataclass(frozen=True)
class _BankEntry:
    window_id: str
    task: str
    latent: np.ndarray
    action_chunk: np.ndarray
    summary_action: np.ndarray
    current_state: np.ndarray
    mask_vec: np.ndarray


@dataclass(frozen=True)
class _GuardEvaluation:
    config: PolicyGuardConfig
    output_dir: Any
    metrics_summary: dict[str, Any]
    manifest: dict[str, Any]
    term_calibration: dict[str, dict[str, float]]
