"""V-JEPA2 guard over prepared contexts with separate training support.

Artifact loading and policy execution belong to the command layer. This entry
point consumes the shared runner's contexts and preserves the published scorer
formulas without selecting artifacts by modification time.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from wm_candidate_selection.policy.guard.guard_runner import run_guard
from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig, WindowContext
from wm_candidate_selection.world_model.pointworld.action_adapter import HandToArmActionAdapter
from wm_candidate_selection.world_model.pointworld.scorer import ActionDegradationScorer
from wm_candidate_selection.world_model.scorer_base import effective_information_access
from wm_candidate_selection.world_model.vjepa2_ac.scorer import Vjepa2ActionHeadScorer
from wm_candidate_selection.world_model.vjepa2_no_ac.scorer import Vjepa2NoAcScorer


def build_scorer(*, family, adapter, action_spec, summary_mean, summary_std):
    """Use thesis names for classes and retain historical artifact family IDs."""
    if family == "vjepa2_ac":
        return Vjepa2ActionHeadScorer(
            adapter=adapter,
            action_spec=action_spec,
            summary_mean=summary_mean,
            summary_std=summary_std,
        )
    if family == "vjepa2_no_ac":
        return Vjepa2NoAcScorer(adapter=adapter)
    if family == "pointworld_proxy":
        return ActionDegradationScorer(
            adapter=adapter,
            action_adapter=HandToArmActionAdapter(
                hand_action_dim=int(adapter.config.action_dim), arm_action_dim=7
            ),
        )
    raise ValueError(f"Unsupported V-JEPA2 scorer family: {family}")


def _episode_source(window: Any) -> str:
    # Preserve the source contract's physical-file identity, including symlinks.
    for field in ("hdf5_path", "mp4_path"):
        value = getattr(window, field, None)
        if value:
            return str(Path(str(value)).resolve())
    if getattr(window, "task", None) and getattr(window, "episode_id", None):
        return f"{window.task}/{window.episode_id}"
    raise ValueError(f"Cannot determine episode source for window {window!r}")


def run_policy_guard(
    *,
    window_stream: Sequence[WindowContext],
    evaluation_windows: Sequence[Any],
    support_windows: Sequence[Any],
    training_support_latents: np.ndarray,
    scorer: Any,
    config: GuardRunConfig,
    output_dir: Path,
    action_keys: tuple[str, ...],
):
    """Score prepared windows using only the explicitly supplied training bank.

    Callers compute normalization on this training bank before constructing the
    scorer. Candidate eligibility is explicit in GuardRunConfig, including B3.
    """
    if not window_stream or not evaluation_windows or not support_windows:
        raise ValueError("Guard requires evaluation contexts and training support windows")
    overlap = {_episode_source(w) for w in evaluation_windows} & {
        _episode_source(w) for w in support_windows
    }
    if overlap:
        raise ValueError("Training-only support overlaps evaluation episode sources")
    expected = {f"{w.task}/{w.episode_id}/{int(w.t0)}" for w in evaluation_windows}
    actual = [ctx.window_id for ctx in window_stream]
    if len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError("Guard contexts must exactly match evaluation windows")
    support = np.asarray(training_support_latents, dtype=np.float32)
    if support.ndim != 2 or len(support) != len(support_windows) or not np.isfinite(support).all():
        raise ValueError("Training support latents must match support windows")
    contexts = [replace(ctx, support_latents=support) for ctx in window_stream]
    access = effective_information_access(
        scorer.information_access(),
        goal_supplied=any(ctx.goal_latent is not None for ctx in contexts),
    )
    return run_guard(
        window_stream=contexts,
        scorer=scorer,
        config=replace(
            config, wm_family=scorer.wm_family(), pipeline_name="V-JEPA2 candidate guard"
        ),
        output_dir=output_dir,
        action_keys=action_keys,
        manifest_extra={
            "support_split_role": "training_only",
            "support_evaluation_episode_overlap_count": 0,
            "goal_source": access.goal_source,
            "candidate_selection_uses_future_frames": access.uses_future_frames,
            "candidate_selection_uses_target_actions": access.uses_target_actions,
        },
    )
