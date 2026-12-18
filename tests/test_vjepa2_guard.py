import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_vjepa2_scoring import SyntheticAdapter, inputs

from wm_candidate_selection.policy.guard.guard_runner_config import GuardRunConfig, WindowContext
from wm_candidate_selection.world_model.vjepa2_ac.action_repr import ActionConditioningSpec
from wm_candidate_selection.world_model.vjepa2_ac.guard import build_scorer, run_policy_guard


def run(tmp_path, *, overlap=False, goal=False, count=3, world_model_only=False):
    kwargs = inputs()
    kwargs["candidates"] += [("third", None, np.full((2, 18), 2, dtype=np.float32))]
    kwargs["goal_latent"] = np.array([3, 3]) if goal else None
    kwargs["support_latents"] = np.full((1, 2), 99, dtype=np.float32)
    ctx = WindowContext(window_id="task/test/0", meta={}, tgt_tf=None, **kwargs)
    ctx.candidates = ctx.candidates[:count]
    model = build_scorer(
        family="vjepa2_ac",
        adapter=SyntheticAdapter(),
        action_spec=ActionConditioningSpec(),
        summary_mean=np.zeros(18),
        summary_std=np.ones(18),
    )
    return run_policy_guard(
        window_stream=[ctx],
        scorer=model,
        evaluation_windows=[SimpleNamespace(task="task", episode_id="test", t0=0)],
        support_windows=[SimpleNamespace(task="task", episode_id="test" if overlap else "train")],
        training_support_latents=np.zeros((1, 2)),
        config=GuardRunConfig(
            selection_mode="world_model_only" if world_model_only else "best_score",
            eligible_candidate_indices=tuple(range(1, count)) if world_model_only else None,
            support_weight=1,
            action_ood_weight=0,
            policy_deviation_weight=0,
        ),
        output_dir=tmp_path,
        action_keys=ActionConditioningSpec().action_keys,
    )


@pytest.mark.parametrize("count", [2, 3])
def test_guard_training_support_argmax_and_variable_k(tmp_path, count):
    result = run(tmp_path, count=count)
    decision = json.loads(result.decision_path.read_text())
    assert decision["selected_source"] == "policy"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["support_split_role"] == "training_only"
    assert not manifest["candidate_selection_uses_future_frames"]
    assert manifest["candidate_count_mean"] == count


def test_guard_rejects_episode_overlap(tmp_path):
    with pytest.raises(ValueError, match="overlaps"):
        run(tmp_path, overlap=True)
    assert not (tmp_path / "manifest.json").exists()


def test_guard_records_oracle_goal_access(tmp_path):
    run(tmp_path, goal=True)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["candidate_selection_uses_future_frames"]
    assert manifest["goal_source"] == "oracle_terminal"


def test_guard_respects_explicit_b3_eligibility(tmp_path):
    result = run(tmp_path, count=3, world_model_only=True)
    decision = json.loads(result.decision_path.read_text())
    assert decision["selected_source"] == "alternative"
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["eligible_candidate_indices"] == [1, 2]
