from types import SimpleNamespace

import numpy as np

from wm_candidate_selection.world_model.lewm import guard_loop


def test_candidate_world_model_excludes_original_policy_and_overrides(monkeypatch):
    chunks = [
        dict(source="act", chunk=np.zeros((2, 2))),
        dict(source="candidate", chunk=np.ones((2, 2))),
    ]
    monkeypatch.setattr(guard_loop, "candidate_chunks_from_baseline_decision", lambda **kw: chunks)
    observed = []

    def score(runtime, **kw):
        observed.extend(kw["candidate_chunks"])
        return np.array([0.5], dtype=np.float32)

    monkeypatch.setattr(guard_loop, "score_export_window_candidates", score)
    context = SimpleNamespace(
        window_lookup={},
        policy_cfg=None,
        planner_enabled=False,
        world_model_only=False,
        candidate_world_model=True,
        lewm_runtime=None,
        obs_len=2,
        pred_len=2,
        config=SimpleNamespace(
            rollout_prefix_steps=2,
            rollout_discount=0.75,
            deviation_penalty_weight=100.0,
            support_penalty_weight=100.0,
            mode="candidate_world_model",
        ),
    )
    result = guard_loop._evaluate_window_selection(
        context=context,
        baseline_payload={"selected_source": "act"},
        act_chunk=chunks[0]["chunk"],
        selected_chunk=chunks[0]["chunk"],
        act_cost=2.0,
        selected_cost=2.0,
        task="task",
        episode_id="episode",
        t0=0,
        window_id="task/episode/0",
    )
    assert len(observed) == 1
    assert result.chosen_source == "candidate"
    assert result.chosen_cost == 0.5
    assert result.use_lewm_override
