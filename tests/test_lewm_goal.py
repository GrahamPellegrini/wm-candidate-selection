from types import SimpleNamespace

import numpy as np
import torch

from wm_candidate_selection.world_model.lewm import runtime


class FakeCostModel:
    def __init__(self):
        self.calls = []

    def get_cost(self, info, actions):
        self.calls.append((info, actions.clone()))
        return actions.square().mean(dim=(-1, -2))


def test_goal_cost_and_discounted_prefixes():
    model = FakeCostModel()
    row = runtime.LewmEpisodeIndexRow(0, "task", "ep", 0, 4, 4, 0, 4)
    rt = SimpleNamespace(
        model=model,
        device=torch.device("cpu"),
        action_mean=torch.zeros((1, 2)),
        action_std=torch.ones((1, 2)),
        episode_rows={("task", "ep"): row},
        h5file={
            "pixels": np.arange(4, dtype=np.uint8)[:, None, None, None].repeat(3, -1),
            "action": np.zeros((4, 2), dtype=np.float32),
        },
    )
    chunks = [
        np.zeros((2, 2), dtype=np.float32),
        np.array([[1.0, 1.0], [3.0, 3.0]], dtype=np.float32),
    ]
    costs = runtime.score_export_window_candidates(
        rt,
        task="task",
        episode_id="ep",
        t0=0,
        obs_len=2,
        pred_len=2,
        candidate_chunks=chunks,
        rollout_prefix_steps=2,
        rollout_discount=0.5,
    )
    np.testing.assert_allclose(costs, [0.0, (5.0 + 0.5 * 1.0) / 1.5])
    assert len(model.calls) == 2
    info, actions = model.calls[0]
    assert info["pixels"].shape == (1, 1, 2, 3, 1, 1)
    assert info["goal"].shape == (1, 1, 1, 3, 1, 1)
    assert actions.shape == (1, 2, 2, 2)
    expected_goal = runtime._normalize_pixels(rt.h5file["pixels"][3:4]).unsqueeze(1)
    torch.testing.assert_close(info["goal"], expected_goal)


def test_planner_negates_cost_and_regularizers(monkeypatch):
    rt = SimpleNamespace(
        action_min=torch.full((1, 2), -2.0),
        action_max=torch.full((1, 2), 2.0),
        action_std=torch.ones((1, 2)),
    )
    chunks = np.array([np.zeros((2, 2)), np.ones((2, 2))], dtype=np.float32)
    monkeypatch.setattr(
        runtime,
        "score_export_window_candidates",
        lambda *args, **kwargs: np.array([2.0, 1.0], dtype=np.float32),
    )

    def planner(base, **kwargs):
        scores = kwargs["score_batch_fn"](chunks)
        np.testing.assert_allclose(scores, [-2.0, -1.5])
        assert np.argmax(scores) == 1
        np.testing.assert_array_equal(kwargs["lower_bound"], np.full((2, 2), -2.0))
        np.testing.assert_array_equal(kwargs["upper_bound"], np.full((2, 2), 2.0))
        assert kwargs["scale_override"] == 1.0
        return chunks[1], scores, {}

    monkeypatch.setattr(runtime, "cem_planner_action_chunks", planner)
    selected, _, _ = runtime.plan_export_window_candidates(
        rt,
        task="task",
        episode_id="ep",
        t0=0,
        obs_len=2,
        pred_len=2,
        base_chunk=chunks[0],
        planner_config=object(),
        deviation_penalty_weight=0.2,
        support_consensus_chunk=chunks[0],
        support_penalty_weight=0.3,
    )
    np.testing.assert_array_equal(selected, chunks[1])
