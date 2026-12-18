from __future__ import annotations

import numpy as np
import pytest
import torch

from wm_candidate_selection.world_model.lewm.runtime import (
    LewmEpisodeIndexRow,
    LewmPilotRuntime,
    policy_state_chunks_to_action_deltas,
    rollout_history_only_candidates,
    score_history_only_candidates,
)


class _HistoryOnlyArray:
    def __init__(self, values: np.ndarray, history_end: int) -> None:
        self.values = values
        self.history_end = history_end
        self.reads: list[slice | int] = []

    def __getitem__(self, key: slice | int) -> np.ndarray:
        end = key + 1 if isinstance(key, int) else key.stop
        if end is None or end > self.history_end:
            raise AssertionError("future frame/action access")
        self.reads.append(key)
        return self.values[key]


class _FakeModel:
    def rollout(self, info: dict, action_sequence: torch.Tensor) -> dict:
        assert "goal" not in info
        # One scalar terminal latent per candidate, derived only from actions.
        terminal = action_sequence[:, :, -1, :].mean(dim=-1, keepdim=True)
        history = torch.zeros(
            terminal.shape[0],
            terminal.shape[1],
            action_sequence.shape[2],
            1,
            device=terminal.device,
        )
        history[:, :, -1, :] = terminal
        return {"predicted_emb": history}


def _runtime() -> tuple[LewmPilotRuntime, _HistoryOnlyArray, _HistoryOnlyArray]:
    pixels = _HistoryOnlyArray(np.zeros((64, 4, 4, 3), dtype=np.uint8), history_end=16)
    actions = _HistoryOnlyArray(np.zeros((64, 2), dtype=np.float32), history_end=16)
    runtime = LewmPilotRuntime(
        model=_FakeModel(),
        export_dir=None,  # type: ignore[arg-type]
        h5file={
            "pixels": pixels,
            "action": actions,
            "state": _HistoryOnlyArray(np.zeros((64, 2), dtype=np.float32), history_end=16),
        },
        action_mean=torch.zeros((1, 2)),
        action_std=torch.ones((1, 2)),
        action_min=torch.full((1, 2), -1.0),
        action_max=torch.full((1, 2), 1.0),
        episode_rows={
            ("task", "episode"): LewmEpisodeIndexRow(
                episode_index=0,
                task="task",
                episode_id="episode",
                offset=0,
                kept_frames=64,
                source_frames=64,
                source_frame_start=0,
                source_frame_end_exclusive=64,
            )
        },
        device=torch.device("cpu"),
    )
    return runtime, pixels, actions


def test_history_only_rollout_never_reads_future() -> None:
    runtime, pixels, actions = _runtime()
    candidates = [
        np.zeros((16, 2), dtype=np.float32),
        np.ones((16, 2), dtype=np.float32),
    ]
    terminal = rollout_history_only_candidates(
        runtime,
        task="task",
        episode_id="episode",
        t0=0,
        obs_len=16,
        pred_len=16,
        candidate_chunks=candidates,
    )
    assert terminal.shape == (2, 1)
    assert pixels.reads == [slice(0, 16, None)]
    assert actions.reads == [slice(0, 16, None)]
    assert runtime.h5file["state"].reads == [slice(0, 16, None)]


def test_causal_score_is_finite_and_uses_training_support() -> None:
    runtime, _, _ = _runtime()
    candidates = [
        np.zeros((16, 2), dtype=np.float32),
        np.full((16, 2), 0.5, dtype=np.float32),
    ]
    result = score_history_only_candidates(
        runtime,
        task="task",
        episode_id="episode",
        t0=0,
        obs_len=16,
        pred_len=16,
        candidate_chunks=candidates,
        support_latents=np.asarray([[0.0], [0.1]], dtype=np.float32),
    )
    assert result["scores"].shape == (2,)
    assert np.all(np.isfinite(result["scores"]))
    assert result["scores"][0] > result["scores"][1]


def test_causal_score_rejects_empty_support() -> None:
    runtime, _, _ = _runtime()
    with pytest.raises(ValueError, match="training-only"):
        score_history_only_candidates(
            runtime,
            task="task",
            episode_id="episode",
            t0=0,
            obs_len=16,
            pred_len=16,
            candidate_chunks=[np.zeros((16, 2), dtype=np.float32)],
            support_latents=np.zeros((0, 1), dtype=np.float32),
        )


def test_policy_state_chunks_are_converted_to_step_deltas() -> None:
    chunks = [np.asarray([[1.5, 2.5], [2.0, 2.0], [1.0, 3.0]], dtype=np.float32)]
    deltas = policy_state_chunks_to_action_deltas(
        chunks,
        current_state=np.asarray([1.0, 2.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        deltas[0],
        np.asarray([[0.5, 0.5], [0.5, -0.5], [-1.0, 1.0]], dtype=np.float32),
    )


def test_argmax_selects_training_supported_rollout():
    runtime, _, _ = _runtime()
    result = score_history_only_candidates(
        runtime,
        task="task",
        episode_id="episode",
        t0=0,
        obs_len=16,
        pred_len=16,
        candidate_chunks=[
            np.zeros((16, 2), dtype=np.float32),
            np.arange(1, 17, dtype=np.float32)[:, None].repeat(2, axis=1),
        ],
        support_latents=np.ones((1, 1), dtype=np.float32),
        action_ood_weight=0,
        policy_deviation_weight=0,
    )
    np.testing.assert_allclose(result["scores"], [-0.25, 0.0])
    assert np.argmax(result["scores"]) == 1


@pytest.mark.parametrize("bad", ["outside_export", "shape", "finite", "latent_width"])
def test_rollout_contracts(bad):
    runtime, _, _ = _runtime()
    chunk = np.zeros((16, 2), dtype=np.float32)
    t0 = 0
    support = np.zeros((1, 1), dtype=np.float32)
    if bad == "outside_export":
        t0 = 60
    elif bad == "shape":
        chunk = np.zeros((15, 2), dtype=np.float32)
    elif bad == "finite":
        chunk[0, 0] = np.nan
    else:
        support = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        score_history_only_candidates(
            runtime,
            task="task",
            episode_id="episode",
            t0=t0,
            obs_len=16,
            pred_len=16,
            candidate_chunks=[chunk],
            support_latents=support,
        )
