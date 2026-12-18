"""Frozen and generated streams preserve deterministic window identity."""

import numpy as np
import torch

from wm_candidate_selection.cli.generic_guard_streams import _build_window_stream


def test_diffusion_k1_receives_explicit_window_ids():
    seen = []

    class Runtime:
        def policy_family(self):
            return "diffusion_transformer"

        def predict_action_candidates(self, batch, **kwargs):
            seen.append(kwargs["window_ids"])
            return torch.zeros((1, 1, 16, 18))

    contexts = list(
        _build_window_stream(
            runtime=Runtime(),
            stats_device={},
            loader=[{"meta": [{"window_id": "task/episode/0"}]}],
            device="cpu",
            limit_windows=None,
            latents=None,
            ids_map=None,
            support_latents=np.zeros((1, 4)),
            action_keys=("rightHand", "leftHand"),
            num_policy_candidates=1,
        )
    )
    assert seen == [["task/episode/0"]]
    assert contexts[0].window_id == "task/episode/0"
