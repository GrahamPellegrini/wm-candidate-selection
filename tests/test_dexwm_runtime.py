from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wm_candidate_selection.world_model.dexwm.upstream_runtime import UpstreamDexWMRuntime


class _FakeDexWM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_token_shape: tuple[int, ...] | None = None

    def forward_from_emb(self, tokens, actions, rel_t, *, action_diff):
        self.last_token_shape = tuple(int(x) for x in tokens.shape)
        pred = tokens.clone()
        pred[:, -1] = pred[:, -1] + actions.flatten(1).mean(dim=1).view(-1, 1, 1)
        return pred, tokens, None, None, None


def _runtime() -> UpstreamDexWMRuntime:
    runtime = object.__new__(UpstreamDexWMRuntime)
    runtime.device = torch.device("cpu")
    runtime.info = SimpleNamespace(data_num_context=8)
    runtime.model = _FakeDexWM()
    return runtime


def test_causal_scorer_repeats_only_observation_tokens() -> None:
    runtime = _runtime()
    observed = np.zeros((1, 1, 2, 3), dtype=np.float32)
    candidates = np.stack(
        [np.zeros((8, 18), dtype=np.float32), np.ones((8, 18), dtype=np.float32)],
        axis=0,
    )
    support = np.zeros((1, 3), dtype=np.float32)

    scores = runtime.score_action_candidates(
        observed,
        candidates,
        np.ones((1, 8), dtype=np.int32),
        support,
    )

    assert scores.shape == (2,)
    assert runtime.model.last_token_shape == (2, 9, 2, 3)
    np.testing.assert_allclose(scores, [0.0, -np.sqrt(3)], atol=1e-6)
    assert scores.dtype == np.float32
    assert int(np.argmax(scores)) == 0


def test_causal_scorer_rejects_future_tokens() -> None:
    runtime = _runtime()
    with pytest.raises(ValueError, match="observation-only"):
        runtime.score_action_candidates(
            np.zeros((1, 9, 2, 3), dtype=np.float32),
            np.zeros((1, 8, 18), dtype=np.float32),
            np.ones((1, 8), dtype=np.int32),
            np.zeros((1, 3), dtype=np.float32),
        )


@pytest.mark.parametrize("bad", ["context", "empty_support", "pooled"])
def test_runtime_rejects_bad_contract(bad):
    runtime = _runtime()
    tokens = np.zeros((1, 1, 2, 3), dtype=np.float32)
    actions = np.zeros((2, 8, 18), dtype=np.float32)
    support = np.zeros((1, 3), dtype=np.float32)
    if bad == "context":
        actions = actions[:, :7]
    elif bad == "empty_support":
        support = support[:0]
    else:
        tokens = tokens.mean(axis=2)
    with pytest.raises(ValueError):
        runtime.score_action_candidates(tokens, actions, np.ones((1, 8)), support)


def test_forward_formats_and_relative_time_contract():
    runtime = _runtime()
    tokens = np.zeros((1, 9, 2, 3), dtype=np.float32)
    rel_t = np.ones((1, 8), dtype=np.int32)
    runtime.forward_from_emb(tokens, np.zeros((1, 8, 18)), rel_t)
    runtime.forward_from_emb(tokens, np.zeros((1, 8, 88, 3)), rel_t)
    with pytest.raises(ValueError, match="rel_t"):
        runtime.forward_from_emb(tokens, np.zeros((1, 8, 18)), rel_t[0])
    with pytest.raises(ValueError, match="88,3"):
        runtime.forward_from_emb(tokens, np.zeros((1, 8, 18)), rel_t, action_diff=False)


def test_image_normalization_and_layout():
    runtime = _runtime()
    runtime.model.encode_image = lambda frames: frames
    image = np.full((1, 1, 2, 2, 3), 255, dtype=np.uint8)
    expected = (np.ones(3) - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    result = runtime.encode_frames(image)
    assert tuple(result.shape) == (1, 1, 3, 2, 2)
    np.testing.assert_allclose(result[0, 0, :, 0, 0], expected, rtol=1e-6)
    with pytest.raises(ValueError, match="frames shape"):
        runtime.encode_frames(image[0])


def test_sparse_attention_preserves_eval_mask():
    from functools import partial

    from wm_candidate_selection.world_model.dexwm.upstream_runtime import _make_sparse_sdpa_flex

    def mask(batch, head, q, k, *, num_tokens, spatial):
        return k >= num_tokens if spatial else k < num_tokens

    q = torch.arange(8, dtype=torch.float32).reshape(1, 1, 4, 2)
    for spatial in [False, True]:
        block = SimpleNamespace(mask_mod=partial(mask, num_tokens=2, spatial=spatial))
        actual = _make_sparse_sdpa_flex()(q, q, q, block_mask=block)
        subset = q[:, :, 2:] if spatial else q[:, :, :2]
        expected = torch.nn.functional.scaled_dot_product_attention(q[:, :, 2:], subset, subset)
        torch.testing.assert_close(actual[:, :, 2:], expected)
        assert torch.count_nonzero(actual[:, :, :2]) == 0
