import pytest
import torch
from torch import nn

from wm_candidate_selection.world_model.dexwm.model import DexWMConfig, DexWMWrapper, load_dexwm


class FakeDino(nn.Module):
    def forward_features(self, image):
        return {"x_norm_patchtokens": torch.ones(len(image), 3, 4)}


class FakePredictor(nn.Module):
    def forward(self, emb, actions, rel_t, prev):
        return emb + prev + actions.sum(), "unused"


def test_original_wrapper_load_is_idempotent_and_predict_unwraps(monkeypatch):
    calls = []
    monkeypatch.setattr(DexWMWrapper, "_load_dino", lambda self: calls.append("dino") or FakeDino())
    monkeypatch.setattr(
        DexWMWrapper, "_load_cdit", lambda self: calls.append("predictor") or FakePredictor()
    )
    model = DexWMWrapper(DexWMConfig(device="cpu")).load()
    assert model.load() is model
    assert calls == ["dino", "predictor"]
    emb = model.encode(torch.zeros(2, 3, 4, 4))
    assert emb.shape == (2, 3, 4)
    predicted = model.predict(emb, torch.ones(2, 1, 1), torch.zeros(2))
    torch.testing.assert_close(predicted, emb + 2)


def test_encode_only_skips_predictor_and_missing_weights_fail(monkeypatch):
    monkeypatch.setattr(DexWMWrapper, "_load_dino", lambda self: FakeDino())
    model = load_dexwm(device="cpu", encode_only=True)
    assert not model.config.load_cdit
    with pytest.raises(RuntimeError, match="explicit local checkpoint"):
        DexWMWrapper(DexWMConfig(device="cpu"))._load_cdit()
