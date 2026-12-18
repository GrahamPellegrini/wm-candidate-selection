import numpy as np
import pytest

from wm_candidate_selection.world_model.vjepa2_ac import model_loader
from wm_candidate_selection.world_model.vjepa2_ac.registry import ModelRegistryEntry


def test_stub_is_explicit_deterministic_and_conditioned(monkeypatch):
    monkeypatch.setattr(model_loader, "torch", None)
    entry = ModelRegistryEntry("test", "test", "", "MIT", "", ["research"], True, "", "torch_hub")
    with pytest.raises(RuntimeError, match="not installed"):
        model_loader.Vjepa2Encoder(entry=entry, device="cpu", allow_stub=False, embed_dim=5)
    encoder = model_loader.Vjepa2Encoder(entry=entry, device="cpu", allow_stub=True, embed_dim=5)
    frames = [np.zeros((2, 4, 4, 3), dtype=np.uint8)]
    first = encoder.encode_batch(frames_batch=frames, conditioning_texts=["a"])
    assert encoder.runtime_info.stub_mode
    assert first.shape == (1, 5)
    assert first.dtype == np.float32
    np.testing.assert_array_equal(
        first, encoder.encode_batch(frames_batch=frames, conditioning_texts=["a"])
    )
    assert not np.array_equal(
        first, encoder.encode_batch(frames_batch=frames, conditioning_texts=["b"])
    )
    with pytest.raises(ValueError, match="identical lengths"):
        encoder.encode_batch(frames_batch=frames, conditioning_texts=[])


def test_output_pooling_and_batch_alignment():
    encoder = object.__new__(model_loader.Vjepa2Encoder)
    tensor = model_loader.torch.arange(24).reshape(2, 3, 4)
    np.testing.assert_allclose(
        encoder._to_embeddings_array({"features": tensor}, 2), tensor.float().mean(dim=1).numpy()
    )
    with pytest.raises(RuntimeError, match="batch mismatch"):
        encoder._to_embeddings_array(np.zeros((3, 4)), 2)
