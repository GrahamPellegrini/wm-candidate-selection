import json
import pickle
from types import SimpleNamespace

import numpy as np
import torch

from wm_candidate_selection.world_model.dexwm import extraction


def test_extraction_original_wrapper_outputs_and_resume(tmp_path, monkeypatch):
    calls = []
    model = SimpleNamespace(
        _device="cpu",
        encode=lambda images: calls.append(len(images)) or torch.ones(len(images), 2, 4),
    )
    monkeypatch.setattr(extraction, "load_dexwm", lambda **kw: model)
    monkeypatch.setattr(
        extraction, "_load_last_obs_frame", lambda w, **kw: np.zeros((4, 4, 3), dtype=np.uint8)
    )
    windows = tmp_path / "windows.pkl"
    windows.write_bytes(
        pickle.dumps([dict(window_id=f"w{i}", split="train", episode_id=str(i)) for i in range(3)])
    )
    config = extraction.DexWMExtractionConfig(
        windows_pkl=str(windows),
        output_dir=str(tmp_path / "output"),
        split="train",
        device="cpu",
        batch_size=2,
    )
    output = extraction.run_dexwm_extraction(config)
    np.testing.assert_array_equal(np.load(output / "emb.npy"), np.ones((3, 4)))
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["n_windows"] == 3
    assert manifest["zero_frame_fallback"] is False
    assert manifest["windows_pkl_sha256"]
    calls.clear()
    assert extraction.run_dexwm_extraction(config) == output
    assert calls == [1]  # embedding-width probe only; every saved window was resumed
    assert len((output / "ids.jsonl").read_text().splitlines()) == 3


def test_dexwm_extraction_records_actual_last_observation_offset(monkeypatch):
    observed = []

    def decode(**kw):
        observed.extend(kw["frame_indices"])
        return [np.zeros((4, 4, 3), dtype=np.uint8)]

    monkeypatch.setattr(extraction, "extract_frames_opencv", decode)
    offsets = set()
    extraction._load_last_obs_frame(
        dict(mp4_path="synthetic.mp4", t0=3, obs_len=16), image_size=4, offsets_seen=offsets
    )
    assert observed == [18]
    assert offsets == {15}
