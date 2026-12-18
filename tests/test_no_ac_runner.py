import json
from types import SimpleNamespace

import numpy as np
import pytest

from wm_candidate_selection.world_model.vjepa2_no_ac import model_loader, trainer


def test_persistence_loss_and_saved_provenance(tmp_path, monkeypatch):
    pair = SimpleNamespace(idx_curr=0, idx_next=1)
    bundle = SimpleNamespace(
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        train_pairs=[pair],
        val_pairs=[pair],
        world_model_dir=tmp_path,
        manifest={"build_id": "synthetic"},
        windows_pkl=tmp_path / "unused.pkl",
    )
    monkeypatch.setattr(trainer, "load_transition_bundle", lambda **kw: bundle)
    metrics = trainer._evaluate_persistence_loss(bundle=bundle, cosine_weight=0.1)
    assert metrics["val_mse"] == pytest.approx(1.0)
    assert metrics["final_loss"] == pytest.approx(1.1)
    output = trainer.run_vjepa2_no_ac_ablation(
        split_name="train",
        world_model_dir=tmp_path,
        windows_pkl=None,
        output_root=tmp_path,
        action_repr="policy_state_delta",
        action_keys=[],
        obs_len=1,
        pred_len=1,
        val_ratio=0.5,
        max_pairs=None,
        seed=42,
        episode_split_manifest=None,
        batch_size=1,
        epochs=1,
        device="cpu",
        num_workers=0,
        run_name=None,
        force=False,
        distributed=False,
        ddp_backend="gloo",
    )
    from pathlib import Path

    manifest = json.loads((Path(output) / "manifest.json").read_text())
    assert manifest["source_world_model_build_id"] == "synthetic"
    assert manifest["metrics"]["effective_pairs"] == 2
    assert manifest["metric_name"] == "action_blind_persistence_loss"


def test_loader_preserves_adapter_contract(tmp_path, monkeypatch):
    adapter = object()
    monkeypatch.setattr(
        model_loader.ActWorldModelAdapter, "from_adapter_json", lambda path, device: adapter
    )
    scorer = model_loader.load_vjepa2_no_ac_scorer(tmp_path / "adapter.json", device="cpu")
    assert scorer._adapter is adapter
