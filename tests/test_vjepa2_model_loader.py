"""Hub code and cached weight provenance without network or model downloads."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from wm_candidate_selection.world_model.vjepa2_ac import model_loader as loader
from wm_candidate_selection.world_model.vjepa2_ac.registry import load_model_registry

PIN = "204698b45b3712590f06245fbfba32d3be539812"


def entry():
    return next(iter(load_model_registry(Path("config/models.yaml")).values()))


def test_model_and_preprocessor_use_same_immutable_revision(monkeypatch, tmp_path):
    hub = Mock(return_value=Mock(embed_dim=1024))
    monkeypatch.setattr(loader.torch.hub, "load", hub)
    monkeypatch.setattr(loader.torch.hub, "get_dir", lambda: str(tmp_path))
    info = loader.Vjepa2Encoder(
        entry=entry(), device="cpu", allow_stub=False, embed_dim=1024,
    ).runtime_info
    assert len(hub.call_args_list) == 2
    assert {c.kwargs["repo_or_dir"] for c in hub.call_args_list} == {
        f"facebookresearch/vjepa2:{PIN}"
    }
    assert info.hub_ref == PIN


@pytest.mark.parametrize("ref", [None, "main", "v1", "abc123"])
def test_mutable_revision_rejected_before_hub(monkeypatch, ref):
    hub = Mock()
    monkeypatch.setattr(loader.torch.hub, "load", hub)
    with pytest.raises(ValueError, match="40-character"):
        loader.Vjepa2Encoder(
            entry=replace(entry(), hub_ref=ref), device="cpu", allow_stub=False, embed_dim=2,
        )
    hub.assert_not_called()


def test_cached_weight_hash_enforced_even_with_stub_allowed(monkeypatch, tmp_path):
    hub = Mock(return_value=Mock(embed_dim=2))
    monkeypatch.setattr(loader.torch.hub, "load", hub)
    monkeypatch.setattr(loader.torch.hub, "get_dir", lambda: str(tmp_path))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "vitl.pt").write_bytes(b"fixture")
    digest = loader.hashlib.sha256(b"fixture").hexdigest()
    info = loader.Vjepa2Encoder(
        entry=replace(entry(), weight_sha256=digest),
        device="cpu", allow_stub=False, embed_dim=2,
    ).runtime_info
    assert info.weight_sha256 == digest
    hub.reset_mock()
    with pytest.raises(ValueError, match="weight SHA-256"):
        loader.Vjepa2Encoder(
            entry=replace(entry(), weight_sha256="0" * 64),
            device="cpu", allow_stub=True, embed_dim=2,
        )
    hub.assert_not_called()


def test_failed_load_does_not_claim_loaded_revision(monkeypatch):
    monkeypatch.setattr(loader.torch.hub, "load", Mock(side_effect=RuntimeError("offline")))
    info = loader.Vjepa2Encoder(
        entry=entry(), device="cpu", allow_stub=True, embed_dim=2,
    ).runtime_info
    assert info.stub_mode and info.hub_ref is None
