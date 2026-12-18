import sys
from types import SimpleNamespace

import pytest
import torch

from wm_candidate_selection.world_model.dexwm import checkpoint as cp


def test_payload_contract(tmp_path):
    path = tmp_path / "tiny.pt"
    with pytest.raises(FileNotFoundError):
        cp.load_checkpoint_payload(path)
    torch.save([], path)
    with pytest.raises(TypeError, match="dict"):
        cp.load_checkpoint_payload(path)
    torch.save({"model": {}}, path)
    with pytest.raises(ValueError, match="args"):
        cp.load_checkpoint_payload(path)


@pytest.mark.parametrize("namespace", [False, True])
def test_checkpoint_metadata_and_compiled_prefix(tmp_path, monkeypatch, namespace):
    args = {
        "dataset": "egodex",
        "model": {"action_dim": 18, "hidden_dim": 3},
        "data": {"num_context": 8},
    }
    if namespace:
        args = SimpleNamespace(**args)
    path = tmp_path / "tiny.pt"
    torch.save(
        {"args": args, "model": {"_orig_mod.weight": torch.zeros(2, 3)}, "train_steps": 7}, path
    )
    monkeypatch.setattr(cp, "add_repo_to_path", lambda p: p)
    monkeypatch.setitem(
        sys.modules,
        "train_wm",
        SimpleNamespace(get_patch_size_from_backbone=lambda name: (14, 224)),
    )
    info = cp.inspect_checkpoint(path, repo_dir=tmp_path)
    assert (info.action_dim, info.data_num_context, info.train_steps) == (18, 8, 7)
    assert info.first_weight_shape == (2, 3)
    assert info.state_dict_keys == 1
    assert list(cp.strip_orig_mod_prefix({"_orig_mod.weight": 1, "bias": 2})) == ["weight", "bias"]


def test_missing_upstream_fails_explicitly(tmp_path):
    with pytest.raises(FileNotFoundError, match="repo not found"):
        cp.add_repo_to_path(tmp_path / "absent")
