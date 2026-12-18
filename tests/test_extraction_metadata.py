from dataclasses import replace

import pytest
import yaml

from wm_candidate_selection.world_model.vjepa2_ac.output_paths import resolve_world_model_output_dir
from wm_candidate_selection.world_model.vjepa2_ac.registry import (
    assert_allowed_use,
    get_default_model_id,
    get_registry_entry,
    load_model_registry,
)


def test_registry_requires_explicit_use_and_unique_default(tmp_path):
    row = dict(
        id="encoder",
        provider="test",
        source_url="https://example.test",
        license="MIT",
        license_url="https://example.test/license",
        allowed_use="research, diagnostic",
        default_for_repo=True,
        notes="synthetic",
    )
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"models": [row]}))
    registry = load_model_registry(path)
    entry = get_registry_entry(registry, get_default_model_id(registry))
    assert entry.allowed_use == ["research", "diagnostic"]
    assert_allowed_use(entry, "research")
    with pytest.raises(PermissionError):
        assert_allowed_use(entry, "production")
    with pytest.raises(ValueError, match="exactly one default"):
        get_default_model_id({"encoder": replace(entry, default_for_repo=False)})
    path.write_text(yaml.safe_dump({"models": [row, row]}))
    with pytest.raises(ValueError, match="Duplicate"):
        load_model_registry(path)


def test_output_build_id_tracks_extraction_parameters(tmp_path):
    windows = tmp_path / "windows.pkl"
    windows.write_bytes(b"synthetic")
    args = dict(
        world_model_root=tmp_path,
        split_name="train part1",
        model_id="test/encoder",
        model_loader="torch_hub",
        model_hub_repo="test/repo",
        model_hub_entrypoint="encode",
        model_hub_ref="abc",
        semantic_manifest=None,
        windows_pkl=windows,
        pose_manifest=None,
        max_windows=None,
        k_frames=2,
        frame_sampling="uniform",
        batch_size=4,
        run_name=None,
    )
    first = resolve_world_model_output_dir(**args)
    assert first == resolve_world_model_output_dir(**args)
    assert first[2] != resolve_world_model_output_dir(**{**args, "k_frames": 3})[2]
    assert first[0].is_relative_to(tmp_path)
    assert len(first[2]) == 16
