import json
import pickle
from pathlib import Path

import pytest

from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.world_model.vjepa2_ac.curriculum import prepare_curriculum_pilot
from wm_candidate_selection.world_model.vjepa2_ac.validation_scope import (
    assert_exact_validation_ids,
    assert_training_derived_windows,
    prepare_downstream_validation_bundle,
)


def test_training_validation_scope_and_curriculum(tmp_path):
    windows = [
        WindowRef(
            task="task",
            episode_id=str(i),
            t0=0,
            T=64,
            hdf5_path=tmp_path / "train" / f"{i}.hdf5",
            mp4_path=tmp_path / "train" / f"{i}.mp4",
        )
        for i in range(6)
    ]
    paths = []
    for count in (2, 4, 6):
        path = tmp_path / f"{count}.pkl"
        path.write_bytes(pickle.dumps(windows[:count]))
        paths.append(path)
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            dict(
                schema_version="wm_candidate_selection.episode_split_manifest.v1",
                train_episode_ids=["task/0", "task/2", "task/4"],
                eval_episode_ids=["task/1", "task/3", "task/5"],
                eval_window_ids=["task/1/0", "task/3/0", "task/5/0"],
            )
        )
    )
    extraction = tmp_path / "extraction"
    extraction.mkdir()
    (extraction / "manifest.json").write_text(
        json.dumps(dict(split_name="train_part1_2_3", build_id="synthetic"))
    )
    pilot = prepare_curriculum_pilot(
        part1_windows_pkl=paths[0],
        part1_2_windows_pkl=paths[1],
        part1_2_3_windows_pkl=paths[2],
        final_extraction_dir=extraction,
        episode_split_manifest=split,
        output_dir=tmp_path / "pilot",
        seeds=(42,),
        stage_exposure_items=10,
    )
    spec = json.loads(pilot.read_text())
    assert spec["condition_stages"]["B"][0]["exposure_items"] == 30
    assert spec["allowlists"]["delta_stage2"]["num_episodes"] == 1
    output = prepare_downstream_validation_bundle(
        windows_pkl=paths[2],
        episode_split_manifest=split,
        output_dir=tmp_path / "curriculum_validation",
    )
    manifest = json.loads(output.read_text())
    assert manifest["num_support_windows"] == manifest["num_validation_windows"] == 3
    assert manifest["support_validation_episode_overlap_count"] == 0
    with pytest.raises(ValueError, match="frozen validation order"):
        assert_exact_validation_ids(
            selected_ids=["task/5/0", "task/3/0", "task/1/0"], episode_split_manifest=split
        )
    bad = WindowRef(
        task="task",
        episode_id="x",
        t0=0,
        T=64,
        hdf5_path=Path("test/x.hdf5"),
        mp4_path=Path("test/x.mp4"),
    )
    with pytest.raises(ValueError, match="canonical test"):
        assert_training_derived_windows([bad])
