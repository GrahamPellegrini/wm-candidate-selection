import json
import pickle
from pathlib import Path

import numpy as np

from wm_candidate_selection.data.indexer import WindowRef
from wm_candidate_selection.world_model.vjepa2_ac import extraction, model_loader, pipeline


def test_lean_pipeline_writes_aligned_outputs_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setattr(model_loader, "torch", None)
    monkeypatch.setattr(
        extraction, "extract_frames_opencv", lambda **kw: np.zeros((2, 4, 4, 3), dtype=np.uint8)
    )
    windows = tmp_path / "windows_obs2_pred2.pkl"
    windows.write_bytes(
        pickle.dumps(
            [
                WindowRef(
                    task="task",
                    episode_id=str(i),
                    t0=0,
                    T=8,
                    hdf5_path=tmp_path / f"{i}.hdf5",
                    mp4_path=tmp_path / f"{i}.mp4",
                )
                for i in range(3)
            ]
        )
    )
    args = dict(
        split_name="train_part1",
        windows_pkl=windows,
        semantic_dir=None,
        pose_dir=None,
        world_model_root=tmp_path / "outputs",
        model_id=None,
        conditioning_mode="lean",
        max_windows=None,
        full=True,
        batch_size=2,
        k_frames=2,
        frame_sampling="even",
        force=False,
        run_name=None,
        device="cpu",
        allow_stub=True,
        required_use="noncommercial_research",
        embedding_dim=5,
        num_shards=1,
        shard_idx=0,
    )
    output = pipeline.build_vjepa2_ac_index(**args)
    saved = np.load(output / "embeddings.npy").copy()
    assert saved.shape == (3, 5)
    assert (output / "window_ids.txt").read_text().splitlines() == [f"task/{i}/0" for i in range(3)]
    assert json.loads((output / "manifest.json").read_text())["pose_index_dir"] is None
    assert json.loads((output / "progress.json").read_text())["status"] == "completed"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["observation_frame_offsets"] == [0, 3]
    assert manifest["max_frame_offset"] == 3
    assert manifest["frames_include_prediction_horizon"] is True
    assert pipeline.build_vjepa2_ac_index(**args) == output
    np.testing.assert_array_equal(saved, np.load(output / "embeddings.npy"))
