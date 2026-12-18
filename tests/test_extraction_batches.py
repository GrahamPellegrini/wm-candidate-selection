import json

import numpy as np

from wm_candidate_selection.world_model.vjepa2_ac import extraction


def test_shards_cover_uneven_pool_once():
    bounds = [extraction.shard_bounds(11, 3, i) for i in range(3)]
    assert bounds == [(0, 4), (4, 8), (8, 11)]


def test_resume_truncates_to_last_durable_row(tmp_path):
    artifacts = extraction.ExtractionArtifacts(
        *(tmp_path / name for name in ("ids", "meta", "cond", "emb.npy", "progress.json"))
    )
    args = dict(
        artifacts=artifacts,
        force=False,
        num_total=3,
        embed_dim=2,
        split_name="train",
        pipeline_id="test",
        build_id="abc",
        model_id="test",
        batch_size=1,
        num_shards=1,
        shard_idx=0,
    )
    session = extraction.prepare_extraction_session(**args)
    session.embeddings_mm[0] = [1, 2]
    session.embeddings_mm.flush()
    session.write_progress("running", 2)
    artifacts.ids_path.write_text("a\nb\n")
    artifacts.meta_path.write_text("{}\n")
    artifacts.cond_path.write_text("{}\n{}\n")
    resumed = extraction.prepare_extraction_session(**args)
    assert resumed.num_processed == 1
    assert artifacts.ids_path.read_text() == "a\n"
    assert len(artifacts.cond_path.read_text().splitlines()) == 1
    np.testing.assert_array_equal(resumed.embeddings_mm[0], [1, 2])
    assert json.loads(artifacts.progress_path.read_text())["num_processed"] == 1
