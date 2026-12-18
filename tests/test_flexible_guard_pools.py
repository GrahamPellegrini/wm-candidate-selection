import json

import pytest

from wm_candidate_selection.world_model.vjepa2_ac.guard_utils import (
    frozen_candidate_pool_k,
    load_frozen_candidate_pool,
)


@pytest.mark.parametrize("k", [2, 8])
def test_frozen_pool_infers_k_and_rejects_wrong_pins(tmp_path, k):
    row = {"window_id": "a", "candidates": [dict(source=f"c{i}", chunk=[[i]]) for i in range(k)]}
    path = tmp_path / "candidates.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert frozen_candidate_pool_k(load_frozen_candidate_pool(tmp_path)) == k
    with pytest.raises(ValueError, match="expected"):
        load_frozen_candidate_pool(tmp_path, expected_k=k + 1)
    row2 = {"window_id": "b", "candidates": row["candidates"][:-1]}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row2) + "\n")
    with pytest.raises(ValueError, match="Ragged"):
        load_frozen_candidate_pool(tmp_path)
    path.write_text("")
    with pytest.raises(ValueError, match="no windows"):
        load_frozen_candidate_pool(tmp_path)
