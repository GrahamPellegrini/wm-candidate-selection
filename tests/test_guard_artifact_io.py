import json
from dataclasses import replace

import numpy as np
import pytest

from wm_candidate_selection.world_model.vjepa2_ac.guard_config import PolicyGuardConfig
from wm_candidate_selection.world_model.vjepa2_ac.guard_utils import (
    apply_selection_config,
    load_frozen_candidate_pool,
)


def test_frozen_pool_keeps_order_and_provenance_and_rejects_duplicates(tmp_path):
    row = dict(
        window_id="task/episode/0",
        candidates=[
            dict(source=f"c{i}", reference_window_id=f"train/{i}/0", chunk=[[i, 0]])
            for i in range(5)
        ],
    )
    path = tmp_path / "candidates.jsonl"
    path.write_text(json.dumps(row) + "\n")
    pool = load_frozen_candidate_pool(tmp_path)[row["window_id"]]
    assert [c[0] for c in pool] == [f"c{i}" for i in range(5)]
    assert pool[3][1] == "train/3/0"
    np.testing.assert_array_equal(pool[3][2], [[3, 0]])
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_frozen_candidate_pool(tmp_path)


def test_selection_file_only_overrides_default_values(tmp_path):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(dict(goal_weight=7, support_weight=9)))
    config = replace(PolicyGuardConfig(), selection_config=str(path), support_weight=2)
    resolved = apply_selection_config(config)
    assert resolved.goal_weight == 7
    assert resolved.support_weight == 2
