import hashlib
import json

import pytest

from wm_candidate_selection.world_model.dexwm.artifacts import _require_sha256, _selection_hash


def test_selection_order_and_hash(tmp_path):
    path = tmp_path / "index.jsonl"
    rows = [
        dict(row=i, window_id=f"t/e/{i}", temporal_seed=0, total_frames=10, source_part="part1")
        for i in range(2)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert _selection_hash(path) == (hashlib.sha256(b"t/e/0\nt/e/1\n").hexdigest(), 2, {"part1": 2})
    rows[1]["row"] = 3
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="non-contiguous"):
        _selection_hash(path)
    with pytest.raises(ValueError, match="64-character"):
        _require_sha256("bad", label="selection")
