from dataclasses import replace
from types import SimpleNamespace

import pytest

from wm_candidate_selection.world_model.lewm.guard import (
    LewmGuardConfig,
    _resolve_windows_pkl,
    _selected_window_ids,
)


def test_guard_preserves_frozen_order_and_requires_explicit_ids(tmp_path):
    baseline = SimpleNamespace(
        manifest={"windows_pkl": "synthetic.pkl"}, decisions_by_window={"a": {}, "b": {}}
    )
    config = LewmGuardConfig(require_window_ids_file=True)
    with pytest.raises(ValueError, match="window-ids-file"):
        _selected_window_ids(baseline, None, config)
    ids = tmp_path / "ids.txt"
    ids.write_text("b\na\n")
    selected = _selected_window_ids(baseline, None, replace(config, window_ids_file=str(ids)))
    assert selected == ["b", "a"]
    assert str(_resolve_windows_pkl(config, baseline)) == "synthetic.pkl"
    with pytest.raises(ValueError, match="windows_pkl"):
        _resolve_windows_pkl(config, SimpleNamespace(manifest={}))
