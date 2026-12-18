from pathlib import Path

from wm_candidate_selection.world_model.lewm.objective_sweep import (
    _materialize_effective_window_ids_file,
)


def test_objective_sweep_preserves_order_when_capping_ids(tmp_path):
    source = tmp_path / "ids.txt"
    source.write_text("b\na\nc\n")
    output = _materialize_effective_window_ids_file(
        source_path=str(source), limit_windows=2, run_dir=tmp_path
    )
    assert Path(output).read_text().splitlines() == ["b", "a"]
    assert (
        _materialize_effective_window_ids_file(
            source_path=None, limit_windows=None, run_dir=tmp_path
        )
        is None
    )
