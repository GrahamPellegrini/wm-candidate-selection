import csv

from wm_candidate_selection.world_model.lewm.guard_output import _write_csv


def test_guard_csv_preserves_union_of_metric_fields(tmp_path):
    path = tmp_path / "metrics.csv"
    _write_csv(path, [{"window_id": "a", "cost": 1.0}, {"window_id": "b", "override": True}])
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["window_id"] == "a"
    assert rows[0]["cost"] == "1.0"
    assert rows[1]["override"] == "True"
