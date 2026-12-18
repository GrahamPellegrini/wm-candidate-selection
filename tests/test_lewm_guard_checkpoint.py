from wm_candidate_selection.world_model.lewm.guard_checkpoint import (
    checkpoint_record,
    load_checkpoint,
)


def test_guard_checkpoint_restores_costs_and_ignores_partial_line(tmp_path):
    path = tmp_path / "progress.jsonl"
    row = checkpoint_record(
        "task/episode/0",
        act_cost=2.0,
        selected_cost=1.0,
        cost_row={"cost": 1},
        candidate_count=None,
        best_cost=None,
        margin_over_baseline=None,
        chosen_source=None,
        reference_source=None,
        chosen_cost=None,
        use_lewm_override=None,
        chosen_metrics=None,
        act_metrics=None,
        baseline_metrics=None,
        has_window=False,
        choice_row=None,
        emitted_row=None,
    )
    path.write_text(row + "\n" + "{partial\n")
    done, accumulated = load_checkpoint(path)
    assert done == {"task/episode/0"}
    assert accumulated["act_costs"] == [2.0]
    assert accumulated["selected_costs"] == [1.0]
    assert accumulated["wins"] == 1
    assert accumulated["lewm_cost_rows"] == [{"cost": 1}]
    assert load_checkpoint(tmp_path / "missing")[0] == set()
