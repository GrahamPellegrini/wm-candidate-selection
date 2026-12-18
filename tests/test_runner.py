"""Exercise bounded dispatch, frozen-pool options and numerical command output."""

import json
import sys

import pytest

from wm_candidate_selection.cli.runner import main


def test_freeze_fixes_policy_only_mode(monkeypatch):
    from wm_candidate_selection.cli import policy_guard_generic

    seen = []
    monkeypatch.setattr(policy_guard_generic, "main", lambda: seen.append(sys.argv[:]))
    main(["freeze", "policy", "--checkpoint-path", "checkpoint.pt", "--num-policy-candidates", "8"])
    assert seen[0][-4:] == ["--scorer", "none", "--selection-mode", "policy_only"]
    with pytest.raises(SystemExit) as exc:
        main(["freeze", "policy", "--scorer=vjepa2_ac"])
    assert exc.value.code == 2


def test_convergence_plan_dispatch(tmp_path):
    output = tmp_path / "plan.json"
    assert (
        main(["converge", "plan", "--model", "act", "--size", "1k", "--output", str(output)]) == 0
    )
    rows = json.loads(output.read_text())
    assert len(rows) == 1
    assert rows[0]["effective_train_items"] == 960


def test_rank_keeps_audit_metadata(monkeypatch, tmp_path):
    from wm_candidate_selection.evaluation import ranking

    monkeypatch.setattr(
        ranking, "load_rows", lambda *a, **k: ([{"episode": "e", "rho": 1}], {"undefined": 0}, 0.0)
    )
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"42": "saved-run"}))
    output = tmp_path / "rank.json"
    main(
        [
            "rank",
            "windows",
            "--runs-json",
            str(runs),
            "--output",
            str(output),
            "--bootstrap-samples",
            "10",
        ]
    )
    result = json.loads(output.read_text())
    assert result["rho"] == 1
    assert result["audit"]["42"]["undefined_counts"]["undefined"] == 0
