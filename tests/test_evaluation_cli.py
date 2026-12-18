"""Validate API and candidate-eligibility forwarding for artifact evaluation."""

import sys

from wm_candidate_selection.cli import policy_guard


def test_guard_uses_artifact_api_and_explicit_b3_contract(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(policy_guard, "run_policy_guard", lambda cfg: seen.append(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--windows-pkl",
            str(tmp_path / "test.pkl"),
            "--support-windows-pkl",
            str(tmp_path / "train.pkl"),
            "--candidate-source",
            "policy_frozen",
            "--frozen-policy-candidates-run-dir",
            str(tmp_path),
            "--selection-mode",
            "world_model_only",
        ],
    )
    policy_guard.main()
    cfg = seen[0]
    assert cfg.windows_pkl == tmp_path / "test.pkl" or str(cfg.windows_pkl) == str(
        tmp_path / "test.pkl"
    )
    assert str(cfg.support_windows_pkl) == str(tmp_path / "train.pkl")
    assert cfg.b3_eligibility == "exclude_policy_baseline"
    assert cfg.selection_mode == "world_model_only"
