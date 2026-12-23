"""Table 6.1 (tab:branch1_baseline) frozen-decision aggregation regression."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from wm_candidate_selection.evaluation import b1_regression as b1


def test_cpu_frozen_fixture(tmp_path):
    """Selected errors are decoys; unequal episode sizes test window weighting."""
    def save(name, value):
        path = tmp_path / name
        path.write_text(value)
        return dict(path=name, sha256=b1.sha256(path))

    decisions, pools = [], []
    for i, error in enumerate((1, 1, 4)):
        wid = f"task/ep{i // 2}/{i}"
        decisions.append(dict(
            window_id=wid, meta=dict(task="task", episode_id=f"ep{i // 2}"),
            act_action_chunk=[[i]], metrics=dict(
                act_immediate_translation_l2=error, act_immediate_rotation_deg_mean=error * 10,
                selected_immediate_translation_l2=999,
            ),
        ))
        pools.append(dict(window_id=wid, candidates=[dict(chunk=[[i]])]))
    spec = dict(
        decisions=save("decisions.jsonl", "".join(json.dumps(d) + "\n" for d in decisions)),
        candidates=save("candidates.jsonl", "".join(json.dumps(p) + "\n" for p in pools)),
        n_windows=3, n_episodes=2,
        window_ids_sha256=hashlib.sha256(
            "".join(d["window_id"] + "\n" for d in decisions).encode()
        ).hexdigest(),
    )
    spec["manifest"] = save("manifest.json", json.dumps(dict(
        num_windows=3, candidates_sha256=spec["candidates"]["sha256"],
    )))
    reference = dict(test_index=save("index", "fixture"), policies={
        p: {str(s): spec for s in (42, 43, 44)} for p in ("DP", "ACT")
    })
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(reference))
    result = b1.replay(path)
    assert result["DP"]["mean"] == [2, 20]
    assert result["ACT"] == result["DP"]
    # Independent literal bootstrap for this tiny, deliberately unequal fixture.
    rng, draws = np.random.default_rng(20260907), []
    for _ in range(2000):
        rows = []
        for _ in rng.integers(0, 3, 3):
            for ep in rng.integers(0, 2, 2):
                rows.extend(([1, 10], [1, 10]) if ep == 0 else ([4, 40],))
        draws.append(np.mean(rows, axis=0))
    assert np.allclose(result["DP"]["ci95"], np.percentile(draws, [2.5, 97.5], axis=0).T)
    pools[0]["candidates"][0]["chunk"] = [[999]]
    bad_pool = save("bad_pool.jsonl", "".join(json.dumps(p) + "\n" for p in pools))
    bad_spec = dict(spec, candidates=bad_pool)
    bad_spec["manifest"] = save("bad_manifest.json", json.dumps(dict(
        num_windows=3, candidates_sha256=bad_pool["sha256"],
    )))
    with pytest.raises(ValueError, match="Candidate 0 differs"):
        b1.load_seed(bad_spec, tmp_path)
    with pytest.raises(ValueError, match="Incomplete frozen run"):
        b1.load_seed(dict(spec, n_windows=4), tmp_path)
    (tmp_path / "decisions.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        b1.replay(path)
    (tmp_path / "decisions.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        b1.replay(path)


def test_table_6_1_frozen_b1():
    path = os.environ.get("B1_REGRESSION_REFERENCE")
    if path:
        results = b1.replay(path)
        print("External artifact replay: hashes, pools and saved errors checked")
    else:
        path = Path(__file__).parents[1] / "references" / "b1_table_6_1.json"
        results = b1.frozen_summary(path)
        print("Published summary check only; external artifact replay was not run")
    # Thesis corrections reference: tab:branch1_baseline, printed precision.
    expected = {
        "DP": ([0.117, 40.01], [[0.114, 0.120], [39.61, 40.42]]),
        "ACT": ([0.0647, 22.38], [[0.024, 0.142], [12.66, 41.43]]),
    }
    mismatches = []
    for policy, result in results.items():
        mean, ci = expected[policy]
        for metric, digits in enumerate((4, 2)):
            for label, actual, target in (
                ("mean", result["mean"][metric], mean[metric]),
                ("CI low", result["ci95"][metric][0], ci[metric][0]),
                ("CI high", result["ci95"][metric][1], ci[metric][1]),
            ):
                print(f"{policy} metric={metric} {label}: value={actual:.15g} "
                      f"expected={target} abs_difference={abs(actual - target):.15g}")
                # Means must match the printed precision. The thesis bootstrap
                # has a known RNG-stream endpoint difference; the lead approved
                # 0.05 in table units (metres or degrees) for intervals only.
                matches = (round(actual, digits) == target if label == "mean"
                           else abs(actual - target) <= 0.05)
                if not matches:
                    mismatches.append(f"{policy} metric={metric} {label}: {actual} != {target}")
    assert not mismatches, "\n".join(mismatches)


def test_frozen_reference_rejects_bad_provenance(tmp_path):
    path = Path(__file__).parents[1] / "references" / "b1_table_6_1.json"
    ref = json.loads(path.read_text())
    ref["policies"]["DP"]["seeds"]["42"]["decisions_sha256"] = "bad"
    bad = tmp_path / "reference.json"
    bad.write_text(json.dumps(ref))
    with pytest.raises(ValueError, match="source SHA-256"):
        b1.frozen_summary(bad)


def test_main_table_report_reference():
    path = Path(__file__).parents[1] / "references" / "main_table_results.json"
    ref = json.loads(path.read_text())
    assert ref["kind"] == "reported_results_v1"
    assert {row["policy"] for row in ref["rows"]} == {"DP", "ACT"}
    for row in ref["rows"]:
        assert row["translation_ci"][0] <= row["translation_pct"] <= row["translation_ci"][1]
        assert row["rotation_ci"][0] <= row["rotation_deg"] <= row["rotation_ci"][1]


def test_archived_claim_reference_consistency():
    path = Path(__file__).parents[1] / "references" / "additional_results.json"
    records = {r["claim"]: r["values"] for r in json.loads(path.read_text())["records"]}
    wins = records["dp_b2_win_tie_loss"]["point"]
    assert sum(wins[key] for key in ("win", "tie", "loss")) == pytest.approx(100)
    assert wins["tie"] == wins["kept0"]
    for row in records["dp_oracle_headroom"].values():
        assert row["capture"] == pytest.approx(row["guard_delta_pct"] / row["oracle_delta_pct"])
