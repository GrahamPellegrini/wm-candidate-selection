"""Per-window Spearman ranks and an episode-clustered bootstrap.

Ported from source PR #48. Scores are costs by default: positive rho means
better ranking of lower-error candidates. Higher-is-better scores are negated
before ranking. Ties use average ranks; constant/nonfinite windows are undefined.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def window_correlations(scores, errors, *, score_direction="lower"):
    """Average ranks handle partial ties; constant or nonfinite rows are undefined."""
    if score_direction not in {"lower", "higher"}:
        raise ValueError("score_direction must be lower or higher")
    scores, errors = np.asarray(scores, float), np.asarray(errors, float)
    if scores.shape != errors.shape or scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("Expected aligned (windows, K) scores and errors with K >= 2")
    if score_direction == "higher":
        scores = -scores
    finite = np.isfinite(scores).all(1) & np.isfinite(errors).all(1)
    constant_score = finite & (np.ptp(scores, axis=1) == 0)
    constant_error = finite & (np.ptp(errors, axis=1) == 0)
    valid = finite & ~constant_score & ~constant_error
    rho = np.full(len(scores), np.nan)
    a, b = rankdata(scores[valid], axis=1), rankdata(errors[valid], axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    rho[valid] = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return rho, dict(
        nonfinite=int((~finite).sum()),
        constant_score=int(constant_score.sum()),
        constant_error=int(constant_error.sum()),
        undefined=int((~valid).sum()),
        partial_score_ties=int(sum(len(set(s)) < scores.shape[1] for s in scores[valid])),
    )


def summarize(seed_rows, n_boot=10000, rng_seed=20261216):
    """Resample physical episodes jointly across fixed seeds, never resample seeds."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    groups = defaultdict(list)
    per_seed = {}
    for seed, rows in seed_rows.items():
        vals = [r["rho"] for r in rows if r["rho"] is not None]
        if not np.isfinite(vals).all() or any(abs(v) > 1 for v in vals):
            raise ValueError("Defined rho values must be finite and in [-1, 1]")
        per_seed[seed] = dict(
            rho=float(np.mean(vals)) if vals else None, n_windows=len(rows), n_defined=len(vals)
        )
        for r in rows:
            if r["rho"] is not None:
                groups[r["episode"]].append(r["rho"])
    if not groups:
        return dict(per_seed=per_seed, rho=None, ci95=None, n_episodes=0)
    # The same episode appears in each seed: keep those observations together.
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(rng_seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        draws.append(sums[idx].sum() / counts[idx].sum())
    return dict(
        per_seed=per_seed,
        rho=float(sums.sum() / counts.sum()),
        ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
        n_episodes=len(groups),
    )


def score_map(decision):
    """Align named guard scores and native DexWM score vectors by source."""
    scores = decision["scores"]
    if isinstance(scores, dict):
        names, values = scores["sources"], scores["values"]
    else:
        names = [c["source"] for c in decision["candidate_decompositions"]]
        values = scores
    if len(set(names)) != len(names):
        raise ValueError("Duplicate score source")
    return dict(zip(names, values, strict=True))


def load_rows(run_dir, target_cache, window_cache, *, score_direction="lower"):
    from wm_candidate_selection.policy.guard.chunk_metrics import action_chunk_to_tf
    from wm_candidate_selection.policy.guard.comparison_utils import (
        target_chunk_for_window,
        windows_map,
    )
    from wm_candidate_selection.policy.shared.data import IndexedPolicyDataConfig
    from wm_candidate_selection.utils.runtime_paths import normalize_path_for_runtime

    rd = Path(run_dir)
    manifest = json.loads((rd / "manifest.json").read_text())
    wp = normalize_path_for_runtime(Path(manifest["windows_pkl"]))
    keys = tuple(manifest["action_keys"])
    if str(wp) not in window_cache:
        window_cache[str(wp)] = windows_map(wp)
    icfg = IndexedPolicyDataConfig(
        windows_pkl=str(wp),
        action_keys=keys,
        obs_len=manifest.get("obs_len", 16),
        pred_len=manifest.get("pred_len", 16),
    )
    decisions = {}
    with (rd / "decisions.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            if d["window_id"] in decisions:
                raise ValueError("Duplicate decision window")
            decisions[d["window_id"]] = d
    ids, scores, errors, checks = [], [], [], []
    seen = set()
    candidate_count = None
    with (rd / "candidates.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            wid = row["window_id"]
            if wid in seen:
                raise ValueError("Duplicate candidate window")
            seen.add(wid)
            d = decisions[wid]
            candidates = row["candidates"]
            sources = [c["source"] for c in candidates]
            if len(sources) < 2 or len(set(sources)) != len(sources):
                raise ValueError(f"{wid}: expected K >= 2 distinct sources")
            if candidate_count is None:
                candidate_count = len(sources)
            if candidate_count != len(sources):
                raise ValueError("Candidate K differs between windows")
            smap = score_map(d)
            if set(smap) != set(sources):
                raise ValueError(f"{wid}: score and candidate sources differ")
            sc = [smap[s] for s in sources]
            cache_key = (str(wp), keys, icfg.obs_len, icfg.pred_len, wid)
            if cache_key not in target_cache:
                target = target_chunk_for_window(
                    wid, windows_by_id=window_cache[str(wp)], indexed_cfg=icfg
                )
                target_cache[cache_key] = action_chunk_to_tf(target, action_keys=keys).numpy()[
                    0, ..., :3, 3
                ]
            chunks = np.stack([np.asarray(c["chunk"], np.float32) for c in candidates])
            xyz = action_chunk_to_tf(chunks, action_keys=keys).numpy()[..., :3, 3]
            # Exact translation_l2 formula from per_sample_chunk_metrics, without rotation work.
            er = np.sqrt(
                np.mean(np.square(xyz - target_cache[cache_key]), axis=-1, dtype=np.float32)
            ).mean(axis=(1, 2))
            si = sources.index(d["selected_source"])
            if "selected_immediate_translation_l2" in d["metrics"]:
                checks.append(
                    abs(float(er[si]) - d["metrics"]["selected_immediate_translation_l2"])
                )
            else:
                # Native DexWM saved total loss, plus its complete selected chunk.
                # Exact chunk agreement is stronger than a rounded scalar check.
                diff = float(
                    np.max(
                        np.abs(
                            np.asarray(candidates[si]["chunk"])
                            - np.asarray(d["selected_action_chunk"])
                        )
                    )
                )
                if diff != 0:
                    raise ValueError(f"Saved selected chunk mismatch: {diff}")
                checks.append(diff)
            ids.append(wid)
            scores.append(sc)
            errors.append(er)
    if seen != set(decisions):
        raise ValueError("Candidate and decision window sets differ")
    if not checks:
        raise ValueError("Saved candidate pool is empty")
    if not np.isfinite(checks).all() or max(checks) > 1e-6:
        raise ValueError(f"Saved selected error mismatch: {max(checks)}")
    rho, counts = window_correlations(scores, errors, score_direction=score_direction)
    rows = [
        dict(window_id=w, episode=w.rsplit("/", 1)[0], rho=float(r) if np.isfinite(r) else None)
        for w, r in zip(ids, rho)
    ]
    return rows, counts, max(checks)


def verify_regenerated_pool(original_dir, regenerated_dir):
    """Accept only complete, bit-exact selected chunks and selected sources."""

    def read(path):
        with Path(path).open() as handle:
            rows = [json.loads(line) for line in handle]
        result = {r["window_id"]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate regeneration window")
        return result

    original = read(Path(original_dir) / "decisions.jsonl")
    decisions = read(Path(regenerated_dir) / "decisions.jsonl")
    pools = read(Path(regenerated_dir) / "candidates.jsonl")
    matched, maxdiff = 0, 0.0
    for wid in original.keys() & pools.keys() & decisions.keys():
        d = original[wid]
        chunk = next(
            c["chunk"] for c in pools[wid]["candidates"] if c["source"] == d["selected_source"]
        )
        a, b = np.asarray(chunk), np.asarray(d["selected_action_chunk"])
        diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
        maxdiff = max(maxdiff, diff)
        matched += int(
            np.array_equal(a, b) and decisions[wid]["selected_source"] == d["selected_source"]
        )
    return dict(
        accepted=(original.keys() == decisions.keys() == pools.keys() and matched == len(original)),
        n_original=len(original),
        n_regenerated=len(pools),
        exact_matches=matched,
        max_abs_difference=maxdiff,
    )
