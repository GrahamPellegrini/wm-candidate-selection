"""CPU replay of frozen candidate-0 errors, without loading models or dataset pickles.

This checks saved metric aggregation, not metric recomputation from raw poses.
The external replay reference pins every input by SHA-256. Published summaries
contain results and source hashes only; they cannot replace artifact replay.
"""

import hashlib
import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_file(spec, root):
    path = root / spec["path"]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def load_seed(spec, root):
    """Require aligned complete pools and decisions, and the original candidate 0."""
    manifest = json.loads(checked_file(spec["manifest"], root).read_text())
    decisions = checked_file(spec["decisions"], root)
    pools = checked_file(spec["candidates"], root)
    if sha256(pools) != manifest["candidates_sha256"]:
        raise ValueError("Pool differs from run manifest")
    groups, seen = defaultdict(list), set()
    with decisions.open() as dh, pools.open() as ph:
        for dl, pl in zip_longest(dh, ph):
            if dl is None or pl is None:
                raise ValueError("Pool and decision lengths differ")
            decision, pool = json.loads(dl), json.loads(pl)
            wid = decision["window_id"]
            if wid in seen or pool["window_id"] != wid:
                raise ValueError("Duplicate or misaligned window")
            seen.add(wid)
            if pool["candidates"][0]["chunk"] != decision["act_action_chunk"]:
                raise ValueError("Candidate 0 differs from policy baseline")
            m = decision["metrics"]
            values = [m["act_immediate_translation_l2"], m["act_immediate_rotation_deg_mean"]]
            if not np.isfinite(values).all() or min(values) < 0:
                raise ValueError("Invalid candidate-0 metric")
            meta = decision["meta"]
            groups[f"{meta['task']}/{meta['episode_id']}"].append(values)
    if len(seen) != spec["n_windows"] or len(seen) != manifest["num_windows"]:
        raise ValueError("Incomplete frozen run")
    if len(groups) != spec["n_episodes"] or not seen:
        raise ValueError("Unexpected episode count or empty run")
    ids_hash = hashlib.sha256("".join(w + "\n" for w in sorted(seen)).encode()).hexdigest()
    if ids_hash != spec["window_ids_sha256"]:
        raise ValueError("Window set differs from reference")
    return groups, seen


def summarize(seed_data, n_boot=2000):
    """Pool all windows; resample seeds then episodes, matching thesis draw order.

    Defaults: 2,000 draws with RNG seed 20260907, separate from training seeds.
    Each draw resamples seed labels, then task/episode clusters within each seed,
    retaining all windows in each sampled episode.
    Episode sums/counts avoid materializing repeated windows in each draw.
    Episode insertion order and seed order must match the frozen decisions.
    """
    stats = []
    for groups in seed_data:
        arrays = [np.asarray(rows, dtype=np.float64) for rows in groups.values()]
        stats.append((np.array([a.sum(0) for a in arrays]), np.array([len(a) for a in arrays])))
    mean = sum(s.sum(0) for s, _ in stats) / sum(c.sum() for _, c in stats)
    rng = np.random.default_rng(20260907)
    draws = []
    for _ in range(n_boot):
        total, count = np.zeros(2), 0
        for si in rng.integers(0, len(stats), size=len(stats)):
            sums, counts = stats[si]
            idx = rng.integers(0, len(counts), size=len(counts))
            total += sums[idx].sum(0)
            count += counts[idx].sum()
        draws.append(total / count)
    return dict(mean=mean.tolist(), ci95=np.percentile(draws, [2.5, 97.5], axis=0).T.tolist())


def replay(reference_path):
    """Read an external JSON reference with DP/ACT seeds 42, 43 and 44."""
    reference_path = Path(reference_path)
    root = reference_path.parent
    ref = json.loads(reference_path.read_text())
    checked_file(ref["test_index"], root)  # Hash only; never unpickle external data.
    results = {}
    common_ids = None
    if set(ref["policies"]) != {"DP", "ACT"}:
        raise ValueError("Expected DP and ACT references")
    for policy, seeds in ref["policies"].items():
        if set(seeds) != {"42", "43", "44"}:
            raise ValueError("Expected seeds 42, 43 and 44")
        data = []
        for seed in ("42", "43", "44"):
            groups, ids = load_seed(seeds[seed], root)
            if common_ids is not None and common_ids != ids:
                raise ValueError("Policy/seed window sets differ")
            common_ids = ids
            data.append(groups)
        results[policy] = summarize(data)
    return results


def frozen_summary(reference_path):
    """Validate published values/provenance only; do not claim artifact replay."""
    ref = json.loads(Path(reference_path).read_text())
    if ref.get("kind") != "frozen_summary_v1" or set(ref["policies"]) != {"DP", "ACT"}:
        raise ValueError("Expected a frozen DP/ACT summary")
    import re

    def digest(value):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("Invalid source SHA-256")

    digest(ref["test_index_sha256"])
    results, common = {}, None
    for policy, row in ref["policies"].items():
        mean, ci = np.asarray(row["mean"]), np.asarray(row["ci95"])
        if (mean.shape != (2,) or ci.shape != (2, 2)
                or not np.isfinite(mean).all() or not np.isfinite(ci).all()
                or (mean < 0).any() or (ci[:, 0] > mean).any() or (mean > ci[:, 1]).any()):
            raise ValueError("Invalid frozen result values")
        if set(row["seeds"]) != {"42", "43", "44"}:
            raise ValueError("Expected seeds 42, 43 and 44")
        for seed in row["seeds"].values():
            for key in ("manifest_sha256", "decisions_sha256", "candidates_sha256",
                        "window_ids_sha256"):
                digest(seed[key])
            identity = (seed["n_windows"], seed["n_episodes"], seed["window_ids_sha256"])
            if not 0 < identity[1] <= identity[0] or (common and identity != common):
                raise ValueError("Frozen policy/seed window sets differ")
            common = identity
        results[policy] = {"mean": row["mean"], "ci95": row["ci95"]}
    return results
