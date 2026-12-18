"""Shared artifact identity and support/evaluation separation contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

TRAINING_SUPPORT_ROLES = frozenset({"training_only", "training_split"})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def window_episode_source(window: Any) -> str:
    for field_name in ("hdf5_path", "mp4_path"):
        value = getattr(window, field_name, None)
        if value:
            return str(Path(str(value)).resolve())
    task = str(getattr(window, "task", ""))
    episode_id = str(getattr(window, "episode_id", ""))
    if task and episode_id:
        return f"{task}/{episode_id}"
    raise ValueError(f"Cannot determine episode source for window {window!r}")


def assert_disjoint_episode_sources(
    evaluation_windows: Iterable[Any],
    support_windows: Iterable[Any],
) -> int:
    evaluation_sources = {window_episode_source(window) for window in evaluation_windows}
    support_sources = {window_episode_source(window) for window in support_windows}
    overlap = evaluation_sources.intersection(support_sources)
    if overlap:
        preview = ", ".join(sorted(overlap)[:5])
        raise ValueError(
            "Training-only support overlaps evaluation episode sources "
            f"({len(overlap)} overlap(s)): {preview}"
        )
    return 0


def resolve_branch_eligibility(
    branch: str,
    k: int,
    *,
    b3_eligibility: str = "all_candidates",
) -> tuple[int, ...]:
    """Canonical eligible candidate indices for a branch at pool size K.

    Single source of truth so analysis, diagnostic and validation tools cannot drift from
    the runners. B3 defaults to argmax over all K. ``exclude_policy_baseline``
    is the legacy convention that drops candidate index 0.
    """
    branch_name = str(branch).lower()
    if branch_name not in {"b1", "b2", "b3"}:
        raise ValueError(f"branch must be b1, b2 or b3, got {branch!r}")
    if int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if b3_eligibility not in {"all_candidates", "exclude_policy_baseline"}:
        raise ValueError(f"Unknown b3_eligibility: {b3_eligibility!r}")
    if branch_name == "b1":
        return (0,)
    if branch_name == "b3" and b3_eligibility == "exclude_policy_baseline":
        if int(k) < 2:
            raise ValueError(f"b3_eligibility='exclude_policy_baseline' needs k>=2, got {k}")
        return tuple(range(1, int(k)))
    return tuple(range(int(k)))


def resolve_candidate_pool_k(
    rows: Iterable[Any],
    *,
    expected_k: int | None = None,
    source: str = "candidate pool",
) -> int:
    """Verify every row has the same candidate count and return it.

    Replaces the ``len(candidates) != 5`` checks that were scattered across the analysis
    and diagnostic tools, each of which silently pinned the pipeline to K=5.
    """
    resolved: int | None = None if expected_k is None else int(expected_k)
    histogram: dict[int, int] = {}
    seen = 0
    for index, row in enumerate(rows):
        candidates = row.get("candidates") if isinstance(row, Mapping) else row
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
            raise ValueError(f"{source} row {index} has no candidate list")
        size = len(candidates)
        if size < 1:
            raise ValueError(f"{source} row {index} has an empty candidate list")
        histogram[size] = histogram.get(size, 0) + 1
        seen += 1
        if resolved is None:
            resolved = size
        if size != resolved:
            raise ValueError(
                f"Ragged {source}: row {index} has {size} candidates, expected {resolved}"
                + (" (pinned by expected_k)" if expected_k is not None else "")
                + f". Observed sizes: {dict(sorted(histogram.items()))}"
            )
    if resolved is None or seen == 0:
        raise ValueError(f"{source} contains no rows")
    return int(resolved)
