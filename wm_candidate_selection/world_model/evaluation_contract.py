"""Shared artifact identity and support/evaluation separation contracts."""

from __future__ import annotations

import hashlib
from functools import lru_cache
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
    b3_eligibility: str = "exclude_policy_baseline",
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


FAIR_EVALUATION_CONTRACT_VERSION = 2


CONTRACT_REQUIRED_FIELDS = (
    "candidate_source",
    "candidate_selection_uses_future_frames",
    "candidate_selection_uses_target_actions",
    "eligible_candidate_indices",
    "frames_include_prediction_horizon",
    "goal_source",
    "k",
    "max_frame_offset",
    "obs_len",
    "observation_frame_offsets",
    "policy_deviation_weight",
    "pred_len",
    "retrieval_scope",
    "selection_mode",
    "support_evaluation_episode_overlap_count",
    "support_split_role",
    "task_label_used_for_retrieval",
)


def frame_causality_fields(
    *,
    access: Any,
    obs_len: int,
    pred_len: int,
    observation_frame_offsets: Sequence[int] | None = None,
    max_frame_offset: int | None = None,
    frames_include_prediction_horizon: bool | None = None,
) -> dict[str, Any]:
    """The frame-causality block, shared by every runner.

    Two independent sources, OR-ed, because neither alone is sufficient:

    * the encoded frame offsets, which settle whether the scorer was *handed* a frame
      from the prediction horizon;
    * the scorer's own declaration, which covers reading the episode directly - the
      goal-conditioned LeWM scorer takes the terminal frame straight from the LeWM
      export, where no extraction manifest can see it.

    Deriving the flag from ``goal_source`` alone, as the runners once did, made the
    contract's causality gate circular: it checked a constant against itself.
    """
    offsets = (
        None
        if observation_frame_offsets is None
        else [int(offset) for offset in observation_frame_offsets]
    )
    resolved_max = (
        max(offsets) if offsets else (None if max_frame_offset is None else int(max_frame_offset))
    )
    if resolved_max is not None:
        reaches_horizon: bool | None = resolved_max > int(obs_len) - 1
    else:
        # Nothing to derive from; fall back to what the extraction recorded. None here
        # means unproven, and the validator rejects a primary run on that basis.
        reaches_horizon = frames_include_prediction_horizon
    return {
        "candidate_selection_uses_future_frames": bool(
            bool(reaches_horizon) or getattr(access, "uses_future_frames", False)
        ),
        "candidate_selection_uses_target_actions": bool(
            getattr(access, "uses_target_actions", False)
        ),
        "frames_include_prediction_horizon": reaches_horizon,
        "observation_frame_offsets": offsets,
        "max_frame_offset": resolved_max,
        "obs_len": int(obs_len),
        "pred_len": int(pred_len),
        "goal_source": str(getattr(access, "goal_source", "none")),
    }


def candidate_selection_contract_fields(
    *,
    branch: str,
    k: int,
    candidate_source: str,
    selection_mode: str,
    access: Any,
    support_split_role: str | None,
    support_evaluation_episode_overlap_count: int | None,
    retrieval_scope: str,
    task_label_used_for_retrieval: bool,
    policy_deviation_weight: float,
    obs_len: int,
    pred_len: int,
    observation_frame_offsets: Sequence[int],
    b3_eligibility: str = "exclude_policy_baseline",
) -> dict[str, Any]:
    """Build the contract block of a frozen-candidate guard manifest.

    One implementation for every runner. Two things it derives rather than trusting the
    caller to restate, because both were got wrong independently in different runners:

    * ``eligible_candidate_indices`` from branch, K and the B3 convention;
    * frame causality, from the encoded frame offsets against the observation window,
      OR-ed with the scorer's own declaration. Deriving it from the extraction alone
      missed scorers that read the episode directly; asserting it made the check circular.
    """
    if not list(observation_frame_offsets):
        raise ValueError(
            "observation_frame_offsets is required: frame causality cannot be proven "
            "from a manifest that does not say which frames were encoded"
        )
    return {
        **frame_causality_fields(
            access=access,
            obs_len=obs_len,
            pred_len=pred_len,
            observation_frame_offsets=observation_frame_offsets,
        ),
        "candidate_source": str(candidate_source),
        "selection_mode": str(selection_mode),
        "k": int(k),
        "eligible_candidate_indices": list(
            resolve_branch_eligibility(branch, int(k), b3_eligibility=b3_eligibility)
        ),
        "b3_eligibility": (str(b3_eligibility) if str(branch).lower() == "b3" else None),
        "retrieval_scope": str(retrieval_scope),
        "task_label_used_for_retrieval": bool(task_label_used_for_retrieval),
        "policy_deviation_weight": float(policy_deviation_weight),
        "support_split_role": (None if support_split_role is None else str(support_split_role)),
        "support_evaluation_episode_overlap_count": (
            None
            if support_evaluation_episode_overlap_count is None
            else int(support_evaluation_episode_overlap_count)
        ),
    }


PROVENANCE_REQUIRED_FIELDS = (
    "code_commit",
    "code_worktree_dirty",
    "runner_family",
    "seed_resolved",
    "torch_version",
    "created_at",
)


@lru_cache(maxsize=1)
def _code_state() -> tuple[str | None, str | None, tuple[str, ...]]:
    """Git state at import time, i.e. the code that is actually running.

    Captured once and cached deliberately. Reading git when the manifest is written
    records whatever HEAD happens to be at the *end* of a long run, so editing the
    repository while an evaluation is in flight makes the manifest name a commit that
    never produced it. Import time is the closest available proxy for the source that
    was loaded.
    """
    import subprocess

    def _git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    porcelain = _git("status", "--porcelain") or ""
    return (
        _git("rev-parse", "HEAD"),
        _git("rev-parse", "--abbrev-ref", "HEAD"),
        tuple(line for line in porcelain.splitlines() if line.strip()),
    )


def run_provenance(
    *,
    runner_family: str,
    seed: int | None = None,
) -> dict[str, Any]:
    """Capture the code and machine state a run was produced by.

    Every guard run must carry this. Without it two runs from different working-tree
    states are indistinguishable in their manifests, which is exactly how the July-6
    B2/B3 pair ended up unexplainable after the fact.
    """
    import platform
    from datetime import datetime

    commit, branch, dirty_paths = _code_state()

    try:
        import torch

        torch_version = str(torch.__version__)
        gpu_name = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None
    except Exception:
        torch_version = None
        gpu_name = None

    return {
        "code_commit": commit,
        "code_branch": branch,
        "code_worktree_dirty": (None if commit is None else bool(dirty_paths)),
        "code_dirty_path_count": (None if commit is None else len(dirty_paths)),
        "runner_family": str(runner_family),
        "gpu_name": gpu_name,
        "torch_version": torch_version,
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "seed_resolved": (None if seed is None else int(seed)),
        "created_at": datetime.now().isoformat(),
        "contract_version": FAIR_EVALUATION_CONTRACT_VERSION,
    }
