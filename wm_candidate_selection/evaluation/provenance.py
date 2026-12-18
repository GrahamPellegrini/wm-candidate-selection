"""Run identity captured from the executing source tree and environment."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any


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
    except Exception:  # pragma: no cover - torch is always present in practice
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
        "contract_version": "wm_candidate_selection.fair_evaluation.v1",
    }
