from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ExternalTrainingWorkspace:
    output_root: Path
    split_name: str
    run_name: str
    run_dir: Path


def git_rev(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    try:
        result = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-C",
                str(path),
                "rev-parse",
                "--verify",
                "HEAD",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and len(revision) == 40 else None


def git_dirty(path: Path | None) -> bool | None:
    """Return tracked/untracked dirty state, or None when provenance is unknown."""
    if path is None or not path.exists():
        return None
    try:
        result = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-C",
                str(path),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def create_training_workspace(
    *,
    output_root: Path,
    split_name: str,
    run_name: str,
    force: bool = False,
) -> ExternalTrainingWorkspace:
    run_dir = Path(output_root) / str(split_name) / str(run_name) / time.strftime("%Y%m%d-%H%M%S")
    if run_dir.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing training workspace without --force: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    return ExternalTrainingWorkspace(
        output_root=Path(output_root),
        split_name=str(split_name),
        run_name=str(run_name),
        run_dir=run_dir,
    )


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")


def run_logged_subprocess(
    command: Sequence[str],
    *,
    log_path: Path,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    preamble: Sequence[str] = (),
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        for line in preamble:
            handle.write(str(line) + "\n")
        handle.write("Command:\n")
        handle.write(" ".join(str(part) for part in command) + "\n\n")
        handle.flush()
        subprocess.run(
            [str(part) for part in command],
            check=True,
            cwd=(None if cwd is None else str(cwd)),
            env=(None if env is None else dict(env)),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )


def prepend_pythonpath(env: Mapping[str, str], entries: Sequence[Path]) -> dict[str, str]:
    result = dict(env)
    resolved = [str(Path(entry)) for entry in entries if entry is not None]
    existing = result.get("PYTHONPATH", "")
    if existing:
        resolved.append(existing)
    result["PYTHONPATH"] = ":".join(resolved)
    return result


def build_sitecustomize_bootstrap(
    bootstrap_root: Path,
    *,
    pythonpath_entries: Sequence[Path],
) -> Path:
    """Create a sitecustomize hook that prepends repo paths for child processes.

    This is used for external training repos that expect flat, repo-root imports
    such as ``from datasets.egodex import ...`` or ``from models.model import ...``.
    Torch/torchrun child processes do not always inherit the exact import context
    we get from a direct shell invocation, so the shim makes the import path
    explicit and deterministic.
    """

    bootstrap_root = Path(bootstrap_root)
    bootstrap_root.mkdir(parents=True, exist_ok=True)
    target = bootstrap_root / "sitecustomize.py"
    unique_entries = [str(Path(entry)) for entry in pythonpath_entries if entry is not None]
    lines = [
        "from __future__ import annotations",
        "",
        "import sys",
        "",
        f"_ENTRIES = {unique_entries!r}",
        "for _entry in reversed(_ENTRIES):",
        "    if _entry and _entry not in sys.path:",
        "        sys.path.insert(0, _entry)",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")

    # Some upstream repos use flat top-level names that collide with installed
    # packages, especially ``datasets``. Create lightweight shim packages that
    # bind those names to the upstream checkout paths so imports resolve to the
    # repo-local modules deterministically.
    if unique_entries:
        repo_root = Path(unique_entries[0])
        shim_packages = ("datasets", "models", "utils")
        for package_name in shim_packages:
            package_dir = bootstrap_root / package_name
            package_dir.mkdir(parents=True, exist_ok=True)
            package_init = package_dir / "__init__.py"
            package_path = repo_root / package_name
            package_init.write_text(
                "\n".join(
                    [
                        "from __future__ import annotations",
                        "",
                        "from pathlib import Path",
                        "",
                        f"__path__ = [str(Path({str(package_path)!r}))]",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
    return bootstrap_root


def find_checkpoints(
    root: Path, patterns: Sequence[str] = ("*.pth.tar", "*.pt", "*.ckpt")
) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    found: list[Path] = []
    for pattern in patterns:
        found.extend(path for path in root.rglob(pattern) if path.is_file())
    return sorted(set(found), key=lambda path: path.stat().st_mtime)


def base_manifest(
    *,
    schema_version: str,
    split_name: str,
    run_name: str,
    run_dir: Path,
    repo_dirs: Mapping[str, Path | None] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": str(schema_version),
        "split_name": str(split_name),
        "run_name": str(run_name),
        "run_dir": str(run_dir),
    }
    for name, path in (repo_dirs or {}).items():
        manifest[f"{name}_dir"] = None if path is None else str(path)
        manifest[f"{name}_rev"] = git_rev(path)
        manifest[f"{name}_dirty"] = git_dirty(path)
    return manifest
