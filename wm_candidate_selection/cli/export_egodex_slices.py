"""Export egodex slices: command arguments and benchmark operation."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from wm_candidate_selection.cli.common import ArgumentParser
from wm_candidate_selection.data.export import export_window_slices

_WINDOW_STEM_RE = re.compile("windows_obs(?P<obs>\\d+)_pred(?P<pred>\\d+)_s(?P<stride>\\d+)$")


def _parse_action_keys(raw: str) -> tuple[str, ...]:
    keys = tuple((key.strip() for key in str(raw).split(",") if key.strip()))
    if not keys:
        raise ValueError("Expected at least one action key")
    return keys


def _infer_lengths(
    windows_pkl: Path, obs_len: int | None, pred_len: int | None
) -> tuple[int | None, int | None]:
    if obs_len is not None and pred_len is not None:
        return (int(obs_len), int(pred_len))
    match = _WINDOW_STEM_RE.fullmatch(windows_pkl.stem)
    if match is None:
        return (obs_len, pred_len)
    return (
        int(match.group("obs")) if obs_len is None else int(obs_len),
        int(match.group("pred")) if pred_len is None else int(pred_len),
    )


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser(
        description="Export bounded EgoDex windows with bimanual per-step actions"
    )
    parser.add_argument(
        "--windows_pkl", type=Path, required=True, help="Path to windows_obs*_pred*_s*.pkl"
    )
    parser.add_argument(
        "--out_dir", type=Path, required=True, help="Output directory for export artifacts"
    )
    parser.add_argument(
        "--obs_len",
        type=int,
        default=None,
        help="Observation length (inferred from windows_pkl stem if omitted)",
    )
    parser.add_argument(
        "--pred_len",
        type=int,
        default=None,
        help="Prediction length (inferred from windows_pkl stem if omitted)",
    )
    parser.add_argument(
        "--action_keys",
        type=str,
        default="transforms/leftHand,transforms/rightHand",
        help="Comma-separated HDF5 keys for the bimanual action stream",
    )
    parser.add_argument(
        "--max_windows_per_episode", type=int, default=2, help="Cap exported slices per episode"
    )
    parser.add_argument("--max_windows", type=int, default=128, help="Global export cap")
    parser.add_argument(
        "--force", action="store_true", help="Delete the output directory before exporting"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    obs_len, pred_len = _infer_lengths(Path(args.windows_pkl), args.obs_len, args.pred_len)
    result = export_window_slices(
        windows_pkl=args.windows_pkl,
        out_dir=args.out_dir,
        obs_len=obs_len,
        pred_len=pred_len,
        action_keys=_parse_action_keys(args.action_keys),
        max_windows_per_episode=int(args.max_windows_per_episode),
        max_windows=int(args.max_windows) if args.max_windows is not None else None,
        force=bool(args.force),
    )
    print(f"Wrote manifest: {result['manifest_path']}")
    print(f"Wrote window ids: {result['window_ids_path']}")
    print(f"Exported windows: {result['num_exported_windows']} / {result['num_source_windows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
