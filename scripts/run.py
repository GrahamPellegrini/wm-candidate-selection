"""Delegate to the installed package; install the project before use."""

from wm_candidate_selection.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
