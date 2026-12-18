"""Command entry point; benchmark handlers arrive in later stages."""

import argparse
from importlib.metadata import version
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Describe the installed scaffold without loading model runtimes."""
    parser = argparse.ArgumentParser(
        prog="wm-candidate-selection",
        description="EgoDex candidate selection. Benchmark commands are not yet ported.",
    )
    parser.add_argument("--version", action="version", version=version("wm-candidate-selection"))
    parser.parse_args(argv)
    parser.print_help()
    return 0
