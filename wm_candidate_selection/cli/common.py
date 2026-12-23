"""Shared command configuration and path utilities."""

from __future__ import annotations

import argparse


def parse_float_csv(raw: str) -> tuple[float, ...]:
    return tuple((float(part.strip()) for part in str(raw).split(",") if part.strip()))


def parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple((int(part.strip()) for part in str(raw).split(",") if part.strip()))


def parse_str_csv(raw: str) -> tuple[str, ...]:
    return tuple((str(part.strip()) for part in str(raw).split(",") if part.strip()))


class ArgumentParser(argparse.ArgumentParser):
    """Keep legacy underscore flags while accepting the public hyphen spelling."""

    def add_argument(self, *flags, **kwargs):
        aliases = tuple(
            flag.replace("_", "-") for flag in flags
            if flag.startswith("--") and "_" in flag
            and flag.replace("_", "-") not in flags
        )
        return super().add_argument(*flags, *aliases, **kwargs)
