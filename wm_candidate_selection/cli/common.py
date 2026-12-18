from __future__ import annotations


def parse_float_csv(raw: str) -> tuple[float, ...]:
    return tuple((float(part.strip()) for part in str(raw).split(",") if part.strip()))


def parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple((int(part.strip()) for part in str(raw).split(",") if part.strip()))


def parse_str_csv(raw: str) -> tuple[str, ...]:
    return tuple((str(part.strip()) for part in str(raw).split(",") if part.strip()))
