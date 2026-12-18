from __future__ import annotations

import re


def slugify(value: str, *, fallback: str = "unknown") -> str:
    text = str(value).strip().lower().replace("/", "-")
    text = re.sub(r"[^a-z0-9._-]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text or str(fallback)
