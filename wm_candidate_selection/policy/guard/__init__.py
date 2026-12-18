"""Guard and scoring package namespace for policy evaluation.

Submodules are intentionally not imported here to avoid circular imports between
V-JEPA2 action representations and guard scorers.
"""

__all__ = [
    "guard_runner",
    "chunk_metrics",
    "comparison",
    "planner",
]
