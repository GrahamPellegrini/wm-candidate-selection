"""Policy package namespace for the EgoDex benchmark.

Keep this initializer lightweight. Several world-model modules import
``wm_candidate_selection.policy.shared`` helpers during startup. Importing trainers
or guard scorers here creates circular imports.
"""

__all__ = ["shared", "act", "diffusion", "guard"]
