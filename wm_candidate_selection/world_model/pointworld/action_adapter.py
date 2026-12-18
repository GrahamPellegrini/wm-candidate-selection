"""Action projection for the action-degradation control."""

from __future__ import annotations

import numpy as np


class HandToArmActionAdapter:
    """Project hand pose actions into a reduced action space.

    This proxy retains seven coordinates before zero-padding.
    EgoDex benchmark provides an 18D SE3 wrist-only action space (no finger joints):
      dims  0– 5: left wrist rot6d
      dims  6– 8: left wrist xyz
      dims  9–14: right wrist rot6d
      dims 15–17: right wrist xyz

    The wrist_plus_gripper strategy extracts the left wrist rotation (dims 0–5)
    and summarises the remaining 12 dims as a single scalar mean. Right-hand
    pose is collapsed into this scalar and is not recoverable from the output.
    """

    def __init__(
        self,
        hand_action_dim: int = 18,
        arm_action_dim: int = 7,
        strategy: str = "wrist_plus_gripper",
    ) -> None:
        """Initialize adapter.

        Args:
            hand_action_dim: Dimension of hand action space (18 for SE3 wrist-only)
            arm_action_dim: Dimension of arm action space (typically 6-7)
            strategy: Adaptation strategy ("wrist_only", "wrist_plus_gripper", "projection")
        """
        self.hand_action_dim = int(hand_action_dim)
        self.arm_action_dim = int(arm_action_dim)
        self.strategy = str(strategy)

        if self.strategy not in {"wrist_only", "wrist_plus_gripper", "projection"}:
            raise ValueError(f"Unknown strategy: {strategy}")

    def adapt(self, hand_actions: np.ndarray) -> np.ndarray:
        """Convert hand actions (B, T, 18) → arm actions (B, T, arm_action_dim).

        Args:
            hand_actions: Hand action chunk (B, T, 18) with SE3 wrist-only layout

        Returns:
            Adapted arm actions (B, T, arm_action_dim)
        """
        B, T, D = hand_actions.shape
        if D != self.hand_action_dim:
            raise ValueError(f"Expected {self.hand_action_dim} action dims, got {D}")

        arm_actions = np.zeros((B, T, self.arm_action_dim), dtype=np.float32)

        if self.strategy == "wrist_only":
            # Use wrist 6D (first 6 DOF), zero-pad remaining
            arm_actions[:, :, :6] = hand_actions[:, :, :6]

        elif self.strategy == "wrist_plus_gripper":
            # Wrist 6D + scalar gripper aperture
            arm_actions[:, :, :6] = hand_actions[:, :, :6]
            if self.arm_action_dim >= 7:
                # Mean of dims 6-17 (left xyz and right wrist pose), with no finger DOFs.
                finger_aperture = hand_actions[:, :, 6:].mean(axis=2)
                arm_actions[:, :, 6] = finger_aperture

        elif self.strategy == "projection":
            # Learn a linear projection (for now, just use identity on first N dims)
            min_dim = min(self.hand_action_dim, self.arm_action_dim)
            arm_actions[:, :, :min_dim] = hand_actions[:, :, :min_dim]

        return arm_actions

    def describe(self) -> dict[str, str]:
        """Describe this adapter for logging."""
        return {
            "adapter_type": "hand_to_arm",
            "hand_action_dim": str(self.hand_action_dim),
            "arm_action_dim": str(self.arm_action_dim),
            "strategy": str(self.strategy),
        }
