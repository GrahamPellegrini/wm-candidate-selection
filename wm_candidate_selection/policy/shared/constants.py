from __future__ import annotations

OBS_STATE_KEY = "observation.state"
IMAGE_FEATURE_KEY = "observation.images.main"
ACTION_KEY = "action"
ACTION_IS_PAD_KEY = "action_is_pad"

LEFT_HAND_KEY = "transforms/leftHand"
RIGHT_HAND_KEY = "transforms/rightHand"

DEFAULT_OBSERVATION_KEYS = (LEFT_HAND_KEY, RIGHT_HAND_KEY)
DEFAULT_ACTION_KEYS = (LEFT_HAND_KEY, RIGHT_HAND_KEY)

DEFAULT_POLICY_RUN_NAME = "act_bimanual_rgbstate"
