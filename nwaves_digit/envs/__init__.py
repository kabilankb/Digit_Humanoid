"""Digit task environments for IsaacLab."""

import gymnasium as gym

from . import agents

# Register Digit pick-and-place environments
gym.register(
    id="Isaac-PickPlace-Digit-Abs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.digit_pick_place.digit_pick_place_env_cfg:DigitPickPlaceEnvCfg",
        "robomimic_bc_cfg_entry_point": f"{agents.__name__}:robomimic/bc_rnn_low_dim.json",
    },
    disable_env_checker=True,
)

# Register Shadow Hand VR manipulation environment
gym.register(
    id="Isaac-VRHand-Shadow-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.digit_vr_hand.digit_vr_hand_env_cfg:DigitVRHandEnvCfg",
    },
    disable_env_checker=True,
)
