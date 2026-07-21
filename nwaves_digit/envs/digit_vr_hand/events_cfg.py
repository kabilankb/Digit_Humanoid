"""Event configuration for Shadow Hand VR manipulation."""

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass


@configclass
class EventCfg:
    """Configuration for reset events."""

    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")

    reset_object = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": [-0.02, 0.02],
                "y": [-0.02, 0.02],
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
