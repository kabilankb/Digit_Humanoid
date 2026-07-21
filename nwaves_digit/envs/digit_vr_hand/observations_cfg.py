"""Observation configuration for Shadow Hand VR manipulation."""

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp
from .config import FINGERTIP_BODIES


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy group."""

        # Previous actions
        actions = ObsTerm(func=base_mdp.last_action)

        # Hand joint state (20D positions + 20D velocities)
        hand_joint_pos = ObsTerm(
            func=base_mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        hand_joint_vel = ObsTerm(
            func=base_mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        # Object state
        object_pos = ObsTerm(
            func=base_mdp.root_pos_w,
            params={"asset_cfg": SceneEntityCfg("object")},
        )
        object_rot = ObsTerm(
            func=base_mdp.root_quat_w,
            params={"asset_cfg": SceneEntityCfg("object")},
        )

        # Fingertip positions (5 x 3D = 15D)
        fingertip_positions = ObsTerm(
            func=mdp.get_fingertip_positions,
            params={"fingertip_body_names": FINGERTIP_BODIES},
        )

        # Relative: fingertip-to-object vectors (5 x 3D = 15D)
        fingertip_to_object = ObsTerm(
            func=mdp.fingertip_to_object_obs,
            params={"fingertip_body_names": FINGERTIP_BODIES},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    # Observation groups
    policy: PolicyCfg = PolicyCfg()
