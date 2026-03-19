"""Observation configuration for Digit V4 pick-and-place."""

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp
from .config import LEFT_EEF_LINK, RIGHT_EEF_LINK


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy group."""

        # Previous actions
        actions = ObsTerm(func=base_mdp.last_action)

        # Robot proprioception
        robot_joint_pos = ObsTerm(
            func=base_mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        robot_joint_vel = ObsTerm(
            func=base_mdp.joint_vel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        robot_root_pos = ObsTerm(
            func=base_mdp.root_pos_w,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        robot_root_rot = ObsTerm(
            func=base_mdp.root_quat_w,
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

        # End-effector state (Digit V4 wrist links)
        left_eef_pos = ObsTerm(
            func=mdp.get_eef_pos,
            params={"link_name": LEFT_EEF_LINK},
        )
        left_eef_quat = ObsTerm(
            func=mdp.get_eef_quat,
            params={"link_name": LEFT_EEF_LINK},
        )
        right_eef_pos = ObsTerm(
            func=mdp.get_eef_pos,
            params={"link_name": RIGHT_EEF_LINK},
        )
        right_eef_quat = ObsTerm(
            func=mdp.get_eef_quat,
            params={"link_name": RIGHT_EEF_LINK},
        )

        # Relative object observations
        object = ObsTerm(
            func=mdp.object_obs,
            params={
                "left_eef_link_name": LEFT_EEF_LINK,
                "right_eef_link_name": RIGHT_EEF_LINK,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    # Observation groups
    policy: PolicyCfg = PolicyCfg()
