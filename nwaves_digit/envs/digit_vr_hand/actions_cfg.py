"""Action configuration for Shadow Hand VR manipulation.

Uses direct joint position control for all 20 actuated joints
(2 wrist + 18 finger joints). VR hand tracking provides target
joint positions via the retargeter.
"""

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass

from .config import ALL_JOINT_PATTERN


@configclass
class ActionsCfg:
    """Action specifications for the MDP.

    Single action group for joint position control of all hand joints.
    Action space: 20D (2 wrist + 18 finger joints).
    """

    hand_actions = JointPositionActionCfg(
        asset_name="robot",
        joint_names=ALL_JOINT_PATTERN,
        scale=1.0,
        use_default_offset=True,
    )
