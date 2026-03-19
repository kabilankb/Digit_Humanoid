"""Action configuration for Digit V4 pick-and-place.

Uses Differential Inverse Kinematics for Cartesian control of both arms.
Keyboard/spacemouse SE(3) deltas are converted to joint positions via IK.
"""

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass

from .config import LEFT_ARM_JOINT_NAMES, LEFT_EEF_LINK, RIGHT_ARM_JOINT_NAMES, RIGHT_EEF_LINK


@configclass
class ActionsCfg:
    """Action specifications for the MDP.

    Two separate IK action groups for independent dual-arm Cartesian control:
    - left_arm_actions: SE(3) delta commands for left arm EEF
    - right_arm_actions: SE(3) delta commands for right arm EEF

    Each action group takes a 6D input [dx, dy, dz, droll, dpitch, dyaw]
    and uses differential IK (damped least squares) to convert to joint targets.
    """

    left_arm_actions = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=LEFT_ARM_JOINT_NAMES,
        body_name=LEFT_EEF_LINK,
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            ik_params={"lambda_val": 0.05},
        ),
        scale=0.5,
    )

    right_arm_actions = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=RIGHT_ARM_JOINT_NAMES,
        body_name=RIGHT_EEF_LINK,
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            ik_params={"lambda_val": 0.05},
        ),
        scale=0.5,
    )
