"""Action configuration for Digit V4 pick-and-place.

Uses Differential Inverse Kinematics for Cartesian control of both arms.
Absolute pose commands (7D: pos + quat) are converted to joint positions via IK.
"""

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass

from .config import LEFT_ARM_JOINT_NAMES, LEFT_EEF_LINK, RIGHT_ARM_JOINT_NAMES, RIGHT_EEF_LINK


@configclass
class ActionsCfg:
    """Action specifications for the MDP.

    Two separate IK action groups for independent dual-arm Cartesian control:
    - left_arm_actions: Absolute pose commands for left arm EEF [x, y, z, qw, qx, qy, qz]
    - right_arm_actions: Absolute pose commands for right arm EEF

    Each action group takes a 7D input (pos + quat) and uses differential IK (DLS)
    to convert to joint targets. Total action space: 14D.
    """

    left_arm_actions = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=LEFT_ARM_JOINT_NAMES,
        body_name=LEFT_EEF_LINK,
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
            ik_params={"lambda_val": 0.05},
        ),
        scale=1.0,
    )

    right_arm_actions = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=RIGHT_ARM_JOINT_NAMES,
        body_name=RIGHT_EEF_LINK,
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
            ik_params={"lambda_val": 0.05},
        ),
        scale=1.0,
    )
