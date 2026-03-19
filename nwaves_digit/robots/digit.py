"""Configuration for the Agility Robotics Digit V4 humanoid.

Uses the official Digit V4 USD asset from IsaacLab/Isaac Nucleus.

* :obj:`DIGIT_V4_CFG`: The Digit V4 with default actuator settings (from isaaclab_assets).
* :obj:`DIGIT_V4_HIGH_PD_CFG`: Digit V4 with high PD gains on arm joints for manipulation.

Reference: isaaclab_assets/robots/agility.py
"""

from isaaclab.actuators import ImplicitActuatorCfg

from isaaclab_assets.robots.agility import ARM_JOINT_NAMES, DIGIT_V4_CFG, LEG_JOINT_NAMES

# Re-export for convenience
__all__ = ["DIGIT_V4_CFG", "DIGIT_V4_HIGH_PD_CFG", "LEG_JOINT_NAMES", "ARM_JOINT_NAMES"]


DIGIT_V4_HIGH_PD_CFG = DIGIT_V4_CFG.replace(
    actuators={
        # Legs locked with very high stiffness to hold initial pose
        "legs": ImplicitActuatorCfg(
            joint_names_expr=LEG_JOINT_NAMES,
            stiffness=10000.0,
            damping=1000.0,
        ),
        # Arms with high PD gains for manipulation
        "arms": ImplicitActuatorCfg(
            joint_names_expr=ARM_JOINT_NAMES,
            stiffness=4400.0,
            damping=40.0,
            armature=0.01,
        ),
    },
)
"""Digit V4 configured with high PD gains on arm joints and locked legs for pick-and-place manipulation."""
