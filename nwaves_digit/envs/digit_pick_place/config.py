"""Shared constants and initial pose configuration for Digit V4 pick-and-place."""

import os

from robots.digit import ARM_JOINT_NAMES, LEG_JOINT_NAMES

# Digit V4 USD path — use local asset if downloaded, else fetch from Nucleus
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_LOCAL_USD = os.path.join(_PROJECT_ROOT, "assets", "digit_v4", "digit_v4.usd")

if os.path.isfile(_LOCAL_USD):
    DIGIT_V4_USD_PATH = _LOCAL_USD
else:
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
    DIGIT_V4_USD_PATH = f"{ISAAC_NUCLEUS_DIR}/Robots/Agility/Digit/digit_v4.usd"

# Digit V4 end-effector link names
LEFT_EEF_LINK = "left_arm_wrist_yaw"
RIGHT_EEF_LINK = "right_arm_wrist_yaw"

# Arm joint name patterns (for individual arm control)
LEFT_ARM_JOINT_NAMES = ["left_arm_.*"]
RIGHT_ARM_JOINT_NAMES = ["right_arm_.*"]

# Initial joint positions for a manipulation-ready pose
INIT_JOINT_POS = {
    # Left arm: shoulder pitch forward, elbow bent to bring hands above table
    "left_arm_shoulder_roll": 0.0,
    "left_arm_shoulder_pitch": -0.5,
    "left_arm_shoulder_yaw": 0.0,
    "left_arm_elbow": -1.5708,
    "left_arm_wrist_roll": 0.0,
    "left_arm_wrist_pitch": 0.0,
    "left_arm_wrist_yaw": 0.0,
    # Right arm: same pose
    "right_arm_shoulder_roll": 0.0,
    "right_arm_shoulder_pitch": 0.5,
    "right_arm_shoulder_yaw": 0.0,
    "right_arm_elbow": 1.5708,
    "right_arm_wrist_roll": 0.0,
    "right_arm_wrist_pitch": 0.0,
    "right_arm_wrist_yaw": 0.0,
    # Legs locked at zero
    ".*_hip_roll": 0.0,
    ".*_hip_yaw": 0.0,
    ".*_hip_pitch": 0.0,
    ".*_knee": 0.0,
    ".*_toe_a": 0.0,
    ".*_toe_b": 0.0,
}

# Robot spawn position and orientation (90° anti-clockwise Z rotation)
ROBOT_POS = (0.0, 0.0, 1.05)
ROBOT_ROT = (0.7071, 0.0, 0.0, 0.7071)
