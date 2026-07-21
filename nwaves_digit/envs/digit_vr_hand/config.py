"""Shared constants and configuration for the Shadow Hand VR task."""

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

# Shadow Hand USD path
SHADOW_HAND_USD_PATH = f"{ISAAC_NUCLEUS_DIR}/Robots/ShadowRobot/ShadowHand/shadow_hand_instanceable.usd"

# All actuated finger joint names (20 joints total)
# Wrist: 2 joints
WRIST_JOINT_NAMES = ["robot0_WRJ0", "robot0_WRJ1"]

# Finger joints: 18 joints (5 fingers)
FINGER_JOINT_NAMES = [
    # Fore finger (3 joints)
    "robot0_FFJ3", "robot0_FFJ2", "robot0_FFJ1",
    # Middle finger (3 joints)
    "robot0_MFJ3", "robot0_MFJ2", "robot0_MFJ1",
    # Ring finger (3 joints)
    "robot0_RFJ3", "robot0_RFJ2", "robot0_RFJ1",
    # Little finger (4 joints)
    "robot0_LFJ4", "robot0_LFJ3", "robot0_LFJ2", "robot0_LFJ1",
    # Thumb (5 joints)
    "robot0_THJ4", "robot0_THJ3", "robot0_THJ2", "robot0_THJ1", "robot0_THJ0",
]

# All actuated joints (wrist + fingers)
ALL_JOINT_NAMES = WRIST_JOINT_NAMES + FINGER_JOINT_NAMES

# Joint name regex pattern for all actuated joints
ALL_JOINT_PATTERN = ["robot0_WR.*", "robot0_(FF|MF|RF|LF|TH)J(3|2|1)", "robot0_(LF|TH)J4", "robot0_THJ0"]

# Fingertip body/link names (for observations and contact sensing)
FINGERTIP_BODIES = [
    "robot0_ffdistal",  # Fore finger tip
    "robot0_mfdistal",  # Middle finger tip
    "robot0_rfdistal",  # Ring finger tip
    "robot0_lfdistal",  # Little finger tip
    "robot0_thdistal",  # Thumb tip
]

# Robot spawn position and orientation
# Hand positioned above table, palm facing down
HAND_POS = (0.0, 0.0, 0.6)
HAND_ROT = (0.0, 0.0, -0.7071, 0.7071)

# Initial joint positions (open hand pose)
INIT_JOINT_POS = {".*": 0.0}

# Number of actuated joints
NUM_JOINTS = 20  # 2 wrist + 18 finger
