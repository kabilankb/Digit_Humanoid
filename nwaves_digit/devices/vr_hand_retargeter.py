"""VR hand tracking retargeter for Shadow Hand 5-finger control.

Maps OpenXR hand tracking data (26 joint poses per hand) to Shadow Hand
joint position targets (20 actuated joints). Uses geometric mapping from
VR finger joint positions to robot finger joint angles.

OpenXR hand joints (per hand):
    palm, wrist, thumb(4), index(4), middle(4), ring(4), little(4) = 26 joints
    Each joint: 7D pose (x, y, z, qw, qx, qy, qz)

Shadow Hand joints (20 total):
    Wrist: WRJ0 (deviation), WRJ1 (flexion) = 2
    ForeFinger: FFJ3, FFJ2, FFJ1 = 3
    MiddleFinger: MFJ3, MFJ2, MFJ1 = 3
    RingFinger: RFJ3, RFJ2, RFJ1 = 3
    LittleFinger: LFJ4 (abduction), LFJ3, LFJ2, LFJ1 = 4
    Thumb: THJ4, THJ3, THJ2, THJ1, THJ0 = 5
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.devices.openxr import OpenXRDevice
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg


# Mapping from OpenXR joint names to indices in HAND_JOINT_NAMES
_XR_JOINT_INDEX = {
    "palm": 0, "wrist": 1,
    "thumb_metacarpal": 2, "thumb_proximal": 3, "thumb_distal": 4, "thumb_tip": 5,
    "index_metacarpal": 6, "index_proximal": 7, "index_intermediate": 8, "index_distal": 9, "index_tip": 10,
    "middle_metacarpal": 11, "middle_proximal": 12, "middle_intermediate": 13, "middle_distal": 14, "middle_tip": 15,
    "ring_metacarpal": 16, "ring_proximal": 17, "ring_intermediate": 18, "ring_distal": 19, "ring_tip": 20,
    "little_metacarpal": 21, "little_proximal": 22, "little_intermediate": 23, "little_distal": 24, "little_tip": 25,
}

# Shadow Hand joint ordering (must match actuator config)
_SHADOW_JOINT_NAMES = [
    "robot0_WRJ1", "robot0_WRJ0",
    "robot0_FFJ3", "robot0_FFJ2", "robot0_FFJ1",
    "robot0_MFJ3", "robot0_MFJ2", "robot0_MFJ1",
    "robot0_RFJ3", "robot0_RFJ2", "robot0_RFJ1",
    "robot0_LFJ4", "robot0_LFJ3", "robot0_LFJ2", "robot0_LFJ1",
    "robot0_THJ4", "robot0_THJ3", "robot0_THJ2", "robot0_THJ1", "robot0_THJ0",
]


def _angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute the angle between two 3D vectors."""
    v1_norm = v1 / (np.linalg.norm(v1) + 1e-8)
    v2_norm = v2 / (np.linalg.norm(v2) + 1e-8)
    dot = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
    return np.arccos(dot)


def _compute_finger_angles(
    metacarpal_pos: np.ndarray,
    proximal_pos: np.ndarray,
    intermediate_pos: np.ndarray,
    distal_pos: np.ndarray,
    tip_pos: np.ndarray,
) -> tuple[float, float, float]:
    """Compute 3 joint angles for a standard finger from OpenXR joint positions.

    Returns:
        (J3_angle, J2_angle, J1_angle) corresponding to:
        - J3: MCP flexion (metacarpal -> proximal vs proximal -> intermediate)
        - J2: PIP flexion (proximal -> intermediate vs intermediate -> distal)
        - J1: DIP flexion (intermediate -> distal vs distal -> tip)
    """
    v_mc_px = proximal_pos - metacarpal_pos
    v_px_in = intermediate_pos - proximal_pos
    v_in_ds = distal_pos - intermediate_pos
    v_ds_tp = tip_pos - distal_pos

    j3 = _angle_between_vectors(v_mc_px, v_px_in)
    j2 = _angle_between_vectors(v_px_in, v_in_ds)
    j1 = _angle_between_vectors(v_in_ds, v_ds_tp)

    return j3, j2, j1


def _compute_thumb_angles(
    wrist_pos: np.ndarray,
    metacarpal_pos: np.ndarray,
    proximal_pos: np.ndarray,
    distal_pos: np.ndarray,
    tip_pos: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Compute 5 joint angles for the thumb from OpenXR joint positions.

    Returns:
        (THJ4, THJ3, THJ2, THJ1, THJ0) corresponding to:
        - THJ4: Thumb abduction/adduction
        - THJ3: Thumb MCP flexion
        - THJ2: Thumb MCP rotation
        - THJ1: Thumb IP proximal flexion
        - THJ0: Thumb IP distal flexion
    """
    v_wr_mc = metacarpal_pos - wrist_pos
    v_mc_px = proximal_pos - metacarpal_pos
    v_px_ds = distal_pos - proximal_pos
    v_ds_tp = tip_pos - distal_pos

    # THJ4: abduction - angle of thumb metacarpal relative to palm plane
    thj4 = _angle_between_vectors(v_wr_mc, v_mc_px) * 0.5

    # THJ3: MCP flexion
    thj3 = _angle_between_vectors(v_wr_mc, v_mc_px)

    # THJ2: rotation component (approximated from cross product)
    cross = np.cross(v_wr_mc, v_mc_px)
    thj2 = np.arctan2(np.linalg.norm(cross), np.dot(v_wr_mc, v_mc_px)) * 0.3

    # THJ1: proximal IP flexion
    thj1 = _angle_between_vectors(v_mc_px, v_px_ds)

    # THJ0: distal IP flexion
    thj0 = _angle_between_vectors(v_px_ds, v_ds_tp)

    return thj4, thj3, thj2, thj1, thj0


def _compute_wrist_angles(
    wrist_quat: np.ndarray,
    robot_root_quat: np.ndarray,
) -> tuple[float, float]:
    """Compute wrist joint angles from OpenXR wrist orientation.

    Args:
        wrist_quat: Wrist quaternion [qw, qx, qy, qz] from OpenXR.
        robot_root_quat: Robot root quaternion [qw, qx, qy, qz].

    Returns:
        (WRJ1_angle, WRJ0_angle) for wrist flexion and deviation.
    """
    # Convert to scipy format [x, y, z, w]
    R_wrist = Rotation.from_quat([wrist_quat[1], wrist_quat[2], wrist_quat[3], wrist_quat[0]])
    R_root = Rotation.from_quat([robot_root_quat[1], robot_root_quat[2], robot_root_quat[3], robot_root_quat[0]])

    # Relative rotation
    R_rel = R_root.inv() * R_wrist
    euler = R_rel.as_euler("xyz")

    # WRJ1: wrist flexion/extension (around X axis)
    wrj1 = np.clip(euler[0], -0.489, 0.14)
    # WRJ0: wrist deviation (around Y axis)
    wrj0 = np.clip(euler[1], -0.698, 0.489)

    return wrj1, wrj0


def _compute_little_finger_abduction(
    ring_metacarpal_pos: np.ndarray,
    little_metacarpal_pos: np.ndarray,
    little_proximal_pos: np.ndarray,
) -> float:
    """Compute little finger abduction angle (LFJ4)."""
    v_ring_little = little_metacarpal_pos - ring_metacarpal_pos
    v_mc_px = little_proximal_pos - little_metacarpal_pos
    angle = _angle_between_vectors(v_ring_little, v_mc_px)
    return np.clip(angle * 0.5, 0.0, 0.698)


class VRHandRetargeter(RetargeterBase):
    """Retargets OpenXR VR hand tracking to Shadow Hand joint positions.

    Maps 26 OpenXR hand joint poses (per hand, right hand used) to 20
    Shadow Hand joint position targets using geometric angle computation.
    """

    def __init__(self, cfg: "VRHandRetargeterCfg"):
        super().__init__(cfg)
        self._root_quat = np.array(cfg.robot_root_quat, dtype=np.float64)
        self._scale = cfg.joint_scale
        self._lp_alpha = cfg.lp_filter_alpha
        self._prev_joints = None

    def retarget(self, data: Any) -> torch.Tensor:
        """Convert OpenXR hand tracking data to Shadow Hand joint positions.

        Args:
            data: Dictionary with TrackingTarget keys containing joint pose dicts.

        Returns:
            20D tensor of joint position targets for Shadow Hand.
        """
        # Use right hand data (Shadow Hand is a right hand)
        right_hand = data.get(OpenXRDevice.TrackingTarget.HAND_RIGHT, {})

        if not right_hand:
            joints = np.zeros(20, dtype=np.float32)
            return torch.tensor(joints, dtype=torch.float32, device=self._sim_device)

        # Extract joint positions from 7D poses (xyz only for angle computation)
        def get_pos(name: str) -> np.ndarray:
            pose = right_hand.get(name, np.zeros(7, dtype=np.float32))
            return np.array(pose[:3], dtype=np.float64)

        def get_quat(name: str) -> np.ndarray:
            pose = right_hand.get(name, np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32))
            return np.array(pose[3:7], dtype=np.float64)

        # Wrist angles
        wrist_quat = get_quat("wrist")
        wrj1, wrj0 = _compute_wrist_angles(wrist_quat, self._root_quat)

        # Index finger (FFJ3, FFJ2, FFJ1)
        ff3, ff2, ff1 = _compute_finger_angles(
            get_pos("index_metacarpal"), get_pos("index_proximal"),
            get_pos("index_intermediate"), get_pos("index_distal"), get_pos("index_tip"),
        )

        # Middle finger (MFJ3, MFJ2, MFJ1)
        mf3, mf2, mf1 = _compute_finger_angles(
            get_pos("middle_metacarpal"), get_pos("middle_proximal"),
            get_pos("middle_intermediate"), get_pos("middle_distal"), get_pos("middle_tip"),
        )

        # Ring finger (RFJ3, RFJ2, RFJ1)
        rf3, rf2, rf1 = _compute_finger_angles(
            get_pos("ring_metacarpal"), get_pos("ring_proximal"),
            get_pos("ring_intermediate"), get_pos("ring_distal"), get_pos("ring_tip"),
        )

        # Little finger abduction + 3 flexion joints
        lfj4 = _compute_little_finger_abduction(
            get_pos("ring_metacarpal"), get_pos("little_metacarpal"), get_pos("little_proximal"),
        )
        lf3, lf2, lf1 = _compute_finger_angles(
            get_pos("little_metacarpal"), get_pos("little_proximal"),
            get_pos("little_intermediate"), get_pos("little_distal"), get_pos("little_tip"),
        )

        # Thumb (THJ4, THJ3, THJ2, THJ1, THJ0)
        thj4, thj3, thj2, thj1, thj0 = _compute_thumb_angles(
            get_pos("wrist"), get_pos("thumb_metacarpal"),
            get_pos("thumb_proximal"), get_pos("thumb_distal"), get_pos("thumb_tip"),
        )

        # Assemble joint targets in Shadow Hand joint order
        joints = np.array([
            wrj1, wrj0,                    # Wrist
            ff3, ff2, ff1,                  # Fore finger
            mf3, mf2, mf1,                 # Middle finger
            rf3, rf2, rf1,                  # Ring finger
            lfj4, lf3, lf2, lf1,           # Little finger
            thj4, thj3, thj2, thj1, thj0,  # Thumb
        ], dtype=np.float32) * self._scale

        # Low-pass filter for smooth motion
        if self._prev_joints is not None:
            joints = self._lp_alpha * joints + (1.0 - self._lp_alpha) * self._prev_joints
        self._prev_joints = joints.copy()

        return torch.tensor(joints, dtype=torch.float32, device=self._sim_device)


@dataclass
class VRHandRetargeterCfg(RetargeterCfg):
    """Configuration for the VR hand tracking to Shadow Hand retargeter.

    Attributes:
        robot_root_pos: Robot spawn position (for reference).
        robot_root_quat: Robot spawn orientation [qw, qx, qy, qz].
        joint_scale: Scale factor for computed joint angles.
        lp_filter_alpha: Low-pass filter alpha (0=full smoothing, 1=no smoothing).
    """

    robot_root_pos: tuple[float, float, float] = (0.0, 0.0, 0.6)
    robot_root_quat: tuple[float, float, float, float] = (0.0, 0.0, -0.7071, 0.7071)
    joint_scale: float = 1.0
    lp_filter_alpha: float = 0.7

    def __post_init__(self):
        self.retargeter_type = VRHandRetargeter
