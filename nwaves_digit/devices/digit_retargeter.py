"""Digit V4 dual-arm retargeter for VR hand tracking (absolute mode).

Transforms OpenXR wrist poses (world frame) into 14D absolute EEF targets
in the robot root body frame for Digit's DifferentialIK action.

Supports separate orientation offsets for left and right hands to align
XR wrist frames with robot EEF frames.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.devices.openxr import OpenXRDevice
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg


class DigitDualArmRetargeter(RetargeterBase):
    """Retargets VR wrist poses to Digit V4 dual-arm absolute poses in robot body frame."""

    def __init__(self, cfg: "DigitDualArmRetargeterCfg"):
        super().__init__(cfg)
        self._root_pos = np.array(cfg.robot_root_pos, dtype=np.float64)
        self._root_quat = np.array(cfg.robot_root_quat, dtype=np.float64)
        self._R_root_inv = Rotation.from_quat(
            [self._root_quat[1], self._root_quat[2], self._root_quat[3], self._root_quat[0]]
        ).inv()

        # Separate orientation offsets for left and right
        self._R_offset_left = Rotation.from_euler(
            "xyz", cfg.left_orientation_offset_deg, degrees=True
        )
        self._R_offset_right = Rotation.from_euler(
            "xyz", cfg.right_orientation_offset_deg, degrees=True
        )

        # Position offset in body frame
        self._pos_offset = np.array(cfg.position_offset, dtype=np.float64)

    def retarget(self, data: Any) -> torch.Tensor:
        """Convert hand tracking data to 14D absolute poses in robot body frame."""
        default_pose = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)

        left_hand = data.get(OpenXRDevice.TrackingTarget.HAND_LEFT, {})
        right_hand = data.get(OpenXRDevice.TrackingTarget.HAND_RIGHT, {})

        left_wrist = left_hand.get("wrist", default_pose)
        right_wrist = right_hand.get("wrist", default_pose)

        left_pose = self._to_body_frame(left_wrist, self._R_offset_left)
        right_pose = self._to_body_frame(right_wrist, self._R_offset_right)

        command = np.concatenate([left_pose, right_pose])
        return torch.tensor(command, dtype=torch.float32, device=self._sim_device)

    def _to_body_frame(self, pose7: np.ndarray, R_offset: Rotation) -> np.ndarray:
        """Transform wrist pose from world frame to robot root body frame with offset."""
        pos_w = pose7[:3].astype(np.float64)
        quat_w = pose7[3:7].astype(np.float64)

        # Position: R_root^-1 * (pos_world - root_pos) + offset
        pos_b = self._R_root_inv.apply(pos_w - self._root_pos) + self._pos_offset

        # Orientation: R_root^-1 * R_target * R_offset
        R_target = Rotation.from_quat([quat_w[1], quat_w[2], quat_w[3], quat_w[0]])
        R_b = self._R_root_inv * R_target * R_offset
        q = R_b.as_quat()  # scipy: [x,y,z,w]

        return np.array([pos_b[0], pos_b[1], pos_b[2], q[3], q[0], q[1], q[2]], dtype=np.float32)


@dataclass
class DigitDualArmRetargeterCfg(RetargeterCfg):
    """Configuration for the Digit V4 dual-arm VR retargeter (absolute mode).

    Attributes:
        robot_root_pos: Robot spawn position.
        robot_root_quat: Robot spawn orientation [qw,qx,qy,qz].
        left_orientation_offset_deg: Euler [rx,ry,rz] degrees for left hand.
        right_orientation_offset_deg: Euler [rx,ry,rz] degrees for right hand.
        position_offset: Position offset [x,y,z] in robot body frame.
    """

    robot_root_pos: tuple[float, float, float] = (0.0, 0.0, 1.05)
    robot_root_quat: tuple[float, float, float, float] = (0.7071, 0.0, 0.0, 0.7071)
    left_orientation_offset_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_orientation_offset_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        self.retargeter_type = DigitDualArmRetargeter
