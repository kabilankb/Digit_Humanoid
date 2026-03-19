"""Digit V4 retargeter for XR hand tracking.

Maps OpenXR left/right wrist poses to 12D SE(3) delta commands
for the dual-arm DifferentialInverseKinematics action.

Data flow:
    XR hand tracking → wrist poses (7D each: pos + quat)
    → compute delta from previous frame
    → output 12D: [left_6D_delta, right_6D_delta]
    → DifferentialInverseKinematicsAction converts to joint positions via IK
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.devices.device_base import DeviceBase
from isaaclab.devices.retargeter_base import RetargeterBase, RetargeterCfg


class DigitRetargeter(RetargeterBase):
    """Retargets XR hand tracking data to Digit V4 dual-arm SE(3) deltas.

    Receives wrist poses for both hands from OpenXR device, computes
    frame-to-frame deltas, and outputs 12D tensor for the IK action.
    """

    def __init__(self, cfg: "DigitRetargeterCfg"):
        super().__init__(cfg)
        self._pos_scale = cfg.pos_scale
        self._rot_scale = cfg.rot_scale

        # Previous wrist poses for delta computation
        self._prev_left_pos: np.ndarray | None = None
        self._prev_left_quat: np.ndarray | None = None
        self._prev_right_pos: np.ndarray | None = None
        self._prev_right_quat: np.ndarray | None = None

    def get_requirements(self) -> list[RetargeterBase.Requirement]:
        return [RetargeterBase.Requirement.HAND_TRACKING]

    def retarget(self, data: Any) -> torch.Tensor:
        """Convert XR hand tracking data to 12D SE(3) deltas.

        Args:
            data: Dict with DeviceBase.TrackingTarget.HAND_LEFT and HAND_RIGHT
                  entries. Each contains a dict mapping joint names to 7D poses
                  (3D position + 4D quaternion [w,x,y,z]).

        Returns:
            12D tensor: [left_dx, left_dy, left_dz, left_rx, left_ry, left_rz,
                         right_dx, right_dy, right_dz, right_rx, right_ry, right_rz]
        """
        left_hand = data.get(DeviceBase.TrackingTarget.HAND_LEFT, {})
        right_hand = data.get(DeviceBase.TrackingTarget.HAND_RIGHT, {})

        # Extract wrist poses (7D: pos3 + quat4 [w,x,y,z])
        left_wrist = left_hand.get("wrist", np.zeros(7))
        right_wrist = right_hand.get("wrist", np.zeros(7))

        left_pos = np.array(left_wrist[:3])
        left_quat = np.array(left_wrist[3:7])  # [w, x, y, z]
        right_pos = np.array(right_wrist[:3])
        right_quat = np.array(right_wrist[3:7])

        # Compute deltas from previous frame
        left_delta = self._compute_delta(
            left_pos, left_quat, self._prev_left_pos, self._prev_left_quat
        )
        right_delta = self._compute_delta(
            right_pos, right_quat, self._prev_right_pos, self._prev_right_quat
        )

        # Store current as previous for next frame
        self._prev_left_pos = left_pos.copy()
        self._prev_left_quat = left_quat.copy()
        self._prev_right_pos = right_pos.copy()
        self._prev_right_quat = right_quat.copy()

        # Concatenate: [left_6D, right_6D]
        command = np.concatenate([left_delta, right_delta])
        return torch.tensor(command, dtype=torch.float32, device=self._sim_device)

    def _compute_delta(
        self,
        curr_pos: np.ndarray,
        curr_quat: np.ndarray,
        prev_pos: np.ndarray | None,
        prev_quat: np.ndarray | None,
    ) -> np.ndarray:
        """Compute 6D SE(3) delta between current and previous pose.

        Returns:
            6D array: [dx, dy, dz, rx, ry, rz] (rotation as rotation vector)
        """
        if prev_pos is None or prev_quat is None:
            return np.zeros(6)

        # Position delta
        d_pos = (curr_pos - prev_pos) * self._pos_scale

        # Rotation delta: delta_R = R_curr * R_prev^-1
        try:
            # scipy uses [x, y, z, w] convention
            r_curr = Rotation.from_quat([curr_quat[1], curr_quat[2], curr_quat[3], curr_quat[0]])
            r_prev = Rotation.from_quat([prev_quat[1], prev_quat[2], prev_quat[3], prev_quat[0]])
            d_rot = (r_curr * r_prev.inv()).as_rotvec() * self._rot_scale
        except Exception:
            d_rot = np.zeros(3)

        return np.concatenate([d_pos, d_rot])


@dataclass
class DigitRetargeterCfg(RetargeterCfg):
    """Configuration for the Digit V4 XR retargeter."""

    pos_scale: float = 1.0
    rot_scale: float = 1.0

    def __post_init__(self):
        self.retargeter_type = DigitRetargeter
