"""Meta Quest controller device via ADB (OculusReader).

Reads controller 4x4 pose matrices and button states directly from
Meta Quest via ADB, bypassing OpenXR entirely. Works reliably with
both USB and WiFi connections.

Requires:
    - Meta Quest with teleop APK installed (com.rail.oculus.teleop)
    - ADB connection (USB or WiFi)
    - oculus_reader package: /home/zeux/meta_quest3s_ws/oculus_reader

Flow:
    Quest Controllers (via ADB/logcat)
        -> OculusReader (4x4 matrices + buttons)
        -> ADBController (this module)
            -> transform to robot body frame
            -> compute delta from reference pose
            -> output 14D: [left_7D, right_7D]
        -> DifferentialIK (absolute mode) converts to joint positions
        -> joint positions sent to actuators in simulation

Initialization:
    Close both grippers (grip buttons) for 3 seconds to capture reference pose.

End signal:
    Press A + X buttons simultaneously.
"""

import sys
import os
import time
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.devices.device_base import DeviceBase, DeviceCfg

# Add oculus_reader to path
sys.path.insert(0, "/home/zeux/meta_quest3s_ws/oculus_reader")
from oculus_reader.reader import OculusReader


class LPFilter:
    """Exponential moving-average low-pass filter."""

    def __init__(self, alpha: float):
        self.alpha = alpha
        self._y: np.ndarray | None = None

    def next(self, x: np.ndarray) -> np.ndarray:
        if self._y is None:
            self._y = x.copy()
        else:
            self._y = self._y + self.alpha * (x - self._y)
        return self._y.copy()

    def reset(self):
        self._y = None


def _mat4_to_pose7(mat: np.ndarray) -> np.ndarray:
    """Convert 4x4 homogeneous matrix -> [x, y, z, qw, qx, qy, qz]."""
    pos = mat[:3, 3]
    U, _, Vt = np.linalg.svd(mat[:3, :3])
    rot = Rotation.from_matrix(U @ Vt)
    q = rot.as_quat()  # scipy: [x, y, z, w]
    return np.array([pos[0], pos[1], pos[2], q[3], q[0], q[1], q[2]], dtype=np.float32)


class ADBController(DeviceBase):
    """Meta Quest controller device via ADB for dual-arm teleoperation.

    Reads controller poses and buttons from OculusReader, transforms them
    into the robot body frame, and outputs 14D absolute EEF targets.

    Controls:
        Grip buttons (both) for 3s = Initialize (capture reference pose)
        A + X buttons = End/Reset episode
        Right trigger = Right gripper (not used currently)
        Left trigger = Left gripper (not used currently)
    """

    # Oculus frame -> robot body frame transform (empirically determined)
    # Oculus X (right)   -> Robot -Y (right, robot Y points left)
    # Oculus Y (up)      -> Robot  Z (up)
    # Oculus Z (forward) -> Robot  X (forward)
    _OCULUS_TO_ROBOT = np.array([
        [0,  0,  1, 0],   # Robot X = Oculus Z (forward)
        [-1, 0,  0, 0],   # Robot Y = -Oculus X (right→left)
        [0,  1,  0, 0],   # Robot Z = Oculus Y (up)
        [0,  0,  0, 1],
    ], dtype=np.float64)

    def __init__(self, cfg: "ADBControllerCfg"):
        super().__init__()
        self._cfg = cfg
        self._sim_device = cfg.sim_device
        self._lp_alpha = cfg.lp_filter_alpha

        # Robot root pose for body frame transform
        self._root_pos = np.array(cfg.robot_root_pos, dtype=np.float64)
        self._root_quat = np.array(cfg.robot_root_quat, dtype=np.float64)
        R_root = Rotation.from_quat([self._root_quat[1], self._root_quat[2],
                                      self._root_quat[3], self._root_quat[0]])
        self._R_root_inv = R_root.inv()

        # Start OculusReader
        print(f"[ADBController] Connecting to Quest via ADB (ip={cfg.quest_ip})...")
        self._reader = OculusReader(ip_address=cfg.quest_ip, run=True)
        print("[ADBController] OculusReader connected.")

        # Reference poses (captured at init)
        self._ref_right: np.ndarray | None = None
        self._ref_left: np.ndarray | None = None

        # Filters
        self._right_filter = LPFilter(alpha=self._lp_alpha)
        self._left_filter = LPFilter(alpha=self._lp_alpha)

        # State
        self._is_initialized = False
        self._additional_callbacks: dict[str, Callable] = {}

        # Start initialization in background
        self._init_thread = threading.Thread(target=self._initialize, daemon=True)
        self._init_thread.start()

    def __del__(self):
        if hasattr(self, "_reader"):
            self._reader.stop()

    def __str__(self) -> str:
        msg = f"ADB Controller Device: {self.__class__.__name__}\n"
        msg += f"\tQuest IP: {self._cfg.quest_ip or 'USB'}\n"
        msg += f"\tInitialized: {self._is_initialized}\n"
        msg += "\t----------------------------------------------\n"
        msg += "\tGrip both controllers for 3s = Initialize\n"
        msg += "\tA + X buttons = Reset episode\n"
        msg += "\tMove controllers to position end-effectors\n"
        return msg

    def reset(self):
        self._ref_right = None
        self._ref_left = None
        self._right_filter.reset()
        self._left_filter.reset()
        self._is_initialized = False
        self._init_thread = threading.Thread(target=self._initialize, daemon=True)
        self._init_thread.start()

    def add_callback(self, key: str, func: Callable):
        self._additional_callbacks[key] = func

    def advance(self) -> torch.Tensor:
        """Returns 14D tensor: [left_7D, right_7D] absolute poses [x,y,z, qw,qx,qy,qz]."""
        transforms, buttons = self._reader.get_transformations_and_buttons()

        # Check end signal (A + X)
        if buttons and buttons.get("A", False) and buttons.get("X", False):
            if "R" in self._additional_callbacks:
                self._additional_callbacks["R"]()

        if not self._is_initialized:
            return torch.zeros(14, dtype=torch.float32, device=self._sim_device)

        left_pose = self._compute_absolute(transforms, "l", self._ref_left, self._left_filter)
        right_pose = self._compute_absolute(transforms, "r", self._ref_right, self._right_filter)

        command = np.concatenate([left_pose, right_pose])
        return torch.tensor(command, dtype=torch.float32, device=self._sim_device)

    def _initialize(self):
        """Wait for both grip buttons held for 3 seconds, then capture reference."""
        dt = 0.03
        progress = 0.0
        threshold = 3.0

        print("[ADBController] Close both grippers for 3s to initialize...")

        while progress < threshold:
            transforms, buttons = self._reader.get_transformations_and_buttons()
            if not buttons or "r" not in transforms:
                time.sleep(dt)
                continue

            r_grip = buttons.get("rightGrip", (0.0,))[0] > 0.5
            l_grip = buttons.get("leftGrip", (0.0,))[0] > 0.5

            if r_grip and l_grip:
                progress += dt
            else:
                progress = 0.0

            print(f"  Grip both controllers ... {progress:.1f}/{threshold:.1f}s", end="\r")
            time.sleep(dt)

        # Capture reference poses
        transforms, _ = self._reader.get_transformations_and_buttons()
        if "r" in transforms:
            self._ref_right = transforms["r"] @ self._OCULUS_TO_ROBOT
        if "l" in transforms:
            self._ref_left = transforms["l"] @ self._OCULUS_TO_ROBOT

        self._right_filter.reset()
        self._left_filter.reset()
        self._is_initialized = True
        print("\n[ADBController] Initialized! Move controllers to teleoperate.")

    def _compute_absolute(
        self,
        transforms: dict,
        side: str,
        ref: np.ndarray | None,
        lp: LPFilter,
    ) -> np.ndarray:
        """Compute 7D absolute pose [x, y, z, qw, qx, qy, qz] in robot body frame."""
        if side not in transforms or ref is None:
            return np.zeros(7, dtype=np.float32)

        # Current controller pose in robot frame
        current = transforms[side] @ self._OCULUS_TO_ROBOT
        U, _, Vt = np.linalg.svd(current[:3, :3])
        current[:3, :3] = U @ Vt

        # Delta position from reference (filtered)
        delta_pos = current[:3, 3] - ref[:3, 3]
        delta_pos = lp.next(delta_pos)

        # Delta rotation from reference
        delta_rot = ref[:3, :3].T @ current[:3, :3]

        # Convert rotation to quaternion [qw, qx, qy, qz]
        q = Rotation.from_matrix(delta_rot).as_quat()  # scipy: [x,y,z,w]

        return np.array([delta_pos[0], delta_pos[1], delta_pos[2],
                         q[3], q[0], q[1], q[2]], dtype=np.float32)


@dataclass
class ADBControllerCfg(DeviceCfg):
    """Configuration for the ADB-based Meta Quest controller device."""

    quest_ip: str | None = None  # None = USB, or Quest IP for WiFi
    lp_filter_alpha: float = 0.5
    robot_root_pos: tuple[float, float, float] = (0.0, 0.0, 1.05)
    robot_root_quat: tuple[float, float, float, float] = (0.7071, 0.0, 0.0, 0.7071)

    def __post_init__(self):
        self.class_type = ADBController
