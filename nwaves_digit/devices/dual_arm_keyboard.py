"""Dual-arm keyboard controller for Digit V4.

Outputs 12D: [left_arm_6D, right_arm_6D] SE(3) deltas.

Key bindings:
    TAB               = Switch active arm (left / right)
    W/S               = Move EEF along X +/-
    A/D               = Move EEF along Y +/-
    Q/E               = Move EEF along Z +/-
    Z/X               = Rotate EEF roll +/-
    T/G               = Rotate EEF pitch +/-
    C/V               = Rotate EEF yaw +/-
    R                 = Reset episode (callback)
    L                 = Zero all deltas
"""

import weakref
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import carb
import omni

from isaaclab.devices.device_base import DeviceBase, DeviceCfg


class DualArmKeyboard(DeviceBase):
    """Dual-arm keyboard controller outputting 12D SE(3) deltas.

    Controls one arm at a time via keyboard. Press TAB to switch arms.
    Output: [left_dx, left_dy, left_dz, left_rx, left_ry, left_rz,
             right_dx, right_dy, right_dz, right_rx, right_ry, right_rz]
    """

    def __init__(self, cfg: "DualArmKeyboardCfg"):
        super().__init__()
        self._cfg = cfg
        self._sim_device = cfg.sim_device
        self.pos_sensitivity = cfg.pos_sensitivity
        self.rot_sensitivity = cfg.rot_sensitivity

        # Keyboard interface
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )

        # Per-arm delta buffers
        self._left_delta_pos = np.zeros(3)
        self._left_delta_rot = np.zeros(3)
        self._right_delta_pos = np.zeros(3)
        self._right_delta_rot = np.zeros(3)

        # Active arm
        self._active_arm = "right"

        # Additional callbacks
        self._additional_callbacks: dict[str, Callable] = {}

        # Key bindings
        self._create_key_bindings()

    def __del__(self):
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)
        self._keyboard_sub = None

    def __str__(self) -> str:
        msg = f"Dual-Arm Keyboard Controller: {self.__class__.__name__}\n"
        msg += f"\tActive arm: {self._active_arm.upper()}\n"
        msg += "\tTAB = Switch arm | WASD/QE = position | ZX/TG/CV = rotation"
        return msg

    @property
    def active_arm(self) -> str:
        return self._active_arm

    def reset(self):
        self._left_delta_pos = np.zeros(3)
        self._left_delta_rot = np.zeros(3)
        self._right_delta_pos = np.zeros(3)
        self._right_delta_rot = np.zeros(3)

    def add_callback(self, key: str, func: Callable):
        self._additional_callbacks[key] = func

    def advance(self) -> torch.Tensor:
        """Returns 12D tensor: [left_6D, right_6D] SE(3) deltas."""
        left_rot_vec = Rotation.from_euler("XYZ", self._left_delta_rot).as_rotvec()
        right_rot_vec = Rotation.from_euler("XYZ", self._right_delta_rot).as_rotvec()

        command = np.concatenate([
            self._left_delta_pos, left_rot_vec,
            self._right_delta_pos, right_rot_vec,
        ])
        return torch.tensor(command, dtype=torch.float32, device=self._sim_device)

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "TAB":
                self._active_arm = "left" if self._active_arm == "right" else "right"
                print(f"  >> Active arm: {self._active_arm.upper()}")
                return True

            if event.input.name == "L":
                self.reset()
                return True

            if event.input.name in self._POS_KEYS:
                delta = self._POS_KEYS[event.input.name]
                if self._active_arm == "left":
                    self._left_delta_pos += delta
                else:
                    self._right_delta_pos += delta

            elif event.input.name in self._ROT_KEYS:
                delta = self._ROT_KEYS[event.input.name]
                if self._active_arm == "left":
                    self._left_delta_rot += delta
                else:
                    self._right_delta_rot += delta

        if event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            if event.input.name in self._POS_KEYS:
                delta = self._POS_KEYS[event.input.name]
                if self._active_arm == "left":
                    self._left_delta_pos -= delta
                else:
                    self._right_delta_pos -= delta

            elif event.input.name in self._ROT_KEYS:
                delta = self._ROT_KEYS[event.input.name]
                if self._active_arm == "left":
                    self._left_delta_rot -= delta
                else:
                    self._right_delta_rot -= delta

        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name in self._additional_callbacks:
                self._additional_callbacks[event.input.name]()

        return True

    def _create_key_bindings(self):
        s = self.pos_sensitivity
        r = self.rot_sensitivity
        self._POS_KEYS = {
            "W": np.asarray([s, 0, 0]),
            "S": np.asarray([-s, 0, 0]),
            "A": np.asarray([0, s, 0]),
            "D": np.asarray([0, -s, 0]),
            "Q": np.asarray([0, 0, s]),
            "E": np.asarray([0, 0, -s]),
        }
        self._ROT_KEYS = {
            "Z": np.asarray([r, 0, 0]),
            "X": np.asarray([-r, 0, 0]),
            "T": np.asarray([0, r, 0]),
            "G": np.asarray([0, -r, 0]),
            "C": np.asarray([0, 0, r]),
            "V": np.asarray([0, 0, -r]),
        }


@dataclass
class DualArmKeyboardCfg(DeviceCfg):
    """Configuration for the dual-arm keyboard device."""

    pos_sensitivity: float = 0.005
    rot_sensitivity: float = 0.005

    def __post_init__(self):
        self.class_type = DualArmKeyboard
