"""Keyboard controller for Shadow Hand 5-finger control.

Outputs 20D joint position targets for the Shadow Hand.

Key bindings:
    1-5             = Select finger (1=Index, 2=Middle, 3=Ring, 4=Little, 5=Thumb)
    W/S             = Wrist flexion/extension (WRJ1)
    A/D             = Wrist deviation (WRJ0)
    UP/DOWN         = Curl selected finger (increase/decrease all joints)
    LEFT/RIGHT      = Spread selected finger (abduction, LF/TH only)
    O               = Open all fingers (reset to zero)
    P               = Close all fingers (power grasp)
    R               = Reset episode (callback)
    L               = Zero all deltas
"""

import weakref
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

import carb
import omni

from isaaclab.devices.device_base import DeviceBase, DeviceCfg


# Joint limits (approximate, in radians)
_JOINT_LIMITS = {
    # Wrist
    "WRJ1": (-0.489, 0.14),
    "WRJ0": (-0.698, 0.489),
    # Fingers: (lower, upper) for flexion joints
    "FFJ3": (-0.349, 0.349),
    "FFJ2": (0.0, 1.571),
    "FFJ1": (0.0, 1.571),
    "MFJ3": (-0.349, 0.349),
    "MFJ2": (0.0, 1.571),
    "MFJ1": (0.0, 1.571),
    "RFJ3": (-0.349, 0.349),
    "RFJ2": (0.0, 1.571),
    "RFJ1": (0.0, 1.571),
    "LFJ4": (0.0, 0.698),
    "LFJ3": (-0.349, 0.349),
    "LFJ2": (0.0, 1.571),
    "LFJ1": (0.0, 1.571),
    "THJ4": (-1.047, 1.047),
    "THJ3": (0.0, 1.222),
    "THJ2": (-0.209, 0.209),
    "THJ1": (-0.524, 0.524),
    "THJ0": (-1.047, 1.047),
}

# Joint order matching Shadow Hand actuator config
_JOINT_ORDER = [
    "WRJ1", "WRJ0",
    "FFJ3", "FFJ2", "FFJ1",
    "MFJ3", "MFJ2", "MFJ1",
    "RFJ3", "RFJ2", "RFJ1",
    "LFJ4", "LFJ3", "LFJ2", "LFJ1",
    "THJ4", "THJ3", "THJ2", "THJ1", "THJ0",
]

# Finger groups: which joint indices to curl for each finger
_FINGER_CURL_INDICES = {
    1: [2, 3, 4],        # Index: FFJ3, FFJ2, FFJ1
    2: [5, 6, 7],        # Middle: MFJ3, MFJ2, MFJ1
    3: [8, 9, 10],       # Ring: RFJ3, RFJ2, RFJ1
    4: [12, 13, 14],     # Little: LFJ3, LFJ2, LFJ1
    5: [16, 17, 18, 19], # Thumb: THJ3, THJ2, THJ1, THJ0
}

# Finger spread (abduction) indices
_FINGER_SPREAD_INDICES = {
    4: 11,  # Little: LFJ4
    5: 15,  # Thumb: THJ4
}

# Power grasp target positions
_POWER_GRASP = np.zeros(20)
_POWER_GRASP[3] = 1.2   # FFJ2
_POWER_GRASP[4] = 1.2   # FFJ1
_POWER_GRASP[6] = 1.2   # MFJ2
_POWER_GRASP[7] = 1.2   # MFJ1
_POWER_GRASP[9] = 1.2   # RFJ2
_POWER_GRASP[10] = 1.2  # RFJ1
_POWER_GRASP[13] = 1.2  # LFJ2
_POWER_GRASP[14] = 1.2  # LFJ1
_POWER_GRASP[15] = 0.8  # THJ4
_POWER_GRASP[16] = 0.8  # THJ3
_POWER_GRASP[18] = 0.4  # THJ1


class HandKeyboard(DeviceBase):
    """Keyboard controller for Shadow Hand outputting 20D joint position targets.

    Select a finger with keys 1-5, then use arrow keys to curl/spread.
    Use W/S/A/D for wrist control. O=open hand, P=power grasp.
    """

    def __init__(self, cfg: "HandKeyboardCfg"):
        super().__init__()
        self._cfg = cfg
        self._sim_device = cfg.sim_device
        self._sensitivity = cfg.sensitivity

        # Keyboard interface
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )

        # State
        self._joint_targets = np.zeros(20, dtype=np.float32)
        self._active_finger = 1  # 1=Index, 2=Middle, 3=Ring, 4=Little, 5=Thumb
        self._callbacks = {}

        # Key press state
        self._keys_pressed = set()

        print("[HandKeyboard] Controls:")
        print("  1-5: Select finger | UP/DOWN: Curl | LEFT/RIGHT: Spread")
        print("  W/S: Wrist flex | A/D: Wrist dev | O: Open | P: Grasp | R: Reset")

    def __del__(self):
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)

    def __str__(self) -> str:
        return f"HandKeyboard(finger={self._active_finger})"

    def reset(self):
        self._joint_targets[:] = 0.0
        self._keys_pressed.clear()

    def add_callback(self, key: str, func: Callable):
        self._callbacks[key] = func

    def advance(self) -> torch.Tensor:
        """Compute and return 20D joint position targets."""
        delta = self._sensitivity

        # Wrist control
        if carb.input.KeyboardInput.W in self._keys_pressed:
            self._joint_targets[0] += delta  # WRJ1 flexion
        if carb.input.KeyboardInput.S in self._keys_pressed:
            self._joint_targets[0] -= delta
        if carb.input.KeyboardInput.A in self._keys_pressed:
            self._joint_targets[1] -= delta  # WRJ0 deviation
        if carb.input.KeyboardInput.D in self._keys_pressed:
            self._joint_targets[1] += delta

        # Finger curl
        finger = self._active_finger
        if carb.input.KeyboardInput.UP in self._keys_pressed:
            for idx in _FINGER_CURL_INDICES[finger]:
                self._joint_targets[idx] += delta
        if carb.input.KeyboardInput.DOWN in self._keys_pressed:
            for idx in _FINGER_CURL_INDICES[finger]:
                self._joint_targets[idx] -= delta

        # Finger spread (abduction)
        if finger in _FINGER_SPREAD_INDICES:
            spread_idx = _FINGER_SPREAD_INDICES[finger]
            if carb.input.KeyboardInput.LEFT in self._keys_pressed:
                self._joint_targets[spread_idx] -= delta
            if carb.input.KeyboardInput.RIGHT in self._keys_pressed:
                self._joint_targets[spread_idx] += delta

        # Clamp to joint limits
        for i, name in enumerate(_JOINT_ORDER):
            lo, hi = _JOINT_LIMITS[name]
            self._joint_targets[i] = np.clip(self._joint_targets[i], lo, hi)

        return torch.tensor(self._joint_targets.copy(), dtype=torch.float32, device=self._sim_device)

    def _on_keyboard_event(self, event, *args, **kwargs):
        """Handle keyboard events."""
        if event.type == carb.input.KeyboardEventType.KEY_PRESS or event.type == carb.input.KeyboardEventType.KEY_REPEAT:
            self._keys_pressed.add(event.input)
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self._keys_pressed.discard(event.input)

        # Finger selection on press
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input == carb.input.KeyboardInput.KEY_1:
                self._active_finger = 1
                print(f"[HandKeyboard] Active finger: Index")
            elif event.input == carb.input.KeyboardInput.KEY_2:
                self._active_finger = 2
                print(f"[HandKeyboard] Active finger: Middle")
            elif event.input == carb.input.KeyboardInput.KEY_3:
                self._active_finger = 3
                print(f"[HandKeyboard] Active finger: Ring")
            elif event.input == carb.input.KeyboardInput.KEY_4:
                self._active_finger = 4
                print(f"[HandKeyboard] Active finger: Little")
            elif event.input == carb.input.KeyboardInput.KEY_5:
                self._active_finger = 5
                print(f"[HandKeyboard] Active finger: Thumb")
            elif event.input == carb.input.KeyboardInput.O:
                self._joint_targets[:] = 0.0
                print("[HandKeyboard] Open hand")
            elif event.input == carb.input.KeyboardInput.P:
                self._joint_targets[:] = _POWER_GRASP
                print("[HandKeyboard] Power grasp")
            elif event.input == carb.input.KeyboardInput.L:
                self._joint_targets[:] = 0.0
                print("[HandKeyboard] Zeroed all joints")
            elif event.input == carb.input.KeyboardInput.R:
                if "R" in self._callbacks:
                    self._callbacks["R"]()

        return True


@dataclass
class HandKeyboardCfg(DeviceCfg):
    """Configuration for the Shadow Hand keyboard controller.

    Attributes:
        sensitivity: Joint angle increment per key press step.
        sim_device: Simulation device string.
    """

    sensitivity: float = 0.02
    sim_device: str = "cuda:0"

    def __post_init__(self):
        self.class_type = HandKeyboard
