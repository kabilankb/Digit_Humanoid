"""Record demonstrations for Digit pick-and-place via teleoperation.

Supports:
  - keyboard: Dual-arm keyboard control (TAB to switch arms)
  - xr: OpenXR hand tracking (both arms simultaneously, requires x86 + VR headset)

Both modes output 14D absolute EEF poses [left_pos(3)+quat(4), right_pos(3)+quat(4)]
which the environment's DifferentialInverseKinematics action converts to joint positions.

Usage:
    # Keyboard teleoperation
    python scripts/record_demos.py --task Isaac-PickPlace-Digit-Abs-v0 \
        --teleop_device keyboard --dataset_file ./datasets/digit_demos.hdf5

    # XR hand tracking (requires --xr flag, x86 platform with VR headset)
    python scripts/record_demos.py --task Isaac-PickPlace-Digit-Abs-v0 \
        --teleop_device xr --xr --dataset_file ./datasets/digit_demos.hdf5

Reference: IsaacLab/scripts/tools/record_demos.py
"""

import argparse
import contextlib
import logging
import os
import sys
import time

# Add project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from isaaclab.app import AppLauncher

# CLI arguments
parser = argparse.ArgumentParser(description="Record demonstrations for Digit pick-and-place.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument(
    "--teleop_device", type=str, default="keyboard",
    help="Teleoperation device: keyboard (dual-arm), xr (hand tracking).",
)
parser.add_argument(
    "--dataset_file", type=str, default="./datasets/digit_demos.hdf5",
    help="File path to export recorded demos.",
)
parser.add_argument("--step_hz", type=int, default=30, help="Environment stepping rate in Hz.")
parser.add_argument("--num_demos", type=int, default=0, help="Number of demos to record (0=infinite).")
parser.add_argument(
    "--num_success_steps", type=int, default=10,
    help="Number of continuous successful steps to conclude a demo.",
)

# Append IsaacLab AppLauncher args and parse
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Enable XR if xr device selected
if "xr" in args_cli.teleop_device.lower():
    vars(args_cli)["xr"] = True

# Launch simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import carb
import omni

import gymnasium as gym
import torch

from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode

# Register Digit environments
import envs  # noqa: F401

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

logger = logging.getLogger(__name__)


class RateLimiter:
    """Enforce a fixed rate in the demo recording loop."""

    def __init__(self, hz: int):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.033, self.sleep_duration)

    def sleep(self, env):
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()
        self.last_time = self.last_time + self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def create_teleop_device(env_cfg, device_name: str, callbacks: dict):
    """Create teleoperation device from env config.

    Args:
        env_cfg: Environment config with teleop_devices field.
        device_name: Name of the device ("keyboard" or "xr").
        callbacks: Dict of key→function callbacks to register.

    Returns:
        Teleop device instance.
    """
    if hasattr(env_cfg, "teleop_devices") and device_name in env_cfg.teleop_devices.devices:
        device_cfg = env_cfg.teleop_devices.devices[device_name]
        if hasattr(device_cfg, "class_type"):
            device_cls = device_cfg.class_type
        else:
            from isaaclab.devices.openxr import OpenXRDevice
            device_cls = OpenXRDevice

        # Build retargeters if present
        retargeters = []
        if hasattr(device_cfg, "retargeters") and device_cfg.retargeters:
            for ret_cfg in device_cfg.retargeters:
                ret_cls = ret_cfg.retargeter_type
                if ret_cls is not None:
                    retargeters.append(ret_cls(ret_cfg))

        if retargeters:
            device = device_cls(cfg=device_cfg, retargeters=retargeters)
        else:
            device = device_cls(cfg=device_cfg)

        for key, func in callbacks.items():
            device.add_callback(key, func)

        print(f"Created teleop device: {device}")
        return device

    # Fallback to keyboard
    from devices import DualArmKeyboard, DualArmKeyboardCfg

    print(f"Device '{device_name}' not available, falling back to keyboard")
    device = DualArmKeyboard(DualArmKeyboardCfg(
        pos_sensitivity=0.05,
        rot_sensitivity=0.05,
    ))
    for key, func in callbacks.items():
        device.add_callback(key, func)
    return device


def main():
    # Rate limiter (XR handles its own rate)
    rate_limiter = None if getattr(args_cli, "xr", False) else RateLimiter(args_cli.step_hz)

    # Setup output directories
    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Parse and configure environment
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.env_name = args_cli.task.split(":")[-1]

    # XR performance: reduce GPU load so the headset gets smooth frames.
    # Each sim.render() is a stereo XR frame — minimize how many happen per loop.
    is_xr = getattr(args_cli, "xr", False)
    if is_xr:
        try:
            from isaaclab.devices.openxr import remove_camera_configs
            env_cfg = remove_camera_configs(env_cfg)
        except (ImportError, Exception):
            pass

        env_cfg.enable_cameras = False
        # Reduce decimation so each env.step() finishes faster → more frequent XR frames.
        env_cfg.decimation = 2
        # Skip all renders inside env.step(); only our main-loop render() submits XR frames.
        env_cfg.sim.render_interval = env_cfg.decimation + 1

        settings = carb.settings.get_settings()
        settings.set_bool("/app/hydra/renderSettings/useUsdAttributes", False)
        settings.set_bool("/rtx/hydra/cameras/enabled", False)
        settings.set_string("/rtx/rendermode", "RaytracedLighting")
        settings.set_string("/persistent/xr/profile/ar/renderQuality", "performance")
        settings.set_int("/rtx/directLighting/sampledLighting/autoMode", 0)
        settings.set_int("/rtx/directLighting/sampledLighting/samplesPerPixel", 1)
        settings.set_bool("/rtx/post/aa/op", False)
        settings.set_bool("/rtx/post/motionblur/enabled", False)
        settings.set_bool("/rtx/ambientOcclusion/enabled", False)
        settings.set_bool("/rtx/reflections/enabled", False)
        settings.set_bool("/rtx/translucency/enabled", False)
        settings.set_bool("/rtx/indirectDiffuse/enabled", False)
        settings.set_int("/rtx/post/dlss/execMode", 0)
        settings.set_int("/rtx/shadows/sampleCount", 1)
        print("[INFO] XR mode: decimation=2, 1 render/step, post-fx off")

    # Extract success term for manual checking
    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None

    # Disable timeout termination (let human control episode length)
    env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False

    # Configure recorder manager
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_file_name
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # Deactivate USD-embedded cameras on the Digit robot (chest, pelvis cameras)
    if is_xr:
        try:
            stage = omni.usd.get_context().get_stage()
            for prim in stage.Traverse():
                if prim.GetTypeName() == "Camera" and any(
                    p in str(prim.GetPath()) for p in [
                        "chest_camera", "pelvis_camera"
                    ]
                ):
                    prim.SetActive(False)
        except Exception:
            pass

    total_action_dim = env.action_space.shape[1]
    print(f"\nAction space: total={total_action_dim}")

    from isaaclab.utils import math as math_utils
    _robot = env.scene["robot"]

    # Detect control mode: IK-based (Digit dual-arm) vs joint-position (Shadow Hand)
    _is_joint_pos_mode = False
    try:
        _left_body_idx = _robot.find_bodies("left_arm_wrist_yaw")[0][0]
        _right_body_idx = _robot.find_bodies("right_arm_wrist_yaw")[0][0]
    except (ValueError, IndexError):
        # Not a Digit robot — use direct joint position mode (no EEF calibration)
        _is_joint_pos_mode = True
        _left_body_idx = 0
        _right_body_idx = 0

    def _get_eef_pose():
        """Get current EEF poses in body frame as 14D tensor [l_pos, l_quat, r_pos, r_quat].
        For joint-position mode, returns current joint positions instead."""
        if _is_joint_pos_mode:
            return _robot.data.joint_pos[0, :total_action_dim].to(env.device)
        root_pos = _robot.data.root_pos_w
        root_quat = _robot.data.root_quat_w
        l_pos_b, l_quat_b = math_utils.subtract_frame_transforms(
            root_pos, root_quat,
            _robot.data.body_pos_w[0, _left_body_idx].unsqueeze(0),
            _robot.data.body_quat_w[0, _left_body_idx].unsqueeze(0),
        )
        r_pos_b, r_quat_b = math_utils.subtract_frame_transforms(
            root_pos, root_quat,
            _robot.data.body_pos_w[0, _right_body_idx].unsqueeze(0),
            _robot.data.body_quat_w[0, _right_body_idx].unsqueeze(0),
        )
        return torch.cat([l_pos_b[0], l_quat_b[0], r_pos_b[0], r_quat_b[0]]).to(env.device)

    # Recording state
    should_reset = False
    teleop_enabled = False
    teleop_just_started = False
    # Calibration offsets: position is additive, orientation is multiplicative
    _pos_offset_left = torch.zeros(3, device=env.device)
    _pos_offset_right = torch.zeros(3, device=env.device)
    _quat_offset_left = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)  # identity
    _quat_offset_right = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    current_demo_count = 0
    success_step_count = 0

    def reset_cb():
        nonlocal should_reset
        should_reset = True

    # Create teleop device
    teleop = create_teleop_device(
        env_cfg,
        args_cli.teleop_device,
        callbacks={"R": reset_cb},
    )

    # Keyboard listener for Start/Stop (S) and Reset (R)
    _appwindow = omni.appwindow.get_default_app_window()
    _input = carb.input.acquire_input_interface()
    _keyboard = _appwindow.get_keyboard()

    def _on_keyboard(event, *args):
        nonlocal teleop_enabled, teleop_just_started, should_reset
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "S":
                teleop_enabled = not teleop_enabled
                if teleop_enabled:
                    teleop_just_started = True
                state = "ENABLED" if teleop_enabled else "DISABLED"
                print(f"\n  >> Teleoperation {state}")
            elif event.input.name == "R":
                should_reset = True
                teleop_enabled = False
                print("\n  >> Reset episode")
        return True

    _kb_sub = _input.subscribe_to_keyboard_events(_keyboard, _on_keyboard)

    # Reset environment
    env.sim.reset()
    env.reset()
    teleop.reset()

    print(f"\nRecording demos for {args_cli.task}")
    print(f"Teleop device: {args_cli.teleop_device}")
    print("\nControls:")
    print("  S = Start/Stop teleoperation (arms hold pose until started)")
    print("  R = Reset episode\n")
    print("  >> Teleoperation DISABLED — press S to start\n")

    with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
        while simulation_app.is_running():
            # Always poll teleop to keep XR tracking data fresh
            raw_action = teleop.advance()

            if raw_action.shape[0] < total_action_dim:
                pad = torch.zeros(total_action_dim - raw_action.shape[0], device=env.device)
                raw_action = torch.cat([raw_action.to(env.device), pad])
            elif raw_action.shape[0] > total_action_dim:
                raw_action = raw_action[:total_action_dim].to(env.device)
            else:
                raw_action = raw_action.to(env.device)

            if teleop_enabled:
                if _is_joint_pos_mode:
                    # Joint-position mode: pass actions directly (no calibration needed)
                    action = raw_action
                    if teleop_just_started:
                        teleop_just_started = False
                        print("  >> Teleop started (joint position mode)")
                else:
                    # IK mode: calibrate so arms don't jump on first frame
                    if teleop_just_started:
                        eef = _get_eef_pose()
                        _pos_offset_left[:] = eef[0:3] - raw_action[0:3]
                        _pos_offset_right[:] = eef[7:10] - raw_action[7:10]
                        _quat_offset_left[:] = math_utils.quat_mul(
                            eef[3:7].unsqueeze(0),
                            math_utils.quat_conjugate(raw_action[3:7].unsqueeze(0)),
                        ).squeeze(0)
                        _quat_offset_right[:] = math_utils.quat_mul(
                            eef[10:14].unsqueeze(0),
                            math_utils.quat_conjugate(raw_action[10:14].unsqueeze(0)),
                        ).squeeze(0)
                        teleop_just_started = False
                        print("  >> Calibrated: position + orientation offset applied")

                    l_pos = raw_action[0:3] + _pos_offset_left
                    l_quat = math_utils.quat_mul(
                        _quat_offset_left.unsqueeze(0), raw_action[3:7].unsqueeze(0)
                    ).squeeze(0)
                    r_pos = raw_action[7:10] + _pos_offset_right
                    r_quat = math_utils.quat_mul(
                        _quat_offset_right.unsqueeze(0), raw_action[10:14].unsqueeze(0)
                    ).squeeze(0)
                    action = torch.cat([l_pos, l_quat, r_pos, r_quat])
            else:
                # Teleop disabled — hold current pose
                action = _get_eef_pose()

            actions = action.unsqueeze(0).repeat(env.num_envs, 1)
            env.step(actions)

            # Check success
            if success_term is not None:
                if bool(success_term.func(env, **success_term.params)[0]):
                    success_step_count += 1
                    if success_step_count >= args_cli.num_success_steps:
                        env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
                        env.recorder_manager.set_success_to_episodes(
                            [0], torch.tensor([[True]], dtype=torch.bool, device=env.device)
                        )
                        env.recorder_manager.export_episodes([0])
                        should_reset = True
                        print("Success! Demo recorded.")
                else:
                    success_step_count = 0

            # Update demo count
            if env.recorder_manager.exported_successful_episode_count > current_demo_count:
                current_demo_count = env.recorder_manager.exported_successful_episode_count
                print(f"Recorded {current_demo_count} successful demonstrations.")

            # Check if done
            if args_cli.num_demos > 0 and current_demo_count >= args_cli.num_demos:
                print(f"All {current_demo_count} demonstrations recorded.")
                break

            # Handle reset
            if should_reset:
                teleop_enabled = False
                _pos_offset_left[:] = 0.0
                _pos_offset_right[:] = 0.0
                _quat_offset_left[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
                _quat_offset_right[:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
                env.sim.reset()
                env.recorder_manager.reset()
                env.reset()
                teleop.reset()
                success_step_count = 0
                should_reset = False
                print("  >> Episode reset. Press S to start teleoperation.")

            if env.sim.is_stopped():
                break

            if rate_limiter:
                rate_limiter.sleep(env)
            else:
                env.sim.render()

    env.close()
    print(f"Session complete: {current_demo_count} demos saved to {args_cli.dataset_file}")


if __name__ == "__main__":
    main()
    simulation_app.close()
