"""Record demonstrations for Digit pick-and-place via teleoperation.

Supports:
  - keyboard: Dual-arm keyboard control (TAB to switch arms)
  - xr: OpenXR hand tracking (both arms simultaneously, requires x86 + VR headset)

Both modes output 12D SE(3) deltas [left_arm_6D, right_arm_6D] which the
environment's DifferentialInverseKinematics action converts to joint positions.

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
        device_cls = device_cfg.class_type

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

    total_action_dim = env.action_space.shape[1]
    print(f"\nAction space: total={total_action_dim}")

    # Recording state
    should_reset = False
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

    # Reset environment
    env.sim.reset()
    env.reset()
    teleop.reset()

    print(f"\nRecording demos for {args_cli.task}")
    print(f"Teleop device: {args_cli.teleop_device}")
    if args_cli.teleop_device == "keyboard":
        print("\nControls (Cartesian EEF control via IK):")
        print("  TAB         = Switch active arm (left / right)")
        print("  W/S         = Move EEF along X +/-")
        print("  A/D         = Move EEF along Y +/-")
        print("  Q/E         = Move EEF along Z +/-")
        print("  Z/X         = Rotate EEF roll +/-")
        print("  T/G         = Rotate EEF pitch +/-")
        print("  C/V         = Rotate EEF yaw +/-")
        print("  R           = Reset episode")
        print("  L           = Zero all deltas\n")
    elif "xr" in args_cli.teleop_device:
        print("\nXR hand tracking active — move both hands to control arms")
        print("  R           = Reset episode\n")

    with contextlib.suppress(KeyboardInterrupt) and torch.inference_mode():
        while simulation_app.is_running():
            # Get 12D SE(3) deltas: [left_6D, right_6D]
            action = teleop.advance()

            # Pad or trim to match action space
            if action.shape[0] < total_action_dim:
                pad = torch.zeros(total_action_dim - action.shape[0], device=env.device)
                action = torch.cat([action.to(env.device), pad])
            elif action.shape[0] > total_action_dim:
                action = action[:total_action_dim]
            else:
                action = action.to(env.device)

            actions = action.unsqueeze(0).repeat(env.num_envs, 1)

            # Step environment (IK conversion happens inside the action manager)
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
                env.sim.reset()
                env.recorder_manager.reset()
                env.reset()
                teleop.reset()
                success_step_count = 0
                should_reset = False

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
