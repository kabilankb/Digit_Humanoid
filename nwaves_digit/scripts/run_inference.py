"""Run inference with a trained policy on the Digit pick-and-place task.

This script loads a trained robomimic checkpoint and evaluates it in the
Isaac Lab simulation environment.

Usage:
    python scripts/run_inference.py \
        --task Isaac-PickPlace-Digit-Abs-v0 \
        --checkpoint ./logs/robomimic/.../model_epoch_2000.pth \
        --num_rollouts 10 --horizon 800

Reference: IsaacLab/scripts/imitation_learning/robomimic/play.py
"""

import argparse
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate trained policy for Digit pick-and-place.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth).")
parser.add_argument("--horizon", type=int, default=800, help="Step horizon per rollout.")
parser.add_argument("--num_rollouts", type=int, default=1, help="Number of evaluation rollouts.")
parser.add_argument("--seed", type=int, default=101, help="Random seed.")
parser.add_argument("--norm_factor_min", type=float, default=None, help="Action normalization min.")
parser.add_argument("--norm_factor_max", type=float, default=None, help="Action normalization max.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import copy
import random

import gymnasium as gym
import numpy as np
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import torch

# Register Digit environments
import envs  # noqa: F401

from isaaclab_tasks.utils import parse_env_cfg


def rollout(policy, env, success_term, horizon, device):
    """Perform a single rollout and check for success.

    Args:
        policy: Trained robomimic policy.
        env: IsaacLab environment.
        success_term: Success termination condition.
        horizon: Maximum steps per rollout.
        device: Torch device.

    Returns:
        Tuple of (success: bool, trajectory: dict).
    """
    policy.start_episode()
    obs_dict, _ = env.reset()
    traj = dict(actions=[], obs=[], next_obs=[])

    for i in range(horizon):
        # Prepare observations
        obs = copy.deepcopy(obs_dict["policy"])
        for ob in obs:
            obs[ob] = torch.squeeze(obs[ob])

        traj["obs"].append(obs)

        # Compute actions from policy
        actions = policy(obs)

        # Unnormalize if needed
        if args_cli.norm_factor_min is not None and args_cli.norm_factor_max is not None:
            actions = (
                (actions + 1) * (args_cli.norm_factor_max - args_cli.norm_factor_min)
            ) / 2 + args_cli.norm_factor_min

        actions = torch.from_numpy(actions).to(device=device).view(1, env.action_space.shape[1])

        # Step environment
        obs_dict, _, terminated, truncated, _ = env.step(actions)
        obs = obs_dict["policy"]

        traj["actions"].append(actions.tolist())
        traj["next_obs"].append(obs)

        # Check success
        if bool(success_term.func(env, **success_term.params)[0]):
            return True, traj
        elif terminated or truncated:
            return False, traj

    return False, traj


def main():
    # Configure environment
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=1,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.terminations.time_out = None
    env_cfg.recorders = None

    # Extract success term
    success_term = env_cfg.terminations.success
    env_cfg.terminations.success = None

    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # Set seeds
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    random.seed(args_cli.seed)

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)

    # Run rollouts
    results = []
    for trial in range(args_cli.num_rollouts):
        print(f"[INFO] Starting trial {trial + 1}/{args_cli.num_rollouts}")
        policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=device)
        success, traj = rollout(policy, env, success_term, args_cli.horizon, device)
        results.append(success)
        print(f"[INFO] Trial {trial + 1}: {'SUCCESS' if success else 'FAIL'}")

    # Print summary
    num_success = results.count(True)
    print(f"\n{'='*50}")
    print(f"Results: {num_success}/{len(results)} successful")
    print(f"Success rate: {num_success / len(results):.1%}")
    print(f"{'='*50}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
