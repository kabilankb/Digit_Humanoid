"""Generate augmented dataset using MimicGen from annotated demonstrations.

This script takes a small set of annotated human demonstrations and uses MimicGen
to generate a much larger training dataset by adapting the demonstrations to
varied scene configurations (object poses, etc.).

Usage:
    python scripts/generate_mimicgen_dataset.py \
        --task Isaac-PickPlace-Digit-Abs-v0 \
        --input_file ./datasets/digit_demos_annotated.hdf5 \
        --output_file ./datasets/digit_mimicgen_dataset.hdf5 \
        --generation_num_trials 1000 --num_envs 4

Reference: IsaacLab/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py
"""

import argparse
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Generate MimicGen dataset for Digit pick-and-place.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--generation_num_trials", type=int, default=None, help="Number of demos to generate.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments.")
parser.add_argument("--input_file", type=str, required=True, help="Path to annotated source dataset.")
parser.add_argument(
    "--output_file", type=str, default="./datasets/digit_mimicgen_dataset.hdf5",
    help="Path to export generated dataset.",
)
parser.add_argument("--pause_subtask", action="store_true", help="Pause after every subtask (debug).")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import asyncio
import inspect
import logging
import os
import random

import gymnasium as gym
import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLMimicEnv

import isaaclab_mimic.envs  # noqa: F401

from isaaclab_mimic.datagen.generation import env_loop, setup_async_generation, setup_env_config
from isaaclab_mimic.datagen.utils import get_env_name_from_dataset, setup_output_paths

import envs  # noqa: F401

logger = logging.getLogger(__name__)


def main():
    num_envs = args_cli.num_envs

    # Setup output paths
    output_dir, output_file_name = setup_output_paths(args_cli.output_file)
    task_name = args_cli.task
    if task_name:
        task_name = args_cli.task.split(":")[-1]
    env_name = task_name or get_env_name_from_dataset(args_cli.input_file)

    # Configure environment
    env_cfg, success_term = setup_env_config(
        env_name=env_name,
        output_dir=output_dir,
        output_file_name=output_file_name,
        num_envs=num_envs,
        device=args_cli.device,
        generation_num_trials=args_cli.generation_num_trials,
    )

    # Create environment
    env = gym.make(env_name, cfg=env_cfg).unwrapped

    if not isinstance(env, ManagerBasedRLMimicEnv):
        raise ValueError("The environment must derive from ManagerBasedRLMimicEnv")

    # Check for deprecated API signatures
    if "action_noise_dict" not in inspect.signature(env.target_eef_pose_to_action).parameters:
        logger.warning(
            f'The "noise" parameter in "{env_name}" environment\'s mimic API '
            '"target_eef_pose_to_action" is deprecated. Update to use action_noise_dict.'
        )

    # Set seeds
    random.seed(env.cfg.datagen_config.seed)
    np.random.seed(env.cfg.datagen_config.seed)
    torch.manual_seed(env.cfg.datagen_config.seed)

    env.reset()

    # Setup async data generation
    async_components = setup_async_generation(
        env=env,
        num_envs=num_envs,
        input_file=args_cli.input_file,
        success_term=success_term,
        pause_subtask=args_cli.pause_subtask,
        motion_planners=None,
    )

    try:
        data_gen_tasks = asyncio.ensure_future(asyncio.gather(*async_components["tasks"]))
        env_loop(
            env,
            async_components["reset_queue"],
            async_components["action_queue"],
            async_components["info_pool"],
            async_components["event_loop"],
        )
    except asyncio.CancelledError:
        print("Tasks were cancelled.")
    finally:
        data_gen_tasks.cancel()
        try:
            async_components["event_loop"].run_until_complete(data_gen_tasks)
        except asyncio.CancelledError:
            print("Remaining async tasks cancelled and cleaned up.")

    env.close()
    print(f"Dataset generation complete. Output: {args_cli.output_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    simulation_app.close()
