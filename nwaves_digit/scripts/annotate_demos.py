"""Annotate recorded demonstrations with subtask signals for MimicGen.

This script replays recorded demonstrations and adds mimic annotations
(subtask termination/start signals) required for MimicGen dataset generation.

Usage:
    # Automatic annotation (requires get_subtask_term_signals implementation):
    python scripts/annotate_demos.py --task Isaac-PickPlace-Digit-Abs-v0 \
        --input_file ./datasets/digit_demos.hdf5 \
        --output_file ./datasets/digit_demos_annotated.hdf5 --auto

    # Manual annotation (mark subtask boundaries via keyboard):
    python scripts/annotate_demos.py --task Isaac-PickPlace-Digit-Abs-v0 \
        --input_file ./datasets/digit_demos.hdf5 \
        --output_file ./datasets/digit_demos_annotated.hdf5

Reference: IsaacLab/scripts/imitation_learning/isaaclab_mimic/annotate_demos.py
"""

import argparse
import contextlib
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Annotate demonstrations for Digit pick-and-place.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--input_file", type=str, default="./datasets/digit_demos.hdf5",
    help="Input dataset file to annotate.",
)
parser.add_argument(
    "--output_file", type=str, default="./datasets/digit_demos_annotated.hdf5",
    help="Output annotated dataset file.",
)
parser.add_argument("--auto", action="store_true", default=False, help="Automatically annotate subtasks.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

from isaaclab.envs import ManagerBasedRLMimicEnv
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

import envs  # noqa: F401

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

# Keyboard state
is_paused = False
current_action_index = 0
marked_subtask_action_indices = []
skip_episode = False


def play_cb():
    global is_paused
    is_paused = False


def pause_cb():
    global is_paused
    is_paused = True


def skip_episode_cb():
    global skip_episode
    skip_episode = True


def mark_subtask_cb():
    global current_action_index, marked_subtask_action_indices
    marked_subtask_action_indices.append(current_action_index)
    print(f"Marked subtask signal at action index: {current_action_index}")


class PreStepDatagenInfoRecorder(RecorderTerm):
    """Records datagen info (EEF poses, object poses, target poses) at each step."""

    def record_pre_step(self):
        eef_pose_dict = {}
        for eef_name in self._env.cfg.subtask_configs.keys():
            eef_pose_dict[eef_name] = self._env.get_robot_eef_pose(eef_name=eef_name)

        datagen_info = {
            "object_pose": self._env.get_object_poses(),
            "eef_pose": eef_pose_dict,
            "target_eef_pose": self._env.action_to_target_eef_pose(self._env.action_manager.action),
        }
        return "obs/datagen_info", datagen_info


@configclass
class PreStepDatagenInfoRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = PreStepDatagenInfoRecorder


class PreStepSubtaskTermsObservationsRecorder(RecorderTerm):
    """Records subtask completion signals at each step."""

    def record_pre_step(self):
        return "obs/datagen_info/subtask_term_signals", self._env.get_subtask_term_signals()


@configclass
class PreStepSubtaskTermsObservationsRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = PreStepSubtaskTermsObservationsRecorder


@configclass
class MimicRecorderManagerCfg(ActionStateRecorderManagerCfg):
    """Mimic-specific recorder terms."""
    record_pre_step_datagen_info = PreStepDatagenInfoRecorderCfg()
    record_pre_step_subtask_term_signals = PreStepSubtaskTermsObservationsRecorderCfg()


def replay_episode(env, episode, success_term=None):
    """Replay an episode and optionally check for success."""
    global current_action_index, skip_episode, is_paused

    initial_state = episode.data["initial_state"]
    actions = episode.data["actions"]
    env.sim.reset()
    env.recorder_manager.reset()
    env.reset_to(initial_state, None, is_relative=True)

    first_action = True
    for action_index, action in enumerate(actions):
        current_action_index = action_index
        if first_action:
            first_action = False
        else:
            while is_paused or skip_episode:
                env.sim.render()
                if skip_episode:
                    return False
                continue
        action_tensor = torch.Tensor(action).reshape([1, action.shape[0]])
        env.step(action_tensor)

    if success_term is not None:
        if not bool(success_term.func(env, **success_term.params)[0]):
            return False
    return True


def main():
    global is_paused, current_action_index, marked_subtask_action_indices

    if not os.path.exists(args_cli.input_file):
        raise FileNotFoundError(f"Input dataset file {args_cli.input_file} does not exist.")

    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(args_cli.input_file)
    env_name = dataset_file_handler.get_env_name()
    episode_count = dataset_file_handler.get_num_episodes()

    if episode_count == 0:
        print("No episodes found in the dataset.")
        return 0

    output_dir = os.path.dirname(args_cli.output_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.output_file))[0]
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if args_cli.task is not None:
        env_name = args_cli.task.split(":")[-1]

    env_cfg = parse_env_cfg(env_name, device=args_cli.device, num_envs=1)
    env_cfg.env_name = env_name

    # Extract success term
    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None

    env_cfg.terminations = None

    # Setup recorder
    env_cfg.recorders = MimicRecorderManagerCfg()
    if not args_cli.auto:
        env_cfg.recorders.record_pre_step_subtask_term_signals = None
    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_file_name

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # Setup keyboard for manual mode
    if not args_cli.headless:
        from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
        keyboard = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
        keyboard.add_callback("N", play_cb)
        keyboard.add_callback("B", pause_cb)
        keyboard.add_callback("Q", skip_episode_cb)
        if not args_cli.auto:
            keyboard.add_callback("S", mark_subtask_cb)
        keyboard.reset()

    env.reset()

    exported_count = 0
    with contextlib.suppress(KeyboardInterrupt) and torch.inference_mode():
        while simulation_app.is_running() and not simulation_app.is_exiting():
            for episode_index, episode_name in enumerate(dataset_file_handler.get_episode_names()):
                print(f"\nAnnotating episode #{episode_index} ({episode_name})")
                episode = dataset_file_handler.load_episode(episode_name, env.device)

                success = replay_episode(env, episode, success_term)

                if success and not skip_episode:
                    env.recorder_manager.set_success_to_episodes(
                        None, torch.tensor([[True]], dtype=torch.bool, device=env.device)
                    )
                    env.recorder_manager.export_episodes()
                    exported_count += 1
                    print(f"\tExported annotated episode ({exported_count} total).")
                else:
                    print("\tSkipped episode.")
            break

    print(f"\nExported {exported_count} annotated episodes.")
    env.close()
    return exported_count


if __name__ == "__main__":
    count = main()
    simulation_app.close()
