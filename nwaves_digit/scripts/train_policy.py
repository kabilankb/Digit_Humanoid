"""Train a behavior cloning policy from demonstrations using robomimic.

This script loads an HDF5 demonstration dataset and trains a BC-RNN policy
for the Digit pick-and-place task.

Usage:
    python scripts/train_policy.py \
        --task Isaac-PickPlace-Digit-Abs-v0 \
        --algo bc \
        --dataset ./datasets/digit_mimicgen_dataset.hdf5 \
        --epochs 2000

Reference: IsaacLab/scripts/imitation_learning/robomimic/train.py
"""

import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from isaaclab.app import AppLauncher

# Launch headless for training
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

"""Rest everything follows."""

import argparse
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from collections import OrderedDict

import gymnasium as gym
import h5py
import numpy as np
import psutil
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.train_utils as TrainUtils
import torch
from robomimic.algo import algo_factory
from robomimic.config import Config, config_factory
from robomimic.utils.log_utils import DataLogger, PrintLogger
from torch.utils.data import DataLoader

# Register Digit environments
import envs  # noqa: F401


def normalize_hdf5_actions(config: Config, log_dir: str) -> str:
    """Normalize actions in HDF5 dataset to [-1, 1] range."""
    base, ext = os.path.splitext(config.train.data)
    normalized_path = base + "_normalized" + ext

    print(f"Creating normalized dataset at {normalized_path}")
    shutil.copyfile(config.train.data, normalized_path)

    with h5py.File(normalized_path, "r+") as f:
        dataset_paths = [f"/data/demo_{str(i)}/actions" for i in range(len(f["data"].keys()))]

        dataset = np.array(f[dataset_paths[0]]).flatten()
        for i, path in enumerate(dataset_paths):
            if i != 0:
                data = np.array(f[path]).flatten()
                dataset = np.append(dataset, data)

        max_val = np.max(dataset)
        min_val = np.min(dataset)

        for path in dataset_paths:
            data = np.array(f[path])
            normalized_data = 2 * ((data - min_val) / (max_val - min_val)) - 1
            del f[path]
            f[path] = normalized_data

        with open(os.path.join(log_dir, "normalization_params.txt"), "w") as nf:
            nf.write(f"min: {min_val}\n")
            nf.write(f"max: {max_val}\n")

    return normalized_path


def train(config: Config, device: str, log_dir: str, ckpt_dir: str, video_dir: str):
    """Train a model using the algorithm specified in config."""
    np.random.seed(config.train.seed)
    torch.manual_seed(config.train.seed)

    print("\n============= New Training Run with Config =============")
    print(config)
    print(f"\n>>> Logs: {log_dir}")
    print(f">>> Checkpoints: {ckpt_dir}")

    if config.experiment.logging.terminal_output_to_txt:
        logger = PrintLogger(os.path.join(log_dir, "log.txt"))
        sys.stdout = logger
        sys.stderr = logger

    ObsUtils.initialize_obs_utils_with_config(config)

    dataset_path = os.path.expanduser(config.train.data)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    print("\n============= Loaded Environment Metadata =============")
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=config.train.data)
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=config.train.data, all_obs_keys=config.all_obs_keys, verbose=True
    )

    if config.experiment.env is not None:
        env_meta["env_name"] = config.experiment.env

    # Create validation environments
    envs = OrderedDict()
    if config.experiment.rollout.enabled:
        env_names = [env_meta["env_name"]]
        if config.experiment.additional_envs is not None:
            for name in config.experiment.additional_envs:
                env_names.append(name)
        for env_name in env_names:
            env = EnvUtils.create_env_from_metadata(
                env_meta=env_meta, env_name=env_name, render=False,
                render_offscreen=config.experiment.render_video,
                use_image_obs=shape_meta["use_images"],
            )
            envs[env.name] = env

    # Setup training
    data_logger = DataLogger(log_dir, config=config, log_tb=config.experiment.logging.log_tb)
    model = algo_factory(
        algo_name=config.algo_name, config=config,
        obs_key_shapes=shape_meta["all_shapes"],
        ac_dim=shape_meta["ac_dim"], device=device,
    )

    with open(os.path.join(log_dir, "..", "config.json"), "w") as outfile:
        json.dump(config, outfile, indent=4)

    print("\n============= Model Summary =============")
    print(model)

    # Load training data
    trainset, validset = TrainUtils.load_data_for_training(config, obs_keys=shape_meta["all_obs_keys"])
    train_sampler = trainset.get_dataset_sampler()

    obs_normalization_stats = None
    if config.train.hdf5_normalize_obs:
        obs_normalization_stats = trainset.get_obs_normalization_stats()

    train_loader = DataLoader(
        dataset=trainset, sampler=train_sampler, batch_size=config.train.batch_size,
        shuffle=(train_sampler is None), num_workers=config.train.num_data_workers, drop_last=True,
    )

    valid_loader = None
    if config.experiment.validate:
        num_workers = min(config.train.num_data_workers, 1)
        valid_sampler = validset.get_dataset_sampler()
        valid_loader = DataLoader(
            dataset=validset, sampler=valid_sampler, batch_size=config.train.batch_size,
            shuffle=(valid_sampler is None), num_workers=num_workers, drop_last=True,
        )

    # Training loop
    best_valid_loss = None
    last_ckpt_time = time.time()
    train_num_steps = config.experiment.epoch_every_n_steps
    valid_num_steps = config.experiment.validation_epoch_every_n_steps

    for epoch in range(1, config.train.num_epochs + 1):
        step_log = TrainUtils.run_epoch(
            model=model, data_loader=train_loader, epoch=epoch, num_steps=train_num_steps
        )
        model.on_epoch_end(epoch)

        epoch_ckpt_name = f"model_epoch_{epoch}"

        # Checkpoint saving logic
        should_save_ckpt = False
        if config.experiment.save.enabled:
            time_check = (config.experiment.save.every_n_seconds is not None) and (
                time.time() - last_ckpt_time > config.experiment.save.every_n_seconds
            )
            epoch_check = (
                config.experiment.save.every_n_epochs is not None
                and epoch > 0
                and epoch % config.experiment.save.every_n_epochs == 0
            )
            epoch_list_check = epoch in config.experiment.save.epochs
            last_epoch_check = epoch == config.train.num_epochs
            should_save_ckpt = time_check or epoch_check or epoch_list_check or last_epoch_check

        if should_save_ckpt:
            last_ckpt_time = time.time()

        print(f"Train Epoch {epoch}")
        print(json.dumps(step_log, sort_keys=True, indent=4))
        for k, v in step_log.items():
            if k.startswith("Time_"):
                data_logger.record(f"Timing_Stats/Train_{k[5:]}", v, epoch)
            else:
                data_logger.record(f"Train/{k}", v, epoch)

        # Validation
        if config.experiment.validate and valid_loader is not None:
            with torch.no_grad():
                step_log = TrainUtils.run_epoch(
                    model=model, data_loader=valid_loader, epoch=epoch,
                    validate=True, num_steps=valid_num_steps
                )
            for k, v in step_log.items():
                if k.startswith("Time_"):
                    data_logger.record(f"Timing_Stats/Valid_{k[5:]}", v, epoch)
                else:
                    data_logger.record(f"Valid/{k}", v, epoch)

            print(f"Validation Epoch {epoch}")
            print(json.dumps(step_log, sort_keys=True, indent=4))

            valid_check = "Loss" in step_log
            if valid_check and (best_valid_loss is None or step_log["Loss"] <= best_valid_loss):
                best_valid_loss = step_log["Loss"]
                if config.experiment.save.enabled and config.experiment.save.on_best_validation:
                    epoch_ckpt_name += f"_best_validation_{best_valid_loss}"
                    should_save_ckpt = True

        if should_save_ckpt:
            TrainUtils.save_model(
                model=model, config=config, env_meta=env_meta, shape_meta=shape_meta,
                ckpt_path=os.path.join(ckpt_dir, epoch_ckpt_name + ".pth"),
                obs_normalization_stats=obs_normalization_stats,
            )

        # Log memory usage
        process = psutil.Process(os.getpid())
        mem_usage = int(process.memory_info().rss / 1000000)
        data_logger.record("System/RAM Usage (MB)", mem_usage, epoch)
        print(f"\nEpoch {epoch} Memory Usage: {mem_usage} MB\n")

    data_logger.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default=None, help="Override experiment name.")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset path.")
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--algo", type=str, default="bc", help="Algorithm name.")
    parser.add_argument("--log_dir", type=str, default="robomimic", help="Log directory.")
    parser.add_argument("--normalize_training_actions", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    args = parser.parse_args()

    if args.task is None:
        raise ValueError("Please provide a task name via --task.")

    # Load config from gym registry
    cfg_entry_point_key = f"robomimic_{args.algo}_cfg_entry_point"
    task_name = args.task.split(":")[-1]
    cfg_entry_point_file = gym.spec(task_name).kwargs.pop(cfg_entry_point_key)

    if cfg_entry_point_file is None:
        raise ValueError(f"No configuration found for task '{task_name}' with key '{cfg_entry_point_key}'.")

    if ":" in cfg_entry_point_file:
        mod_name, file_name = cfg_entry_point_file.split(":")
        mod = importlib.import_module(mod_name)
        mod_path = os.path.dirname(mod.__file__)
        config_file = os.path.join(mod_path, file_name)
    else:
        config_file = cfg_entry_point_file

    with open(config_file) as f:
        ext_cfg = json.load(f)
        config = config_factory(ext_cfg["algo_name"])
    with config.values_unlocked():
        config.update(ext_cfg)

    if args.dataset is not None:
        config.train.data = args.dataset
    if args.name is not None:
        config.experiment.name = args.name
    if args.epochs is not None:
        config.train.num_epochs = args.epochs

    config.train.output_dir = os.path.abspath(os.path.join("./logs", args.log_dir, args.task))

    log_dir, ckpt_dir, video_dir = TrainUtils.get_exp_dir(config)

    if args.normalize_training_actions:
        config.train.data = normalize_hdf5_actions(config, log_dir)

    device = TorchUtils.get_torch_device(try_to_use_cuda=config.train.cuda)
    config.lock()

    res_str = "finished run successfully!"
    try:
        train(config, device, log_dir, ckpt_dir, video_dir)
    except Exception as e:
        res_str = f"run failed with error:\n{e}\n\n{traceback.format_exc()}"
    print(res_str)


if __name__ == "__main__":
    main()
    simulation_app.close()
