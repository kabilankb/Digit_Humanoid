"""Termination functions for the Digit pick-and-place task.

Reference: IsaacLab/source/isaaclab_tasks/.../pick_place/mdp/terminations.py
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def task_done_pick_place(
    env: ManagerBasedRLEnv,
    task_link_name: str = "",
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    right_eef_max_x: float = 0.26,
    min_x: float = 0.40,
    max_x: float = 0.85,
    min_y: float = 0.35,
    max_y: float = 0.60,
    max_height: float = 1.10,
    min_vel: float = 0.20,
) -> torch.Tensor:
    """Determine if the pick-and-place task is complete.

    Checks:
    1. Object is within the target x/y range
    2. Object is below a minimum height
    3. Object velocity is below threshold
    4. Robot EEF is retracted back towards body

    Args:
        env: The RL environment instance.
        task_link_name: Name of the link to check for retraction.
        object_cfg: Configuration for the object entity.
        right_eef_max_x: Maximum x position of the task link for completion.
        min_x: Minimum x position of the object for completion.
        max_x: Maximum x position of the object for completion.
        min_y: Minimum y position of the object for completion.
        max_y: Maximum y position of the object for completion.
        max_height: Maximum height of the object for completion.
        min_vel: Minimum velocity magnitude of the object for completion.

    Returns:
        Boolean tensor indicating which environments completed the task.
    """
    if task_link_name == "":
        raise ValueError("task_link_name must be provided to task_done_pick_place")

    object: RigidObject = env.scene[object_cfg.name]

    # Object position relative to environment origin
    object_x = object.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    object_y = object.data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    object_height = object.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    object_vel = torch.abs(object.data.root_vel_w)

    # EEF position relative to environment origin
    robot_body_pos_w = env.scene["robot"].data.body_pos_w
    eef_idx = env.scene["robot"].data.body_names.index(task_link_name)
    eef_x = robot_body_pos_w[:, eef_idx, 0] - env.scene.env_origins[:, 0]

    # Check all success conditions
    done = object_x < max_x
    done = torch.logical_and(done, object_x > min_x)
    done = torch.logical_and(done, object_y < max_y)
    done = torch.logical_and(done, object_y > min_y)
    done = torch.logical_and(done, object_height < max_height)
    done = torch.logical_and(done, eef_x < right_eef_max_x)
    done = torch.logical_and(done, object_vel[:, 0] < min_vel)
    done = torch.logical_and(done, object_vel[:, 1] < min_vel)
    done = torch.logical_and(done, object_vel[:, 2] < min_vel)

    return done


def root_height_below_minimum(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate if the asset root height falls below a minimum."""
    asset: RigidObject = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return height < minimum_height
