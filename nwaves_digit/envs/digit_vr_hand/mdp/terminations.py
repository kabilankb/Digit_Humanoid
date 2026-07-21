"""Termination functions for the Shadow Hand VR manipulation task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def task_done_grasp(
    env: ManagerBasedRLEnv,
    lift_height: float = 1.1,
    min_vel: float = 0.15,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Task is done when the object is lifted above a threshold height and is stable.

    Args:
        env: The RL environment instance.
        lift_height: Minimum height of the object for success.
        min_vel: Maximum velocity magnitude for the object to be considered stable.
        object_cfg: Configuration for the object entity.

    Returns:
        Boolean tensor indicating which environments completed the task.
    """
    obj: RigidObject = env.scene[object_cfg.name]

    object_height = obj.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    object_vel = torch.norm(obj.data.root_vel_w[:, :3], dim=-1)

    done = torch.logical_and(object_height > lift_height, object_vel < min_vel)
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
