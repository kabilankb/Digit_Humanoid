"""Event functions for the Digit pick-and-place task.

Handles reset events and domain randomization.
Reference: IsaacLab/source/isaaclab_tasks/.../pick_place/mdp/pick_place_events.py
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def reset_object_pose_uniform(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """Reset the object to a random position uniformly within the given ranges.

    Args:
        env: The environment instance.
        env_ids: The environment IDs to reset.
        pose_range: Dict with keys ``x``, ``y``, ``z``, ``roll``, ``pitch``, ``yaw``.
        object_cfg: Configuration for the object asset.
    """
    obj = env.scene[object_cfg.name]
    root_states = obj.data.default_root_state[env_ids].clone()

    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=obj.device)

    rand_samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=obj.device
    )
    orientations_delta = math_utils.quat_from_euler_xyz(
        rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + rand_samples[:, 0:3]
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)

    obj.write_root_pose_to_sim(
        torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )
