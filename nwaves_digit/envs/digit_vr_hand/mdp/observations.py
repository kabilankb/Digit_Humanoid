"""Observation functions for the Shadow Hand VR manipulation task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def get_fingertip_positions(
    env: ManagerBasedRLEnv,
    fingertip_body_names: list[str],
) -> torch.Tensor:
    """Get fingertip positions in world frame relative to env origin.

    Returns: (num_envs, 5*3) tensor of 5 fingertip xyz positions.
    """
    body_pos_w = env.scene["robot"].data.body_pos_w
    positions = []
    for name in fingertip_body_names:
        idx = env.scene["robot"].data.body_names.index(name)
        pos = body_pos_w[:, idx] - env.scene.env_origins
        positions.append(pos)
    return torch.cat(positions, dim=1)


def fingertip_to_object_obs(
    env: ManagerBasedRLEnv,
    fingertip_body_names: list[str],
) -> torch.Tensor:
    """Get vectors from each fingertip to the object center.

    Returns: (num_envs, 5*3) tensor of 5 fingertip-to-object vectors.
    """
    body_pos_w = env.scene["robot"].data.body_pos_w
    object_pos = env.scene["object"].data.root_pos_w - env.scene.env_origins
    vectors = []
    for name in fingertip_body_names:
        idx = env.scene["robot"].data.body_names.index(name)
        tip_pos = body_pos_w[:, idx] - env.scene.env_origins
        vectors.append(object_pos - tip_pos)
    return torch.cat(vectors, dim=1)


def get_fingertip_contact_forces(
    env: ManagerBasedRLEnv,
    fingertip_body_names: list[str],
) -> torch.Tensor:
    """Get contact force magnitudes at each fingertip.

    Returns: (num_envs, 5) tensor of force magnitudes.
    """
    net_forces = env.scene["contact_sensors"].data.net_forces_w_history[:, 0]
    forces = []
    sensor_body_names = env.scene["contact_sensors"].data.body_names
    for name in fingertip_body_names:
        if name in sensor_body_names:
            idx = sensor_body_names.index(name)
            force_mag = torch.norm(net_forces[:, idx], dim=-1, keepdim=True)
            forces.append(force_mag)
    if forces:
        return torch.cat(forces, dim=1)
    return torch.zeros(env.num_envs, len(fingertip_body_names), device=env.device)
