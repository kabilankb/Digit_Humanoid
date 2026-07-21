"""Termination configuration for Shadow Hand VR manipulation."""

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)

    # Object fell off the table
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.3, "asset_cfg": SceneEntityCfg("object")},
    )

    # Grasp success: object lifted above threshold height
    success = DoneTerm(
        func=mdp.task_done_grasp,
        params={"lift_height": 1.1},
    )
