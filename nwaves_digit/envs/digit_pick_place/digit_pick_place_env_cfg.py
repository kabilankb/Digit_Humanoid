"""Manager-based environment configuration for Digit V4 pick-and-place.

Reference: IsaacLab/source/isaaclab_tasks/.../pick_place/pickplace_gr1t2_env_cfg.py
"""

from isaaclab.devices.device_base import DevicesCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from .actions_cfg import ActionsCfg
from .events_cfg import EventCfg
from .observations_cfg import ObservationsCfg
from .scene_cfg import DigitPickPlaceSceneCfg
from .terminations_cfg import TerminationsCfg

from devices import DualArmKeyboardCfg, DigitRetargeterCfg


@configclass
class DigitPickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the Digit V4 pick-and-place environment."""

    # Scene settings
    scene: DigitPickPlaceSceneCfg = DigitPickPlaceSceneCfg(
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
    )

    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()

    # MDP settings
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    # Unused managers
    commands = None
    rewards = None
    curriculum = None

    def __post_init__(self):
        """Post initialization."""
        self.decimation = 6
        self.episode_length_s = 20.0
        self.sim.dt = 1 / 120  # 120Hz simulation
        self.sim.render_interval = 2
        self.viewer.eye = (2.0, 2.0, 2.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)
        self.enable_cameras = True

        # Teleop devices
        devices = {
            "keyboard": DualArmKeyboardCfg(
                pos_sensitivity=0.05,
                rot_sensitivity=0.05,
                sim_device=self.sim.device,
            ),
        }

        # Add XR device if OpenXR is available on this platform
        try:
            from isaaclab.devices.openxr import OpenXRDeviceCfg, XrCfg

            devices["xr"] = OpenXRDeviceCfg(
                retargeters=[
                    DigitRetargeterCfg(
                        sim_device=self.sim.device,
                        pos_scale=1.0,
                        rot_scale=1.0,
                    ),
                ],
                sim_device=self.sim.device,
                xr_cfg=XrCfg(
                    anchor_pos=(0.0, 0.0, 0.0),
                    anchor_rot=(1.0, 0.0, 0.0, 0.0),
                ),
            )
        except ImportError:
            pass

        self.teleop_devices = DevicesCfg(devices=devices)
