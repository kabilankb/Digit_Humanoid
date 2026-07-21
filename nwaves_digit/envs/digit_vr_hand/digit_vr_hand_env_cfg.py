"""Manager-based environment configuration for Shadow Hand VR manipulation.

5-finger dexterous hand controlled by VR hand tracking for grasping tasks.
"""

from isaaclab.devices.device_base import DevicesCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from .actions_cfg import ActionsCfg
from .events_cfg import EventCfg
from .observations_cfg import ObservationsCfg
from .scene_cfg import ShadowHandVRSceneCfg
from .terminations_cfg import TerminationsCfg

from devices import VRHandRetargeterCfg, HandKeyboardCfg


@configclass
class DigitVRHandEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the Shadow Hand VR manipulation environment."""

    # Scene settings
    scene: ShadowHandVRSceneCfg = ShadowHandVRSceneCfg(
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
        self.decimation = 4
        self.episode_length_s = 30.0
        self.sim.dt = 1 / 120  # 120Hz simulation
        self.sim.render_interval = 2
        self.viewer.eye = (0.5, 0.5, 1.2)
        self.viewer.lookat = (0.0, 0.0, 0.8)
        self.enable_cameras = True

        # Teleop devices
        devices = {
            "keyboard": HandKeyboardCfg(
                sensitivity=0.02,
                sim_device=self.sim.device,
            ),
        }

        # VR hand tracking: OpenXR hand joints -> retargeter -> joint positions
        try:
            from isaaclab.devices.openxr import OpenXRDeviceCfg, XrCfg

            from .config import HAND_POS, HAND_ROT

            devices["handtracking"] = OpenXRDeviceCfg(
                retargeters=[
                    VRHandRetargeterCfg(
                        sim_device=self.sim.device,
                        robot_root_pos=HAND_POS,
                        robot_root_quat=HAND_ROT,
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
