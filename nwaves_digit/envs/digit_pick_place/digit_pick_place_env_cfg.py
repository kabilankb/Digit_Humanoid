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

from devices import DualArmKeyboardCfg, DigitDualArmRetargeterCfg, ADBControllerCfg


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
        self.viewer.eye = (0.0, 0.5, 3.5)
        self.viewer.lookat = (0.0, 0.5, 1.0)
        self.enable_cameras = True

        # Teleop devices
        devices = {
            "keyboard": DualArmKeyboardCfg(
                pos_sensitivity=0.05,
                rot_sensitivity=0.05,
                sim_device=self.sim.device,
            ),
        }

        # Hand tracking: VR controllers -> retargeter -> IK -> joints -> simulation
        # Uses OpenXR hand tracking to read wrist poses (works with Quest controllers too)
        try:
            from isaaclab.devices.openxr import OpenXRDeviceCfg, XrCfg

            from .config import ROBOT_POS, ROBOT_ROT

            devices["handtracking"] = OpenXRDeviceCfg(
                retargeters=[
                    DigitDualArmRetargeterCfg(
                        sim_device=self.sim.device,
                        robot_root_pos=ROBOT_POS,
                        robot_root_quat=ROBOT_ROT,
                        # Orientation offsets: compensate XR wrist → robot EEF alignment
                        left_orientation_offset_deg=(35.0, 0.0, 0.0),
                        right_orientation_offset_deg=(-35.0, 0.0, 0.0),
                        position_offset=(0.0, 0.0, 0.0),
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

        # ADB: Quest controllers via ADB -> direct pose reading -> IK -> joints
        from .config import ROBOT_POS, ROBOT_ROT

        devices["adb_teleop"] = ADBControllerCfg(
            quest_ip="192.168.1.12",  # Quest WiFi IP
            lp_filter_alpha=0.5,
            robot_root_pos=ROBOT_POS,
            robot_root_quat=ROBOT_ROT,
            sim_device=self.sim.device,
        )

        self.teleop_devices = DevicesCfg(devices=devices)
