"""VR Teleoperation node for Digit V4 upper body using SEW-based IK.

Uses the Shoulder-Elbow-Wrist (SEW) swivel angle parameterization with
constrained optimization to solve 7-DOF IK for each arm. The SEW angle
is computed from the VR-tracked shoulder, elbow, and wrist positions,
ensuring the robot's arm posture mirrors the operator's.

Subscribed topics (all geometry_msgs/PoseStamped, 6DOF each):
  /vr/left_shoulder   - tracked left shoulder pose
  /vr/right_shoulder  - tracked right shoulder pose
  /vr/left_elbow      - tracked left elbow pose
  /vr/right_elbow     - tracked right elbow pose
  /vr/left_wrist      - tracked left wrist pose
  /vr/right_wrist     - tracked right wrist pose

Published topic:
  /upper_body_controller/joint_trajectory (trajectory_msgs/JointTrajectory)
"""

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Empty
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from .arm_kinematics import (
    ArmKinematics,
    LEFT_ARM_CHAIN,
    RIGHT_ARM_CHAIN,
    TORSO_OFFSET,
    compute_sew_angle,
)
from .sew_ik_solver import SEWIKSolver


# All 14 upper body joints in controller order
ALL_UPPER_BODY_JOINTS = [
    'shoulder_roll_joint_left',
    'shoulder_pitch_joint_left',
    'shoulder_yaw_joint_left',
    'elbow_joint_left',
    'left_wrist_roll',
    'left_wrist_pitch',
    'left_wrist_yaw',
    'shoulder_roll_joint_right',
    'shoulder_pitch_joint_right',
    'shoulder_yaw_joint_right',
    'elbow_joint_right',
    'right_wrist_roll',
    'right_wrist_pitch',
    'right_wrist_yaw',
]

# VR body part topic names
VR_TOPICS = [
    'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist',
]


def pose_to_pos_quat(pose):
    """Extract position (3,) and quaternion [w,x,y,z] from a Pose message."""
    pos = np.array([pose.position.x, pose.position.y, pose.position.z])
    quat = np.array([
        pose.orientation.w,
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
    ])
    return pos, quat


class VRTeleopNode(Node):
    """SEW-based constrained optimization IK teleop for Digit V4 upper body.

    For each arm, the node:
      1. Extracts 3D positions of the VR-tracked shoulder, elbow, wrist.
      2. Computes the human operator's SEW swivel angle.
      3. Maps the VR wrist pose to the robot's workspace.
      4. Solves 7-DOF IK with SEW constraint via DLS + null-space projection.
      5. Publishes the resulting joint trajectory.
    """

    def __init__(self):
        super().__init__('vr_teleop_node')

        # ----- Parameters ----- #
        self.declare_parameter('publish_rate', 20.0)
        self.declare_parameter('trajectory_duration_sec', 0.1)
        self.declare_parameter('ik_damping', 0.05)
        self.declare_parameter('ik_max_iter', 20)
        self.declare_parameter('ik_sew_gain', 0.5)
        self.declare_parameter('position_scale', 1.0)
        # Max change in any joint per published command (rad). Rate-limits the
        # output so a bad reference, IK transient, or large VR jump cannot be
        # commanded as a violent instantaneous motion (collision safety).
        self.declare_parameter('max_joint_step', 0.05)

        rate = self.get_parameter('publish_rate').value
        self._traj_duration = self.get_parameter('trajectory_duration_sec').value
        pos_scale = self.get_parameter('position_scale').value
        self._max_joint_step = float(self.get_parameter('max_joint_step').value)

        damping = self.get_parameter('ik_damping').value
        max_iter = int(self.get_parameter('ik_max_iter').value)
        sew_gain = self.get_parameter('ik_sew_gain').value

        # ----- Arm kinematics & IK solvers ----- #
        self._left_arm = ArmKinematics(LEFT_ARM_CHAIN, TORSO_OFFSET)
        self._right_arm = ArmKinematics(RIGHT_ARM_CHAIN, TORSO_OFFSET)

        ik_kwargs = dict(damping=damping, max_iterations=max_iter, sew_gain=sew_gain)
        self._left_ik = SEWIKSolver(self._left_arm, **ik_kwargs)
        self._right_ik = SEWIKSolver(self._right_arm, **ik_kwargs)

        self._pos_scale = pos_scale

        # ----- VR tracking state ----- #
        # Latest 6DOF poses from VR (position + quaternion)
        self._vr_poses = {topic: None for topic in VR_TOPICS}

        # Reference poses for relative mapping (captured on first message)
        self._vr_refs = {topic: None for topic in VR_TOPICS}
        self._refs_captured = {'left': False, 'right': False}

        # Robot shoulder positions (fixed, from FK at q=0)
        q_zero = np.zeros(7)
        self._robot_left_shoulder = self._left_arm.shoulder_position(q_zero)
        self._robot_right_shoulder = self._right_arm.shoulder_position(q_zero)

        # Robot reference EEF positions at q=0 (for relative mapping)
        self._robot_left_wrist_ref = self._left_arm.fk_position(q_zero)
        self._robot_right_wrist_ref = self._right_arm.fk_position(q_zero)
        self._robot_left_ori_ref = self._left_arm.fk_rotation(q_zero)
        self._robot_right_ori_ref = self._right_arm.fk_rotation(q_zero)

        # Robot's natural swivel angle at the neutral (q=0) pose. The desired
        # robot SEW is this plus the operator's SEW *change* from reference, so
        # the arm stays at its neutral posture when the operator is at the
        # reference pose (consistent with the relative position/orientation map).
        self._robot_left_sew_ref = float(self._left_arm.sew_angle(q_zero))
        self._robot_right_sew_ref = float(self._right_arm.sew_angle(q_zero))
        self._vr_sew_ref = {'left': 0.0, 'right': 0.0}

        # Current joint solution
        self._q_left = np.zeros(7)
        self._q_right = np.zeros(7)

        # Last commanded joint positions (14D, left then right) for output
        # rate limiting. Starts at the controller's home pose (zeros).
        self._last_cmd = np.zeros(14)

        # ----- Publisher ----- #
        self._traj_pub = self.create_publisher(
            JointTrajectory,
            '/upper_body_controller/joint_trajectory',
            10,
        )

        # ----- Subscribers ----- #
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        for topic in VR_TOPICS:
            self.create_subscription(
                PoseStamped,
                f'/vr/{topic}',
                lambda msg, t=topic: self._vr_callback(msg, t),
                qos,
            )
            self.get_logger().info(f'Subscribed to /vr/{topic} (PoseStamped 6DOF)')

        # Re-capture references on demand (re-zero the operator pose).
        self.create_subscription(Empty, '/vr_teleop/reset', self._reset_callback, 10)

        # ----- Timer ----- #
        self._timer = self.create_timer(1.0 / rate, self._control_loop)
        self.get_logger().info(
            f'VR Teleop (SEW IK) started — {rate} Hz, '
            f'damping={damping}, sew_gain={sew_gain}, max_iter={max_iter}'
        )

    # ------------------------------------------------------------------ #
    # VR Callback
    # ------------------------------------------------------------------ #

    def _vr_callback(self, msg: PoseStamped, topic: str):
        """Store the latest VR pose for a body part."""
        pos, quat = pose_to_pos_quat(msg.pose)
        self._vr_poses[topic] = (pos, quat)

    # ------------------------------------------------------------------ #
    # Reference capture
    # ------------------------------------------------------------------ #

    def _try_capture_refs(self, side: str):
        """Capture VR reference poses once all 3 body parts are available for a side."""
        parts = [f'{side}_shoulder', f'{side}_elbow', f'{side}_wrist']
        if all(self._vr_poses[p] is not None for p in parts):
            for p in parts:
                self._vr_refs[p] = self._vr_poses[p]
            # Capture the operator's swivel angle at the reference pose so the
            # SEW secondary task tracks the *change* in swivel, not its absolute
            # (frame-dependent) value.
            self._vr_sew_ref[side] = compute_sew_angle(
                self._vr_poses[f'{side}_shoulder'][0],
                self._vr_poses[f'{side}_elbow'][0],
                self._vr_poses[f'{side}_wrist'][0],
            )
            self._refs_captured[side] = True
            self.get_logger().info(f'{side.capitalize()} arm reference captured')

    def _reset_callback(self, _msg: Empty):
        """Re-capture references from the current VR pose (re-zero teleop)."""
        self._refs_captured = {'left': False, 'right': False}
        self.get_logger().info('Reset requested — references will be re-captured')

    # ------------------------------------------------------------------ #
    # Solve one arm
    # ------------------------------------------------------------------ #

    def _solve_arm(self, side: str) -> np.ndarray:
        """Compute joint angles for one arm using SEW IK.

        Steps:
          1. Get VR shoulder/elbow/wrist positions.
          2. Compute the operator's SEW swivel angle.
          3. Map VR wrist pose → robot workspace (relative displacement).
          4. Solve constrained optimization IK.
        """
        shoulder_data = self._vr_poses[f'{side}_shoulder']
        elbow_data = self._vr_poses[f'{side}_elbow']
        wrist_data = self._vr_poses[f'{side}_wrist']

        shoulder_ref = self._vr_refs[f'{side}_shoulder']
        elbow_ref = self._vr_refs[f'{side}_elbow']
        wrist_ref = self._vr_refs[f'{side}_wrist']

        if side == 'left':
            ik = self._left_ik
            robot_shoulder = self._robot_left_shoulder
            robot_wrist_ref = self._robot_left_wrist_ref
            robot_ori_ref = self._robot_left_ori_ref
            robot_sew_ref = self._robot_left_sew_ref
        else:
            ik = self._right_ik
            robot_shoulder = self._robot_right_shoulder
            robot_wrist_ref = self._robot_right_wrist_ref
            robot_ori_ref = self._robot_right_ori_ref
            robot_sew_ref = self._robot_right_sew_ref

        # --- Step 1: VR positions --- #
        vr_shoulder_pos = shoulder_data[0]
        vr_elbow_pos = elbow_data[0]
        vr_wrist_pos = wrist_data[0]
        vr_wrist_quat = wrist_data[1]  # [w, x, y, z]

        # --- Step 2: Desired robot SEW = robot neutral SEW + operator's SEW change --- #
        sew_cur = compute_sew_angle(vr_shoulder_pos, vr_elbow_pos, vr_wrist_pos)
        sew_delta = (sew_cur - self._vr_sew_ref[side] + np.pi) % (2 * np.pi) - np.pi
        sew = robot_sew_ref + sew_delta

        # --- Step 3: Map VR wrist to robot workspace --- #
        # Position: relative displacement from VR reference → applied to robot reference
        delta_pos = (vr_wrist_pos - wrist_ref[0]) * self._pos_scale
        target_pos = robot_wrist_ref + delta_pos

        # Orientation: relative rotation from VR reference → applied to robot reference
        from .arm_kinematics import quat_to_rotation, rotation_to_quat
        R_vr_ref = quat_to_rotation(wrist_ref[1])
        R_vr_cur = quat_to_rotation(vr_wrist_quat)
        R_delta = R_vr_cur @ R_vr_ref.T
        R_target = R_delta @ robot_ori_ref
        target_quat = rotation_to_quat(R_target)

        # --- Step 4: Solve IK --- #
        q = ik.solve(target_pos, target_quat, sew)
        return q

    # ------------------------------------------------------------------ #
    # Control loop
    # ------------------------------------------------------------------ #

    def _control_loop(self):
        """Timer callback: solve IK for both arms and publish trajectory."""
        # Try to capture references if not yet done
        for side in ('left', 'right'):
            if not self._refs_captured[side]:
                self._try_capture_refs(side)

        # Solve each arm if references are captured and data is available
        if self._refs_captured['left'] and all(
            self._vr_poses[p] is not None for p in
            ('left_shoulder', 'left_elbow', 'left_wrist')
        ):
            self._q_left = self._solve_arm('left')

        if self._refs_captured['right'] and all(
            self._vr_poses[p] is not None for p in
            ('right_shoulder', 'right_elbow', 'right_wrist')
        ):
            self._q_right = self._solve_arm('right')

        # Publish
        self._publish_trajectory()

    def _publish_trajectory(self):
        """Publish a JointTrajectory with current IK solutions."""
        traj = JointTrajectory()
        traj.header.stamp = self.get_clock().now().to_msg()
        traj.joint_names = list(ALL_UPPER_BODY_JOINTS)

        point = JointTrajectoryPoint()
        # Left arm (7) + Right arm (7) = 14 joints
        target = np.concatenate([self._q_left, self._q_right])

        # Rate-limit: never command a joint to move more than max_joint_step
        # from the last command in a single cycle (collision/stability safety).
        step = np.clip(target - self._last_cmd,
                       -self._max_joint_step, self._max_joint_step)
        cmd = self._last_cmd + step
        self._last_cmd = cmd

        point.positions = [float(p) for p in cmd]
        point.velocities = [0.0] * 14

        secs = int(self._traj_duration)
        nsecs = int((self._traj_duration - secs) * 1e9)
        point.time_from_start = Duration(sec=secs, nanosec=nsecs)

        traj.points = [point]
        self._traj_pub.publish(traj)


def main(args=None):
    rclpy.init(args=args)
    node = VRTeleopNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
