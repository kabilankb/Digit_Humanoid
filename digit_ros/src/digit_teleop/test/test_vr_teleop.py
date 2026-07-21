"""Deterministic tests for the VR teleop node.

Objective 1: when a SEW/VR command is sent on the topics, the arm should move
without collision.

These tests drive the real node logic (callbacks + control loop) directly
instead of spinning over DDS, so they are deterministic and free of discovery
races. Published trajectories are captured by monkeypatching the publisher.
"""

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped

from digit_teleop.vr_teleop_node import VRTeleopNode

# Operator reference pose (VR world frame): both arms out in front.
REF = {
    'left_shoulder':  (0.0,  0.20, 1.45),
    'left_elbow':     (0.20, 0.20, 1.25),
    'left_wrist':     (0.40, 0.20, 1.25),
    'right_shoulder': (0.0, -0.20, 1.45),
    'right_elbow':    (0.20,-0.20, 1.25),
    'right_wrist':    (0.40,-0.20, 1.25),
}


def _pose(xyz):
    m = PoseStamped()
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in xyz)
    m.pose.orientation.w = 1.0
    return m


@pytest.fixture
def node():
    rclpy.init()
    n = VRTeleopNode()
    n._published = []
    n._traj_pub.publish = lambda msg: n._published.append(
        np.array(msg.points[0].positions))
    yield n
    n.destroy_node()
    rclpy.shutdown()


def _send(n, poses):
    for topic, xyz in poses.items():
        n._vr_callback(_pose(xyz), topic)


def _capture_reference(n):
    """Feed the reference pose and run one loop so references are captured."""
    _send(n, REF)
    n._control_loop()
    assert n._refs_captured == {'left': True, 'right': True}


def _run(n, cycles):
    for _ in range(cycles):
        n._control_loop()
    return n._published[-1].copy()


def test_neutral_at_reference(node):
    """At the reference pose the arm stays at its neutral (home) posture."""
    _capture_reference(node)
    cmd = _run(node, 5)
    assert np.max(np.abs(cmd)) < 1e-3, f"arm drifted from neutral at reference: {cmd}"


def test_arm_moves_on_command(node):
    """A wrist displacement on the topics produces real joint motion."""
    _capture_reference(node)
    ref_cmd = _run(node, 5)

    lift = {k: (v[0], v[1], v[2] + (0.10 if 'wrist' in k else 0.0))
            for k, v in REF.items()}
    _send(node, lift)
    lift_cmd = _run(node, 60)  # enough cycles to converge through the rate limit

    moved = np.max(np.abs(lift_cmd - ref_cmd))
    assert moved > 0.05, f"arm did not move for a 10cm wrist command (max delta {moved})"
    # Both arms should respond to the symmetric command.
    assert np.max(np.abs((lift_cmd - ref_cmd)[:7])) > 0.05
    assert np.max(np.abs((lift_cmd - ref_cmd)[7:])) > 0.05


def test_output_is_rate_limited(node):
    """No single published command exceeds max_joint_step on any joint.

    This is the collision-safety guarantee: even a large/sudden VR jump is
    spread over many cycles rather than commanded instantaneously.
    """
    _capture_reference(node)
    _run(node, 5)

    start = len(node._published)
    # Sudden large jump: wrists forward + up 0.4 m.
    jump = {k: (v[0] + (0.4 if 'wrist' in k else 0.0), v[1],
                v[2] + (0.4 if 'wrist' in k else 0.0))
            for k, v in REF.items()}
    _send(node, jump)
    _run(node, 60)

    steps = [np.max(np.abs(node._published[i] - node._published[i - 1]))
             for i in range(start + 1, len(node._published))]
    assert max(steps) <= node._max_joint_step + 1e-9, \
        f"published step {max(steps)} exceeds limit {node._max_joint_step}"


def test_solution_within_joint_limits(node):
    """The IK solution stays within URDF joint limits (collision-free proxy)."""
    _capture_reference(node)
    jump = {k: (v[0] + (0.4 if 'wrist' in k else 0.0), v[1],
                v[2] + (0.4 if 'wrist' in k else 0.0))
            for k, v in REF.items()}
    _send(node, jump)
    _run(node, 60)

    for arm, q in ((node._left_arm, node._q_left), (node._right_arm, node._q_right)):
        assert np.all(q >= arm.q_lower - 1e-6), f"below lower limit: {q}"
        assert np.all(q <= arm.q_upper + 1e-6), f"above upper limit: {q}"


def test_reset_recaptures_reference(node):
    """The /vr_teleop/reset topic clears references so they re-capture."""
    _capture_reference(node)
    node._reset_callback(None)
    assert node._refs_captured == {'left': False, 'right': False}
