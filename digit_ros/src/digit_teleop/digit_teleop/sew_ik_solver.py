"""SEW-based constrained IK solver for Digit V4 arms (pure NumPy).

Uses damped least-squares (DLS) IK with SEW swivel-angle tracking via
null-space projection. No scipy dependency — runs in real-time at 20Hz+.

The solver iteratively minimizes:
  - Primary task: wrist pose error (position + orientation)
  - Secondary task (null-space): SEW swivel angle matching
  - Joint limits enforced via clamping + repulsive gradient
"""

import numpy as np
from typing import Optional

from .arm_kinematics import (
    ArmKinematics,
    orientation_error,
    quat_to_rotation,
    rotation_to_quat,
)


class SEWIKSolver:
    """Damped least-squares IK with SEW null-space constraint.

    Args:
        arm: ArmKinematics instance (left or right arm).
        damping: DLS damping factor (lambda). Higher = more stable near singularities.
        max_iterations: Max iterations per solve call.
        pos_threshold: Position convergence threshold (meters).
        ori_threshold: Orientation convergence threshold (radians).
        sew_gain: Gain for SEW null-space correction.
        limit_gain: Gain for joint-limit avoidance gradient.
        step_size: Step size for each iteration.
    """

    def __init__(
        self,
        arm: ArmKinematics,
        damping: float = 0.05,
        max_iterations: int = 20,
        pos_threshold: float = 0.005,
        ori_threshold: float = 0.05,
        sew_gain: float = 0.5,
        limit_gain: float = 0.1,
        step_size: float = 1.0,
    ):
        self.arm = arm
        self.damping = damping
        self.max_iterations = max_iterations
        self.pos_threshold = pos_threshold
        self.ori_threshold = ori_threshold
        self.sew_gain = sew_gain
        self.limit_gain = limit_gain
        self.step_size = step_size

        self._q_prev = np.zeros(arm.n_joints)
        self._n = arm.n_joints

    @property
    def q_prev(self) -> np.ndarray:
        return self._q_prev.copy()

    @q_prev.setter
    def q_prev(self, value: np.ndarray):
        self._q_prev = value.copy()

    def _clamp_to_limits(self, q: np.ndarray) -> np.ndarray:
        """Clamp joint angles to URDF limits."""
        return np.clip(q, self.arm.q_lower, self.arm.q_upper)

    def _joint_limit_gradient(self, q: np.ndarray) -> np.ndarray:
        """Repulsive gradient pushing joints away from limits.

        Returns a vector pointing toward the center of the joint range,
        scaled by proximity to the limit.
        """
        q_mid = (self.arm.q_upper + self.arm.q_lower) / 2.0
        q_range = self.arm.q_upper - self.arm.q_lower

        # Normalized distance from center: 0 at center, 1 at limit
        normalized = 2.0 * (q - q_mid) / q_range
        # Gradient: push toward center, stronger near limits
        gradient = -normalized * np.abs(normalized)
        return gradient

    def solve(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        sew_angle: float,
        q_init: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve IK for target 6DOF pose + desired SEW angle.

        Uses damped least-squares for the primary task (wrist pose),
        with SEW angle correction projected into the null space.

        Args:
            target_pos: Desired wrist position (3,) in world frame.
            target_quat: Desired wrist orientation [w, x, y, z].
            sew_angle: Desired SEW swivel angle (radians).
            q_init: Initial guess (if None, uses previous solution).

        Returns:
            Joint angles (7,).
        """
        R_des = quat_to_rotation(target_quat)

        q = q_init.copy() if q_init is not None else self._q_prev.copy()
        q = self._clamp_to_limits(q)

        lam2 = self.damping ** 2
        I = np.eye(self._n)

        for _ in range(self.max_iterations):
            # Current FK
            p_cur = self.arm.fk_position(q)
            R_cur = self.arm.fk_rotation(q)

            # Task-space error (6D)
            e_pos = target_pos - p_cur
            e_ori = orientation_error(R_des, R_cur)
            e = np.concatenate([e_pos, e_ori])

            # Check convergence
            if np.linalg.norm(e_pos) < self.pos_threshold and \
               np.linalg.norm(e_ori) < self.ori_threshold:
                break

            # Jacobian (6 x n)
            J = self.arm.jacobian(q)

            # Damped least-squares pseudo-inverse: J^T (J J^T + λ²I)^{-1}
            JJT = J @ J.T + lam2 * np.eye(6)
            J_pinv = J.T @ np.linalg.solve(JJT, np.eye(6))

            # Primary task: Δq₁ = J⁺ e
            dq_primary = J_pinv @ e

            # Null-space projector: N = I - J⁺ J
            N = I - J_pinv @ J

            # Secondary task: SEW angle correction in null space
            phi_cur = self.arm.sew_angle(q)
            e_sew = sew_angle - phi_cur
            # Wrap to [-π, π]
            e_sew = (e_sew + np.pi) % (2 * np.pi) - np.pi

            # SEW gradient (dφ/dq)
            J_sew = self.arm.sew_jacobian(q)
            dq_sew = self.sew_gain * e_sew * J_sew

            # Joint limit avoidance in null space
            dq_limit = self.limit_gain * self._joint_limit_gradient(q)

            # Combine: null-space secondary tasks
            dq_null = N @ (dq_sew + dq_limit)

            # Total step
            dq = self.step_size * dq_primary + dq_null

            # Limit max step size for stability
            max_step = 0.3
            step_norm = np.linalg.norm(dq)
            if step_norm > max_step:
                dq = dq * (max_step / step_norm)

            q = q + dq
            q = self._clamp_to_limits(q)

        self._q_prev = q.copy()
        return q

    def solve_position_only(
        self,
        target_pos: np.ndarray,
        sew_angle: float,
        q_init: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve IK for position + SEW angle only (3DOF primary task).

        Uses the 3-row position Jacobian, leaving more null-space freedom
        for SEW tracking.
        """
        q = q_init.copy() if q_init is not None else self._q_prev.copy()
        q = self._clamp_to_limits(q)

        lam2 = self.damping ** 2
        I = np.eye(self._n)

        for _ in range(self.max_iterations):
            p_cur = self.arm.fk_position(q)
            e_pos = target_pos - p_cur

            if np.linalg.norm(e_pos) < self.pos_threshold:
                break

            J_full = self.arm.jacobian(q)
            J_pos = J_full[:3, :]  # Position rows only (3 x n)

            JJT = J_pos @ J_pos.T + lam2 * np.eye(3)
            J_pinv = J_pos.T @ np.linalg.solve(JJT, np.eye(3))

            dq_primary = J_pinv @ e_pos

            N = I - J_pinv @ J_pos

            phi_cur = self.arm.sew_angle(q)
            e_sew = (sew_angle - phi_cur + np.pi) % (2 * np.pi) - np.pi
            J_sew = self.arm.sew_jacobian(q)
            dq_sew = self.sew_gain * e_sew * J_sew
            dq_limit = self.limit_gain * self._joint_limit_gradient(q)

            dq_null = N @ (dq_sew + dq_limit)
            dq = self.step_size * dq_primary + dq_null

            max_step = 0.3
            step_norm = np.linalg.norm(dq)
            if step_norm > max_step:
                dq = dq * (max_step / step_norm)

            q = q + dq
            q = self._clamp_to_limits(q)

        self._q_prev = q.copy()
        return q


class DualArmSEWIKSolver:
    """Convenience wrapper for solving both arms.

    Args:
        left_arm: ArmKinematics for the left arm.
        right_arm: ArmKinematics for the right arm.
        **kwargs: Passed to each SEWIKSolver.
    """

    def __init__(self, left_arm: ArmKinematics, right_arm: ArmKinematics, **kwargs):
        self.left = SEWIKSolver(left_arm, **kwargs)
        self.right = SEWIKSolver(right_arm, **kwargs)

    def solve_both(
        self,
        left_target_pos: np.ndarray,
        left_target_quat: np.ndarray,
        left_sew: float,
        right_target_pos: np.ndarray,
        right_target_quat: np.ndarray,
        right_sew: float,
    ) -> tuple:
        """Solve IK for both arms. Returns (left_q, right_q)."""
        q_left = self.left.solve(left_target_pos, left_target_quat, left_sew)
        q_right = self.right.solve(right_target_pos, right_target_quat, right_sew)
        return q_left, q_right
