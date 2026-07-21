"""Forward kinematics for Digit V4 arms built from the URDF joint chain.

Each arm is a 7-DOF chain:
  shoulder_roll → shoulder_pitch → shoulder_yaw → elbow →
  wrist_roll → wrist_pitch → wrist_yaw

The FK is computed via homogeneous transformation matrices taken directly
from the URDF origins + axes.  This module also provides:
  - Jacobian (numerical, central difference)
  - Elbow position extraction (joint 4 origin in world frame)
  - SEW (Shoulder-Elbow-Wrist) swivel angle computation
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def rpy_to_rotation(r: float, p: float, y: float) -> np.ndarray:
    """URDF RPY convention: Rot = Rz(y) @ Ry(p) @ Rx(r)."""
    return _rot_z(y) @ _rot_y(p) @ _rot_x(r)

def rotation_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix → quaternion [w, x, y, z]."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)

def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] → 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])

def homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build 4x4 homogeneous transform from R(3x3) and t(3,)."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

def orientation_error(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Orientation error as a 3-vector (angle-axis) between two rotation matrices."""
    R_err = R_des @ R_cur.T
    # Extract angle-axis from R_err
    angle = np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
    if abs(angle) < 1e-10:
        return np.zeros(3)
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ]) / (2.0 * np.sin(angle))
    return angle * axis


# --------------------------------------------------------------------------- #
# Joint definition (from URDF)
# --------------------------------------------------------------------------- #

@dataclass
class JointDef:
    """A single revolute joint extracted from the URDF."""
    name: str
    origin_xyz: Tuple[float, float, float]
    origin_rpy: Tuple[float, float, float]
    axis: Tuple[float, float, float]   # rotation axis in child frame
    lower: float
    upper: float

    @property
    def T_origin(self) -> np.ndarray:
        """Static transform from parent to child frame at q=0."""
        R = rpy_to_rotation(*self.origin_rpy)
        return homogeneous(R, np.array(self.origin_xyz))

    def T_joint(self, q: float) -> np.ndarray:
        """Joint rotation for angle q about self.axis."""
        ax = np.array(self.axis, dtype=float)
        ax = ax / np.linalg.norm(ax)
        # Rodrigues
        K = np.array([
            [0, -ax[2], ax[1]],
            [ax[2], 0, -ax[0]],
            [-ax[1], ax[0], 0],
        ])
        R = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)
        return homogeneous(R, np.zeros(3))


# --------------------------------------------------------------------------- #
# Digit V4 arm chains (from URDF xacro)
# --------------------------------------------------------------------------- #

# Torso-to-shoulder offset (from the URDF fixed base_to_torso at z=1.05)
TORSO_OFFSET = np.array([0.0, 0.0, 1.05])

LEFT_ARM_CHAIN: List[JointDef] = [
    JointDef('shoulder_roll_joint_left',
             (-0.001, 0.12, 0.4),
             (-1.57079632679, -1.3962633, 1.57079632679),
             (0, 0, 1), -1.309, 1.309),
    JointDef('shoulder_pitch_joint_left',
             (-0.00317, -0.011055, 0.0555),
             (1.57079632679, 0.785398163397, -0.2792527),
             (0, 0, -1), -2.5307, 2.5307),
    JointDef('shoulder_yaw_joint_left',
             (0, -0.165, -0.1),
             (1.57079632679, 0, 0),
             (0, 0, 1), -1.7453, 1.7453),
    JointDef('elbow_joint_left',
             (0, -0.0385, 0.185),
             (1.57079632679, -0.3926991, 0),
             (0, 0, 1), -1.3526, 1.3526),
    JointDef('left_wrist_roll',
             (0.22, 0, 0), (0, 0, 0),
             (1, 0, 0), -1.5708, 1.5708),
    JointDef('left_wrist_pitch',
             (0, 0, 0), (0, 0, 0),
             (0, 1, 0), -1.5708, 1.5708),
    JointDef('left_wrist_yaw',
             (0, 0, 0), (0, 0, 0),
             (0, 0, 1), -1.5708, 1.5708),
]

RIGHT_ARM_CHAIN: List[JointDef] = [
    JointDef('shoulder_roll_joint_right',
             (-0.001, -0.12, 0.4),
             (1.57079632679, -1.3962633, -1.57079632679),
             (0, 0, 1), -1.309, 1.309),
    JointDef('shoulder_pitch_joint_right',
             (-0.00317, 0.011055, 0.0555),
             (-1.57079632679, 0.785398163397, 0.2792527),
             (0, 0, -1), -2.5307, 2.5307),
    JointDef('shoulder_yaw_joint_right',
             (0, 0.165, -0.1),
             (-1.57079632679, 0, 0),
             (0, 0, 1), -1.7453, 1.7453),
    JointDef('elbow_joint_right',
             (0, 0.0385, 0.185),
             (-1.57079632679, -0.3926991, 0),
             (0, 0, 1), -1.3526, 1.3526),
    JointDef('right_wrist_roll',
             (0.22, 0, 0), (0, 0, 0),
             (1, 0, 0), -1.5708, 1.5708),
    JointDef('right_wrist_pitch',
             (0, 0, 0), (0, 0, 0),
             (0, 1, 0), -1.5708, 1.5708),
    JointDef('right_wrist_yaw',
             (0, 0, 0), (0, 0, 0),
             (0, 0, 1), -1.5708, 1.5708),
]


# --------------------------------------------------------------------------- #
# ArmKinematics class
# --------------------------------------------------------------------------- #

class ArmKinematics:
    """Forward kinematics, Jacobian, and SEW angle for one Digit arm.

    Args:
        chain: List of 7 JointDef objects (shoulder×3, elbow×1, wrist×3).
        torso_offset: 3D offset from world origin to torso frame.
    """

    ELBOW_JOINT_IDX = 3  # index of the elbow joint in the chain

    def __init__(self, chain: List[JointDef], torso_offset: np.ndarray = TORSO_OFFSET):
        self.chain = chain
        self.n_joints = len(chain)
        self._T_base = homogeneous(np.eye(3), torso_offset)

        # Joint limits as arrays
        self.q_lower = np.array([j.lower for j in chain])
        self.q_upper = np.array([j.upper for j in chain])

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self.chain]

    def fk(self, q: np.ndarray) -> np.ndarray:
        """Full forward kinematics → 4x4 end-effector pose in world frame."""
        T = self._T_base.copy()
        for i, joint in enumerate(self.chain):
            T = T @ joint.T_origin @ joint.T_joint(q[i])
        return T

    def fk_position(self, q: np.ndarray) -> np.ndarray:
        """End-effector position (3,) in world frame."""
        return self.fk(q)[:3, 3]

    def fk_rotation(self, q: np.ndarray) -> np.ndarray:
        """End-effector rotation (3x3) in world frame."""
        return self.fk(q)[:3, :3]

    def fk_all_frames(self, q: np.ndarray) -> List[np.ndarray]:
        """Return the 4x4 transform of every frame (joint origins) in the chain.

        Returns n_joints+1 frames: [base, after_joint_0, ..., after_joint_n-1].
        """
        frames = [self._T_base.copy()]
        T = self._T_base.copy()
        for i, joint in enumerate(self.chain):
            T = T @ joint.T_origin @ joint.T_joint(q[i])
            frames.append(T.copy())
        return frames

    def shoulder_position(self, q: np.ndarray) -> np.ndarray:
        """Shoulder position = origin of joint 0 in world frame (q-independent)."""
        T = self._T_base @ self.chain[0].T_origin
        return T[:3, 3]

    def elbow_position(self, q: np.ndarray) -> np.ndarray:
        """Elbow position = origin of frame after elbow joint in world frame."""
        frames = self.fk_all_frames(q)
        return frames[self.ELBOW_JOINT_IDX + 1][:3, 3]

    def wrist_position(self, q: np.ndarray) -> np.ndarray:
        """Wrist position = end-effector position."""
        return self.fk_position(q)

    # ------------------------------------------------------------------ #
    # SEW angle
    # ------------------------------------------------------------------ #

    def sew_angle(self, q: np.ndarray) -> float:
        """Compute the SEW (Shoulder-Elbow-Wrist) swivel angle.

        The swivel angle φ is the angle of the elbow about the shoulder→wrist
        line, measured from a reference plane (gravity-aligned).

        Returns:
            φ in radians.
        """
        S = self.shoulder_position(q)
        E = self.elbow_position(q)
        W = self.wrist_position(q)

        return compute_sew_angle(S, E, W)

    # ------------------------------------------------------------------ #
    # Numerical Jacobian
    # ------------------------------------------------------------------ #

    def jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """6×n numerical Jacobian [linear; angular] via central differences."""
        J = np.zeros((6, self.n_joints))
        for i in range(self.n_joints):
            q_plus = q.copy()
            q_minus = q.copy()
            q_plus[i] += eps
            q_minus[i] -= eps

            T_plus = self.fk(q_plus)
            T_minus = self.fk(q_minus)

            # Linear velocity
            J[:3, i] = (T_plus[:3, 3] - T_minus[:3, 3]) / (2 * eps)

            # Angular velocity (from rotation difference)
            R_diff = T_plus[:3, :3] @ T_minus[:3, :3].T
            # Logarithmic map
            angle = np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1, 1))
            if abs(angle) < 1e-10:
                J[3:, i] = 0
            else:
                axis = np.array([
                    R_diff[2, 1] - R_diff[1, 2],
                    R_diff[0, 2] - R_diff[2, 0],
                    R_diff[1, 0] - R_diff[0, 1],
                ]) / (2 * np.sin(angle))
                J[3:, i] = (angle * axis) / (2 * eps)
        return J

    def sew_jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """1×n Jacobian of the SEW angle w.r.t. joint angles."""
        J_sew = np.zeros(self.n_joints)
        for i in range(self.n_joints):
            q_plus = q.copy()
            q_minus = q.copy()
            q_plus[i] += eps
            q_minus[i] -= eps
            J_sew[i] = (self.sew_angle(q_plus) - self.sew_angle(q_minus)) / (2 * eps)
        return J_sew


# --------------------------------------------------------------------------- #
# SEW angle utility (standalone)
# --------------------------------------------------------------------------- #

def compute_sew_angle(S: np.ndarray, E: np.ndarray, W: np.ndarray) -> float:
    """Compute the swivel angle φ from shoulder, elbow, wrist positions.

    The swivel angle is measured in the plane perpendicular to the S→W vector,
    between the projection of E onto that plane and a gravity-aligned reference
    direction.

    Args:
        S: Shoulder position (3,).
        E: Elbow position (3,).
        W: Wrist position (3,).

    Returns:
        Swivel angle φ in radians.
    """
    sw = W - S
    sw_norm = np.linalg.norm(sw)
    if sw_norm < 1e-10:
        return 0.0
    sw_hat = sw / sw_norm

    # Project elbow onto the S-W line
    se = E - S
    proj = np.dot(se, sw_hat) * sw_hat
    e_perp = se - proj  # elbow position in the perpendicular plane
    e_perp_norm = np.linalg.norm(e_perp)
    if e_perp_norm < 1e-10:
        return 0.0

    # Reference direction: gravity projected into the perpendicular plane
    gravity = np.array([0.0, 0.0, -1.0])
    g_proj = gravity - np.dot(gravity, sw_hat) * sw_hat
    g_norm = np.linalg.norm(g_proj)
    if g_norm < 1e-10:
        # S-W line is vertical — use world X as reference
        ref = np.array([1.0, 0.0, 0.0])
        ref = ref - np.dot(ref, sw_hat) * sw_hat
        g_norm = np.linalg.norm(ref)
        if g_norm < 1e-10:
            return 0.0
        g_proj = ref
    g_hat = g_proj / g_norm

    # Second basis vector in the perpendicular plane
    h_hat = np.cross(sw_hat, g_hat)

    # Swivel angle
    phi = np.arctan2(np.dot(e_perp, h_hat), np.dot(e_perp, g_hat))
    return phi
