"""Forward and inverse kinematics for the Franka FR3/Panda."""

from __future__ import annotations

import numpy as np

# Modified DH parameters (a, d, alpha)
DH = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
)
FLANGE_D = 0.107  # m

# FR3 joint limits (rad)
Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])

# Franka Hand default TCP (flange -> fingertip center)
FRANKA_HAND_TCP = np.array(
    [
        [np.cos(-np.pi / 4), -np.sin(-np.pi / 4), 0.0, 0.0],
        [np.sin(-np.pi / 4), np.cos(-np.pi / 4), 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.1034],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
FINGER_BELOW = 0.0089  # m, fingertip bottom below the TCP
HAND_MAX_WIDTH = 0.08  # m

# Hand pointing down above the table
HOME_Q = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])


class IKError(RuntimeError):
    """IK did not converge."""


def _dh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def joint_frames(q: np.ndarray) -> list[np.ndarray]:
    """Base -> joint frames 1..7, then the flange."""
    T = np.eye(4)
    frames = []
    for (a, d, alpha), qi in zip(DH, np.asarray(q, float)):
        T = T @ _dh(a, d, alpha, qi)
        frames.append(T)
    frames.append(T @ _dh(0.0, FLANGE_D, 0.0, 0.0))
    return frames


def fk(q: np.ndarray, tcp: np.ndarray = FRANKA_HAND_TCP) -> np.ndarray:
    """TCP pose in the base frame."""
    return joint_frames(q)[-1] @ tcp


def jacobian(q: np.ndarray, tcp: np.ndarray = FRANKA_HAND_TCP) -> np.ndarray:
    """(6, 7) geometric Jacobian of the TCP in the base frame."""
    frames = joint_frames(q)
    p = (frames[-1] @ tcp)[:3, 3]
    J = np.zeros((6, 7))
    for i in range(7):
        z, o = frames[i][:3, 2], frames[i][:3, 3]
        J[:3, i] = np.cross(z, p - o)
        J[3:, i] = z
    return J


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix."""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - angle < 1e-4:
        B = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(B)))
        axis = B[:, i] / np.sqrt(B[i, i])
        return axis * angle
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2.0 * np.sin(angle)) * angle


def pose_error(T_goal: np.ndarray, T: np.ndarray) -> np.ndarray:
    """(6,) position and rotation error from T to T_goal."""
    return np.concatenate([T_goal[:3, 3] - T[:3, 3], rotvec(T_goal[:3, :3] @ T[:3, :3].T)])


def ik(
    T_goal: np.ndarray,
    q_seed: np.ndarray,
    tcp: np.ndarray = FRANKA_HAND_TCP,
    margin: float = 0.05,
    iters: int = 300,
    tol_pos: float = 1e-4,
    tol_rot: float = 1e-3,
    damping: float = 0.01,
) -> np.ndarray:
    """Damped least-squares IK from q_seed, with a null-space pull toward the seed."""
    q_seed = np.asarray(q_seed, float)
    lo, hi = Q_MIN + margin, Q_MAX - margin
    q = np.clip(q_seed, lo, hi)
    e = pose_error(T_goal, fk(q, tcp))
    for _ in range(iters):
        if np.linalg.norm(e[:3]) < tol_pos and np.linalg.norm(e[3:]) < tol_rot:
            return q
        J = jacobian(q, tcp)
        J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
        dq = J_pinv @ e + (np.eye(7) - J_pinv @ J) @ (0.1 * (q_seed - q))
        step = np.abs(dq).max()
        if step > 0.2:
            dq *= 0.2 / step
        q = np.clip(q + dq, lo, hi)
        e = pose_error(T_goal, fk(q, tcp))
    raise IKError(
        f"IK did not converge: {np.linalg.norm(e[:3]) * 1000:.1f} mm, {np.degrees(np.linalg.norm(e[3:])):.2f} deg off"
    )


def tcp_from_state(q: np.ndarray, O_T_EE: np.ndarray) -> np.ndarray:
    """Flange -> end effector transform configured on the robot."""
    return np.linalg.inv(joint_frames(q)[-1]) @ np.asarray(O_T_EE, float)


def down(yaw: float) -> np.ndarray:
    """Rotation of a hand pointing straight down, turned yaw about z."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])


def hand_yaw(R: np.ndarray) -> float:
    """Yaw of a downward-pointing hand."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def pose_down(xyz, yaw: float) -> np.ndarray:
    """TCP pose at xyz, pointing down at yaw."""
    T = np.eye(4)
    T[:3, :3] = down(yaw)
    T[:3, 3] = xyz
    return T
