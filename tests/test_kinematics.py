"""bamboo.kinematics against states read from the real FR3 (Franka Hand, Desk's default end effector)."""

from __future__ import annotations

import numpy as np
import pytest

from bamboo.kinematics import (
    FRANKA_HAND_TCP,
    HOME_Q,
    Q_MAX,
    Q_MIN,
    IKError,
    fk,
    hand_yaw,
    ik,
    jacobian,
    pose_down,
    rotvec,
    tcp_from_state,
)

# 2026-12-10, the FR3 at rest: q and the robot's own O_T_EE (row-major)
REAL_Q = [
    0.0014818466377335216,
    -0.7815400748344147,
    -0.0009837934296086242,
    -2.3567740518801266,
    0.004309694209596848,
    1.5714327554688403,
    0.7902509548064754,
]
REAL_O_T_EE = [
    [0.9999843851473742, -0.004088359617649251, -0.0038053316568440634, 0.3075992930186018],
    [-0.0040693128329901684, -0.9999792047896455, 0.0049996453523472074, 0.0010417651744723511],
    [-0.0038256928723330082, -0.004984082198676871, -0.999980261303858, 0.48562265878756],
    [0.0, 0.0, 0.0, 1.0],
]
# The same day, joint 7 turned 0.2 rad (a tick of a trajectory log; O_T_EE column-major as logged)
REAL_Q2 = [
    0.0014130057594825452,
    -0.782373212622296,
    -0.0008953634561597226,
    -2.3582547192326704,
    -0.00214429019382053,
    1.5716205289421588,
    0.9858716028770274,
]
REAL_O_T_EE2_COLMAJOR = [
    0.9801202885396574, -0.198366261837702, -0.0038745230588496087, 0.0,
    -0.19835835847662425, -0.9801267736561154, 0.0023312992881966187, 0.0,
    -0.004259975055963734, -0.0015164097490908241, -0.9999897765047377, 0.0,
    0.30732032234695766, -0.00030798004256932666, 0.48519432701733817, 1.0,
]  # fmt: skip


@pytest.mark.parametrize(
    "q, T",
    [
        (REAL_Q, np.array(REAL_O_T_EE)),
        (REAL_Q2, np.array(REAL_O_T_EE2_COLMAJOR).reshape(4, 4).T),
    ],
)
def test_fk_matches_the_robot(q: list, T: np.ndarray) -> None:
    F = fk(np.array(q))
    # 0.15 mm on these states: the robot's TCP is 0.10326 m past the flange, the nominal 0.1034
    assert np.linalg.norm(F[:3, 3] - T[:3, 3]) < 5e-4
    assert np.linalg.norm(rotvec(F[:3, :3] @ T[:3, :3].T)) < np.radians(0.05)


def test_tcp_from_state_is_the_franka_hand() -> None:
    assert np.abs(tcp_from_state(np.array(REAL_Q), np.array(REAL_O_T_EE)) - FRANKA_HAND_TCP).max() < 5e-4


def test_jacobian_matches_finite_differences() -> None:
    q, h = HOME_Q + 0.1, 1e-6
    J = jacobian(q)
    T0 = fk(q)
    for i in range(7):
        dq = np.zeros(7)
        dq[i] = h
        T1 = fk(q + dq)
        assert np.allclose(J[:3, i], (T1[:3, 3] - T0[:3, 3]) / h, atol=1e-5)
        assert np.allclose(J[3:, i], rotvec(T1[:3, :3] @ T0[:3, :3].T) / h, atol=1e-5)


@pytest.mark.parametrize("xyz, yaw", [((0.5, -0.06, 0.04), 0.7), ((0.43, 0.09, 0.25), -0.4), ((0.65, 0.2, 0.1), 1.2)])
def test_ik_reaches_table_poses(xyz: tuple, yaw: float) -> None:
    T = pose_down(xyz, yaw)
    q = ik(T, HOME_Q)
    assert np.all(q >= Q_MIN) and np.all(q <= Q_MAX)
    F = fk(q)
    assert np.linalg.norm(F[:3, 3] - T[:3, 3]) < 1e-4
    assert abs(hand_yaw(F[:3, :3]) - yaw) < 1e-3


def test_ik_out_of_reach_raises() -> None:
    with pytest.raises(IKError):
        ik(pose_down((1.5, 0.0, 0.1), 0.0), HOME_Q)


def test_rotvec_near_pi() -> None:
    axis = np.array([1.0, 2.0, -0.5]) / np.linalg.norm([1.0, 2.0, -0.5])
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    for angle in (np.pi - 1e-6, np.pi):
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
        v = rotvec(R)
        assert abs(np.linalg.norm(v) - angle) < 1e-5
        assert abs(abs(v @ axis) - angle) < 1e-4  # +-axis: the same rotation at pi
