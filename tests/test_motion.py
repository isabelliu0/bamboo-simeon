"""bamboo.motion: speed profiles, paths and their safety checks (no robot)."""

from __future__ import annotations

import numpy as np
import pytest

from bamboo.kinematics import FINGER_BELOW, HOME_Q, Q_MAX, fk, hand_yaw
from bamboo.motion import TICK, MotionError, check_path, execute, joint_path, line, move


@pytest.mark.parametrize("distance, speed, accel", [(0.1, 0.2, 0.5), (0.003, 0.2, 0.5), (1.0, 0.3, 0.5)])
def test_move_is_rest_to_rest_and_covers_the_distance(distance: float, speed: float, accel: float) -> None:
    v = move(distance, speed, accel)
    assert abs(v.sum() * TICK - distance) < 1e-9
    assert v[0] < 0.01 * speed + 1e-6 and v[-1] < 0.01 * speed + 1e-6
    assert v.max() <= speed * 1.001
    assert np.abs(np.diff(v)).max() / TICK <= accel * 1.6  # raised-cosine edges: peak accel near `accel`


def test_joint_path_ends_at_rest_on_the_goal() -> None:
    q1 = HOME_Q + np.array([0.3, -0.1, 0.0, 0.2, 0.0, -0.1, 0.5])
    Q, dur, V = joint_path(HOME_Q, q1)
    assert np.allclose(Q[-1], q1)
    assert np.all(V[-1] == 0)
    assert dur.sum() >= 2.0
    assert check_path(HOME_Q, Q, dur) is None


def test_line_is_straight_and_reaches_the_goal() -> None:
    goal = np.array([0.45, 0.10, 0.20])
    Q, dur, V = line(HOME_Q, goal, 0.5, speed=0.1)
    F = fk(Q[-1])
    assert np.linalg.norm(F[:3, 3] - goal) < 2e-4
    assert abs(hand_yaw(F[:3, :3]) - 0.5) < 2e-3
    p0 = fk(HOME_Q)[:3, 3]
    d = (goal - p0) / np.linalg.norm(goal - p0)
    for q in Q:  # every waypoint on the segment
        p = fk(q)[:3, 3] - p0
        assert np.linalg.norm(p - (p @ d) * d) < 5e-4
    assert np.all(V[-1] == 0) and np.all(dur > 0)
    assert check_path(HOME_Q, Q, dur, floor_z=0.0) is None


def test_check_path_refuses_the_table() -> None:
    Q, dur, _ = line(HOME_Q, [0.45, 0.0, 0.03], 0.0, speed=0.1)
    floor = 0.03 - FINGER_BELOW + 0.005  # the fingertips' lowest point would end 5 mm under it
    assert "below the floor" in check_path(HOME_Q, Q, dur, floor_z=floor)


def test_check_path_refuses_joint_limits_speed_and_a_far_start() -> None:
    near = HOME_Q.copy()
    near[6] = Q_MAX[6] - 0.01
    assert "limit" in check_path(HOME_Q, [near], [10.0])
    far = HOME_Q + 0.3
    assert "first waypoint" in check_path(HOME_Q, [far], [0.1])
    assert check_path(HOME_Q, [far], [2.0]) is None  # reached slowly
    assert "rad/s" in check_path(HOME_Q, [HOME_Q, far], [0.1, 0.1])


def test_check_path_lets_a_joint_back_off_its_limit() -> None:
    q = HOME_Q.copy()
    q[6] = Q_MAX[6] - 0.02  # inside the 5 deg margin already
    away = q.copy()
    away[6] -= 0.01
    assert check_path(q, [away], [1.0]) is None
    closer = q.copy()
    closer[6] += 0.01
    assert "limit" in check_path(q, [closer], [1.0])


class FakeClient:
    def __init__(self, success: bool = True) -> None:
        self.sent: list = []
        self.success = success

    def get_joint_states(self) -> dict:
        return {"qpos": HOME_Q.tolist()}

    def execute_joint_impedance_path(self, Q, joint_vels=None, durations=None) -> dict:
        self.sent.append((Q, joint_vels, durations))
        return {"success": self.success, "error": "" if self.success else "torque limit"}


def test_execute_sends_checked_paths_and_raises_on_failure() -> None:
    Q, dur, V = joint_path(HOME_Q, HOME_Q + 0.1)
    c = FakeClient()
    execute(c, Q, dur, V)
    assert len(c.sent) == 1
    with pytest.raises(MotionError, match="refused"):
        execute(c, [HOME_Q + 0.5], [0.1])
    assert len(c.sent) == 1  # never sent
    with pytest.raises(MotionError, match="failed on the robot"):
        execute(FakeClient(success=False), Q, dur, V)
