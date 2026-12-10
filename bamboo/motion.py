"""
Smooth, checked joint-impedance paths for bamboo.

Paths are dense (a waypoint every DT) and carry joint velocities, so the controller tracks them smoothly
instead of braking toward each waypoint.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bamboo.kinematics import FINGER_BELOW, FRANKA_HAND_TCP, Q_MAX, Q_MIN, fk, hand_yaw, ik, pose_down

TICK = 0.001  # s, the controller's loop
DT = 0.02  # s between waypoints


class MotionError(RuntimeError):
    """A path was refused by the checks or failed on the robot."""


def ramp(v0: float, v1: float, accel: float, jerk_time: float = 0.05) -> np.ndarray:
    """Per-tick speeds from v0 to v1 with smoothed (raised-cosine) acceleration."""
    dv = v1 - v0
    if abs(dv) < 1e-12:
        return np.zeros(0)
    tj = min(jerk_time, abs(dv) / accel)
    T = abs(dv) / accel + tj
    n = max(2, int(np.ceil(T / TICK)))
    t = (np.arange(n) + 0.5) * T / n
    w = np.ones(n)
    if tj > 0:

        def edge(s: np.ndarray) -> np.ndarray:
            return 0.5 * (1 - np.cos(np.pi * np.clip(s / tj, 0, 1)))

        w = np.minimum(edge(t), edge(T - t))
    return v0 + np.cumsum(w / w.sum() * dv)


def move(distance: float, speed: float, accel: float, jerk_time: float = 0.05) -> np.ndarray:
    """Per-tick speeds covering distance from rest to rest."""

    def ramp_distance(v: float) -> float:
        return v * (v / accel + min(jerk_time, v / accel)) / 2

    v = speed
    while 2 * ramp_distance(v) > distance and v > 1e-5:
        v *= 0.98
    up, down_ = ramp(0.0, v, accel, jerk_time), ramp(v, 0.0, accel, jerk_time)
    cruise = (distance - (up.sum() + down_.sum()) * TICK) / v
    out = np.r_[up, np.full(max(0, int(round(cruise / TICK))), v), down_]
    return out * distance / (out.sum() * TICK)


def _sample(profile: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Waypoint tick indices, path fraction, and normalized speed for a profile sampled every dt."""
    total = profile.sum() * TICK
    frac = np.r_[0.0, np.cumsum(profile)] * TICK / total
    step = max(1, int(round(dt / TICK)))
    idx = np.unique(np.r_[np.arange(step, len(frac), step), len(frac) - 1])
    rate = np.r_[profile, 0.0][idx] / total
    return idx, frac[idx], rate


def joint_path(
    q0: np.ndarray,
    q1: np.ndarray,
    speed: float = 0.3,
    accel: float = 0.5,
    min_duration: float = 2.0,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth rest-to-rest joint move. Returns (waypoints, durations, velocities)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dist = max(float(np.abs(q1 - q0).max()), 1e-6)
    profile = move(dist, speed, accel)
    if len(profile) * TICK < min_duration:
        profile = move(dist, dist / min_duration * 1.2, accel)
    idx, frac, rate = _sample(profile, dt)
    Q = q0 + frac[:, None] * (q1 - q0)
    V = rate[:, None] * (q1 - q0)
    V[-1] = 0.0
    return Q, np.diff(np.r_[0, idx]) * TICK, V


def line(
    q0: np.ndarray,
    pos: np.ndarray,
    yaw: float,
    speed: float,
    accel: float = 0.5,
    tcp: np.ndarray = FRANKA_HAND_TCP,
    dt: float = DT,
    yaw_per_m: float = 5.0,
    max_tilt: float = np.radians(5),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Straight TCP move to pos with the hand pointing down. Returns (waypoints, durations, velocities)."""
    q0 = np.asarray(q0, float)
    T0 = fk(q0, tcp)
    tilt = np.arccos(np.clip(-T0[2, 2], -1, 1))
    if tilt > max_tilt:
        raise MotionError(f"line: the hand is tilted {np.degrees(tilt):.1f} deg from pointing down")
    p0, pos = T0[:3, 3], np.asarray(pos, float)
    y0 = hand_yaw(T0[:3, :3])
    dyaw = (float(yaw) - y0 + np.pi) % (2 * np.pi) - np.pi
    length = max(float(np.linalg.norm(pos - p0)), abs(dyaw) / yaw_per_m, 1e-4)
    idx, frac, _ = _sample(move(length, speed, accel), dt)
    q, Q = q0, []
    for f in frac:
        try:
            q = ik(pose_down(p0 + f * (pos - p0), y0 + f * dyaw), q, tcp)
        except Exception as e:
            raise MotionError(f"line to {np.round(pos, 3).tolist()}: {e}") from e
        Q.append(q)
    Q = np.array(Q)
    t = np.r_[0, idx] * TICK
    V = np.gradient(np.vstack([q0, Q]), t, axis=0)[1:]
    V[-1] = 0.0
    return Q, np.diff(t), V


def check_path(
    q_now: np.ndarray,
    Q: np.ndarray,
    durations: np.ndarray,
    floor_z: float | None = None,
    tcp: np.ndarray = FRANKA_HAND_TCP,
    finger_below: float = FINGER_BELOW,
    joint_margin: float = np.radians(5),
    max_joint_speed: float = 1.5,
    start_tol: float = 0.02,
    start_speed: float = 0.5,
    substeps: int = 4,
) -> str | None:
    """Return None if the path is safe to send from q_now, else a description of the problem.

    Checks joint limits, joint speed, distance from the current pose, and (if floor_z is set) fingertip height.
    """
    q_now = np.asarray(q_now, float)
    Q = np.atleast_2d(np.asarray(Q, float))
    durations = np.asarray(durations, float)
    if Q.shape[1] != 7 or len(durations) != len(Q):
        return f"shapes: waypoints {Q.shape}, durations {durations.shape}"
    if np.any(durations <= 0):
        return "a waypoint duration is not positive"
    lo, hi = Q_MIN + joint_margin, Q_MAX - joint_margin
    prev = q_now
    for k, q in enumerate(Q):
        # a joint already inside the margin may only move away from its limit
        bad = ((q < lo) & ~((prev < lo) & (q >= prev - 1e-9))) | ((q > hi) & ~((prev > hi) & (q <= prev + 1e-9)))
        if np.any(bad):
            j = int(np.argmax(bad))
            return (
                f"waypoint {k}: joint {j + 1} at {q[j]:.3f} rad, within {np.degrees(joint_margin):.0f} deg of its limit"
            )
        speed = np.abs(q - prev).max() / durations[k]
        if k == 0:
            if np.abs(q - prev).max() > start_tol and speed > start_speed:
                return f"first waypoint is {np.abs(q - prev).max():.3f} rad from the arm, reached at {speed:.2f} rad/s"
        elif speed > max_joint_speed:
            return f"waypoint {k}: {speed:.2f} rad/s, over {max_joint_speed} rad/s"
        if floor_z is not None:
            for s in np.linspace(0, 1, substeps + 1)[1:]:
                z = fk(prev + s * (q - prev), tcp)[2, 3] - finger_below
                if z < floor_z:
                    return f"waypoint {k}: fingertips at z {z:.4f} m, below the floor {floor_z:.4f} m"
        prev = q
    return None


def execute(
    client: Any,
    Q: np.ndarray,
    durations: np.ndarray,
    V: np.ndarray | None = None,
    q_now: np.ndarray | None = None,
    label: str = "path",
    **check_kw: Any,
) -> dict:
    """Check a path, send it and wait. Raises MotionError if refused or failed."""
    if q_now is None:
        q_now = np.asarray(client.get_joint_states()["qpos"], float)
    problem = check_path(q_now, Q, durations, **check_kw)
    if problem:
        raise MotionError(f"{label}: refused: {problem}")
    result: dict = client.execute_joint_impedance_path(np.asarray(Q), joint_vels=V, durations=list(durations))
    if not result.get("success"):
        raise MotionError(f"{label}: failed on the robot: {result.get('error')}")
    return result
