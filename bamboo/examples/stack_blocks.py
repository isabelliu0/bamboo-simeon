#!/usr/bin/env python3
"""
Stack one block on another with the Franka Hand, using calibrated RealSense cameras.

1. The scene camera finds the blocks (and how many are stacked at each spot).
2. Optionally, the wrist camera looks down at each block to refine its yaw.
3. Pick one block and place it on the other; every move is checked before it is sent.

Needs the vision extra: pip install -e ".[vision]"
WARNING: this moves the robot. Try --dry-run first and keep the emergency stop in reach.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

from bamboo import BambooFrankaClient
from bamboo.kinematics import FINGER_BELOW, FRANKA_HAND_TCP, HOME_Q, fk, hand_yaw, rotvec, tcp_from_state
from bamboo.motion import MotionError, check_path, execute, joint_path, line

# Lab setup (measure your own)
TABLE_Z = 0.0155  # m, table top in the base frame
BLOCK = 0.044  # m, block side length
WORKSPACE = dict(xmin=0.25, xmax=0.80, ymax=0.40)  # m

# Grasp
PICK_HEIGHT = 0.015  # m, fingertips above the block's bottom
PLACE_CLEARANCE = 0.002  # m, gap above the target when released
GRASP_OPEN = 0.07  # m
GRASP_FORCE_N = 15.0  # N
WIDTH_TOL = 0.005  # m

# Motion
LOOK_HEIGHT = 0.40  # m, wrist camera height above the table
TRANSIT_CLEARANCE = 0.06  # m, above the tallest stack
APPROACH = 0.05  # m, length of the slow final descent
TRANSIT_SPEED, NEAR_SPEED = 0.15, 0.05  # m/s
FLOOR = 0.005  # m, lowest fingertip height above the table
CONTACT_N = 8.0  # N, external force that counts as contact (free motion reads ~1-2.5 N)


def load_calibration(calib_dir: Path) -> dict:
    """Map camera name ("scene"/"wrist") to its serial and calibration matrix."""
    cams = {}
    for f in sorted(calib_dir.glob("*.json")):
        d = json.loads(f.read_text())
        name = d.get("name")
        key = {"scene": "base_from_camera", "wrist": "ee_from_camera"}.get(name)
        if key and key in d:
            cams[name] = dict(serial=str(d["serial"]), T=np.array(d[key], float), file=f.name)
    if "scene" not in cams:
        sys.exit(f"no scene camera calibration (name 'scene', base_from_camera) in {calib_dir}")
    return cams


def capture(serial: str, n_avg: int = 5, warmup: int = 30) -> dict:
    """Color image, depth aligned to color (median of n_avg frames), and intrinsics."""
    import pyrealsense2 as rs

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    profile = pipe.start(cfg)
    try:
        sensor = profile.get_device().first_depth_sensor()
        if sensor.supports(rs.option.visual_preset):
            sensor.set_option(rs.option.visual_preset, 3)  # high accuracy
        scale = sensor.get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(warmup):
            pipe.wait_for_frames()
        depths, color = [], None
        for _ in range(n_avg):
            frames = align.process(pipe.wait_for_frames())
            color = np.asanyarray(frames.get_color_frame().get_data()).copy()
            depths.append(np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * scale)
        stack = np.stack(depths)
        stack[stack == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.nan_to_num(np.nanmedian(stack, axis=0), nan=0.0)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        return dict(color=color, depth=depth, K=K)
    finally:
        pipe.stop()


def to_base(cap: dict, base_from_cam: np.ndarray) -> np.ndarray:
    """Each pixel's depth point in the base frame (NaN where there is no depth)."""
    depth, K = cap["depth"], cap["K"]
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    z = np.where(depth > 0, depth, np.nan)
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)
    return P @ base_from_cam[:3, :3].T + base_from_cam[:3, 3]


def find_blocks(cap: dict, base_from_cam: np.ndarray, min_px: int = 150) -> list[dict]:
    """Detect blocks (sorted by y) from depth above the table, estimated from this capture."""
    import cv2

    B = to_base(cap, base_from_cam)
    x, y, z = B[..., 0], B[..., 1], B[..., 2]
    with np.errstate(invalid="ignore"):
        inws = (x > WORKSPACE["xmin"]) & (x < WORKSPACE["xmax"]) & (np.abs(y) < WORKSPACE["ymax"])
        near_table = inws & (np.abs(z - TABLE_Z) < 0.03)
    if near_table.sum() < 1000:
        return []
    zt = z[near_table]
    hist, edges = np.histogram(zt, bins=np.arange(zt.min(), zt.max() + 0.0025, 0.0025))
    mode = edges[np.argmax(hist)] + 0.00125
    table = float(np.median(zt[np.abs(zt - mode) < 0.005]))
    with np.errstate(invalid="ignore"):
        mask = inws & (z > table + 0.5 * BLOCK) & (z < table + 6 * BLOCK)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    blocks = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        pts = B[labels == i]
        top_z = np.percentile(pts[:, 2], 95)
        top = pts[pts[:, 2] > top_z - 0.008]
        if len(top) < 30:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
        levels = max(1, int(round((top_z - table) / BLOCK)))
        blocks.append(
            dict(
                xy=np.array([cx, cy]) / 1000,
                yaw=float(np.radians(ang) % (np.pi / 2)),
                levels=levels,
                top_z=TABLE_Z + levels * BLOCK,
                size=float(max(w, h)) / 1000,
                pix=np.argwhere(labels == i).mean(0)[::-1],
            )
        )
    return sorted(blocks, key=lambda b: b["xy"][1])


def annotate(cap: dict, blocks: list[dict], path: Path) -> None:
    import cv2

    img = cap["color"].copy()
    for i, b in enumerate(blocks):
        u, v = b["pix"].astype(int)
        cv2.circle(img, (u, v), 5, (0, 0, 255), -1)
        text = f"{i}: ({b['xy'][0]:.3f}, {b['xy'][1]:.3f}) x{b['levels']}"
        cv2.putText(img, text, (u - 80, v - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(path), img)


def nearest_turn(yaw: float, ref: float) -> float:
    """The 90-degree-equivalent of yaw closest to ref."""
    return float(yaw + np.pi / 2 * np.round((ref - yaw) / (np.pi / 2)))


class Arm:
    """Checked arm and gripper moves. With dry=True, paths are planned and checked but never sent."""

    def __init__(self, client: BambooFrankaClient, dry: bool):
        self.client, self.dry = client, dry
        self.floor_z = TABLE_Z + FLOOR
        self._q = np.asarray(client.get_joint_states()["qpos"], float)
        self.logs: list[dict] = []

    def q(self) -> np.ndarray:
        if not self.dry:
            self._q = np.asarray(self.client.get_joint_states()["qpos"], float)
        return self._q

    def tcp(self) -> np.ndarray:
        return fk(self.q())

    def _run(self, Q: np.ndarray, dur: np.ndarray, V: np.ndarray, label: str) -> dict | None:
        q0 = self.q()
        print(f"  {label}: {len(Q)} waypoints, {dur.sum():.1f} s")
        if self.dry:
            problem = check_path(q0, Q, dur, floor_z=self.floor_z)
            if problem:
                raise MotionError(f"{label}: refused: {problem}")
            self._q = Q[-1].copy()
            return None
        r = execute(self.client, Q, dur, V, q_now=q0, label=label, floor_z=self.floor_z)
        if r.get("log"):
            self.logs.append(r["log"])
        return r.get("log")

    def line(self, pos, yaw: float, speed: float, label: str, contact_check: bool = False) -> None:
        """Straight TCP move. With contact_check, raises GraspError if the hand hit something."""
        x, y, _ = pos
        if not (WORKSPACE["xmin"] <= x <= WORKSPACE["xmax"] and abs(y) <= WORKSPACE["ymax"]):
            raise MotionError(f"{label}: ({x:.3f}, {y:.3f}) is outside the workspace")
        Q, dur, V = line(self.q(), pos, yaw, speed)
        log = self._run(Q, dur, V, label)
        if contact_check and log is not None and len(log["O_F_ext_hat_K"]):
            force = np.linalg.norm(log["O_F_ext_hat_K"][:, :3], axis=1).max()
            if force > CONTACT_N:
                raise GraspError(f"{label}: the hand touched something ({force:.1f} N)")

    def joint(self, q1: np.ndarray, label: str) -> None:
        Q, dur, V = joint_path(self.q(), q1)
        self._run(Q, dur, V, label)

    def open(self, width: float = GRASP_OPEN) -> None:
        print(f"  open to {width * 100:.1f} cm")
        if not self.dry:
            r = self.client.open_gripper(speed=0.05, width=width)
            if not r.get("success"):
                raise MotionError(f"open gripper: {r}")

    def grasp(self, width: float) -> float:
        """Close on an object of the given width; raises GraspError if the fingers miss."""
        force = (GRASP_FORCE_N - 5.0) / 65.0  # bamboo maps 0..1 onto 5..70 N
        print(f"  grasp ({GRASP_FORCE_N:.0f} N, expecting {width * 100:.1f} cm)")
        if self.dry:
            return width
        r = self.client.close_gripper(speed=0.05, force=force, expected_width=width, width_tolerance=WIDTH_TOL)
        got = r.get("width")
        if got is None:  # older server
            got = self.client.get_gripper_state()["state"]["width"]
        if abs(got - width) > WIDTH_TOL or not r.get("success"):
            raise GraspError(f"the fingers stopped at {got * 100:.1f} cm, not {width * 100:.1f} cm")
        return float(got)


class GraspError(RuntimeError):
    """The fingers didn't close on the block."""


def look_yaw(arm: Arm, cams: dict, block: dict, name: str, out: Path) -> float:
    """Refine a block's yaw with the wrist camera looking straight down."""
    T = arm.tcp()
    arm.line([*block["xy"], TABLE_Z + LOOK_HEIGHT], hand_yaw(T[:3, :3]), TRANSIT_SPEED, f"look at the {name} block")
    if arm.dry:
        return block["yaw"]
    time.sleep(0.3)
    O_T_EE = np.array(arm.client.get_joint_states()["ee_pose"])
    cap = capture(cams["wrist"]["serial"], n_avg=3, warmup=15)
    seen = find_blocks(cap, O_T_EE @ cams["wrist"]["T"], min_px=1500)
    annotate(cap, seen, out / f"wrist_{name}.png")
    near = [b for b in seen if np.linalg.norm(b["xy"] - block["xy"]) < 0.04]
    if not near:
        print(f"    wrist camera: no block within 4 cm; keeping the scene's yaw {np.degrees(block['yaw']):.0f} deg")
        return block["yaw"]
    b = min(near, key=lambda b: np.linalg.norm(b["xy"] - block["xy"]))
    print(f"    wrist camera: yaw {np.degrees(b['yaw']):.1f} deg (scene {np.degrees(block['yaw']):.1f})")
    return b["yaw"]


def kinematics_check(logs: list[dict]) -> None:
    """Compare our FK against the robot's O_T_EE in the logs."""
    errs, angs = [], []
    for log in logs:
        for q, T in zip(log["q"][::10], log["O_T_EE"][::10]):
            T = T.reshape(4, 4).T  # column-major
            F = fk(q)
            errs.append(np.linalg.norm(F[:3, 3] - T[:3, 3]))
            angs.append(np.linalg.norm(rotvec(F[:3, :3] @ T[:3, :3].T)))
    if errs:
        print(
            f"kinematics: FK vs the robot's O_T_EE over {len(errs)} ticks: max {max(errs) * 1000:.2f} mm, "
            f"{np.degrees(max(angs)):.3f} deg"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--server-ip", default="localhost")
    p.add_argument("--control-port", type=int, default=5555)
    p.add_argument("--calib-dir", type=Path, required=True, help="the cameras' calibration JSON files")
    p.add_argument("--pick", type=int, default=0, help="the block to pick (index from the scene detection)")
    p.add_argument("--place", type=int, default=1, help="the block or stack to put it on")
    p.add_argument("--no-wrist", action="store_true", help="don't use the wrist camera (yaw from the scene camera)")
    p.add_argument(
        "--allow-stacks",
        action="store_true",
        help="pick from or place onto a stack taller than 1 block (camera positions are less certain up there)",
    )
    p.add_argument("--dry-run", action="store_true", help="plan and check every move, never move")
    p.add_argument(
        "--out", type=Path, default=Path(tempfile.gettempdir()) / f"bamboo_stack_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cams = load_calibration(args.calib_dir)
    use_wrist = "wrist" in cams and not args.no_wrist

    with BambooFrankaClient(server_ip=args.server_ip, control_port=args.control_port, gripper_type="franka") as c:
        s = c.get_joint_states()
        if s.get("wall_time") is None:
            sys.exit("ABORT: the control node predates the start-pose fix (no wall_time); rebuild it first")
        if np.abs(s["dq"]).max() > 0.01:
            sys.exit("ABORT: the arm is moving")
        tcp_err = np.abs(tcp_from_state(s["qpos"], np.array(s["ee_pose"])) - FRANKA_HAND_TCP).max()
        if tcp_err > 0.002:
            sys.exit(f"ABORT: the end effector configured in Desk isn't the Franka Hand's default ({tcp_err:.4f} off)")
        arm = Arm(c, args.dry_run)
        start_q = arm.q()

        print("scene camera: looking for blocks")
        scene = capture(cams["scene"]["serial"])
        blocks = find_blocks(scene, cams["scene"]["T"])
        annotate(scene, blocks, args.out / "scene_before.png")
        for i, b in enumerate(blocks):
            print(
                f"  {i}: ({b['xy'][0]:.3f}, {b['xy'][1]:.3f}), {b['levels']} high, yaw {np.degrees(b['yaw']):.0f} deg"
            )
        if args.pick == args.place or max(args.pick, args.place) >= len(blocks):
            sys.exit(f"ABORT: --pick and --place must be two of the {len(blocks)} blocks found")
        src, dst = dict(blocks[args.pick]), dict(blocks[args.place])
        # Scene calibration is only accurate near single-block height
        if not args.allow_stacks and (src["levels"] > 1 or dst["levels"] > 1):
            sys.exit("ABORT: picking from or placing onto a stack needs --allow-stacks")
        tallest = max(b["top_z"] for b in blocks) + BLOCK
        transit_z = tallest + TRANSIT_CLEARANCE + PICK_HEIGHT + FINGER_BELOW

        try:
            if np.arccos(np.clip(-arm.tcp()[2, 2], -1, 1)) > np.radians(5):
                arm.joint(HOME_Q, "to the home pose (hand down)")
            arm.open()
            if use_wrist:
                dst["yaw"] = look_yaw(arm, cams, dst, "place", args.out)
                src["yaw"] = look_yaw(arm, cams, src, "pick", args.out)

            # pick
            gy = nearest_turn(src["yaw"], hand_yaw(arm.tcp()[:3, :3]))
            bottom = src["top_z"] - BLOCK
            grasp_z = bottom + PICK_HEIGHT + FINGER_BELOW
            print(
                f"pick at ({src['xy'][0]:.3f}, {src['xy'][1]:.3f}), TCP z {grasp_z:.3f}, yaw {np.degrees(gy):.0f} deg"
            )
            arm.line([*src["xy"], max(transit_z, arm.tcp()[2, 3])], gy, TRANSIT_SPEED, "over the pick block")
            arm.line([*src["xy"], grasp_z + APPROACH], gy, TRANSIT_SPEED, "down")
            arm.line([*src["xy"], grasp_z], gy, NEAR_SPEED, "down to the block", contact_check=True)
            width = arm.grasp(BLOCK)
            print(f"    holding it ({width * 100:.1f} cm)")
            arm.line([*src["xy"], transit_z], gy, NEAR_SPEED, "lift")

            # place
            py = nearest_turn(dst["yaw"], gy)
            place_z = dst["top_z"] + PLACE_CLEARANCE + PICK_HEIGHT + FINGER_BELOW
            print(
                f"place at ({dst['xy'][0]:.3f}, {dst['xy'][1]:.3f}), TCP z {place_z:.3f}, yaw {np.degrees(py):.0f} deg"
            )
            arm.line([*dst["xy"], transit_z], py, TRANSIT_SPEED, "over the target")
            arm.line([*dst["xy"], place_z + APPROACH], py, TRANSIT_SPEED, "down")
            arm.line([*dst["xy"], place_z], py, NEAR_SPEED, "set it down", contact_check=True)
            arm.open()
            arm.line([*dst["xy"], transit_z], py, NEAR_SPEED, "up")
            arm.joint(start_q, "back to the start pose")
        except GraspError as e:
            print(f"GRASP FAILED: {e}; backing off")
            arm.open()
            T = arm.tcp()
            arm.line([*T[:2, 3], transit_z], hand_yaw(T[:3, :3]), NEAR_SPEED, "up")
            arm.joint(start_q, "back to the start pose")
            sys.exit(1)
        except MotionError as e:
            sys.exit(f"STOPPED: {e}\nNo further motion. Check the arm, then move it back by hand or teleop.")

        kinematics_check(arm.logs)
        if args.dry_run:
            print(f"dry run: every move planned and checked. Images in {args.out}")
            return
        time.sleep(0.5)
        after = capture(cams["scene"]["serial"])
        seen = find_blocks(after, cams["scene"]["T"])
        annotate(after, seen, args.out / "scene_after.png")
        there = [b for b in seen if np.linalg.norm(b["xy"] - dst["xy"]) < 0.03]
        levels = max((b["levels"] for b in there), default=0)
        want = dst["levels"] + 1
        print(("STACKED" if levels >= want else "NOT STACKED") + f": {levels} high at the target (wanted {want})")
        print(f"images in {args.out}")


if __name__ == "__main__":
    main()
