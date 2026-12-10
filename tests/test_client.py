"""Client-side handling of control node replies, with a fake socket (no robot, no server)."""

from __future__ import annotations

import msgpack
import numpy as np
import pytest
import zmq

from bamboo.client import TRAJECTORY_LOG_COLUMNS, BambooFrankaClient


class FakeSocket:
    """Stands in for the REQ socket: records requests, replies with canned messages."""

    def __init__(self, reply: dict) -> None:
        self.reply = msgpack.packb(reply)
        self.sent: list[dict] = []
        self.opts = {zmq.RCVTIMEO: 5000}

    def send(self, data: bytes) -> None:
        self.sent.append(msgpack.unpackb(data, raw=False))

    def recv(self) -> bytes:
        return self.reply

    def getsockopt(self, opt: int) -> int:
        return self.opts[opt]

    def setsockopt(self, opt: int, value: int) -> None:
        self.opts[opt] = value


def make_client(reply: dict) -> BambooFrankaClient:
    client = BambooFrankaClient.__new__(BambooFrankaClient)  # skip connecting
    client.control_socket = FakeSocket(reply)
    client.gripper_socket = None
    client.enable_gripper = False
    client.gripper_type = "franka"
    return client


def server_log(n: int) -> dict:
    """A log as the server packs it: flat lists, n rows."""
    log: dict = {}
    for key, width in TRAJECTORY_LOG_COLUMNS.items():
        log[key] = [float(i) for i in range(n * width)]
    log["truncated"] = False
    return log


def path() -> np.ndarray:
    return np.zeros((2, 7))


def test_reply_with_log() -> None:
    client = make_client({"success": True, "error": "", "log": server_log(5)})
    result = client.execute_joint_impedance_path(path(), durations=[1.0, 1.0])
    assert result["success"] is True
    log = result["log"]
    assert log["t"].shape == (5,)
    assert log["time_sec"].shape == (5,)
    for key in ("q", "dq", "tau_J", "q_cmd"):
        assert log[key].shape == (5, 7)
        assert log[key].dtype == np.float64
    assert log["O_T_EE"].shape == (5, 16)
    assert log["O_F_ext_hat_K"].shape == (5, 6)
    # row-major rows of the flat list: row 1 of q is values 7..13
    np.testing.assert_array_equal(log["q"][1], np.arange(7, 14))
    assert log["truncated"] is False
    # the socket timeout is restored after the trajectory
    assert client.control_socket.opts[zmq.RCVTIMEO] == 5000


def test_failed_reply_keeps_log() -> None:
    client = make_client({"success": False, "error": "Trajectory execution failed", "log": server_log(3)})
    result = client.execute_joint_impedance_path(path())
    assert result["success"] is False
    assert result["error"] == "Trajectory execution failed"
    assert result["log"]["q"].shape == (3, 7)


def test_empty_log() -> None:
    client = make_client({"success": False, "error": "Empty trajectory", "log": server_log(0)})
    result = client.execute_joint_impedance_path(path())
    assert result["log"]["t"].shape == (0,)
    assert result["log"]["q"].shape == (0, 7)


def test_reply_without_log() -> None:
    """A server without logging: the old reply shape, no 'log' key in the result."""
    client = make_client({"success": True, "error": ""})
    assert client.execute_joint_impedance_path(path()) == {"success": True}
    client = make_client({"success": False, "error": "Joint limit violated"})
    assert client.execute_joint_impedance_path(path()) == {"success": False, "error": "Joint limit violated"}


def test_malformed_log_does_not_fail_the_trajectory() -> None:
    log = server_log(2)
    log["q"] = log["q"][:-1]  # not a multiple of 7
    client = make_client({"success": True, "error": "", "log": log})
    assert client.execute_joint_impedance_path(path()) == {"success": True}


def robot_state(**extra: float) -> dict:
    eye = np.eye(4)
    eye[:3, 3] = [0.3, 0.1, 0.5]
    return {
        "q": [0.0] * 7,
        "dq": [0.0] * 7,
        "tau_J": [0.0] * 7,
        "O_T_EE": eye.T.reshape(-1).tolist(),  # column-major, as libfranka sends it
        "time_sec": 12.5,
        **extra,
    }


def test_joint_states_wall_time() -> None:
    client = make_client({"success": True, "data": robot_state(wall_time=1764400000.25)})
    states = client.get_joint_states()
    assert states["wall_time"] == 1764400000.25
    assert states["ee_pose"][0][3] == 0.3
    assert client.control_socket.sent == [{"command": "get_robot_state"}]


def test_joint_states_without_wall_time() -> None:
    client = make_client({"success": True, "data": robot_state()})
    assert client.get_joint_states()["wall_time"] is None


def franka_client(reply: dict) -> BambooFrankaClient:
    client = make_client(reply)
    client.enable_gripper = True
    client.gripper_type = "franka"
    return client


def test_close_gripper_sends_the_expected_width() -> None:
    client = franka_client({"success": True, "width": 0.0436})
    r = client.close_gripper(speed=0.05, force=0.15, expected_width=0.044, width_tolerance=0.005)
    assert r == {"success": True, "width": 0.0436}
    sent = client.control_socket.sent[-1]
    assert sent["command"] == "close_gripper"
    assert sent["width"] == 0.044 and sent["epsilon_inner"] == 0.005 and sent["epsilon_outer"] == 0.005
    assert client.control_socket.opts[zmq.RCVTIMEO] == 5000


def test_close_gripper_without_a_width_keeps_the_old_message() -> None:
    client = franka_client({"success": True})
    client.close_gripper()
    assert set(client.control_socket.sent[-1]) == {"command", "speed", "force"}


def test_open_gripper_width() -> None:
    client = franka_client({"success": True})
    client.open_gripper(width=0.07)
    assert client.control_socket.sent[-1]["width"] == 0.07
    client.open_gripper()
    assert client.control_socket.sent[-1]["width"] == 0.08


class TimeoutSocket(FakeSocket):
    def recv(self) -> bytes:
        raise zmq.Again()


def test_a_timeout_replaces_the_socket() -> None:
    from bamboo.client import BambooTimeoutError

    client = franka_client({})
    client.control_socket = TimeoutSocket({})
    recreated = []
    client._recreate_control_socket = lambda: recreated.append(True)  # type: ignore[method-assign]
    with pytest.raises(BambooTimeoutError):
        client.get_gripper_state()
    assert recreated == [True]
    assert client.execute_joint_impedance_path(np.zeros((1, 7)))["success"] is False
    assert recreated == [True, True]
