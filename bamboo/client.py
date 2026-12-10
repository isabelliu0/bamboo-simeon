from __future__ import annotations

import logging
import time
from typing import TypedDict

import msgpack
import numpy as np
import zmq

_log = logging.getLogger(__name__)

SOCKET_TIMEOUT_MS = 5000
# Gripper commands can take longer than 5 s
GRIPPER_TIMEOUT_MS = 15000


class BambooConnectionError(Exception):
    """Raised when connection to bamboo control node fails."""

    pass


class BambooTimeoutError(Exception):
    """Raised when operation times out."""

    pass


class BambooGripperError(Exception):
    """Raised when gripper operation fails."""

    pass


class JointStates(TypedDict, total=False):
    """Type definition for joint states dictionary."""

    ee_pose: list[list[float]]
    qpos: list[float]
    dq: list[float]
    tau_J: list[float]
    time_sec: float
    wall_time: float
    gripper_state: float
    gripper_is_grasped: bool
    gripper_is_moving: bool


# Columns of the per-tick trajectory log and their width per tick. The server
# sends each as a flat list (n * k values, tick after tick); the client returns
# them as numpy arrays of shape (n,) for k == 1 and (n, k) otherwise.
TRAJECTORY_LOG_COLUMNS = {
    "t": 1,  # control computer's system clock, Unix seconds
    "time_sec": 1,  # robot clock (libfranka robot_state.time), seconds
    "q": 7,  # measured joint positions, rad
    "dq": 7,  # measured joint velocities, rad/s
    "tau_J": 7,  # measured joint torques, Nm
    "q_cmd": 7,  # interpolator setpoint for the tick, rad
    "O_T_EE": 16,  # EE pose, libfranka's column-major 4x4 (reshape(n, 4, 4).transpose(0, 2, 1) for row-major)
    "O_F_ext_hat_K": 6,  # estimated external wrench in the base frame, [N, N, N, Nm, Nm, Nm]
}


def _parse_trajectory_log(raw: dict) -> dict:
    """Convert the server's trajectory log (flat lists) to numpy arrays.

    Returns a dict with the TRAJECTORY_LOG_COLUMNS keys present in ``raw`` as float64
    arrays of shape (n,) or (n, k), and ``truncated`` (bool). Unknown keys pass through.
    """
    log: dict = {}
    for key, value in raw.items():
        if key in TRAJECTORY_LOG_COLUMNS:
            width = TRAJECTORY_LOG_COLUMNS[key]
            arr = np.asarray(value, dtype=np.float64)
            log[key] = arr.reshape(-1) if width == 1 else arr.reshape(-1, width)
        elif key == "truncated":
            log[key] = bool(value)
        else:
            log[key] = value
    log.setdefault("truncated", False)
    return log


class BambooFrankaClient:
    """Client for communicating with the bamboo control node."""

    def __init__(
        self,
        control_port: int = 5555,
        server_ip: str = "localhost",
        gripper_port: int = 5559,
        enable_gripper: bool = True,
        gripper_type: str = "robotiq",
    ):
        """Initialize Bamboo Franka Client.

        Args:
            control_port: Port of the bamboo control node (default: 5555)
            server_ip: IP address of the bamboo control node server
            gripper_port: ZMQ port of the gripper server (default: 5559)
            enable_gripper: Whether to enable gripper commands
            gripper_type: Type of gripper - "robotiq" or "franka" (default: "robotiq")
        """
        self.control_port = control_port
        self.server_ip = server_ip
        self.gripper_port = gripper_port
        self.enable_gripper = enable_gripper
        self.gripper_type = gripper_type

        # Validate gripper type
        if gripper_type not in ["robotiq", "franka"]:
            raise ValueError(f"Invalid gripper_type '{gripper_type}'. Must be 'robotiq' or 'franka'")

        # Set up ZMQ context and control socket
        self.zmq_context = zmq.Context()

        # Set up control socket (REQ socket for request-response)
        self.control_socket = self.zmq_context.socket(zmq.REQ)
        self.control_socket.connect(f"tcp://{self.server_ip}:{self.control_port}")
        self.control_socket.setsockopt(zmq.RCVTIMEO, SOCKET_TIMEOUT_MS)
        _log.debug(f"Control client connected to {self.server_ip}:{self.control_port}")

        self.gripper_socket = None

        # For Robotiq, create separate gripper socket to gripper_server
        # For Franka, gripper commands go through control_socket to control_node
        if enable_gripper and gripper_type == "robotiq":
            # Set up ZMQ socket for gripper commands (REQ socket for request-response)
            self.gripper_socket = self.zmq_context.socket(zmq.REQ)
            self.gripper_socket.connect(f"tcp://{self.server_ip}:{gripper_port}")
            self.gripper_socket.setsockopt(zmq.RCVTIMEO, SOCKET_TIMEOUT_MS)
            _log.debug(f"Gripper client connected to {self.server_ip}:{gripper_port}")

        # Test connection by trying to receive a state message
        self._test_connection()

    def _recreate_control_socket(self) -> None:
        """Recreate the control socket after it becomes corrupted.

        This is necessary when ZMQ REQ socket gets into a bad state,
        typically after connection issues or pattern violations.
        """
        _log.warning("Recreating control socket due to socket error")

        # Close the old socket if it exists
        if hasattr(self, "control_socket") and self.control_socket is not None:
            try:
                self.control_socket.close()
            except Exception as e:
                _log.warning(f"Failed to close corrupted control socket: {e}")

        # Try to create a new socket with the existing context
        try:
            self.control_socket = self.zmq_context.socket(zmq.REQ)
        except zmq.ZMQError as e:
            # If socket creation fails, the context itself may be corrupted
            # Recreate the entire context
            _log.warning(f"Failed to create socket from existing context ({e}). Recreating ZMQ context...")

            # Close gripper socket if it exists
            if hasattr(self, "gripper_socket") and self.gripper_socket is not None:
                try:
                    self.gripper_socket.close()
                except Exception as e2:
                    _log.warning(f"Failed to close gripper socket: {e2}")

            # Terminate old context
            try:
                self.zmq_context.term()
            except Exception as e2:
                _log.warning(f"Failed to terminate ZMQ context: {e2}")

            # Create new context and sockets
            self.zmq_context = zmq.Context()
            self.control_socket = self.zmq_context.socket(zmq.REQ)

            # Recreate gripper socket if it was enabled and gripper type is robotiq
            if self.enable_gripper and self.gripper_type == "robotiq":
                self.gripper_socket = self.zmq_context.socket(zmq.REQ)
                self.gripper_socket.connect(f"tcp://{self.server_ip}:{self.gripper_port}")
                self.gripper_socket.setsockopt(zmq.RCVTIMEO, SOCKET_TIMEOUT_MS)
                _log.debug(f"Gripper socket recreated at {self.server_ip}:{self.gripper_port}")

        self.control_socket.connect(f"tcp://{self.server_ip}:{self.control_port}")
        self.control_socket.setsockopt(zmq.RCVTIMEO, SOCKET_TIMEOUT_MS)
        _log.debug(f"Control socket reconnected to {self.server_ip}:{self.control_port}")

    def _test_connection(self) -> None:
        """Test connection to the bamboo control node.

        Raises:
            BambooConnectionError: If connection test fails
        """
        try:
            # Try to receive a state message to verify connection
            _log.debug(f"Establishing connection to bamboo control node at {self.server_ip}:{self.control_port}...")
            self._get_latest_state()
            _log.info(f"Successfully connected to bamboo control node at {self.server_ip}:{self.control_port}")
        except Exception as e:
            raise BambooConnectionError(
                f"Could not connect to bamboo control node at {self.server_ip}:{self.control_port}. "
                f"Make sure the bamboo control node is running. Error: {e}"
            ) from e

    def _get_latest_state(self, max_retries: int = 3) -> dict:
        """Get the latest robot state from the bamboo control node.

        Args:
            max_retries: Maximum number of retry attempts if socket becomes corrupted (default: 3)

        Returns:
            dict: The latest robot state containing q, dq, tau_J, O_T_EE, time_sec,
            and wall_time (control computer's Unix time) from servers that send it

        Raises:
            BambooConnectionError: If server returns error or max retries exceeded
            BambooTimeoutError: If state read times out
        """
        last_error = None

        for attempt in range(max_retries):
            try:
                # Create request
                request = {"command": "get_robot_state"}

                # Send request
                self.control_socket.send(msgpack.packb(request))

                # Receive response
                response_data = self.control_socket.recv()
                response = msgpack.unpackb(response_data, raw=False)

                if not response.get("success", False):
                    raise BambooConnectionError(f"Failed to get robot state: {response.get('error', 'Unknown error')}")

                return response["data"]

            except zmq.Again:
                # A REQ socket that missed its reply can't send again
                self._recreate_control_socket()
                raise BambooTimeoutError("Timeout waiting for robot state response") from None

            except zmq.ZMQError as e:
                # Handle socket corruption errors (e.g., "Socket operation on non-socket")
                last_error = e
                if attempt < max_retries - 1:
                    _log.warning(f"ZMQ socket error on attempt {attempt + 1}/{max_retries}: {e}. Recreating socket...")
                    self._recreate_control_socket()
                    # Retry the operation with the new socket
                    continue

        # Max retries exceeded, raise error
        raise BambooConnectionError(
            f"Failed to get robot state after {max_retries} attempts due to socket errors: {last_error}"
        ) from last_error

    def get_joint_states(self) -> JointStates:
        """Get current robot joint states.

        Returns:
            Dict with 'ee_pose', 'qpos', 'dq', 'tau_J', 'time_sec', 'wall_time', 'gripper_state'.
            'wall_time' is the control computer's system clock (Unix seconds) when the state
            was read, or None if the server does not send it.

        Raises:
            BambooConnectionError: If connection to controller fails
            BambooTimeoutError: If state read times out
            BambooGripperError: If gripper state read fails
        """
        # Get latest state from bamboo control node
        state_msg = self._get_latest_state()

        # Extract joint positions
        qpos = list(state_msg["q"])  # Convert to list for JSON serialization

        # Extract joint velocities
        dq = list(state_msg["dq"])

        # Extract joint torques
        tau_J = list(state_msg["tau_J"])

        # Extract timestamp
        time_sec = float(state_msg["time_sec"])

        # Control computer's system clock (Unix seconds) when the state was read;
        # None from a server that predates it
        wall_time = state_msg.get("wall_time")
        wall_time = float(wall_time) if wall_time is not None else None

        # Extract end-effector pose (4x4 transformation matrix)
        # Convert flat array to 4x4 matrix (column-major)
        ee_pose_flat = list(state_msg["O_T_EE"])
        ee_pose_matrix = np.array(ee_pose_flat).reshape(4, 4)
        # Transpose from column-major to row-major
        ee_pose = ee_pose_matrix.T.tolist()

        # Get gripper state if available, otherwise use default
        if self.enable_gripper:
            gripper_result = self.get_gripper_state()
            if not gripper_result.get("success"):
                raise BambooGripperError(f"Failed to get gripper state: {gripper_result.get('error', 'Unknown error')}")
            gripper_state = gripper_result["state"]["width"]
            gripper_is_grasped = gripper_result["state"]["is_grasped"]
            gripper_is_moving = gripper_result["state"]["is_moving"]
        else:
            gripper_state = 0.0  # No gripper enabled
            gripper_is_grasped = False
            gripper_is_moving = False

        return {
            "ee_pose": ee_pose,
            "qpos": qpos,
            "dq": dq,
            "tau_J": tau_J,
            "time_sec": time_sec,
            "wall_time": wall_time,
            "gripper_state": gripper_state,
            "gripper_is_grasped": gripper_is_grasped,
            "gripper_is_moving": gripper_is_moving,
        }

    def close(self) -> None:
        """Clean up ZMQ resources."""
        if hasattr(self, "control_socket") and self.control_socket is not None:
            self.control_socket.close()
        if hasattr(self, "gripper_socket") and self.gripper_socket is not None:
            self.gripper_socket.close()
        if hasattr(self, "zmq_context") and self.zmq_context is not None:
            self.zmq_context.term()

    def __enter__(self) -> BambooFrankaClient:
        """Context manager entry."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object | None,
    ) -> None:
        """Context manager exit."""
        self.close()

    def get_joint_positions(self) -> list[float]:
        return self.get_joint_states()["qpos"]

    def _send_panda_hand_command(self, command: dict, timeout_ms: int = GRIPPER_TIMEOUT_MS) -> dict:
        """Send a command to the control node.

        Args:
            command: Dict with command to send
            timeout_ms: Timeout in milliseconds (default GRIPPER_TIMEOUT_MS: a grasp can outlast 5 s)

        Returns:
            Dict with response from control node

        Raises:
            BambooTimeoutError: If command times out
        """
        try:
            # Save old timeout
            old_timeout = self.control_socket.getsockopt(zmq.RCVTIMEO)
            self.control_socket.setsockopt(zmq.RCVTIMEO, timeout_ms)

            try:
                # Send command
                self.control_socket.send(msgpack.packb(command))

                # Receive response
                response_data = self.control_socket.recv()
                response = msgpack.unpackb(response_data, raw=False)

                return response  # type: ignore[no-any-return]
            finally:
                # Restore timeout
                self.control_socket.setsockopt(zmq.RCVTIMEO, old_timeout)

        except zmq.Again:
            self._recreate_control_socket()
            raise BambooTimeoutError("Timeout waiting for control node response") from None

    def _recreate_gripper_socket(self) -> None:
        """Recreate the Robotiq gripper socket after a timeout."""
        _log.warning("Recreating gripper socket")
        if self.gripper_socket is not None:
            try:
                self.gripper_socket.close(linger=0)
            except Exception as e:
                _log.warning(f"Failed to close gripper socket: {e}")
        self.gripper_socket = self.zmq_context.socket(zmq.REQ)
        self.gripper_socket.connect(f"tcp://{self.server_ip}:{self.gripper_port}")
        self.gripper_socket.setsockopt(zmq.RCVTIMEO, SOCKET_TIMEOUT_MS)

    def _send_robotiq_command(self, command: dict, timeout_ms: int = GRIPPER_TIMEOUT_MS) -> dict:
        """Send a command to the gripper server.

        Args:
            command: Dict with command to send
            timeout_ms: Timeout in milliseconds (longer than the server's own 5 s wait for a blocking move)

        Returns:
            Dict with response from gripper server

        Raises:
            BambooGripperError: If gripper not enabled
            BambooTimeoutError: If gripper command times out
        """
        if not self.enable_gripper or self.gripper_socket is None:
            raise BambooGripperError("Gripper not enabled or not connected")

        try:
            old_timeout = self.gripper_socket.getsockopt(zmq.RCVTIMEO)
            self.gripper_socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            try:
                # Send command
                self.gripper_socket.send(msgpack.packb(command))

                # Receive response
                response_data = self.gripper_socket.recv()
                response = msgpack.unpackb(response_data, raw=False)

                return response  # type: ignore[no-any-return]
            finally:
                self.gripper_socket.setsockopt(zmq.RCVTIMEO, old_timeout)

        except zmq.Again:
            self._recreate_gripper_socket()
            raise BambooTimeoutError("Timeout waiting for gripper server response") from None

    def _validate_gains(
        self, joint_confs: np.ndarray, gains: np.ndarray | None, label: str
    ) -> list[list[float]] | None:
        gains_per_waypoint = None
        if gains is not None:
            if not isinstance(gains, np.ndarray):
                raise TypeError(f"{label} must be a numpy array, got {type(gains)}")

            # Validate non-negative
            if np.any(gains < 0):
                raise ValueError(f"All {label} values must be >= 0, got min value {gains.min()}")

            if gains.ndim == 1:
                # Single array of 7 values for all waypoints
                if gains.shape[0] != 7:
                    raise ValueError(f"{label} must have shape (7,), got {gains.shape}")
                # Broadcast to all waypoints - convert to list for each waypoint
                gains_per_waypoint = [gains.tolist()] * joint_confs.shape[0]
            elif gains.ndim == 2:
                # Per-waypoint gains
                if gains.shape[0] != joint_confs.shape[0]:
                    raise ValueError(
                        f"{label} must have same number of rows as joint_confs "
                        f"({joint_confs.shape[0]}), got {gains.shape[0]}"
                    )
                if gains.shape[1] != 7:
                    raise ValueError(f"{label} must have 7 columns, got {gains.shape[1]}")
                # Convert each row to list
                gains_per_waypoint = [gains[i].tolist() for i in range(gains.shape[0])]
            else:
                raise ValueError(f"{label} must be 1D or 2D array, got {gains.ndim}D")

        return gains_per_waypoint

    def execute_joint_impedance_path(
        self,
        joint_confs: np.ndarray,
        joint_vels: np.ndarray | None = None,
        durations: list | None = None,
        default_duration: float = 0.5,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
    ) -> dict:
        """Execute joint impedance trajectory and wait for completion.

        Args:
            joint_confs: (n, 7) array of joint configurations
            joint_vels: (n, 7) array of of joint velocities for each waypoint
            durations: Optional list of durations (in seconds) for each waypoint.
                      If None, all waypoints use default_duration.
                      If shorter than joint_confs, remaining waypoints use default_duration.
            default_duration: Default duration in seconds for waypoints (default: 1.0s)
            kp: Optional stiffness gains. Can be:
                - None: Use controller's tuned defaults for all waypoints
                - np.ndarray of shape (7,): Use same custom gains for all waypoints
                - np.ndarray of shape (n, 7): Use different gains per waypoint
            kd: Optional damping gains. Can be:
                - None: Use controller's tuned defaults for all waypoints
                - np.ndarray of shape (7,): Use same custom gains for all waypoints
                - np.ndarray of shape (n, 7): Use different gains per waypoint

        Returns:
            Dict with 'success' (bool), 'error' (str) if failed, and 'log' if the server sent one
            (also for a failed trajectory: the log runs up to the abort). 'log' maps each
            TRAJECTORY_LOG_COLUMNS key to a numpy array with one row per 1 kHz control tick:
            't' (n,) control computer's Unix time; 'time_sec' (n,) robot clock; 'q', 'dq',
            'tau_J', 'q_cmd' (n, 7); 'O_T_EE' (n, 16) column-major; 'O_F_ext_hat_K' (n, 6);
            plus 'truncated' (bool). Servers without logging send no 'log' key.
        """
        try:
            # Validate joint_confs shape
            if joint_confs.ndim != 2:
                raise ValueError(f"joint_confs must be 2D array, got {joint_confs.ndim}D")
            if joint_confs.shape[1] != 7:
                raise ValueError(f"joint_confs must have 7 columns, got {joint_confs.shape[1]}")

            _log.debug(f"Executing {joint_confs.shape[0]} joint waypoints")

            # Validate kp and kd
            kp_per_waypoint = self._validate_gains(joint_confs, kp, "kp")
            kd_per_waypoint = self._validate_gains(joint_confs, kd, "kd")

            # Validate joint_vels parameter
            if joint_vels is None:
                joint_vels = np.array([[0, 0, 0, 0, 0, 0, 0]] * joint_confs.shape[0])
            else:
                if joint_vels.ndim != 2:
                    raise ValueError(f"joint_vels must be 2D array, got {joint_vels.ndim}D")
                if joint_vels.shape[1] != 7:
                    raise ValueError(f"joint_vels must have 7 columns, got {joint_vels.shape[1]}")
                if joint_vels.shape[0] != joint_confs.shape[0]:
                    raise ValueError(
                        f"joint_vels rows ({joint_vels.shape[0]}) must match joint_confs rows ({joint_confs.shape[0]})"
                    )

            # Build trajectory request with all waypoints
            waypoints = []
            total_duration = 0.0

            # Create each waypoint as a TimedWaypoint
            for i, joint_conf in enumerate(joint_confs):
                joint_vel = joint_vels[i]

                # Get waypoint duration
                waypoint_duration = durations[i] if (durations is not None and i < len(durations)) else default_duration
                if waypoint_duration <= 0:
                    waypoint_duration = default_duration
                total_duration += waypoint_duration

                # Create timed waypoint
                waypoint = {
                    "q_goal": joint_conf.tolist(),
                    "velocity": joint_vel.tolist(),
                    "duration": waypoint_duration,
                }

                if kp_per_waypoint is not None:
                    waypoint["kp"] = kp_per_waypoint[i]
                if kd_per_waypoint is not None:
                    waypoint["kd"] = kd_per_waypoint[i]

                waypoints.append(waypoint)

            # Create trajectory request
            trajectory_request = {"waypoints": waypoints, "default_duration": default_duration, "default_velocity": []}

            # Create full request
            request = {"command": "execute_trajectory", "data": trajectory_request}

            # Calculate appropriate timeout (total duration + buffer for settling + safety margin)
            # Add 2 seconds for robot settling time plus 50% safety margin
            trajectory_timeout_ms = int((total_duration + 2.0) * 1.5 * 1000)
            # Minimum timeout of 100ms
            trajectory_timeout_ms = max(trajectory_timeout_ms, 100)

            # Temporarily set socket timeout for this trajectory
            old_timeout = self.control_socket.getsockopt(zmq.RCVTIMEO)
            self.control_socket.setsockopt(zmq.RCVTIMEO, trajectory_timeout_ms)
            _log.debug(
                f"Set trajectory timeout to {trajectory_timeout_ms/1000.0:.1f}s for {total_duration:.1f}s trajectory"
            )

            try:
                # Send trajectory to control node and wait for completion
                _log.debug("Sending trajectory to control node...")
                self.control_socket.send(msgpack.packb(request))

                # Receive response (this will block until trajectory completes)
                response_data = self.control_socket.recv()
                response = msgpack.unpackb(response_data, raw=False)
            finally:
                # Restore original timeout
                self.control_socket.setsockopt(zmq.RCVTIMEO, old_timeout)

            result: dict
            if response.get("success", False):
                _log.debug("Trajectory completed successfully")
                result = {"success": True}
            else:
                error_msg = response.get("error", "Trajectory execution failed")
                _log.error(
                    f"Trajectory failed: {error_msg}. \n"
                    f" You may have to restart the controller node on the machine connected to the robot."
                )
                result = {"success": False, "error": error_msg}
            if isinstance(response.get("log"), dict):
                # A malformed log must not turn a finished trajectory into an error
                try:
                    result["log"] = _parse_trajectory_log(response["log"])
                except (TypeError, ValueError) as e:
                    _log.warning(f"Could not parse the trajectory log: {e}")
            return result

        except zmq.Again:
            _log.error("Timeout waiting for trajectory completion")
            self._recreate_control_socket()
            return {"success": False, "error": "Timeout waiting for trajectory completion"}
        except ValueError as e:
            # Validation errors from parameter checks
            error_msg = f"Invalid trajectory parameters: {e}"
            _log.error(error_msg)
            return {"success": False, "error": error_msg}

    def open_gripper(
        self, speed: float = 0.05, force: float = 0.1, blocking: bool = True, width: float | None = None
    ) -> dict:
        """Open the gripper.

        Args:
            speed: Gripper opening speed (0.0 to 1.0 for robotiq, 0.01 to 0.1 for panda hand)
            force: Gripper force (Robotiq only)
            blocking: Whether to block until gripper finishes (Robotiq only, Franka always blocks)
            width: Opening (m); default fully open (0.08 Franka Hand, 0.085 Robotiq 2F-85)

        Returns:
            Dict with response from gripper

        Raises:
            BambooGripperError: If gripper not enabled or command fails
            BambooTimeoutError: If gripper command times out
        """
        if not self.enable_gripper:
            raise BambooGripperError("Gripper not enabled")

        if self.gripper_type == "franka":
            command = {
                "command": "open_gripper",
                "width": 0.08 if width is None else float(width),
                "speed": speed,
            }
            return self._send_panda_hand_command(command)
        else:
            command = {
                "command": "open_gripper",
                "width": 0.085 if width is None else float(width),
                "speed": speed,
                "force": force,
                "blocking": blocking,
            }
            return self._send_robotiq_command(command)

    def close_gripper(
        self,
        speed: float = 0.05,
        force: float = 0.8,
        blocking: bool = True,
        expected_width: float | None = None,
        width_tolerance: float = 0.005,
    ) -> dict:
        """Close the gripper.

        Args:
            speed: Gripper closing speed (0.0 to 1.0 for robotiq, 0.01 to 0.1 for panda hand)
            force: Gripper force (0.0 to 1.0, mapped to 5-70N for Franka)
            blocking: Whether to block until gripper finishes (Robotiq only, Franka always blocks)
            expected_width: Franka Hand only. The object's width (m): the grasp succeeds only if the fingers stop
                within width_tolerance of it. Without it the server accepts any width from 0 to 0.08 m, so
                'success' is True even when the fingers close on nothing.
            width_tolerance: Allowed difference (m) from expected_width, either way.

        Returns:
            Dict with response from gripper. Franka Hand servers from this version on also return 'width', where
            the fingers stopped (m).

        Raises:
            BambooGripperError: If gripper not enabled or command fails
            BambooTimeoutError: If gripper command times out
        """
        if not self.enable_gripper:
            raise BambooGripperError("Gripper not enabled")

        if self.gripper_type == "franka":
            command = {
                "command": "close_gripper",
                "speed": speed,
                "force": force,  # Will be converted to Newtons in C++ (5-70N)
            }
            if expected_width is not None:
                command["width"] = float(expected_width)
                command["epsilon_inner"] = float(width_tolerance)
                command["epsilon_outer"] = float(width_tolerance)
            return self._send_panda_hand_command(command)
        if expected_width is not None:
            _log.warning("expected_width is only supported for the Franka Hand; ignored")
        command = {
            "command": "close_gripper",
            "speed": speed,
            "force": force,
            "blocking": blocking,
        }
        return self._send_robotiq_command(command)

    def get_gripper_state(self) -> dict:
        """Get current gripper state.

        Returns:
            Dict with 'success' and 'state' from gripper

        Raises:
            BambooGripperError: If gripper not enabled or command fails
            BambooTimeoutError: If gripper command times out
        """
        if not self.enable_gripper:
            raise BambooGripperError("Gripper not enabled")

        command = {"command": "get_gripper_state"}

        if self.gripper_type == "franka":
            return self._send_panda_hand_command(command)
        else:
            return self._send_robotiq_command(command)


def main() -> None:
    """Simple test of the BambooFrankaClient."""
    import argparse

    parser = argparse.ArgumentParser(description="Test Bamboo Franka Client")
    parser.add_argument("--port", default=5555, type=int, help="Port of bamboo control node")
    parser.add_argument("--ip", default="localhost", type=str, help="IP address of bamboo control node server")
    parser.add_argument("--samples", default=5, type=int, help="Number of state samples to fetch")
    parser.add_argument("--gripper-port", default=5559, type=int, help="ZMQ port of gripper server")
    parser.add_argument("--no-gripper", action="store_true", help="Disable gripper commands")
    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    print(f"Testing BambooFrankaClient at {args.ip}:{args.port}")

    try:
        with BambooFrankaClient(
            control_port=args.port,
            server_ip=args.ip,
            gripper_port=args.gripper_port,
            enable_gripper=not args.no_gripper,
        ) as client:
            print(f"\nFetching {args.samples} state samples:")
            print("-" * 60)

            for i in range(args.samples):
                result = client.get_joint_states()
                print(f"Sample {i+1}:")
                print(f"  Joint positions: {[f'{q:.4f}' for q in result['qpos']]}")
                print(
                    f"  EE position: [{result['ee_pose'][0][3]:.4f}, "
                    f"{result['ee_pose'][1][3]:.4f}, {result['ee_pose'][2][3]:.4f}]"
                )
                print(f"  Gripper state: {result['gripper_state']}")

                if i < args.samples - 1:
                    time.sleep(0.2)  # Small delay between samples

        print("\nTest completed successfully!")

    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"Error during test: {e}")


if __name__ == "__main__":
    main()
