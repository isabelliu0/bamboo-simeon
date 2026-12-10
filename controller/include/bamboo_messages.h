#pragma once

#include <msgpack.hpp>
#include <string>
#include <vector>

namespace bamboo_msgs {
// Robot state message
struct RobotState {
  std::vector<double> q;      // Joint positions (7)
  std::vector<double> dq;     // Joint velocities (7)
  std::vector<double> tau_J;  // Joint torques (7)
  std::vector<double> O_T_EE; // End-effector pose (16 - 4x4 matrix)
  double time_sec;            // Robot's own clock (libfranka robot_state.time)
  double wall_time; // Control computer's system clock, Unix seconds, read
                    // right after the state (for estimating clock offsets)

  MSGPACK_DEFINE_MAP(q, dq, tau_J, O_T_EE, time_sec, wall_time)
};

// Per-tick log of one trajectory, returned as the "log" field of the
// execute_trajectory reply. One row per libfranka control callback (1 kHz),
// including the tick that ends the trajectory (also when it ends early).
// Every field is a flat array; a field with k values per tick holds n * k
// values, row after row (row i is [i * k, (i + 1) * k)), n = t.size().
struct TrajectoryLog {
  std::vector<double> t;        // System clock at the tick, Unix seconds (n)
  std::vector<double> time_sec; // Robot clock, robot_state.time, s (n)
  std::vector<double> q;        // Measured joint positions, rad (n * 7)
  std::vector<double> dq;       // Measured joint velocities, rad/s (n * 7)
  std::vector<double> tau_J;    // Measured joint torques, Nm (n * 7)
  std::vector<double> q_cmd;    // Interpolator setpoint for the tick, rad
                                // (n * 7)
  std::vector<double> O_T_EE;   // EE pose, each row libfranka's column-major
                                // 4x4 (n * 16)
  std::vector<double> O_F_ext_hat_K; // Estimated external wrench, base frame,
                                     // [N, N, N, Nm, Nm, Nm] (n * 6)
  bool truncated = false; // True if the log filled up and later ticks were
                          // dropped (the trajectory itself was unaffected)

  MSGPACK_DEFINE_MAP(t, time_sec, q, dq, tau_J, q_cmd, O_T_EE, O_F_ext_hat_K,
                     truncated)
};

// Waypoint with timing information
struct TimedWaypoint {
  std::vector<double> q_goal;   // Goal joint positions (7)
  std::vector<double> velocity; // Desired velocity at waypoint (7)
  double duration;              // Duration for this waypoint
  std::vector<double> kp;       // Stiffness (7)
  std::vector<double> kd;       // Damping (7)

  MSGPACK_DEFINE_MAP(q_goal, velocity, duration, kp, kd)
};

// Trajectory request
struct TrajectoryRequest {
  std::vector<TimedWaypoint> waypoints;
  double default_duration;
  std::vector<double> default_velocity;

  MSGPACK_DEFINE_MAP(waypoints, default_duration, default_velocity)
};
} // namespace bamboo_msgs
