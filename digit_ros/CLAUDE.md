# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ROS 2 (Humble) workspace for VR teleoperation of the Agility Robotics Digit V4 humanoid **upper body** in Gazebo Classic. The operator's VR-tracked shoulder/elbow/wrist poses drive both 7-DOF arms via SEW (Shoulder-Elbow-Wrist) constrained IK; the legs are locked.

This is the ROS/Gazebo sibling of the Isaac Lab pipeline in `../nwaves_digit/` — same robot, but a different simulator and control stack. The two are independent: this workspace has no dependency on Isaac Sim.

## Build & Run

Standard colcon workflow from the workspace root (`digit_ros/`):

```bash
# Build all three packages
colcon build --symlink-install

# Source the overlay (required in every new shell before launching)
source install/setup.bash      # or setup.zsh

# Build a single package
colcon build --packages-select digit_teleop
```

Launch targets:

```bash
# Full system: Gazebo + controllers + VR teleop node
ros2 launch digit_teleop digit_full.launch.py

# Gazebo simulation + ros2_control controllers only
ros2 launch digit_gazebo digit_gazebo.launch.py        # gui:=false verbose:=true

# VR teleop node alone (expects controllers already running)
ros2 launch digit_teleop vr_teleop.launch.py

# Visualize URDF in RViz with joint sliders (no Gazebo)
ros2 launch digit_description display.launch.py
```

After editing the `vr_teleop_node` Python source, `colcon build --symlink-install` plus re-source makes the change live (symlink install means launch/config edits don't even need a rebuild).

## Architecture

Three packages, two build types:

- **`digit_description`** (`ament_cmake`) — URDF/xacro, meshes, RViz config. Single source of truth for robot geometry and joint limits. `urdf/digit.urdf.xacro` is the robot; `urdf/digit.ros2_control.xacro` declares the `ros2_control` hardware interfaces.
- **`digit_gazebo`** (`ament_cmake`) — Gazebo Classic launch, world, and `ros2_control` controller YAML. Installs `launch config worlds` to `share/`.
- **`digit_teleop`** (`ament_python`) — The VR teleop node and IK math. Console entry point `vr_teleop_node` (see `setup.py`).

### Teleop control pipeline

```
VR tracker poses (/vr/{side}_{shoulder,elbow,wrist}, PoseStamped 6DOF)
  → VRTeleopNode (20 Hz timer)
  → per-arm SEW IK: compute operator swivel angle, map VR wrist delta to robot workspace
  → SEWIKSolver (DLS + null-space SEW tracking, pure NumPy)
  → /upper_body_controller/joint_trajectory (JointTrajectory, 14 joints)
  → JointTrajectoryController → gazebo_ros2_control → Gazebo
```

The three `digit_teleop` modules form a clean layering — edit the lowest layer that fits:
- `arm_kinematics.py` — FK, numerical Jacobian, and the SEW swivel-angle definition. The Digit arm chains (`LEFT_ARM_CHAIN`, `RIGHT_ARM_CHAIN`) are hand-transcribed `JointDef`s from the URDF origins/axes/limits. **If you change the URDF arm geometry or limits, update these chains to match** — they are not parsed from the URDF at runtime.
- `sew_ik_solver.py` — `SEWIKSolver` (DLS pose tracking with SEW angle in the null space, joint-limit avoidance) and `DualArmSEWIKSolver`.
- `vr_teleop_node.py` — ROS glue: subscriptions, reference-pose capture, relative VR→robot mapping, trajectory publishing.

### Relative teleop mapping

On the first frame where all three trackers for a side are available, the node captures a VR reference pose. Robot motion is driven by the *displacement* from that reference (position and orientation) applied to the robot's FK pose at q=0 — not by absolute VR coordinates. So the operator's starting pose defines the neutral robot pose.

### ros2_control / Gazebo gotcha

`gazebo_ros2_control` (Gazebo Classic) with a plain `position` interface uses kinematic `SetPosition`, which **does not hold an articulated arm against gravity**. The URDF therefore declares a custom `position_pid` command interface (`pos_pid_iface` macro in `digit.ros2_control.xacro`) so the plugin applies PID→effort via `SetForce`. Per-joint PID gains live in `<param>` tags in that xacro. The interface is still exported to controllers as `position`, so the controller YAML is unchanged.

### Joint groups

- **Upper body** (14 joints, controlled): `upper_body_controller`. Joint order is fixed and shared between three places that must stay in sync — `ALL_UPPER_BODY_JOINTS` in `vr_teleop_node.py`, the `upper_body_controller.joints` list in `digit_controllers.yaml`, and the joint names in the URDF. Order is left arm (7) then right arm (7).
- **Legs** (14 joints, locked): `leg_controller` holds them at position with high PID gains. Not teleoperated.

## Launch timing fragility

`digit_gazebo.launch.py` sequences startup with **hard-coded `TimerAction` delays** (spawn at 10 s, `joint_state_broadcaster` at 25 s, arm/leg controllers at 35 s) rather than event handlers. On slower or faster machines these may need tuning. The robot is spawned by calling `spawn_entity.py` with `/usr/bin/python3` explicitly to avoid picking up a venv/uv Python.

## Key tuning points

- IK behavior: `config/vr_teleop.yaml` (`ik_damping`, `ik_sew_gain`, `ik_max_iter`, `position_scale`, `publish_rate`).
- Joint PID gains (Gazebo holding torque): `<param>` tags in `digit.ros2_control.xacro`.
- Controller setup (joint lists, command/state interfaces, rates): `digit_controllers.yaml`.
- Arm geometry / joint limits: must be consistent between `digit.urdf.xacro` and the `*_ARM_CHAIN` definitions in `arm_kinematics.py`.

## Conventions

- Quaternions are `[w, x, y, z]` throughout (`pose_to_pos_quat`, `quat_to_rotation`, `rotation_to_quat`). ROS messages are converted on entry.
- URDF RPY convention is `Rz(yaw) @ Ry(pitch) @ Rx(roll)` (`rpy_to_rotation`).
- The IK stack is intentionally pure NumPy (no scipy/KDL) so it runs in real time at 20 Hz+.
