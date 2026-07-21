# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

This repo holds **two independent stacks** for the Agility Robotics Digit V4 humanoid. They share the robot but use different simulators, build systems, and Python environments — never assume changes in one affect the other.

- **`nwaves_digit/`** — Isaac Lab (Isaac Sim 4.5+) imitation-learning pipeline for dual-arm pick-and-place. Manager-based Gymnasium envs, BC-RNN via robomimic, MimicGen augmentation, keyboard/XR/ADB teleop. Runs in the Isaac Sim Python environment. See `nwaves_digit/CLAUDE.md` for commands, env registrations, and architecture.
- **`digit_ros/`** — ROS 2 Humble + Gazebo Classic workspace for VR teleoperation of Digit's upper body via SEW-constrained IK. Three colcon packages (`digit_description`, `digit_gazebo`, `digit_teleop`). Pure NumPy IK at 20 Hz. Runs against system `/usr/bin/python3` (rclpy). See `digit_ros/CLAUDE.md` for build/launch commands and the control pipeline.

The two stacks are not wired together: there is no shared code, no shared build, and no message bridge. They are siblings, not layers.

## Working across both stacks

- Pick the right Python: Isaac Lab scripts must run inside the Isaac Sim Python; ROS nodes use `/usr/bin/python3`. Mixing them breaks imports.
- The Digit URDF in `digit_ros/src/digit_description/` and the Digit USD used by `nwaves_digit/` describe the same robot but are maintained separately. If joint limits, link names, or arm geometry change in one, the other does **not** auto-update.
- When a task touches only one stack, read that subdirectory's `CLAUDE.md` first — it contains the detailed architecture, tuning points, and gotchas (notably the `gazebo_ros2_control` PID workaround in `digit_ros` and the manager-based config layering in `nwaves_digit`).
