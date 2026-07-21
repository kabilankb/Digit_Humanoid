# Digit_Humanoid

Two independent simulation stacks for the Agility Robotics **Digit V4** humanoid. They share the same physical robot but use different simulators, build systems, and Python environments — changes in one do not affect the other.

| Stack | Simulator | Purpose |
|---|---|---|
| [`nwaves_digit/`](nwaves_digit) | Isaac Lab (Isaac Sim 4.5+) | Imitation-learning pipeline for dual-arm pick-and-place |
| [`digit_ros/`](digit_ros) | ROS 2 Humble + Gazebo Classic | VR teleoperation of the upper body via SEW-constrained IK |

## `nwaves_digit/` — Isaac Lab imitation learning

Manager-based Gymnasium environment for Digit V4 dual-arm pick-and-place, with keyboard / OpenXR / ADB teleop and a full record → annotate → augment → train → evaluate pipeline (BC-RNN via robomimic, MimicGen augmentation).

```bash
# First-time setup: download robot USD asset
python scripts/download_asset.py

# 1. Record demonstrations
python scripts/record_demos.py --task Isaac-PickPlace-Digit-Abs-v0 --teleop_device keyboard --dataset_file ./datasets/digit_demos.hdf5 --num_demos 10

# 2. Annotate demos for MimicGen
python scripts/annotate_demos.py --task Isaac-PickPlace-Digit-Abs-v0 --input_file ./datasets/digit_demos.hdf5 --output_file ./datasets/digit_demos_annotated.hdf5 --auto

# 3. Generate augmented dataset
python scripts/generate_mimicgen_dataset.py --task Isaac-PickPlace-Digit-Abs-v0 --input_file ./datasets/digit_demos_annotated.hdf5 --output_file ./datasets/digit_mimicgen_dataset.hdf5 --generation_num_trials 1000 --num_envs 4

# 4. Train BC-RNN policy
python scripts/train_policy.py --task Isaac-PickPlace-Digit-Abs-v0 --algo bc --dataset ./datasets/digit_mimicgen_dataset.hdf5 --epochs 2000

# 5. Evaluate trained policy
python scripts/run_inference.py --task Isaac-PickPlace-Digit-Abs-v0 --checkpoint ./logs/robomimic/<exp>/model_epoch_2000.pth --num_rollouts 10
```

All scripts run with the Isaac Sim Python environment. See [`nwaves_digit/CLAUDE.md`](nwaves_digit/CLAUDE.md) for architecture details, environment registrations, and platform notes.

## `digit_ros/` — ROS 2 + Gazebo VR teleop

Three colcon packages (`digit_description`, `digit_gazebo`, `digit_teleop`) driving Digit's upper body from VR-tracked shoulder/elbow/wrist poses through a pure-NumPy SEW IK solver running at 20 Hz. Legs are locked in place.

```bash
# Build all packages
colcon build --symlink-install
source install/setup.bash

# Full system: Gazebo + controllers + VR teleop node
ros2 launch digit_teleop digit_full.launch.py

# Visualize the URDF in RViz (no Gazebo)
ros2 launch digit_description display.launch.py
```

Runs against the system `/usr/bin/python3` (rclpy). See [`digit_ros/CLAUDE.md`](digit_ros/CLAUDE.md) for the control pipeline, launch timing gotchas, and tuning points.

## Notes

- The Digit URDF (`digit_ros/src/digit_description/`) and the Digit USD (`nwaves_digit/`) describe the same robot but are maintained separately — joint limit or geometry changes in one do not propagate to the other.
- Pick the matching Python for whichever stack you're working in; mixing Isaac Sim Python and system Python breaks imports.
