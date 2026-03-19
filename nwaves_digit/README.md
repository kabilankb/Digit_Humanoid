# Digit V4 Pick-and-Place — Imitation Learning Pipeline

Dual-arm pick-and-place for the [Agility Robotics Digit V4](https://agilityrobotics.com/) humanoid using imitation learning in [IsaacLab](https://github.com/isaac-sim/IsaacLab) (manager-based workflow).

## Overview

The pipeline follows four stages:

```
1. Record Demos  →  2. Annotate  →  3. Augment (MimicGen)  →  4. Train Policy  →  5. Evaluate
```

| Stage | Script | Output |
|-------|--------|--------|
| Record demonstrations | `scripts/record_demos.py` | `datasets/digit_demos.hdf5` |
| Annotate subtasks | `scripts/annotate_demos.py` | `datasets/digit_demos_annotated.hdf5` |
| Augment with MimicGen | `scripts/generate_mimicgen_dataset.py` | `datasets/digit_mimicgen_dataset.hdf5` |
| Train BC-RNN policy | `scripts/train_policy.py` | `logs/robomimic/.../model.pth` |
| Run inference | `scripts/run_inference.py` | — |

## Project Structure

```
nwaves_digit/
├── README.md
├── robots/
│   └── digit.py                    # DIGIT_V4_CFG, DIGIT_V4_HIGH_PD_CFG
├── devices/
│   ├── __init__.py
│   ├── dual_arm_keyboard.py        # DualArmKeyboard (12D output, TAB switches arms)
│   └── digit_retargeter.py         # DigitRetargeter (XR hand tracking → 12D deltas)
├── envs/
│   ├── __init__.py                 # gym.register("Isaac-PickPlace-Digit-Abs-v0")
│   └── digit_pick_place/
│       ├── config.py               # Constants, EEF links, initial pose
│       ├── scene_cfg.py            # Scene: robot, table, object, lights
│       ├── actions_cfg.py          # Dual-arm IK actions (Cartesian → joint via DLS)
│       ├── observations_cfg.py     # Observations: proprioception, EEF, object
│       ├── terminations_cfg.py     # Terminations: object drop, task success
│       ├── events_cfg.py           # Reset events
│       ├── digit_pick_place_env_cfg.py  # Main env config (assembles everything)
│       └── mdp/
│           ├── __init__.py
│           ├── observations.py     # Custom observation functions
│           ├── terminations.py     # Custom termination functions
│           └── events.py           # Custom event functions
├── config/
│   └── agents/robomimic/
│       └── bc_rnn_low_dim.json     # BC-RNN training config
├── scripts/
│   ├── record_demos.py             # Teleoperation demo recording
│   ├── annotate_demos.py           # MimicGen annotation
│   ├── generate_mimicgen_dataset.py # MimicGen data augmentation
│   ├── train_policy.py             # BC-RNN training via robomimic
│   └── run_inference.py            # Policy evaluation
└── datasets/                       # HDF5 demo storage
```

## Prerequisites

- **IsaacLab** installed and sourced (tested with Isaac Sim 4.5+)
- No additional pip packages required — all dependencies are bundled with Isaac Sim

## Setup — Download Robot Asset

The Digit V4 USD is hosted on NVIDIA Nucleus. Download it locally for offline use and faster loading:

```bash
python scripts/download_asset.py
```

This saves the USD and all referenced meshes to `assets/digit_v4/`. The environment auto-detects the local file and uses it. If not downloaded, it falls back to fetching from Nucleus at runtime.

## Robot Configuration

The Digit V4 USD asset is loaded from Isaac Nucleus. The robot is configured as:

- **Fixed base** (`fix_root_link=True`) — lower body is anchored
- **Gravity disabled** — robot stays in place
- **Legs locked** — high stiffness (10000) and damping (1000) hold legs at zero
- **Arms** — high PD gains (stiffness=4400, damping=40) for manipulation
- **Orientation** — 90° anti-clockwise Z rotation to face the table
- **IK control** — Differential Inverse Kinematics (Damped Least Squares) converts Cartesian EEF deltas to joint positions

### Initial Arm Pose

Both arms start in a manipulation-ready pose (defined in `envs/digit_pick_place/config.py`):

| Joint | Left Arm | Right Arm |
|-------|----------|-----------|
| shoulder_pitch | -0.5 rad | 0.5 rad |
| elbow | -1.5708 rad (−90°) | 1.5708 rad (90°) |
| All others | 0.0 | 0.0 |

To change the initial pose, edit `INIT_JOINT_POS` in `envs/digit_pick_place/config.py`.

## Teleoperation

### Keyboard (works on any platform)

```bash
python scripts/record_demos.py \
    --task Isaac-PickPlace-Digit-Abs-v0 \
    --teleop_device keyboard \
    --dataset_file ./datasets/digit_demos.hdf5 \
    --num_demos 10 \
    --enable_cameras
```

**Controls:**

| Key | Action |
|-----|--------|
| TAB | Switch active arm (left / right) |
| W / S | Move EEF along X +/− |
| A / D | Move EEF along Y +/− |
| Q / E | Move EEF along Z +/− |
| Z / X | Rotate EEF roll +/− |
| T / G | Rotate EEF pitch +/− |
| C / V | Rotate EEF yaw +/− |
| R | Reset episode |
| L | Zero all deltas |

Sensitivity can be changed in `digit_pick_place_env_cfg.py` (`pos_sensitivity`, `rot_sensitivity`).

### XR Hand Tracking (x86 + VR headset)

Requires an x86 system with OpenXR support (e.g., Meta Quest 3S via Quest Link + SteamVR).

```bash
python scripts/record_demos.py \
    --task Isaac-PickPlace-Digit-Abs-v0 \
    --teleop_device xr \
    --xr \
    --dataset_file ./datasets/digit_demos.hdf5 \
    --num_demos 10 \
    --enable_cameras
```

Both hands are tracked simultaneously:
- **Left hand** → Left arm EEF
- **Right hand** → Right arm EEF

The `DigitRetargeter` converts wrist poses to frame-to-frame SE(3) deltas which are fed through the IK solver.

> **Note:** XR is not available on ARM platforms (e.g., DGX with Cortex-A725). The env config auto-detects this and only registers the XR device on supported platforms. On ARM, use keyboard teleoperation.

## Action Space

The environment uses **Differential Inverse Kinematics** for Cartesian control:

```
Action: 12D tensor = [left_arm_6D, right_arm_6D]
Each 6D: [dx, dy, dz, droll, dpitch, dyaw] — SE(3) deltas in EEF frame
```

The `DifferentialInverseKinematicsAction` (Damped Least Squares, λ=0.05) converts these Cartesian deltas to joint position targets automatically inside `env.step()`.

## Full Pipeline

### Step 1 — Record Demonstrations

```bash
python scripts/record_demos.py \
    --task Isaac-PickPlace-Digit-Abs-v0 \
    --teleop_device keyboard \
    --dataset_file ./datasets/digit_demos.hdf5 \
    --num_demos 10 \
    --enable_cameras
```

### Step 2 — Annotate Demos for MimicGen

```bash
python scripts/annotate_demos.py \
    --task Isaac-PickPlace-Digit-Abs-v0 \
    --input_file ./datasets/digit_demos.hdf5 \
    --output_file ./datasets/digit_demos_annotated.hdf5 \
    --auto
```

### Step 3 — Augment Dataset with MimicGen

```bash
python scripts/generate_mimicgen_dataset.py \
    --task Isaac-PickPlace-Digit-Abs-v0 \
    --input_file ./datasets/digit_demos_annotated.hdf5 \
    --output_file ./datasets/digit_mimicgen_dataset.hdf5 \
    --generation_num_trials 1000 \
    --num_envs 4
```

### Step 4 — Train BC-RNN Policy

```bash
python scripts/train_policy.py \
    --task Isaac-PickPlace-Digit-Abs-v0 \
    --algo bc \
    --dataset ./datasets/digit_mimicgen_dataset.hdf5 \
    --epochs 2000
```

### Step 5 — Evaluate Policy

```bash
python scripts/run_inference.py \
    --task Isaac-PickPlace-Digit-Abs-v0 \
    --checkpoint ./logs/robomimic/<experiment>/model_epoch_2000.pth \
    --num_rollouts 10 \
    --horizon 800
```

## Portability

This package is standalone. To use on another system:

1. Copy the entire `nwaves_digit/` directory
2. Ensure IsaacLab is installed and sourced
3. Run from the `nwaves_digit/` directory

No additional `pip install` commands are required — all dependencies (scipy, numpy, torch) are bundled with Isaac Sim.

## References

- **IsaacLab manager-based env**: `source/isaaclab_tasks/.../manipulation/pick_place/`
- **GR1T2 pick-place reference**: `pickplace_gr1t2_env_cfg.py`
- **Digit V4 USD asset**: `{ISAAC_NUCLEUS_DIR}/Robots/Agility/Digit/digit_v4.usd`
- **Robot config reference**: `isaaclab_assets/robots/agility.py`
- **Recording reference**: `IsaacLab/scripts/tools/record_demos.py`
