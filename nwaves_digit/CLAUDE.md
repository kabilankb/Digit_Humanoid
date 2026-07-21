# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Digit V4 dual-arm pick-and-place using imitation learning on Isaac Lab. The pipeline has 5 stages: record demos → annotate subtasks → augment via MimicGen → train BC-RNN → evaluate.

Two Gymnasium environments are registered (`envs/__init__.py`):

- **`Isaac-PickPlace-Digit-Abs-v0`** — Digit V4 dual-arm pick-and-place. This is the main env and the only one wired into the full IL pipeline (it has the `robomimic_bc_cfg_entry_point`).
- **`Isaac-VRHand-Shadow-v0`** — A **Shadow Hand** (5-finger dexterous hand, *not* Digit) for VR-hand-tracked grasping. Standalone teleop/manipulation env: no reward/command/curriculum and no MimicGen/robomimic wiring.

Note: the second env lives in `envs/digit_vr_hand/` and its classes are named `Digit*`, but the robot is a Shadow Hand. The `digit_vr_hand`/`Digit` naming is a misnomer.

## Commands

All scripts run with the Isaac Sim Python environment (no separate install step).

```bash
# Download robot USD asset (first-time setup)
python scripts/download_asset.py

# Record demonstrations
python scripts/record_demos.py --task Isaac-PickPlace-Digit-Abs-v0 --teleop_device keyboard --dataset_file ./datasets/digit_demos.hdf5 --num_demos 10

# Annotate demos for MimicGen
python scripts/annotate_demos.py --task Isaac-PickPlace-Digit-Abs-v0 --input_file ./datasets/digit_demos.hdf5 --output_file ./datasets/digit_demos_annotated.hdf5 --auto

# Generate augmented dataset
python scripts/generate_mimicgen_dataset.py --task Isaac-PickPlace-Digit-Abs-v0 --input_file ./datasets/digit_demos_annotated.hdf5 --output_file ./datasets/digit_mimicgen_dataset.hdf5 --generation_num_trials 1000 --num_envs 4

# Train BC-RNN policy
python scripts/train_policy.py --task Isaac-PickPlace-Digit-Abs-v0 --algo bc --dataset ./datasets/digit_mimicgen_dataset.hdf5 --epochs 2000

# Evaluate trained policy
python scripts/run_inference.py --task Isaac-PickPlace-Digit-Abs-v0 --checkpoint ./logs/robomimic/<exp>/model_epoch_2000.pth --num_rollouts 10
```

During recording: **S** = start/stop episode, **R** = reset. Keyboard teleop uses **TAB** to switch arms.

## Architecture

This project uses Isaac Lab's **manager-based** architecture. Each environment is assembled from modular config dataclasses (`@configclass`).

### Module relationships

- **`robots/`** — Articulation config (`DIGIT_V4_HIGH_PD_CFG`) with tuned PD gains. Arms: stiffness=4400/damping=40. Legs: locked rigid (10000/1000). (The Shadow Hand env uses Isaac Lab's stock `SHADOW_HAND_CFG`, not this module.)
- **`devices/`** — Pluggable teleop controllers. Output format depends on the target robot:
  - *Digit arms* (feed Differential IK): `DualArmKeyboard` (12D SE(3) deltas, TAB switches arm), `DigitDualArmRetargeter` (OpenXR hand tracking → 12D deltas), `ADBController` (Meta Quest controllers over ADB → 14D absolute `[left_7D, right_7D]`).
  - *Shadow Hand* (feed direct joint-position action): `HandKeyboard` (keys 1-5 select finger → 20D joint targets), `VRHandRetargeter` (OpenXR 26-joint hand pose → 20D joint angles via geometric mapping).
- **`envs/digit_pick_place/`** — The Digit env definition, split into:
  - `config.py` — Single source of truth for constants (USD path, EEF link names, initial joint positions, robot pose)
  - `scene_cfg.py` — 3D world: robot (fixed base), table, red cube (6cm, 0.2kg)
  - `actions_cfg.py` — Dual-arm Differential IK (14D absolute poses → joint targets, DLS λ=0.05)
  - `observations_cfg.py` — ~84D state vector: joint pos/vel(60D), root pose(7D), EEF poses(14D), object state + relative vectors
  - `terminations_cfg.py` — Episode ends: 20s timeout, object drop (<0.5m), or success
  - `events_cfg.py` — Reset randomization (object pose ±1cm)
  - `digit_pick_place_env_cfg.py` — Master config assembling all components
  - `mdp/` — Custom observation, termination, and event functions
- **`scripts/`** — Pipeline stages 1-5 as standalone scripts
- **`config/agents/robomimic/`** — BC-RNN training hyperparameters (2-layer LSTM, hidden_dim=400)

### Control pipeline

```
Teleop input (12-14D) → DifferentialIK (DLS solver) → joint position targets → Implicit actuators → PhysX (120Hz)
```

Control runs at 20Hz (decimation=6 from 120Hz physics).

### Environment registration

`envs/__init__.py` registers the Gymnasium environment. Adding a new environment requires a new registration entry there plus a corresponding config module.

## Key configuration points

- **Initial joint pose**: `INIT_JOINT_POS` in `envs/digit_pick_place/config.py`
- **Task success criteria**: Thresholds in `envs/digit_pick_place/mdp/terminations.py` (`task_done_pick_place`)
- **Domain randomization**: `pose_range` in `envs/digit_pick_place/events_cfg.py`
- **Training hyperparameters**: `config/agents/robomimic/bc_rnn_low_dim.json`
- **Robot actuator gains**: `robots/digit.py`

## Platform notes

- OpenXR hand tracking (`--teleop_device xr --xr`) requires x86 only
- Keyboard and ADB controllers work on both x86 and ARM
- The env config auto-detects platform for device availability
