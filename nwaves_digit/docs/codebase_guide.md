# Digit V4 Pick-and-Place Codebase Guide
### A Friendly, Detailed Walkthrough of Isaac Sim, Isaac Lab, and the nwaves_digit Project

---

## Table of Contents

1. [Isaac Sim vs. Isaac Lab -- What Is the Difference?](#1-isaac-sim-vs-isaac-lab)
2. [Manager Workflow vs. Direct Workflow](#2-manager-workflow-vs-direct-workflow)
3. [Codebase Detailed Summary](#3-codebase-detailed-summary)
4. [MDP Folder Deep Dive](#4-mdp-folder-deep-dive)

---

## 1. Isaac Sim vs. Isaac Lab

### What Is NVIDIA Isaac Sim?

**Isaac Sim** is NVIDIA's robot simulation platform. Think of it as a **virtual world builder** -- like a hyper-realistic video game engine, but designed specifically for robots. It is built on top of NVIDIA Omniverse and uses the **PhysX** physics engine to simulate how objects move, collide, fall, and interact.

**What Isaac Sim gives you:**

- A photorealistic 3D rendering engine (ray tracing, global illumination)
- A physics engine that simulates gravity, friction, contact forces, and joint dynamics
- The ability to load robot models (USD files), place them in scenes, and run the physics forward
- Sensor simulation (cameras, LiDAR, IMU, contact sensors)
- A graphical user interface (GUI) for editing scenes

**Analogy:** Isaac Sim is like a **film studio stage** -- it has the lights, the cameras, the set pieces, and the physical laws. But it does not tell you *what story to shoot* or *how to direct the actors*. It is the **infrastructure layer**.

```
+---------------------------------------------------------------+
|                        ISAAC SIM                               |
|  +----------+  +----------+  +-----------+  +---------------+ |
|  | Omniverse|  | PhysX    |  | USD Scene |  | Sensor Sim    | |
|  | Renderer |  | Physics  |  | Graph     |  | (Camera,LiDAR)| |
|  +----------+  +----------+  +-----------+  +---------------+ |
|                                                                |
|  Provides: Rendering, Physics, Scene Management, Sensors       |
|  Does NOT provide: RL loops, MDP structure, training pipelines |
+---------------------------------------------------------------+
```

### What Is Isaac Lab?

**Isaac Lab** (formerly called "Isaac Orbit") is a **framework built on top of Isaac Sim** that adds all the structure needed for **robot learning** -- reinforcement learning (RL), imitation learning, and sim-to-real transfer.

**What Isaac Lab adds on top of Isaac Sim:**

- **Environment abstractions** -- Gymnasium-compatible `env.reset()` / `env.step()` API
- **MDP structure** -- Managers for observations, actions, rewards, terminations, events, and curriculum
- **Parallel environments** -- Run thousands of robot instances simultaneously on one GPU
- **Action processing** -- Built-in action types like Differential IK, joint position control, etc.
- **Recorder/dataset tools** -- Record demonstrations, export to HDF5
- **Integration with training libraries** -- robomimic, RSL-RL, RL-Games, Stable Baselines3, SKRL

**Analogy:** If Isaac Sim is the **film studio stage**, then Isaac Lab is the **director, script, and production crew**. It tells the robots what to do, defines what success looks like, collects data, and trains AI policies.

```
+---------------------------------------------------------------+
|                        ISAAC LAB                               |
|  +-------------+  +-----------+  +----------+  +------------+ |
|  | Env Manager |  | Obs/Action|  | Reward / |  | Training   | |
|  | (Gymnasium) |  | Managers  |  | Terminal |  | Pipelines  | |
|  +-------------+  +-----------+  +----------+  +------------+ |
|                                                                |
|  Provides: RL Env API, MDP, Parallel Envs, Data Recording     |
|                                                                |
|  +-----------------------------------------------------------+|
|  |                      ISAAC SIM (underneath)                ||
|  |  Rendering + Physics + Sensors + USD Scene Management      ||
|  +-----------------------------------------------------------+|
+---------------------------------------------------------------+
```

### Key Differences at a Glance

| Aspect | Isaac Sim | Isaac Lab |
|--------|-----------|-----------|
| **What it is** | Simulation platform (renderer + physics) | RL/IL framework on top of Isaac Sim |
| **Level** | Low-level infrastructure | High-level application layer |
| **API style** | Omniverse / USD / PhysX APIs | Gymnasium `env.step()` / `env.reset()` |
| **MDP support** | None (no concept of obs/reward/done) | Full MDP with managers |
| **Parallel envs** | Manual setup | Built-in (`num_envs=4096`) |
| **Training** | Not included | Integrated with robomimic, RSL-RL, etc. |
| **Who uses it** | Scene designers, simulation engineers | ML/RL researchers, roboticists |
| **Analogy** | The stage and equipment | The director and screenplay |

### How They Work Together

In this project (`nwaves_digit`), Isaac Sim handles the "behind the scenes" work:

- Loading the Digit V4 robot USD model
- Simulating joint physics at 120 Hz
- Rendering the scene with a table, a red cube, and the robot
- Computing contact forces when the robot touches the cube

Isaac Lab handles the "directing":

- Defining what observations the robot sees (joint positions, object location, EEF poses)
- Converting 14D Cartesian commands into joint angles via Differential IK
- Deciding when an episode ends (object dropped, task completed, timeout)
- Recording demonstrations to HDF5 files
- Training a BC-RNN policy from those demonstrations

```
 Human Operator                     Isaac Lab                         Isaac Sim
 (VR / Keyboard)                   (Framework)                       (Simulator)
       |                                |                                 |
       |-- hand pose ----------------->|                                 |
       |                               |-- retarget to 14D EEF -------->|
       |                               |                                 |-- run IK
       |                               |                                 |-- solve joints
       |                               |                                 |-- step physics
       |                               |                                 |-- render frame
       |                               |<--- new joint state ------------|
       |                               |<--- new object pose ------------|
       |                               |                                 |
       |                               |-- compute observations          |
       |                               |-- check terminations            |
       |                               |-- record to HDF5                |
       |<-- rendered image ------------|                                 |
```

---

## 2. Manager Workflow vs. Direct Workflow

Isaac Lab offers two different ways to build an RL environment. They both achieve the same goal (a Gymnasium-compatible environment) but differ in *how you organize the code*.

### Manager-Based Workflow

The **Manager-Based workflow** is the approach used in this project. It breaks the MDP into separate, modular **managers**, each responsible for one aspect of the environment.

**How it works:** You define configuration classes (Python dataclasses) for each MDP component, and Isaac Lab's manager system automatically wires them together.

```
ManagerBasedRLEnvCfg
  |
  +-- SceneCfg           -->  SceneManager (spawns robot, table, object, lights)
  +-- ActionsCfg          -->  ActionManager (Differential IK for both arms)
  +-- ObservationsCfg     -->  ObservationManager (joint pos, EEF pose, object state)
  +-- TerminationsCfg     -->  TerminationManager (timeout, object drop, success)
  +-- EventCfg            -->  EventManager (reset to default, randomize object pose)
  +-- RewardsCfg          -->  RewardManager (not used here -- this is imitation learning)
  +-- CommandsCfg         -->  CommandManager (not used here)
  +-- CurriculumCfg       -->  CurriculumManager (not used here)
  +-- RecordersCfg        -->  RecorderManager (records demos to HDF5)
```

**In this project**, the env config file `digit_pick_place_env_cfg.py` assembles everything:

```python
@configclass
class DigitPickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    scene = DigitPickPlaceSceneCfg(num_envs=1)
    observations = ObservationsCfg()
    actions = ActionsCfg()
    terminations = TerminationsCfg()
    events = EventCfg()
    commands = None     # Not used
    rewards = None      # Not used (imitation learning, not RL)
    curriculum = None   # Not used
```

**Each manager cfg** points to individual **term functions**. For example, the terminations config says:

```python
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out)
    object_dropping = DoneTerm(func=mdp.root_height_below_minimum, ...)
    success = DoneTerm(func=mdp.task_done_pick_place, ...)
```

The manager automatically calls each of these functions every step, collects the results, and combines them.

**Advantages of Manager-Based:**

- **Modular** -- each MDP component is in its own file, easy to swap
- **Declarative** -- you describe *what* you want, the framework handles *how*
- **Reusable** -- built-in terms (`base_mdp.joint_pos`, `base_mdp.time_out`) cover common cases
- **Less boilerplate** -- no manual `env.step()` loop to write
- **Better for teams** -- different people can work on observations vs. rewards independently

**When to use:** Most projects, especially when building standard RL/IL tasks. This is the recommended approach.

### Direct Workflow

The **Direct workflow** gives you a raw Python class where you implement `_setup_scene()`, `_pre_physics_step()`, `_get_observations()`, `_get_rewards()`, `_get_dones()`, and `_reset_idx()` yourself.

```python
class MyDirectEnv(DirectRLEnv):
    def _setup_scene(self):
        # Manually spawn robot, objects, etc.
        ...

    def _pre_physics_step(self, actions):
        # Process actions yourself
        self.robot.set_joint_position_target(actions)

    def _get_observations(self):
        # Manually build obs tensor
        joint_pos = self.robot.data.joint_pos
        object_pos = self.object.data.root_pos_w
        return {"policy": torch.cat([joint_pos, object_pos], dim=-1)}

    def _get_rewards(self):
        # Manually compute rewards
        dist = torch.norm(self.eef_pos - self.target_pos, dim=-1)
        return -dist

    def _get_dones(self):
        # Manually check terminations
        timeout = self.episode_length_buf >= self.max_episode_length
        fallen = self.object_height < 0.5
        return timeout | fallen, timeout

    def _reset_idx(self, env_ids):
        # Manually reset specific environments
        ...
```

**Advantages of Direct:**

- **Full control** -- you write every line, nothing is hidden
- **Performance** -- can be slightly faster (no manager dispatch overhead)
- **Custom logic** -- easier for non-standard environments that don't fit the MDP pattern
- **Debugging** -- simpler call stack, easier to trace issues

**When to use:** When you need fine-grained control, have a non-standard environment structure, or are building something experimental.

### Side-by-Side Comparison

| Aspect | Manager-Based | Direct |
|--------|--------------|--------|
| **Code organization** | Separate config files per component | Single class with methods |
| **Observations** | `ObservationsCfg` + term functions | `_get_observations()` method |
| **Actions** | `ActionsCfg` (IK, joint pos, etc.) | `_pre_physics_step()` method |
| **Rewards** | `RewardsCfg` + term functions | `_get_rewards()` method |
| **Terminations** | `TerminationsCfg` + term functions | `_get_dones()` method |
| **Resets** | `EventCfg` (automatic) | `_reset_idx()` method |
| **Boilerplate** | Less (framework handles wiring) | More (you write everything) |
| **Flexibility** | Constrained to MDP pattern | Unlimited |
| **Learning curve** | Higher (must learn manager APIs) | Lower (just override methods) |
| **Best for** | Standard RL/IL tasks, team projects | Custom envs, research prototypes |

### Why This Project Uses Manager-Based

This project uses the Manager-Based workflow because:

1. The pick-and-place task fits the standard MDP pattern perfectly
2. It leverages built-in Isaac Lab action types (DifferentialIK) without custom code
3. The modular structure makes it easy to swap observations, add new termination conditions, or change the scene
4. It integrates seamlessly with Isaac Lab's recording system for imitation learning
5. The configuration pattern makes it simple to register as a Gymnasium environment

---

## 3. Codebase Detailed Summary

### Project Overview

This project implements a **dual-arm pick-and-place task** for the **Agility Robotics Digit V4** humanoid robot. The robot uses both arms to pick up a red cube from a table and place it at a target location. The full pipeline covers: teleoperation demo recording, annotation, data augmentation (MimicGen), policy training (BC-RNN), and evaluation.

### Directory Structure

```
nwaves_digit/
+-- README.md                          # Project documentation
+-- robots/                            # Robot hardware configuration
|   +-- __init__.py
|   +-- digit.py
+-- devices/                           # Teleoperation input devices
|   +-- __init__.py
|   +-- dual_arm_keyboard.py
|   +-- digit_retargeter.py
|   +-- adb_controller.py
+-- envs/                              # Environment definitions
|   +-- __init__.py                    # Gymnasium registration
|   +-- agents/
|   |   +-- __init__.py
|   +-- digit_pick_place/
|       +-- __init__.py
|       +-- config.py                  # Constants and initial poses
|       +-- scene_cfg.py               # 3D scene layout
|       +-- actions_cfg.py             # Action space (dual-arm IK)
|       +-- observations_cfg.py        # What the robot observes
|       +-- terminations_cfg.py        # When episodes end
|       +-- events_cfg.py              # Reset/randomization events
|       +-- digit_pick_place_env_cfg.py  # Master environment config
|       +-- mdp/                       # Custom MDP functions
|           +-- __init__.py
|           +-- observations.py
|           +-- terminations.py
|           +-- events.py
+-- config/
|   +-- agents/robomimic/
|       +-- bc_rnn_low_dim.json        # Training hyperparameters
+-- scripts/                           # Executable pipeline scripts
|   +-- record_demos.py
|   +-- annotate_demos.py
|   +-- generate_mimicgen_dataset.py
|   +-- train_policy.py
|   +-- run_inference.py
|   +-- download_asset.py
+-- datasets/                          # HDF5 demonstration files
|   +-- digit_demos.hdf5
+-- digit/                             # URDF model files
|   +-- urdf/
+-- source/                            # (Empty -- reserved)
+-- docs/                              # Documentation and PDF generation
```

---

### File-by-File Breakdown

#### robots/ -- Robot Hardware Configuration

##### robots/__init__.py

**Purpose:** Package initializer that re-exports the Digit V4 robot configurations.

**Exports:** `DIGIT_V4_CFG`, `DIGIT_V4_HIGH_PD_CFG`, `ARM_JOINT_NAMES`, `LEG_JOINT_NAMES`

**Why needed:** Provides a clean import path so other modules can write `from robots.digit import DIGIT_V4_HIGH_PD_CFG` without knowing the internal structure.

##### robots/digit.py

**Purpose:** Defines the physical actuator configuration for the Digit V4 humanoid robot.

**What it does:**

- Imports the base `DIGIT_V4_CFG` from Isaac Lab's built-in asset library (`isaaclab_assets.robots.agility`)
- Creates `DIGIT_V4_HIGH_PD_CFG` -- a modified version with **high PD gains** tuned for manipulation:
  - **Legs:** Stiffness=10,000, Damping=1,000 (essentially locked rigid -- the robot stands still)
  - **Arms:** Stiffness=4,400, Damping=40, Armature=0.01 (responsive for pick-and-place)

**Why needed:** The default Digit config has PD gains designed for walking. For manipulation, the arms need higher stiffness to accurately track IK-computed joint targets, and the legs must be locked so the robot does not topple over.

**Relationship:** Used by `scene_cfg.py` to spawn the robot with the correct actuator properties.

---

#### devices/ -- Teleoperation Input Devices

##### devices/__init__.py

**Purpose:** Package initializer that exports all three teleoperation device classes.

**Exports:** `DualArmKeyboard`, `DualArmKeyboardCfg`, `DigitDualArmRetargeter`, `DigitDualArmRetargeterCfg`, `ADBController`, `ADBControllerCfg`

##### devices/dual_arm_keyboard.py

**Purpose:** Keyboard-based teleoperation controller for dual-arm control.

**Key class: `DualArmKeyboard`**

- Subscribes to Omniverse keyboard events
- Maintains separate delta buffers for left and right arms
- TAB key switches which arm is active
- WASDQE keys control position, ZXTGCV keys control rotation
- `advance()` returns a **12D tensor**: `[left_dx, left_dy, left_dz, left_rx, left_ry, left_rz, right_dx, ...]`

**Key class: `DualArmKeyboardCfg`**

- Configuration dataclass with `pos_sensitivity` and `rot_sensitivity` parameters

**Why needed:** Provides a simple, platform-independent way to teleoperate the robot for recording demonstrations without VR hardware.

**Relationship:** Created by `digit_pick_place_env_cfg.py` and used by `record_demos.py`.

##### devices/digit_retargeter.py

**Purpose:** Transforms VR (OpenXR) wrist poses from world frame into the robot's body frame for Differential IK.

**Key class: `DigitDualArmRetargeter`**

- Takes raw wrist poses from OpenXR hand tracking (position + quaternion in world frame)
- Applies inverse robot root transform to convert to body frame
- Applies configurable orientation offsets per hand (to align VR wrist frame with robot EEF frame)
- `retarget()` returns a **14D tensor**: `[left_pos(3) + left_quat(4), right_pos(3) + right_quat(4)]`

**Why needed:** VR hand tracking reports poses in world coordinates, but the Differential IK controller expects commands in the robot's local body frame. This module bridges that gap with proper coordinate transformations.

**Relationship:** Used as a retargeter inside `OpenXRDeviceCfg` in `digit_pick_place_env_cfg.py`.

##### devices/adb_controller.py

**Purpose:** Meta Quest controller input via ADB (Android Debug Bridge), bypassing OpenXR entirely.

**Key class: `ADBController`**

- Connects to Meta Quest headset via ADB (USB or WiFi)
- Reads raw 4x4 pose matrices from the `OculusReader` library
- Transforms Oculus coordinate frame to robot body frame (Oculus X->Robot -Y, Oculus Y->Robot Z, Oculus Z->Robot X)
- Implements initialization ritual: grip both controllers for 3 seconds to capture reference pose
- Applies low-pass filtering for smooth motion
- `advance()` returns **14D tensor**: absolute EEF targets `[left_7D, right_7D]`

**Key class: `LPFilter`** -- Exponential moving average filter for smoothing controller jitter

**Why needed:** OpenXR can be unreliable or unavailable on some platforms. ADB provides a direct, reliable connection to Quest controllers that works on both x86 and ARM systems.

**Relationship:** Configured in `digit_pick_place_env_cfg.py` as the `adb_teleop` device option.

---

#### envs/ -- Environment Definitions

##### envs/__init__.py

**Purpose:** Registers the Digit pick-and-place environment with Gymnasium.

**What it does:**

- Calls `gym.register()` with ID `"Isaac-PickPlace-Digit-Abs-v0"`
- Points to `ManagerBasedRLEnv` as the entry point class
- Links to the environment config `DigitPickPlaceEnvCfg`
- Links to the robomimic BC-RNN training config

**Why needed:** This is the bridge between the project's custom config and Gymnasium's standardized API. After this registration, anyone can create the env with `gym.make("Isaac-PickPlace-Digit-Abs-v0")`.

##### envs/agents/__init__.py

**Purpose:** Empty package marker for agent configurations. The actual config file is `config/agents/robomimic/bc_rnn_low_dim.json`.

##### envs/digit_pick_place/__init__.py

**Purpose:** Empty package marker for the digit_pick_place environment module.

##### envs/digit_pick_place/config.py

**Purpose:** Central constants file -- the **single source of truth** for shared values.

**What it defines:**

- `DIGIT_V4_USD_PATH` -- Path to the robot model (local asset if available, else Nucleus URL)
- `LEFT_EEF_LINK` / `RIGHT_EEF_LINK` -- End-effector link names (`"left_arm_wrist_yaw"`, `"right_arm_wrist_yaw"`)
- `LEFT_ARM_JOINT_NAMES` / `RIGHT_ARM_JOINT_NAMES` -- Regex patterns for arm joints
- `INIT_JOINT_POS` -- Initial joint angles (arms bent at 90 degrees, legs at zero)
- `ROBOT_POS` / `ROBOT_ROT` -- Spawn position `(0, 0, 1.05)` and 90-degree Z rotation

**Why needed:** Avoids magic numbers scattered across files. Every module that needs the EEF link name or initial pose imports it from here.

**Relationship:** Imported by `scene_cfg.py`, `actions_cfg.py`, `observations_cfg.py`, `terminations_cfg.py`, and `digit_retargeter.py`.

##### envs/digit_pick_place/scene_cfg.py

**Purpose:** Defines the 3D scene layout -- what objects exist and where they are placed.

**Key class: `DigitPickPlaceSceneCfg`**

Components:

| Element | Type | Position | Details |
|---------|------|----------|---------|
| `robot` | ArticulationCfg | (0, 0, 1.05) | Digit V4 with high PD gains, fixed base, gravity off, self-collision enabled |
| `packing_table` | AssetBaseCfg | (0, 0.55, 0) | Kinematic table from Nucleus (no physics -- it stays put) |
| `object` | RigidObjectCfg | (-0.45, 0.45, 0.9996) | Red cube, 6cm, 0.2 kg, with collision and physics |
| `ground` | AssetBaseCfg | (0, 0, 0) | Ground plane |
| `light` | AssetBaseCfg | World origin | Dome light, warm white, intensity 3000 |

**Why needed:** Without this, there would be no robot, no table, and no object to pick up. The scene config is the foundation that everything else builds upon.

**Relationship:** Referenced by `digit_pick_place_env_cfg.py` as the `scene` field.

##### envs/digit_pick_place/actions_cfg.py

**Purpose:** Defines how the robot interprets incoming action commands.

**Key class: `ActionsCfg`**

- Two `DifferentialInverseKinematicsActionCfg` groups:
  - `left_arm_actions` -- controls the left arm's 7 joints via IK from the left wrist link
  - `right_arm_actions` -- controls the right arm's 7 joints via IK from the right wrist link
- Both use:
  - `command_type="pose"` -- absolute 7D pose commands (position + quaternion)
  - `use_relative_mode=False` -- absolute target, not delta
  - `ik_method="dls"` -- Damped Least Squares with lambda=0.05

**Total action space:** 14D = 7D (left arm pose) + 7D (right arm pose)

**Why needed:** Converts high-level Cartesian commands (where you want the hand to be) into low-level joint angles that the robot actuators can execute. This is the core of the control pipeline.

**Relationship:** Used by `digit_pick_place_env_cfg.py`. The action manager calls this at every `env.step()`.

##### envs/digit_pick_place/observations_cfg.py

**Purpose:** Defines what information the policy (or recorder) sees at each timestep.

**Key class: `ObservationsCfg`**

Observation terms in the `policy` group:

| Term | Function | Shape | Description |
|------|----------|-------|-------------|
| `actions` | `base_mdp.last_action` | 14D | Previous action taken |
| `robot_joint_pos` | `base_mdp.joint_pos` | 30D | All joint positions |
| `robot_joint_vel` | `base_mdp.joint_vel` | 30D | All joint velocities |
| `robot_root_pos` | `base_mdp.root_pos_w` | 3D | Robot base position |
| `robot_root_rot` | `base_mdp.root_quat_w` | 4D | Robot base orientation |
| `object_pos` | `base_mdp.root_pos_w` | 3D | Object position |
| `object_rot` | `base_mdp.root_quat_w` | 4D | Object orientation |
| `left_eef_pos` | `mdp.get_eef_pos` | 3D | Left hand position |
| `left_eef_quat` | `mdp.get_eef_quat` | 4D | Left hand orientation |
| `right_eef_pos` | `mdp.get_eef_pos` | 3D | Right hand position |
| `right_eef_quat` | `mdp.get_eef_quat` | 4D | Right hand orientation |
| `object` | `mdp.object_obs` | 13D | Object pos, quat, and relative vectors to both EEFs |

Settings: `enable_corruption=False` (no noise), `concatenate_terms=False` (dict output for robomimic compatibility).

**Why needed:** The policy needs to know the state of the world to decide what action to take. These observations are also recorded to HDF5 during demonstration collection.

**Relationship:** Used by `digit_pick_place_env_cfg.py`. The custom functions come from `mdp/observations.py`.

##### envs/digit_pick_place/terminations_cfg.py

**Purpose:** Defines when an episode ends (and why).

**Key class: `TerminationsCfg`**

| Term | Function | Condition |
|------|----------|-----------|
| `time_out` | `base_mdp.time_out` | Episode exceeds `episode_length_s` (20 seconds) |
| `object_dropping` | `mdp.root_height_below_minimum` | Object falls below height 0.5m |
| `success` | `mdp.task_done_pick_place` | Object placed in target zone, EEF retracted, object stationary |

**Why needed:** Without terminations, episodes would run forever. These conditions trigger episode resets and, for the success condition, signal when a demonstration is complete.

**Relationship:** Used by `digit_pick_place_env_cfg.py`. During demo recording, the `success` term is extracted and checked manually (not automatically) so the human controls episode length.

##### envs/digit_pick_place/events_cfg.py

**Purpose:** Defines what happens at reset time (between episodes).

**Key class: `EventCfg`**

| Event | Function | Mode | Description |
|-------|----------|------|-------------|
| `reset_all` | `base_mdp.reset_scene_to_default` | reset | Restore entire scene to initial state |
| `reset_object` | `base_mdp.reset_root_state_uniform` | reset | Randomize object position by +/-1cm in X and Y |

**Why needed:** Each new episode needs a fresh starting state. The small position randomization prevents the policy from memorizing a single exact object location.

**Relationship:** Used by `digit_pick_place_env_cfg.py`.

##### envs/digit_pick_place/digit_pick_place_env_cfg.py

**Purpose:** The **master configuration file** -- the single class that assembles all MDP components into a complete environment.

**Key class: `DigitPickPlaceEnvCfg(ManagerBasedRLEnvCfg)`**

- Assembles: scene, observations, actions, terminations, events
- Sets unused managers to `None` (commands, rewards, curriculum)
- Simulation settings: 120 Hz physics, decimation=6 (20 Hz control), 20s episodes
- Camera settings: viewer positioned at `(0, 0.5, 3.5)` looking at `(0, 0.5, 1.0)`
- Configures three teleoperation devices:
  - `keyboard` -- DualArmKeyboard with sensitivity 0.05
  - `handtracking` -- OpenXR device with DigitDualArmRetargeter (35-degree orientation offset)
  - `adb_teleop` -- ADBController connecting to Quest at IP 192.168.1.12

**Why needed:** This is the entry point that `gym.make()` uses to create the environment. It is the glue that ties everything together.

**Relationship:** Referenced by `envs/__init__.py` in the gym.register call. Used by all scripts.

---

#### config/ -- Training Configurations

##### config/agents/robomimic/bc_rnn_low_dim.json

**Purpose:** Hyperparameter configuration for the BC-RNN (Behavior Cloning with RNN) training algorithm from robomimic.

**Why needed:** Tells the training script how to set up the neural network (RNN hidden size, learning rate, batch size, number of epochs, which observation keys to use, etc.).

**Relationship:** Referenced in the `gym.register()` call as `robomimic_bc_cfg_entry_point`. Used by `train_policy.py`.

---

#### scripts/ -- Pipeline Scripts

##### scripts/record_demos.py

**Purpose:** The main teleoperation script for recording demonstrations.

**What it does:**

1. Creates the simulation environment
2. Creates the selected teleoperation device (keyboard, VR, or ADB)
3. Runs a loop: read teleop input -> step simulation -> check success -> record to HDF5
4. Rate-limits the loop to 30 Hz for keyboard, or freerunning for XR
5. Provides global controls: S = start/stop teleop, R = reset episode
6. Prints debug info (controller poses) every 0.5s

**Key components:**

- `RateLimiter` class -- enforces steady 30 Hz stepping
- `create_teleop_device()` -- factory function that creates the right device from config
- Action space padding -- handles mismatch between device output dim and env action dim
- When teleop is disabled, holds current EEF pose (reads body frame pose and feeds it back)

**Why needed:** This is Step 1 of the pipeline -- without recorded demonstrations, there is nothing to train on.

**Relationship:** Uses `envs/__init__.py` (to register the env), `devices/` (for teleop input), and `digit_pick_place_env_cfg.py` (for env config).

##### scripts/annotate_demos.py

**Purpose:** Adds MimicGen annotation to recorded demonstrations.

**What it does:**

1. Loads recorded HDF5 demonstrations
2. Replays each episode in simulation
3. Records datagen info (EEF poses, object poses, target poses) at each step
4. Either automatically detects subtask boundaries or lets the user mark them manually via keyboard (S key)
5. Exports annotated episodes to a new HDF5 file

**Key components:**

- `PreStepDatagenInfoRecorder` -- records EEF and object poses before each physics step
- `PreStepSubtaskTermsObservationsRecorder` -- records subtask completion signals
- `replay_episode()` -- replays an episode by applying recorded actions
- Manual mode: N=play, B=pause, Q=skip, S=mark subtask boundary

**Why needed:** This is Step 2 of the pipeline. MimicGen needs subtask annotations to know how to segment and recombine demonstration trajectories.

**Relationship:** Takes output from `record_demos.py`, produces input for `generate_mimicgen_dataset.py`.

##### scripts/generate_mimicgen_dataset.py

**Purpose:** Uses MimicGen to create a large augmented dataset from a small set of annotated demonstrations.

**What it does:**

1. Loads annotated demonstrations
2. Sets up parallel environments (configurable with `--num_envs`)
3. Uses MimicGen's async generation pipeline to adapt demonstrations to varied object poses
4. Exports the augmented dataset to HDF5

**Why needed:** This is Step 3 of the pipeline. Recording thousands of demonstrations by hand is impractical. MimicGen can take 10 demos and generate 1000+ synthetic ones.

**Relationship:** Takes output from `annotate_demos.py`, produces input for `train_policy.py`.

##### scripts/train_policy.py

**Purpose:** Trains a BC-RNN (Behavior Cloning with Recurrent Neural Network) policy from the demonstration dataset.

**What it does:**

1. Loads the robomimic training config
2. Loads the HDF5 dataset
3. Optionally normalizes actions to [-1, 1] range
4. Creates the BC-RNN model using robomimic's `algo_factory`
5. Runs the training loop with validation, checkpointing, and logging
6. Saves model checkpoints to `logs/robomimic/`

**Key components:**

- `normalize_hdf5_actions()` -- normalizes all actions in the dataset
- `train()` -- main training loop with epoch-level logging, validation, and memory monitoring

**Why needed:** This is Step 4 -- turns demonstrations into a neural network policy.

**Relationship:** Takes output from `generate_mimicgen_dataset.py`, produces model checkpoints for `run_inference.py`.

##### scripts/run_inference.py

**Purpose:** Evaluates a trained policy by running it in the simulation.

**What it does:**

1. Loads a trained robomimic checkpoint
2. Creates the simulation environment
3. Runs multiple rollouts: policy produces actions -> env steps -> checks success
4. Reports success rate

**Key components:**

- `rollout()` -- runs one episode, checking for success at each step
- Action denormalization -- if actions were normalized during training, reverses the normalization

**Why needed:** This is Step 5 -- verifies that the trained policy actually works.

**Relationship:** Uses model checkpoints from `train_policy.py` and the same env config.

##### scripts/download_asset.py

**Purpose:** Downloads the Digit V4 USD asset and all referenced meshes from NVIDIA Nucleus to a local directory.

**What it does:**

1. Connects to Nucleus server
2. Downloads `digit_v4.usd` and all files in the Digit directory recursively
3. Saves to `assets/digit_v4/`

**Why needed:** Local assets load much faster and work offline. Without this, the environment must fetch the USD from Nucleus every time.

**Relationship:** The `config.py` file automatically detects whether the local asset exists and uses it if available.

---

#### Other Directories

##### datasets/

Contains HDF5 demonstration files. Currently has `digit_demos.hdf5` (96 bytes -- empty/minimal, no demos recorded yet).

##### digit/urdf/

Contains URDF model files for the Digit robot (alternative format to USD).

##### source/

Empty directory, reserved for future use.

##### docs/

Contains documentation files and this guide.

---

### How Files Relate to Each Other

```
                          +------------------+
                          |  envs/__init__.py |  <-- gym.register()
                          +--------+---------+
                                   |
                                   v
                  +-------------------------------+
                  | digit_pick_place_env_cfg.py    |  <-- Master config
                  +------+---+---+---+---+--------+
                         |   |   |   |   |
           +-------------+   |   |   |   +------------+
           |                 |   |   |                 |
           v                 v   |   v                 v
    +------------+    +--------+ | +--------+   +----------+
    | scene_cfg  |    |actions | | |  obs   |   |termin    |
    |   .py      |    |_cfg.py| | |_cfg.py |   |ations    |
    +-----+------+    +---+---+ | +---+----+   |_cfg.py   |
          |               |     |     |         +----+-----+
          v               |     |     v              |
    +----------+          |     |  +------+          |
    | robots/  |          |     |  | mdp/ |<---------+
    | digit.py |          |     |  |      |
    +----------+          |     |  +--+---+
                          |     |     |
                          v     v     v
                     +--------+-+--------+
                     |  config.py         |  <-- Shared constants
                     +--------------------+

    scripts/record_demos.py  -->  uses env + devices/  -->  outputs datasets/
    scripts/annotate_demos.py -->  replays datasets/  -->  outputs annotated datasets/
    scripts/generate_mimicgen_dataset.py  -->  augments  -->  outputs large datasets/
    scripts/train_policy.py  -->  trains on datasets/  -->  outputs logs/checkpoints
    scripts/run_inference.py  -->  loads checkpoint  -->  evaluates in env
```

---

## 4. MDP Folder Deep Dive

The `mdp/` folder (`envs/digit_pick_place/mdp/`) contains **custom MDP functions** specific to the Digit pick-and-place task. These extend Isaac Lab's built-in MDP functions with task-specific logic.

### What Is an MDP?

**MDP** stands for **Markov Decision Process** -- the mathematical framework that underlies reinforcement learning and imitation learning. An MDP has five components:

```
MDP = (S, A, T, R, gamma)

S = States        -- What the world looks like (observations)
A = Actions       -- What the robot can do
T = Transitions   -- How the world changes after an action (physics simulation)
R = Rewards       -- How good a state/action is (not used here -- imitation learning)
gamma = Discount  -- How much to value future vs. present (not used here)

+ Events          -- What happens at reset (Isaac Lab extension)
+ Terminations    -- When an episode ends (Isaac Lab extension)
```

In Isaac Lab, each MDP component maps to a **manager** and a set of **term functions**:

| MDP Component | Isaac Lab Manager | mdp/ File |
|---------------|-------------------|-----------|
| Observations (S) | ObservationManager | `observations.py` |
| Actions (A) | ActionManager | (defined in `actions_cfg.py`) |
| Transitions (T) | PhysX engine | (handled by Isaac Sim) |
| Events | EventManager | `events.py` |
| Terminations | TerminationManager | `terminations.py` |

### mdp/__init__.py

```python
from isaaclab.envs.mdp import *       # Import all built-in MDP functions
from .observations import *           # Import custom observation functions
from .terminations import *           # Import custom termination functions
from .events import *                 # Import custom event functions
```

**Purpose:** Acts as a single import point. When `observations_cfg.py` writes `from . import mdp`, it gets access to ALL MDP functions -- both Isaac Lab built-ins and this project's custom functions.

**Why needed:** Without this, you would need separate imports for built-in and custom functions. This "flat namespace" pattern makes the config files cleaner.

---

### mdp/observations.py -- What the Robot Sees

This file defines **five custom observation functions** that read simulation state and return tensors. They are called automatically by the ObservationManager at every timestep.

#### Function: `object_obs(env, left_eef_link_name, right_eef_link_name) -> Tensor`

**Returns:** A 13D tensor per environment:

```
[object_pos(3), object_quat(4), left_eef_to_object(3), right_eef_to_object(3)]
```

**What it computes:**

1. Reads left and right EEF positions from robot body state
2. Reads object position and quaternion from rigid body state
3. Subtracts environment origins (for multi-env support)
4. Computes relative vectors from each EEF to the object

**Why it matters:** The relative vectors (`eef_to_object`) are critical for the policy. They tell the network "how far is my hand from the thing I need to grab?" -- much more useful than absolute coordinates.

**Used by:** `ObservationsCfg.PolicyCfg.object` term.

#### Function: `get_eef_pos(env, link_name) -> Tensor`

**Returns:** 3D position `[x, y, z]` of the specified end-effector link, relative to the environment origin.

**How it works:**

1. Looks up the body index for the given link name (e.g., `"left_arm_wrist_yaw"`)
2. Reads position from `robot.data.body_pos_w`
3. Subtracts `env.scene.env_origins` for multi-env offset

**Used by:** `ObservationsCfg.PolicyCfg.left_eef_pos` and `right_eef_pos` terms.

#### Function: `get_eef_quat(env, link_name) -> Tensor`

**Returns:** 4D quaternion `[qw, qx, qy, qz]` orientation of the specified end-effector link.

**How it works:** Same as `get_eef_pos` but reads from `robot.data.body_quat_w`.

**Used by:** `ObservationsCfg.PolicyCfg.left_eef_quat` and `right_eef_quat` terms.

#### Function: `get_robot_joint_state(env, joint_names) -> Tensor`

**Returns:** Joint positions for the specified joints (supports regex patterns like `"left_arm_.*"`).

**How it works:**

1. Uses `robot.find_joints()` to resolve regex joint name patterns to indices
2. Indexes into `robot.data.joint_pos` with those indices

**Note:** This function is defined but not currently used in the observation config -- the config uses built-in `base_mdp.joint_pos` instead (which returns ALL joints). This function exists for cases where you only want a subset.

#### Function: `get_all_robot_link_state(env) -> Tensor`

**Returns:** Full body link state tensor (all links, all 13D state: pos + quat + lin_vel + ang_vel).

**Note:** This function is also currently unused in the config but is available for future use (e.g., full-body state observations for more complex policies).

---

### mdp/terminations.py -- When Episodes End

This file defines **two custom termination functions** that determine when an episode should be terminated.

#### Function: `task_done_pick_place(env, task_link_name, ...) -> BoolTensor`

**Returns:** A boolean tensor `[True/False]` per environment, indicating whether the pick-and-place task is complete.

**Success criteria (ALL must be true simultaneously):**

```
1. Object X position is within [0.40, 0.85]     -- object is in the target X zone
2. Object Y position is within [0.35, 0.60]     -- object is in the target Y zone
3. Object height is below 1.10m                  -- object is on the table, not floating
4. Right EEF X position is below 0.26            -- robot hand has retracted from object
5. Object velocity (X, Y, Z) is all below 0.20   -- object has stopped moving
```

**Why all five checks?**

- Position checks ensure the object is in the target zone
- Height check prevents "success" while the object is mid-air
- EEF retraction check ensures the robot has released the object
- Velocity check prevents "success" while the object is still sliding

**Parameters and their defaults:**

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `task_link_name` | (required) | Which EEF link to check for retraction |
| `right_eef_max_x` | 0.26 | Max X for EEF (must be "pulled back") |
| `min_x` / `max_x` | 0.40 / 0.85 | Target X zone for object |
| `min_y` / `max_y` | 0.35 / 0.60 | Target Y zone for object |
| `max_height` | 1.10 | Max height for object |
| `min_vel` | 0.20 | Max velocity for object (all axes) |

**Used by:** `TerminationsCfg.success` term. During demo recording, this is checked manually to detect successful demonstrations.

#### Function: `root_height_below_minimum(env, minimum_height, asset_cfg) -> BoolTensor`

**Returns:** A boolean tensor indicating if the asset (typically the object) has fallen below a minimum height.

**What it checks:** `object_height < minimum_height` (default: 0.5m)

**Why needed:** If the robot accidentally knocks the object off the table, the episode should end immediately rather than continuing pointlessly. This is a "failure" termination.

**Used by:** `TerminationsCfg.object_dropping` term.

---

### mdp/events.py -- What Happens at Reset

This file defines **one custom event function** for resetting the environment between episodes.

#### Function: `reset_object_pose_uniform(env, env_ids, pose_range, object_cfg)`

**What it does:**

1. Gets the object's default root state (position and orientation from config)
2. Generates random samples uniformly within `pose_range` for X, Y, Z, roll, pitch, yaw
3. Adds the random offsets to the default position
4. Multiplies orientation quaternion by random rotation delta
5. Writes the new pose to the simulation

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `env` | ManagerBasedEnv | The environment instance |
| `env_ids` | Tensor | Which environments to reset |
| `pose_range` | dict | Ranges like `{"x": [-0.01, 0.01], "y": [-0.01, 0.01]}` |
| `object_cfg` | SceneEntityCfg | Which asset to randomize |

**Note on usage:** This custom function is defined but the actual event config (`events_cfg.py`) uses Isaac Lab's built-in `reset_root_state_uniform` instead, with similar parameters. This custom version exists as a reference/alternative with slightly different API.

**Why domain randomization matters:** If the object is always in exactly the same position, the policy memorizes that position and fails when anything changes. Even +/- 1cm randomization forces the policy to generalize.

---

### How the MDP Pieces Fit Together

Here is the complete flow of one environment step:

```
env.step(action)
    |
    +-- 1. ACTION MANAGER processes action
    |       - Takes 14D input [left_7D, right_7D]
    |       - DifferentialIK converts to joint position targets
    |       - Sets joint position targets on actuators
    |
    +-- 2. PHYSICS (Isaac Sim) steps forward
    |       - Runs at 120 Hz (6 sub-steps per control step)
    |       - Simulates joints, contacts, gravity
    |       - Updates all body positions and velocities
    |
    +-- 3. OBSERVATION MANAGER collects observations
    |       - Calls each term function:
    |         - base_mdp.joint_pos()      -> 30D joint positions
    |         - base_mdp.joint_vel()      -> 30D joint velocities
    |         - mdp.get_eef_pos()         -> 3D per arm (x2)
    |         - mdp.get_eef_quat()        -> 4D per arm (x2)
    |         - mdp.object_obs()          -> 13D object state
    |         - base_mdp.last_action()    -> 14D previous action
    |         - ...
    |       - Packs into observation dict
    |
    +-- 4. TERMINATION MANAGER checks terminations
    |       - base_mdp.time_out()               -> episode too long?
    |       - mdp.root_height_below_minimum()   -> object fell off table?
    |       - mdp.task_done_pick_place()         -> task completed?
    |       - OR-combines all termination signals
    |
    +-- 5. EVENT MANAGER (if reset triggered)
    |       - base_mdp.reset_scene_to_default()  -> restore scene
    |       - base_mdp.reset_root_state_uniform() -> randomize object
    |
    +-- 6. RECORDER MANAGER (if recording)
            - Records observations, actions to HDF5
            - Marks success/failure for the episode

Returns: (observations, reward=0.0, terminated, truncated, info)
```

---

## Glossary

| Term | Definition |
|------|-----------|
| **MDP** | Markov Decision Process -- the math framework for RL with states, actions, transitions, and rewards |
| **USD** | Universal Scene Description -- NVIDIA/Pixar file format for 3D scenes |
| **EEF** | End-Effector -- the "hand" or tip of a robot arm |
| **IK** | Inverse Kinematics -- computing joint angles to achieve a desired hand position |
| **DLS** | Damped Least Squares -- a robust IK solving method that avoids singularities |
| **SE(3)** | Special Euclidean group in 3D -- represents position + orientation (6 degrees of freedom) |
| **PD gains** | Proportional-Derivative controller gains (stiffness and damping) for joint actuators |
| **Quaternion** | 4D representation of 3D rotation [qw, qx, qy, qz], avoids gimbal lock |
| **BC-RNN** | Behavior Cloning with Recurrent Neural Network -- learns by imitating demonstrations |
| **MimicGen** | A tool that takes a few demonstrations and generates many more by adapting them to new scenarios |
| **Retargeting** | Mapping motion from one coordinate system to another (e.g., VR hand to robot arm) |
| **Decimation** | Running physics multiple times per control step (here: 6 physics steps per 1 control step) |
| **HDF5** | Hierarchical Data Format -- efficient binary file format for storing large datasets |
| **OpenXR** | Open standard for VR/AR device access |
| **ADB** | Android Debug Bridge -- tool for communicating with Android devices (Meta Quest) |
| **Nucleus** | NVIDIA's cloud asset server for sharing 3D models and scenes |

---

*Generated for the nwaves_digit project -- Digit V4 dual-arm pick-and-place in Isaac Lab.*
