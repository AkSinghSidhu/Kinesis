# Kinesis

**Kinesis** is a procedural humanoid animation engine written in C++20. Instead of playing back baked animation clips, it drives a physically simulated humanoid with layered, priority-based behaviors — balance, stepping, falling, impact reactions, grabbing, and injury response — in real time.

![Kinesis playroom with the Rowan character](assets/Rowan/preview.png)

## Highlights

- **21-body, 20-joint humanoid rig** with capsule mass properties, exact local inertia tensors, spherical and hinge joints, and anatomical swing/twist limits.
- **Physics-driven animation** — semi-implicit rigid-body integration, PGS joint and contact solving, Coulomb friction, restitution, penetration correction, and coupled joint/contact iterations.
- **Dual simulation modes** — run the complete physics loop internally, or let an external host engine own body integration and apply Kinesis actuator torques and wrenches.
- **Layered behavior system** — behaviors write per-joint targets and gains into priority-sorted layers that are blended into the final actuators every control step.
- **Seven built-in behaviors** — active balance and capture-point stepping, fall protection, hit reactions, blast response, analytical arm grabbing, panic/fire response, and injury relaxation.
- **Static collision world** — planes, spheres, boxes, and BVH-accelerated triangle meshes, plus capsule-based self-collision and world raycasts.
- **Whole-body biomechanics** — center of mass, linear and angular momentum, support bounds, capture point, stability margin, and uprightness.
- **Interactive OpenGL playroom** — poke, drag, and shoot a character, inspect physics capsules, slow time, switch to ragdoll mode, and benchmark crowds of up to 256 characters.
- **Character pipeline** — bake a rigged GLB into the compact `KIN1` runtime cache with `tools/bake_rowan.py`; a complete sample character, Rowan, ships with the project.
- **Seven CTest suites** covering math, rig kinematics, joint solving, collision, simulation, balance, and behavior integration.

## Build

### Requirements

- CMake 3.20 or newer
- A C++20 compiler (GCC, Clang, or MSVC)
- GLFW 3 and OpenGL + GLU for the playroom
- Optional: Cairo and pkg-config for the clickable toolbar
- Optional: OpenMP for parallel crowd simulation

On Debian/Ubuntu:

```sh
sudo apt install build-essential cmake libglfw3-dev libglu1-mesa-dev libcairo2-dev pkg-config
```

### Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Run the playroom

```sh
./build/kinesis_playroom
```

The playroom is built only when GLFW and OpenGL are available. The core engine target, `kinesis_core`, has no windowing or graphics dependency and can be linked into a game or tool directly:

```sh
cmake --build build --target kinesis_core
```

## Playroom controls

| Input | Action |
|---|---|
| `P` / `D` / `S` | Select Poke, Drag, or Shoot |
| Left click | Use the selected tool on a highlighted body part |
| Shift + left click | Shoot |
| Right drag | Orbit the camera |
| Shift + right drag | Pan the camera |
| Mouse wheel | Zoom |
| `Space` | Play or pause |
| `T` | Toggle quarter-speed simulation |
| `R` | Reset the camera and standing pose |
| `M` | Toggle physics capsule display |
| `K` | Toggle dead/ragdoll mode |
| `1` / `2` / `3` | Fire at the chest, strike the head, or trigger a blast |
| `4` / `5` / `6` / `7` | Toggle curl, panic, relaxation, and grab |
| Arrow keys | Change the character's lean |
| `N` | Open the crowd-size prompt (1–256 characters) |
| `B` | Hide characters while simulations keep running |
| `Esc` | Close the window |

In Drag mode, hold left click on a body part to pull it across the view and release to let go. Orange highlights indicate active contacts. The crowd view reports rendered FPS, completed simulation ticks per second, and average physics time per tick.

## Using the engine

```cpp
#include "kinesis/sim/command_bus.hpp"

using namespace kinesis;

CollisionWorld world;
world.addPlane({Vec3::unitY(), 0.0f});

SimulationEngine engine;
engine.setWorld(&world);

StandardBehaviorSet behaviors = TaskDispatcher::registerStandardBehaviors(engine);
engine.reset();

// Advance with a frame delta. Kinesis runs fixed 60 Hz behavior steps internally.
engine.advance(1.0f / 60.0f);

// Fire a composite gameplay task: radial blast impulses plus a shielding reflex.
TaskDispatcher::dispatchExplosion(engine, {0.0f, 1.0f, 2.0f});
```

`SimulationEngine` owns the rig, solvers, behavior stack, and feedback queue. Behaviors can be activated, deactivated, or tuned by ID or name through the `CommandBus`, and gameplay code can subscribe to feedback events such as balance loss, footsteps, impacts, grabs, flinches, blasts, and injury changes.

### Simulation modes

- **SelfOwnedPhysics** — Kinesis integrates the rigid bodies, solves joints and world contacts, and runs behaviors on a fixed 60 Hz control loop with three physics substeps per step (180 Hz by default).
- **ExternalPhysics** — the host engine supplies body transforms and velocities through `syncExternalState` or `stepExternal`; Kinesis returns equal-and-opposite joint torques, actuator targets, and per-body wrenches for the host to apply.

## Built-in behaviors

| Behavior | What it does |
|---|---|
| **Balance** | Four-state standing controller (`Balanced`, `Stepping`, `Staggering`, `Fallen`) using capture-point stepping, support-margin tracking, ankle/hip/spine corrections, counter-arm motion, lean and crouch offsets, and automatic recovery. |
| **FallReflex** | Catch-fall arm reaching, airborne windmilling, raycast-driven impact bracing, protective rolling, and foetal curl. |
| **HitReaction** | Localized directional flinch driven by an impulse, with attack/decay shaping and optional limb weakening. |
| **BlastResponse** | Radial explosion response with face shielding, chest tuck, and a post-blast relaxation taper. |
| **Grab** | Actuator-only two-link analytical arm IK for reaching and holding world-space targets. |
| **PanicFire** | Rapid arm swatting, hunching, and frantic foot pumping for on-fire or panic states. |
| **InjuryRelax** | Smooth global and per-body-group muscle softening used for injuries, stuns, and relaxation. |

`TaskDispatcher` composes these into higher-level tasks: `dispatchShotReaction`, `dispatchMeleeHit`, and `dispatchExplosion`.

## Architecture

```text
include/kinesis/math        vectors, quaternions, transforms, AABBs, geometry
include/kinesis/rig         body and joint descriptions, humanoid rig, kinematics
include/kinesis/physics     joint solver, contact solver, actuator wrenches
include/kinesis/world       collision world, BVH triangle meshes, materials
include/kinesis/sim         simulation engine, behavior interfaces, command bus
include/kinesis/behaviors   built-in balance, reflex, and perturbation behaviors
src/                        implementations of the core library
apps/playroom/              interactive OpenGL/GLFW viewer
tools/bake_rowan.py         GLB-to-KIN1 character baker
assets/Rowan/               runtime character cache, preview, and source assets
tests/                      CTest suites for the core engine
```

The core library is `kinesis_core`; the playroom is an optional executable built on top of it.

### Control loop

1. Compute whole-body biomechanics from the current rig state.
2. Run every active behavior in ascending priority order into its own write buffer.
3. Blend the buffers into joint actuators, applying per-joint gains and muscle scaling.
4. Run the configured physics substeps: gravity, joint motors and limits, world contacts, and self-collision.
5. Emit feedback events and repeat on the next fixed step.

Behavior priorities run from posture (`10`) through balance (`20`), reflexes (`30`), perturbations (`40`), and overrides (`50`), so higher-level reactions can take control without disabling the lower layers.

## Character pipeline

The sample character Rowan is supplied in `assets/Rowan/`. The runtime file `rowan.kin` is a compact little-endian cache:

- Magic `KIN1`
- `uint32` texture width and height, followed by RGBA8 pixels
- 21 batches in `BodyId` order, each with a `float32` XYZ bind pivot, a `uint32` vertex count, and triangle-list vertices of eight floats (pivot-relative XYZ, normal XYZ, UV)

To rebuild the cache from a rigged GLB:

```sh
python3 tools/bake_rowan.py
cmake --build build --target kinesis_playroom
```

The supplied `assets/Rowan/source/` folder contains the editable Blender/Blockbench sources, the exported GLB, rig and morph data, and the texture atlas. The baker expects one bone per vertex at weight 1, one embedded texture atlas, and the 21-body chain mapping used by the default rig. The runtime asset is ready to use; Python with NumPy and Pillow is only needed when rebaking.

## Tests

```sh
ctest --test-dir build --output-on-failure
```

The suites are:

- `MathAndGeometry`
- `HumanoidRigAndKinematics`
- `JointActuatorsAndSolver`
- `CollisionAndWorldContacts`
- `SimulationLoopAndDualMode`
- `BalanceAndStepping`
- `BehaviorsAndIntegration`

## License

No license file is included in this repository. Add one before redistributing the engine or its assets.
