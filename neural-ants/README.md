# Neural Ants

A weight-space **Neural Cellular Automaton (NCA)** that solves collective ant transport through a double-barrier obstacle course — compiled directly into `float32` weights with **no training**, **no gradients**, **no global clock**, **no leader cell**, **no coordinate channels**, and **no hard-coded shape or wall dimensions**.

---

## Problem Setup

A colony of simulated ants (default **`157` ants**, adjustable from `20` to `500`) must transport an asymmetric rigid I-shape (`80 × 134.6 px`: top bar `80 × 14`, stem `14 × 106.6`, bottom bar `35 × 14`) across a `720 × 408` arena through **two `12 px` barrier walls** separated by `100 px`, each containing a single **`55 px` slit**, and deliver it into a circular **`r = 30 px` nest**.

Because the `80 px` bar is wider than the `55 px` slits and the `134.6 px` body is longer than the `88 px` clear chamber between the walls, the colony cannot pull straight toward the nest. It must coordinate translation, lateral shift, corner-pivoting torque, and escape maneuvers to hook the object through both slits without wedging.

---

## Core Idea

Every ant executes the **exact same 3-layer residual ReLU neural network** over its local `3 × 3` neighborhood on a `38 × 64` spatial grid (`11 px` cells):

- **Free & scouting ants** wander the arena carrying local cell-hop odometry (`dNest`, `dBody`). As they walk through both `55 px` slits, they deposit and locally relax obstacle-aware nest-distance (`SD`) and body-recruitment (`DB`) pheromones onto the cells they visit. Empty cells only undergo slow scalar evaporation and never run the neural network or diffuse through walls.
- **Attached carrier ants** grip around the object perimeter (`AT = 1`) and run the same `3 × 3` network (`K = 4` ticks/move) strictly at their own positions to compute a zero-sum center-of-mass lever arm `(RX, RY)`, track progress (`HB`), propagate an excitable stress action potential `(ST, RF)` when wedged, and exert a coherent collective force field `(FX, FY)` simultaneously.

Because the network evaluates only at ant-occupied cells (`~38` attached + `~49` free cells out of `2,432` cells at `N = 157`), each full simulation move executes in **`~0.85 ms`** in JavaScript and runs smoothly at 60 fps in the browser.

---

## Neural Network Architecture

```text
Input: 3 × 3 local patch (12 channels)
  └─► Conv 3×3 (12 → 54) + ReLU
        └─► Conv 1×1 (54 → 21) + ReLU
              └─► Conv 1×1 (21 → 11)  ──► Residual add to channels 1..11
```

- **Parameters:** `C = 12`, `H1 = 54`, `H2 = 21`, **`262` non-zero `float32` weights** (`3.60%` of `7,283` floats, `28.4 KB` total binary; channel `0 = AT` is read-only).
- **Sparse Runtime:** [`public/ca.js`](./public/ca.js) loads [`public/weights.bin`](./public/weights.bin), [`public/model.json`](./public/model.json), and [`public/scene.bin`](./public/scene.bin) into flat CSR typed arrays and evaluates `ca.stepCells(state, cellIndices)` synchronously only on ant-occupied cells.

### State Channels (`12` Channels per Cell)

| Group | Channels | Role |
|---|---|---|
| Carrier occupancy | `AT` | Read-only binary mask marking cells occupied by attached carrier ants. Zero `(x, y)` coordinates. |
| Obstacle-aware nest scent | `SD` | 4-neighbor ReLU min-relaxation preserving scout trails and wall fixed points (`SMAX`). |
| Body recruitment halo | `DB` | 1-channel wall-masked recruitment pheromone guiding wandering ants smoothly onto the load and nest. |
| Linear heading consensus | `SX, SY` | 1-unit shifted linear Laplacian smoothing the downhill nest gradient `−∇SD` across carriers. |
| Zero-sum CoM lever arm | `RX, RY` | Shifted Neumann Laplacian converging to exact `(x − x_cm, y − y_cm)`; rotating 90° yields pure clockwise torque with machine-zero net force (`2 × 10⁻¹²`). |
| Progress memory | `HB` | Ring-minimum best nest distance reached anywhere on the carrier ring. |
| Excitable stress & nest calm | `ST, RF` | Local stall stress (`ST`) ramps into wall-hooking (`ST ≥ 8`) and fires an all-or-none escape spike (`RF := 1.0` at `ST = 56`) that pulls back and rotates in open space; once inside the nest (`HB < 3.5`), goal quiescence clamps `ST = 0` permanently so the load parks calmly at center. |
| Collective force output | `FX, FY` | Factored 1-unit gated 2D force vector read simultaneously by all attached carriers. |

---

## Rigid-Body Physics Engine (`public/ants_env.js`)

The simulation uses an exact sub-stepped **Separating Axis Theorem (SAT) OBB-vs-AABB sequential-impulse rigid-body solver** across all three body rectangles, barrier walls, and arena borders (`4` substeps × `6` iterations per physics step, mass `85`, inertia `175000`, drag `0.93 / 0.91`):
- Applies real contact impulses with rotational corner-pivoting torque (`r × J`).
- Enforces per-substep speed caps (`≤ 0.55 px/substep`, `≤ 0.028 rad/step`), eliminating wall tunneling and pop-through across the `12 px` barriers.
- Snaps attaching ants just inside the body perimeter (`1.2 px` inset) so carriers distribute evenly around the load without stripping off on doorway grazes.

---

## Project Structure

```text
neural-ants/
├── README.md
└── public/
    ├── index.html         # Interactive browser demo (20–500 ants slider, default 157)
    ├── demo.js            # Canvas renderer, controls, live field overlays, mouse drag
    ├── ca.js              # Sparse float32 CSR runtime (stepCells at ant positions only)
    ├── ants_ca_runner.js  # Grid maintenance, ant odometry exchange, and sparse NCA driver
    ├── ants_env.js        # SAT impulse rigid-body solver and ant colony dynamics
    ├── weights.bin        # Compiled float32 weights (262 non-zeros, 28.4 KB)
    ├── model.json         # Tensor layout and 12-channel metadata
    └── scene.bin          # Initial grid state
```

---

## Run Locally

```bash
python -m http.server 8791 --directory public
```

Open `http://localhost:8791/` in your browser and press **Play**. You can adjust the **Ants** slider (`20–500`, starting at the critical `157`-ant threshold), drag the I-shape or nest, toggle the barrier walls, inspect passive fields (`Pheromones & Stress`, `CoM Lever Arm`, `Collective Force`, `Action Potential`), or click **Reset** for a fresh random seed.

---

## Verification Results (`N = 157` Ants, Exact SAT Physics)

| Starting Pose (same `262` weights) | Delivered to Nest | Wall 1 / Wall 2 | Speed | Max Penetration | Max Substep Jump |
|---|---:|:---:|---:|---:|---:|
| `angle   0°`, seed 7 | **1,107 moves** | Y / Y | `0.85 ms/m` | `0.76 px` | `0.49 px` |
| `angle   0°`, seed 42 (default) | **364 moves** | Y / Y | `0.80 ms/m` | `0.64 px` | `0.47 px` |
| `angle +45°`, seed 11 | **539 moves** | Y / Y | `0.68 ms/m` | `0.61 px` | `0.50 px` |
| `angle -45°`, seed 42 | **806 moves** | Y / Y | `0.67 ms/m` | `0.58 px` | `0.48 px` |
| `angle  90°`, seed 42 | **334 moves** | Y / Y | `0.66 ms/m` | `0.58 px` | `0.50 px` |
| `angle -90°`, seed 21 | **850 moves** | Y / Y | `0.66 ms/m` | `0.62 px` | `0.52 px` |
| `angle 135°`, seed 33 | **457 moves** | Y / Y | `0.67 ms/m` | `0.65 px` | `0.46 px` |
| `angle 180°`, seed 42 | **245 moves** | Y / Y | `0.67 ms/m` | `0.59 px` | `0.49 px` |

- **8 / 8 (100%)** starting orientations delivered through both barriers into the circular nest (**24 / 24** across 3 seeds × 8 orientations at `N = 157`), with calm dead-center nest settling (`11.4 px`, `ST = 0.0`, `97.5%` ant cohesion) and **100% PASS** on physics integrity (`maxPenetration ≤ 0.76 px`, `maxJump ≤ 0.52 px`).
