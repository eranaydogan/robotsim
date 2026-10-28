# robotsim — C++ Mobile Robot Navigation & Reinforcement Learning

[![CI](https://github.com/eranaydogan/robotsim/actions/workflows/ci.yml/badge.svg)](https://github.com/eranaydogan/robotsim/actions/workflows/ci.yml)

A **C++17 mobile-robot simulation environment** with a Gymnasium-compatible Python interface, designed to study goal-directed navigation with simulated LiDAR and reinforcement learning. The project combines robot dynamics, geometric sensing, control baselines, reproducible experiments, and simulation-performance analysis.

**Status:** Phases **0–3 completed** (tested simulator, Python interface, and PPO training). Phases **4–7 planned**. See the [project plan](docs/PROJECT_PLAN.md).

![Trained PPO agent reaching a goal](docs/results/phase3_episode.png)

## Results — Phase 3

A PPO agent was trained for **2,000,000 environment steps per run** with **three training seeds**. Each policy was evaluated using **1,000 held-out episodes**, deterministic actions, and randomized robot start/goal configurations in a **fixed 2D warehouse map**.

| Policy | Success | Collision | Timeout | Mean episode length |
|---|---:|---:|---:|---:|
| Random | 0.3% | 99.7% | 0.0% | 37.8 |
| Tuned rule-based controller | 73.1% | 22.4% | 4.5% | 173.4 |
| **PPO (3 training seeds)** | **87.6% ± 3.7%** | **5.6% ± 3.5%** | **6.9% ± 1.4%** | **101.5** |

PPO outperformed the tuned rule-based controller by **14.5 percentage points** in average success rate, under the tested conditions. This does **not** establish performance on previously unseen maps or physical robots.

![Learning curve across training seeds](docs/results/phase3_learning_curve.png)

### Reproducibility

All three training runs were repeated six weeks later from the tagged source tree, in a fresh virtual environment created from [`requirements-phase3.lock.txt`](requirements-phase3.lock.txt). Every reported metric matched, and the resulting policy weights were **bit-for-bit identical** to the committed checkpoint. The rerun is scripted in [`scripts/rerun_phase3.ps1`](scripts/rerun_phase3.ps1); environment versions and source commit are recorded in [`docs/results/phase3_reproduction.json`](docs/results/phase3_reproduction.json).

### Failure analysis

Collision rates varied from **2.0% to 9.0% across training seeds**, more than the success rates did. This makes collision avoidance a less stable outcome of the current training setup. One observed failure mode occurs when the robot starts close to a wall with the goal behind it:

![Example remaining collision failure](docs/results/phase3_episode_collision.png)

These limitations motivate future experiments with sensor noise, procedural maps, dynamic obstacles, and domain randomization.

The documented Phase 3 experiments took approximately **2.8 minutes per training run** on an **Intel Core i9-13900HX** (8 parallel environments, CPU-only).

[Training results](docs/results/phase3_training.md) · [Baseline results](docs/results/phase3_baselines.md) · [Design decisions](docs/DECISIONS.md)

## Architecture

```text
  PPO / rule-based / random policies
                 |
       Gymnasium RobotNavEnv
                 |
          pybind11 bindings
                 |
          C++17 World / Config
        /          |          \
  Kinematics   Geometry &    36-beam
  and reward   collision     LiDAR
                 |
        State and observations
                 |
          Evaluation / plots
```

The native core includes exact unicycle integration for a differential-drive robot, circle–AABB collision checking, slab-based LiDAR raycasting, a 40-element normalized observation vector, and a portable xoshiro256** random-number generator. Repeated runs are bit-for-bit deterministic for the same binary, seed, and action sequence; floating-point results can differ slightly across compilers.

### Measured simulation performance

| Measured workload | Steps/s | Time/step |
|---|---:|---:|
| C++ core: step + observation | 518,803 | 1.93 µs |
| `World.step` through Python bindings | 1,211,751 | 0.83 µs |
| `World.step` + observation | 327,426 | 3.05 µs |
| `RobotNavEnv.step` | 133,959 | 7.47 µs |

**These workloads do not perform identical work**: for example, `World.step` alone does not generate an observation. The figures show where interface overhead arises; they should not be read as a like-for-like speed ranking. Native vectorization is planned to reduce overhead when stepping many environments.

Benchmarks use a warm-up run, report the median over repetitions, and pin the measuring thread to a performance core, because scheduler migration between performance and efficiency cores on a hybrid CPU changed results by up to 45%.

[Native C++ benchmark](docs/results/phase1_speed.md) · [Python-interface benchmark](docs/results/phase2_speed.md)

## Development status

| Phase | Scope | Status |
|---|---|---|
| 0 | CMake, MSVC, pybind11, doctest, pytest, Windows CI | ✅ Complete |
| 1 | C++ simulation core, robot dynamics, LiDAR and geometry | ✅ Complete |
| 2 | Gymnasium interface, rendering and performance measurements | ✅ Complete |
| 3 | PPO training, tuned baseline comparison, evaluation | ✅ Complete |
| 4 | Native vectorized environments and throughput benchmarking | Planned |
| 5 | Sensor realism, domain randomization and unseen-map evaluation | Planned |
| 6 | Episode recording, animated replay and Unity visualization | Planned |
| 7 | Documentation consolidation and final release | Planned |

The detailed implementation tasks, acceptance criteria, and future experiments are maintained in [PROJECT_PLAN.md](docs/PROJECT_PLAN.md), rather than duplicated here.

## Installation and quick start

**Development environment:** Windows 10/11 x64, Visual Studio 2022 with *Desktop development with C++*, Python 3.12 (64-bit).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install scikit-build-core pybind11 cmake numpy gymnasium pytest matplotlib pillow
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install stable-baselines3 tensorboard
python -m pip install -e . --no-build-isolation
```

To reproduce the published experiments exactly, install the pinned versions instead:

```powershell
python -m pip install -r requirements-phase3.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e . --no-build-isolation
```

Use the Gymnasium environment:

```python
import gymnasium as gym
import robotsim  # registers RobotNav-v0

env = gym.make("RobotNav-v0")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

Evaluate the committed checkpoint (`ppo-s0` is one training seed, **not** the three-seed average):

```python
from robotsim.sb3 import SB3Policy, load_ppo
from robotsim.evaluate import evaluate

result = evaluate(SB3Policy(load_ppo("models/ppo-s0.zip")), episodes=1000)
print(result.success_rate, result.collision_rate)
```

Build and run tests:

```powershell
cmake -S . -B build/tests -DBUILD_TESTING=ON
cmake --build build/tests --config Release
ctest --test-dir build/tests -C Release --output-on-failure
python -m pytest
```

Train and aggregate three seeds:

```powershell
python scripts/train.py --seed 0 --name ppo-s0
python scripts/train.py --seed 1 --name ppo-s1
python scripts/train.py --seed 2 --name ppo-s2
python scripts/collect_results.py --runs ppo-s0 ppo-s1 ppo-s2 --output docs/results/phase3_training.md --plot docs/results/phase3_learning_curve.png
```

## Current limitations

- Existing evaluations use a fixed warehouse layout with randomized start and goal locations.
- Sensor observations and vehicle actions are idealized; sensor noise and wheel slip are not yet modeled.
- Environments contain static obstacles; procedural maps and moving obstacles are planned.
- No transfer to physical robot hardware has been evaluated.
- Reproducibility has been verified on Windows with MSVC; results on other compilers may differ in the last floating-point digits.

## Documentation

- [Project plan, phases and acceptance criteria](docs/PROJECT_PLAN.md)
- [Engineering design decisions](docs/DECISIONS.md)
- [Phase 1 native benchmark](docs/results/phase1_speed.md)
- [Phase 2 Python benchmark](docs/results/phase2_speed.md)
- [Phase 3 experiment report](docs/results/phase3_training.md)

## License

MIT — see [LICENSE](LICENSE).