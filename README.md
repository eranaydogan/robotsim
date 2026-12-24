# robotsim — C++ Mobile Robot Navigation & Reinforcement Learning

[![CI](https://github.com/eranaydogan/robotsim/actions/workflows/ci.yml/badge.svg)](https://github.com/eranaydogan/robotsim/actions/workflows/ci.yml)

A **C++17 mobile-robot simulation environment** with a Gymnasium-compatible Python interface, designed to study goal-directed navigation with simulated LiDAR and reinforcement learning. The project combines robot dynamics, geometric sensing, control baselines, reproducible experiments, and simulation-performance analysis.

**Status:** Phases **0–4 completed** (tested simulator, Python interface, PPO training, and native vectorized environments). Phases **5–7 planned**. See the [project plan](docs/PROJECT_PLAN.md).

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

The experiment was run three times over three months, and for each of the three seeds all repetitions produced **bit-for-bit identical** policy weights and identical evaluation results:

| Repetition | Code | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| 2026-09-18, first run | working tree before the Phase 3 release | `90f3c14b` | `bd9d8529` | `ddb64436` |
| 2026-10-28, rerun | tag `v0.4-phase3`, fresh virtual environment | `90f3c14b` | `bd9d8529` | `ddb64436` |
| 2026-12-24, regression check | Phase 4 code | `90f3c14b` | `bd9d8529` | `ddb64436` |

The entries are the beginning of the SHA-256 of the weights. All runs used the same computer and the versions in [`requirements-phase3.lock.txt`](requirements-phase3.lock.txt); identical weights are not expected on other platforms. The three models are in [`models/`](models), and `python scripts/check_reproduction.py` compares them with the recorded checksums. [`scripts/rerun_phase3.ps1`](scripts/rerun_phase3.ps1) repeats the whole experiment.

[Full comparison](docs/results/phase3_reproduction.md) · [Run summaries](docs/results/phase3_runs.json) · [Environment manifest](docs/results/phase3_reproduction.json)

### Failure analysis

Collision rates varied from **2.0% to 9.0% across training seeds**. The absolute spread is similar to that of the success rate (3.5 and 3.7 percentage points of standard deviation), but relative to its mean the collision rate varies far more. This makes collision avoidance a less stable outcome of the current training setup. One observed failure mode occurs when the robot starts close to a wall with the goal behind it:

![Example remaining collision failure](docs/results/phase3_episode_collision.png)

These limitations motivate future experiments with sensor noise, procedural maps, dynamic obstacles, and domain randomization.

The documented Phase 3 experiments took approximately **2.8 minutes per training run** on an **Intel Core i9-13900HX** (8 parallel environments, CPU-only).

[Training results](docs/results/phase3_training.md) · [Baseline results](docs/results/phase3_baselines.md) · [Design decisions](docs/DECISIONS.md)

## Architecture

```text
  PPO / rule-based / random policies
                 |
   Gymnasium RobotNavEnv  /  SB3 RobotVecEnv
                 |
          pybind11 bindings
                 |
     C++17 World  /  VecWorld + thread pool
        /          |          \
  Kinematics   Geometry &    36-beam
  and reward   collision     LiDAR
                 |
        State and observations
                 |
          Evaluation / plots
```

The native core includes exact unicycle integration for a differential-drive robot, circle–AABB collision checking, slab-based LiDAR raycasting, a 40-element normalized observation vector, and a portable xoshiro256** random-number generator. Repeated runs are bit-for-bit deterministic for the same binary, seed, and action sequence; floating-point results can differ slightly across compilers.

## Performance — Phase 4

`robotsim.vec_env.RobotVecEnv` steps many environments with a single call into C++, optionally on several threads. All figures below were measured on an Intel Core i9-13900HX under Windows 11.

**Environment steps per second**, through the Stable-Baselines3 interface and without a policy network:

| Method | 8 environments | 64 environments |
|---|---:|---:|
| `SubprocVecEnv` | 35,258 | – |
| `DummyVecEnv` | 80,693 | 88,570 |
| Native, 1 thread | 637,920 | 1,203,092 |
| Native, 8 threads | 753,831 | 2,459,758 |
| **Native, 8 threads, over `DummyVecEnv`** | **9.3x** | **27.8x** |

`SubprocVecEnv` is slower than `DummyVecEnv` here, because a step is so short that communication between processes costs more than the step itself. Starting the processes is not included in the timings.

**Total PPO training time**, 2,000,000 steps with 8 environments, mean of three seeds:

| Environment | Training time | of which stepping environments | Success rate |
|---|---:|---:|---:|
| `DummyVecEnv` | 165 s | 35 s | 87.6% ± 3.7% |
| Native, 1 thread | **134 s** | **9 s** | 87.4% ± 1.0% |

Training became 19% shorter, far less than the environment speedup, because most of the time is spent on the policy network. More threads do not help at this batch size: they fall asleep while the network is evaluated and have to be woken for every step ([D-016](docs/DECISIONS.md)). These runs predate the LiDAR optimization below, which changes the speed but not the results.

**LiDAR optimization.** Scanning took 76% of a simulation step with observation. Casting two rays at a time with SSE2 raised the single-core C++ throughput from 523,266 to **1,762,026 steps/s (3.4x)**, with bit-identical results.

**Thread scaling.** With 256 environments, 8 threads are 6.3x as fast as one (78% parallel efficiency). Beyond that, efficiency drops; a likely reason is that the additional threads run on efficiency cores or share a performance core, while every step waits for the slowest thread. The highest measured throughput was 15.7 million steps/s with 32 threads.

![Thread scaling of the native environment](docs/results/phase4_scaling.png)

[Vectorized environments](docs/results/phase4_speed.md) · [Training time](docs/results/phase4_training.md) · [C++ core](docs/results/phase4_core_speed.md) · Earlier: [Phase 1 core](docs/results/phase1_speed.md), [Phase 2 Python interface](docs/results/phase2_speed.md)

## Development status

| Phase | Scope | Status |
|---|---|---|
| 0 | CMake, MSVC, pybind11, doctest, pytest, CI | ✅ Complete |
| 1 | C++ simulation core, robot dynamics, LiDAR and geometry | ✅ Complete |
| 2 | Gymnasium interface, rendering and performance measurements | ✅ Complete |
| 3 | PPO training, tuned baseline comparison, evaluation | ✅ Complete |
| 4 | Native vectorized environments and throughput benchmarking | ✅ Complete |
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

Step many environments at once with Stable-Baselines3:

```python
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from robotsim.vec_env import RobotVecEnv

model = PPO("MlpPolicy", VecMonitor(RobotVecEnv(num_envs=8)), device="cpu")
model.learn(total_timesteps=100_000)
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

Add `--vec-env native` to train on the native environment. It is faster, but gives other episodes for the same seed, so the published Phase 3 numbers are reproduced only without it.

Reproduce the performance measurements:

```powershell
.\scripts\run_cpp_benchmark.ps1
python scripts/benchmark.py
```

## Current limitations

- Existing evaluations use a fixed warehouse layout with randomized start and goal locations.
- Sensor observations and vehicle actions are idealized; sensor noise and wheel slip are not yet modeled.
- Environments contain static obstacles; procedural maps and moving obstacles are planned.
- No transfer to physical robot hardware has been evaluated.
- Windows with MSVC is the main platform, and all published results come from it. The tests also run on Linux with GCC and Clang, including AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer; results on other compilers may differ in the last floating-point digits.

## Documentation

- [Project plan, phases and acceptance criteria](docs/PROJECT_PLAN.md)
- [Engineering design decisions](docs/DECISIONS.md)
- [Phase 1 native benchmark](docs/results/phase1_speed.md)
- [Phase 2 Python benchmark](docs/results/phase2_speed.md)
- [Phase 3 experiment report](docs/results/phase3_training.md)
- [Phase 4 vectorized environment benchmark](docs/results/phase4_speed.md)
- [Phase 4 training time comparison](docs/results/phase4_training.md)

## License

MIT — see [LICENSE](LICENSE).