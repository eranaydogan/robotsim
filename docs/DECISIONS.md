# Design Decisions

Each entry records a decision, its context and consequences.

---

## D-001: Disable Smart App Control on the development machine

**Context:** Windows 11 Smart App Control blocks unsigned executables without cloud reputation. This affected pip's launcher executables in `.venv\Scripts\` and, critically, locally compiled test binaries (`robotsim_tests.exe` could not be started by `ctest`). Self-signed certificates do not satisfy the policy.

**Alternatives considered:**
- Keep Smart App Control enabled and run C++ tests from inside the Python module (which was not blocked). Rejected: couples C++ tests to Python and the same issue would reappear for benchmark executables and the Unity native plugin.

**Decision:** Disable Smart App Control on the development machine. Real-time antivirus protection (Norton) and SmartScreen remain enabled. Only the `build/` directory is excluded from antivirus scanning, because every build produces new executables without reputation that were otherwise held for scanning and slowed down test runs.

**Consequences:** Locally built executables and DLLs run normally. Python tools are still invoked as modules (`python -m pip`, `python -m pytest`), which works regardless of this setting.

---

## D-002: Build C++ tests and the Python module separately

**Context:** The Python module requires Python development headers and pybind11; the C++ unit tests do not.

**Decision:** A plain CMake configure builds the core library and tests only. The Python module is built when CMake is invoked by scikit-build-core (`pip install`), or explicitly with `-DROBOTSIM_BUILD_PYTHON=ON`.

**Consequences:** C++ tests can run without a Python environment. Two build directories are used: `build/tests` and `build/<wheel_tag>`.

---

## D-003: CI uses the latest Windows runner image

**Context:** Local development uses Visual Studio 2022 (MSVC 19.44). The `windows-latest` GitHub runner ships Visual Studio 2026 (MSVC 19.51).

**Decision:** Keep `windows-latest` instead of pinning an older image. CI builds with `/WX`, so every push also verifies that the code is warning-free on a newer MSVC release.

**Consequences:** A new compiler warning in CI may appear before it appears locally. Such failures are treated as real issues. CMake definitions for the Python build are passed via `SKBUILD_CMAKE_DEFINE`, because PowerShell (the default shell on Windows runners) splits `-C` arguments that contain dots.

---

## D-004: Double precision for simulation state, float32 for observations

**Context:** Robot poses are integrated over up to 500 steps, and unit tests compare trajectories against analytic solutions. Neural network inputs are conventionally float32.

**Decision:** Geometry and simulation state use `double`. Only the observation vector exported to Python is `float32`.

**Consequences:** Kinematics tests can use a tolerance of 1e-9 instead of 1e-5. The conversion cost for a 40-element observation is negligible. Axis-aligned boxes name their corners `lo`/`hi` to avoid clashes with the `min`/`max` macros from Windows headers.

---

## D-005: Boundary walls as boxes and seeded versus unseeded reset

**Context:** Collision checks and LiDAR raycasts must treat the map boundary like any other obstacle. Gymnasium passes a seed only on the first `reset`, and Phase 4 auto-resets finished environments without a seed.

**Decision:**
- `World` appends four 1 m thick boxes just outside the map to the obstacle list.
- `World::reset(seed)` restarts the random stream; `World::reset()` continues it.
- Start and goal are placed by rejection sampling with a bounded number of attempts; impossible configurations throw instead of looping forever.

**Consequences:** A single code path handles walls and obstacles. Episode sequences are reproducible from one initial seed.

---

## D-006: Exact unicycle integration, collision priority and tunnelling limit

**Context:** The project plan specified explicit Euler integration. Euler drifts outward on constant turns, and collisions are only checked at discrete poses.

**Decision:**
- Integrate the unicycle model exactly for constant `(v, omega)` over `dt`, falling back to a straight line when `|omega| < 1e-9`.
- If the goal is reached and a collision occurs in the same step, the step counts as a collision, not a success.
- `validate()` requires `v_max * dt <= robot_radius`, so the robot cannot pass through an obstacle between two collision checks.

**Consequences:** Turning trajectories match the analytic circle within 1e-9. Brief grazing contacts along the swept path can still go undetected; swept-volume checks are out of scope.

---

## D-007: Observation written into caller buffers; scope of determinism

**Context:** Phase 4 stores observations of many environments in one preallocated block. Trigonometric functions from different math libraries are not guaranteed to return correctly rounded results.

**Decision:**
- `World::write_observation(float*)` and `World::scan_lidar(double*)` write into buffers owned by the caller and do not allocate in the common case.
- Beam directions are precomputed in the robot frame; a scan evaluates one sin/cos pair for the heading.
- The goal bearing is encoded by rotating the goal vector into the robot frame, without `atan2`.
- Determinism is guaranteed bit for bit for the same binary. The random number generator is exact across platforms, but trajectories may differ in the last digit between compilers because `std::sin`/`std::cos` implementations differ.

**Consequences:** Unit tests avoid geometric configurations that depend on the last bit of a trigonometric result, such as rays aimed exactly at a box corner.

**Measurement (Phase 1 benchmark, 1,000,000 steps):** GCC 13 on Linux and MSVC 19.44 on Windows produced the same number of episodes (26,723), but the accumulated checksum differed in the last hexadecimal digit (`0x1.0835edd13906fp+24` versus `0x1.0835edd139067p+24`, about 3e-8). Episode outcomes matched; bit-level results did not. Differences between the math library trigonometric functions are the most likely cause.

---

## D-008: Benchmark methodology

**Context:** The first benchmark runs on a hybrid CPU (8 performance and 16 efficiency cores) varied by 45 percent between repetitions of identical work, while the checksum stayed the same. The scheduler moved the single benchmark thread between core types, and background applications made it worse.

**Decision:** Every benchmark runs one untimed warm-up followed by several timed repetitions, and reports the median with the minimum and maximum. `--pin` (the default in the runner script) pins the thread to a logical processor of the highest efficiency class reported by `GetLogicalProcessorInformationEx`. The report records CPU, power plan and mode, AC status and commit. A checksum of the simulated data is printed so that a change in speed can be separated from a change in behaviour.

**Consequences:** Three consecutive runs agreed within 0.2 percent. Peak throughput is slightly lower than an unpinned run, because the scheduler can no longer migrate the thread to the fastest available core; repeatability is worth more than the peak number. Reported figures are single-core and must not be extrapolated to the multi-threaded results of Phase 4.

---

## D-009: One source of truth for configuration, and seeding from the Gymnasium generator

**Context:** The plan called for a Python dataclass mirroring the C++ `Config`. Duplicated defaults drift apart. Gymnasium passes a seed to `reset` only on the first call, while episodes continue afterwards.

**Decision:**
- The C++ `Config` is exposed directly through pybind11; `robotsim.Config()` carries the same defaults as the C++ code, and a test asserts a few of them.
- `RobotNavEnv.reset` draws the 64-bit seed of the C++ environment from `self.np_random` on every reset.

**Consequences:** Defaults exist in exactly one place. A single seed reproduces the whole sequence of episodes, which a test verifies; the cost is one 64-bit draw per episode.

---

## D-010: Rendering with the Agg backend, matplotlib as an optional dependency

**Context:** Rendering is needed for debugging, for the render check in `check_env` and for the recordings of Phase 6, but not for training.

**Decision:** `Renderer` uses `Figure` and `FigureCanvasAgg` directly instead of `pyplot`: no global state, no GUI backend, and one figure reused across frames. It is imported lazily on the first `render()` call. matplotlib is an optional extra (`viz`); the render tests are skipped when it is missing and CI installs it so they run. The only render mode is `rgb_array`; a legend names the robot, goal, LiDAR, path and obstacles.

**Consequences:** Training does not import matplotlib. The trail shows only the steps that were rendered, which is documented on the class.

---

## D-011: Three seed pools and a tuned baseline

**Context:** A single training run can succeed by luck, and a weak baseline makes any agent look good. Model selection and reporting must not share episodes.

**Decision:**
- Three disjoint seed pools: training environments start from seed 0, the callback that monitors progress uses seeds from 1,500,000, and the reported evaluation uses seeds from 1,000,000.
- Every policy, baseline or agent, is measured with the same `robotsim.evaluate` protocol: 1,000 episodes, deterministic actions, success, collision and timeout reported separately.
- The rule-based controller's gains come from a small grid search, so PPO is compared against a tuned controller rather than a straw man. Tuning raised it from 52% to 73% success.
- Results are reported over three training seeds as mean and standard deviation.

**Consequences:** The reported figures are never measured on episodes used for training or model selection. Collision rate turned out to vary more across seeds (2.0% to 9.0%) than success rate, which is stated in the README rather than hidden behind the mean.

---

## D-012: Loading Stable-Baselines3 models through memory

**Context:** With torch 2.14 and Stable-Baselines3 2.9 on Windows, `PPO.load` fails with "PytorchStreamReader failed reading file .data/serialization_id". The archives are intact: the same members load correctly from a `BytesIO` or from an extracted file, and the identical versions work on Linux. Stable-Baselines3 passes torch an open member of the model archive.

**Decision:** `robotsim.sb3.load_ppo` wraps `torch.load` for the duration of the call so that file-like inputs are read into memory first, then restores the original function.

**Consequences:** Existing checkpoints load unchanged; saving is untouched. The workaround is scoped to one call and documented for removal once Stable-Baselines3 materialises archive members itself.

---

## D-013: VecWorld semantics are fixed before threads are added

**Context:** Phase 4 steps many environments per call. Adding batching and threading together would make it hard to tell a speedup from a bug.

**Decision:**
- `VecWorld` is first implemented on a single thread and tested bit for bit against independent `World` objects, including automatic resets.
- Results live in buffers that are allocated once and keep their address.
- A finished environment is reset within the same step; its last observation is kept in a separate buffer, because value bootstrapping after a timeout needs it.
- Actions are checked before any environment moves, so an invalid batch changes nothing.
- Per-environment seeds are derived from a base seed with SplitMix64 instead of `base_seed + i`, which would make runs with neighbouring seeds share most of their environments.

**Consequences:** The threaded version has an exact reference to be compared against. Code that keeps observations across steps has to copy them.

---

## D-014: Own thread pool with static blocks

**Context:** `VecWorld` is to use several cores. A step of a small batch takes only tens of microseconds, so starting or waking threads for every step would cost about as much as the work itself.

**Decision:**
- A small pool built on `std::thread` starts its threads once. The calling thread takes part, so a pool of size T starts T - 1 workers. OpenMP is avoided because its runtime could conflict with the one bundled with PyTorch.
- Idle threads poll for 50 microseconds before they sleep, which avoids the wake-up delay while steps follow each other closely.
- Environments are divided into contiguous blocks of nearly equal size. Which environment belongs to which thread is fixed, and environments share no mutable state, so results are bit-identical for every thread count.
- An exception inside a worker is carried to the caller; the pool stays usable.

**Consequences:** Every step is as slow as its slowest block, which matters on CPUs that mix fast and slow cores. Missing memory ordering is not detected by the regular tests on x86, only by ThreadSanitizer, which MSVC does not provide; changes to the pool should be checked with GCC or Clang on Linux.

---

## D-015: The SB3 environment copies observations by default

**Context:** `VecWorld` exposes its buffers to NumPy without copying. The project plan assumed that this is safe with Stable-Baselines3 because its rollout buffer copies what it stores. However, `collect_rollouts` keeps a reference to the last observation, calls `env.step()`, and only then adds that observation to the rollout buffer. With a shared buffer it would store the *next* observation next to the current action, and training would run on wrong data without any error. A single 400,000-step PPO run confirmed this: 4.7% success with shared buffers against 70.0% with copies.

**Decision:** `RobotVecEnv` returns copies of the observations unless `copy_obs=False` is passed. The views exposed by `VecWorld` itself are read-only.

**Consequences:** One small copy per step. `copy_obs=False` is meant for benchmarks and for code that finishes with an observation before the next step.

---

## D-016: Training uses one environment thread by default

**Context:** With 8 environments, eight threads stepped the environments 1.9 times as fast as one thread in the benchmark, where steps follow each other without a pause (1.2 times since D-017 made a step shorter). During PPO training the opposite was measured: 25 s of stepping with eight threads against 9 s with one, for 2,000,000 steps. Between two steps the policy network is evaluated, which takes longer than idle workers poll (D-014), so they fall asleep and have to be woken for every step.

**Decision:** `RobotVecEnv` and `scripts/train.py` default to one thread. Polling for longer was rejected, because it would occupy cores that the network could use.

**Consequences:** Threads pay off for large batches or a fast consumer, not for small PPO runs on the CPU. The model does not depend on the thread count.

---

## D-017: LiDAR rays are cast in pairs with SSE2

**Context:** Scanning took 76% of the time of a step with observation: 36 beams are tested against 14 boxes, with two divisions and several unpredictable branches per test.

**Decision:** `cast_rays` computes the reciprocal directions once per beam and tests two beams at a time without branches, using SSE2 intrinsics. SSE2 is part of every x64 CPU, so no compiler flags or run-time detection are needed; AVX2 would need both. Relying on automatic vectorization was rejected: the same loop was about three times as fast with Clang as with GCC at `-O2`. Beams parallel to an axis, and other architectures, use the original scalar code.

**Consequences:** On the reference machine a scan became 3.0 times and a step with observation 3.4 times as fast. Results are bit-identical to the scalar version, which a test verifies against `ray_aabb`. Seeds, trained models and published evaluation results remain valid.

---

## D-018: The configuration of a running environment is read-only

**Context:** `World.config` was exposed to Python by reference. pybind11 does not preserve `const`, so `world.config.lidar_beams = 4` changed a running world whose beam directions had already been computed. The observation array was then allocated for 8 values while 40 were written, which AddressSanitizer reported as a heap buffer overflow. A larger value exposed uninitialised memory instead.

**Decision:** `World.config` and `RobotNavEnv.config` return copies. To use other parameters, create a new environment.

**Consequences:** Assigning to a field of the returned copy has no effect on the environment. No published result is affected, because no code in this repository changed the configuration of an existing environment.
