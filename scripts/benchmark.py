"""Compares ways of stepping several environments for Stable-Baselines3.

Methods:

* a single ``RobotNavEnv`` in a plain Python loop
* ``DummyVecEnv``: environments stepped one after another in this process
* ``SubprocVecEnv``: one process per environment
* ``RobotVecEnv``: this project's native environment, with one or more threads,
  and once with shared instead of copied observations

The vectorized environments include the episode monitoring that is used for
training. Creating the environments (for ``SubprocVecEnv`` that means starting
Python processes) is not part of the timings. No network is involved: actions are
drawn in advance.

A second part measures how ``VecWorld.step`` scales with the number of threads.

Run ``python scripts/benchmark.py --output docs/results/phase4_speed.md
--plot docs/results/phase4_scaling.png``.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np
import stable_baselines3
from benchmark_env import ROOT, cpu_name, git_commit
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

import robotsim
from robotsim.vec_env import RobotVecEnv

ENV_COUNTS = (1, 4, 8, 16, 64)
SCALING_ENV_COUNTS = (64, 256)
# One process per environment: more than this mostly measures the scheduler.
MAX_PROCESSES = 16
TARGET_ENVS = 8
TARGET_SPEEDUP = 5.0


class Rate(NamedTuple):
    """Environment steps per second over the timed repetitions."""

    median: float
    low: float
    high: float

    @property
    def spread(self) -> float:
        return (self.high - self.low) / self.median


def measure(run: Callable[[int], None], num_envs: int, seconds: float, reps: int) -> Rate:
    """Times `run(k)`, which performs k calls that each step `num_envs` environments.

    The number of calls is chosen so that a repetition takes about `seconds`,
    because the methods differ in speed by orders of magnitude.
    """
    calls = 1
    while True:
        start = time.perf_counter()
        run(calls)
        elapsed = time.perf_counter() - start
        if elapsed >= 0.2 * seconds:
            break
        calls *= 2
    calls = max(1, round(calls * seconds / elapsed))
    run(calls)  # warm-up

    rates = []
    for _ in range(reps):
        start = time.perf_counter()
        run(calls)
        rates.append(calls * num_envs / (time.perf_counter() - start))
    return Rate(statistics.median(rates), min(rates), max(rates))


def make_actions(num_envs: int) -> list[np.ndarray]:
    rng = np.random.default_rng(5)
    return list(rng.uniform(-1.0, 1.0, size=(256, num_envs, 2)).astype(np.float32))


def measure_single_env(seconds: float, reps: int) -> Rate:
    env = robotsim.RobotNavEnv()
    env.reset(seed=1)
    actions = [batch[0] for batch in make_actions(1)]

    def run(calls: int) -> None:
        for k in range(calls):
            _, _, terminated, truncated, _ = env.step(actions[k % len(actions)])
            if terminated or truncated:
                env.reset()

    return measure(run, 1, seconds, reps)


def measure_vec_env(make: Callable[[], Any], num_envs: int, seconds: float, reps: int) -> Rate:
    env = make()
    try:
        env.seed(1)
        env.reset()
        actions = make_actions(num_envs)

        def run(calls: int) -> None:
            for k in range(calls):
                env.step(actions[k % len(actions)])

        return measure(run, num_envs, seconds, reps)
    finally:
        env.close()


def measure_vec_world(num_envs: int, threads: int, seconds: float, reps: int) -> Rate:
    world = robotsim.VecWorld(robotsim.Config(), num_envs, threads)
    world.reset(1)
    actions = make_actions(num_envs)

    def run(calls: int) -> None:
        for k in range(calls):
            world.step(actions[k % len(actions)])

    return measure(run, num_envs, seconds, reps)


def python_vec_env(cls: type, num_envs: int) -> Callable[[], Any]:
    # "spawn" is the only start method on Windows; naming it keeps other
    # platforms comparable.
    kwargs = {"start_method": "spawn"} if cls is SubprocVecEnv else {}
    return lambda: make_vec_env(
        robotsim.RobotNavEnv, n_envs=num_envs, vec_env_cls=cls, vec_env_kwargs=kwargs
    )


def native_vec_env(num_envs: int, threads: int, copy_obs: bool = True) -> Callable[[], Any]:
    return lambda: VecMonitor(RobotVecEnv(num_envs, num_threads=threads, copy_obs=copy_obs))


def thread_counts(num_envs: int, hardware: int) -> list[int]:
    counts = [1]
    while counts[-1] * 2 <= min(num_envs, hardware):
        counts.append(counts[-1] * 2)
    return counts


def plot_scaling(scaling: dict[int, dict[int, Rate]], path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.0, 3.8), dpi=150, layout="constrained")
    FigureCanvasAgg(figure)
    speed_axes, efficiency_axes = figure.subplots(1, 2)

    styles = (("#1f77b4", "o"), ("#ff7f0e", "s"))
    threads: list[int] = []
    for (num_envs, rates), (color, marker) in zip(scaling.items(), styles):
        threads = list(rates)
        base = rates[1].median
        speedups = [rate.median / base for rate in rates.values()]
        style = {"color": color, "marker": marker, "linewidth": 2, "markersize": 6}
        label = f"{num_envs} environments"
        speed_axes.plot(threads, speedups, label=label, **style)
        efficiency_axes.plot(
            threads, [100 * s / t for s, t in zip(speedups, threads)], label=label, **style
        )

    ideal = {"color": "#8a8a8a", "linestyle": "--", "linewidth": 1.2, "zorder": 1}
    speed_axes.plot(threads, threads, label="ideal", **ideal)
    efficiency_axes.axhline(100, label="ideal", **ideal)

    speed_axes.set_yscale("log", base=2)
    speed_axes.set_yticks(threads, [f"{t}x" for t in threads])
    speed_axes.set_title("Speedup over one thread")
    efficiency_axes.set_ylim(0, 110)
    efficiency_axes.set_yticks(range(0, 101, 25), [f"{p}%" for p in range(0, 101, 25)])
    efficiency_axes.set_title("Parallel efficiency")
    for axes in (speed_axes, efficiency_axes):
        axes.set_xscale("log", base=2)
        axes.set_xticks(threads, [str(t) for t in threads])
        axes.minorticks_off()
        axes.set_xlabel("Threads")
        axes.grid(True, color="#e6e6e6", linewidth=0.8)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    speed_axes.legend(frameon=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=1.0, help="duration of a repetition")
    parser.add_argument("--reps", type=int, default=5, help="timed repetitions")
    parser.add_argument("--threads", type=int, default=8,
                        help="threads for the multi-threaded native environment")
    parser.add_argument("--quick", action="store_true", help="smoke test with few environments")
    parser.add_argument("--output", type=str, default="", help="write a Markdown report here")
    parser.add_argument("--plot", type=str, default="", help="write the thread scaling plot here")
    parser.add_argument("--note", type=str, default="",
                        help="measurement conditions to record, such as the power profile")
    args = parser.parse_args()

    seconds, reps = (0.05, 1) if args.quick else (args.seconds, args.reps)
    env_counts = (1, 4) if args.quick else ENV_COUNTS
    scaling_env_counts = (64,) if args.quick else SCALING_ENV_COUNTS
    hardware = os.cpu_count() or 1
    commit = git_commit()  # before the output files change the working tree

    single = "Single env, Python loop"
    dummy = "`DummyVecEnv`"
    subproc = "`SubprocVecEnv`"
    native = "Native, 1 thread"
    shared = "Native, 1 thread, shared observations"
    threaded = f"Native, up to {args.threads} threads"
    methods = [single, dummy, subproc, native, shared, threaded]

    results: dict[tuple[str, int], Rate] = {}

    def record(method: str, num_envs: int, rate: Rate) -> None:
        results[method, num_envs] = rate
        print(f"  {method}, N={num_envs}: {rate.median:,.0f} steps/s", file=sys.stderr, flush=True)

    record(single, 1, measure_single_env(seconds, reps))
    for n in env_counts:
        makers = {
            dummy: python_vec_env(DummyVecEnv, n),
            native: native_vec_env(n, 1),
            shared: native_vec_env(n, 1, copy_obs=False),
        }
        if n <= MAX_PROCESSES:
            makers[subproc] = python_vec_env(SubprocVecEnv, n)
        threads = min(n, args.threads)
        if threads > 1:
            makers[threaded] = native_vec_env(n, threads)
        for method, make in makers.items():
            record(method, n, measure_vec_env(make, n, seconds, reps))

    scaling: dict[int, dict[int, Rate]] = {}
    for n in scaling_env_counts:
        scaling[n] = {}
        for threads in thread_counts(n, hardware):
            rate = measure_vec_world(n, threads, seconds, reps)
            scaling[n][threads] = rate
            print(f"  VecWorld, N={n}, {threads} threads: {rate.median:,.0f} steps/s",
                  file=sys.stderr, flush=True)

    lines = [
        "# robotsim vectorized environment benchmark",
        "",
        f"- Build: {robotsim.build_info()}",
        f"- Python {platform.python_version()}, NumPy {np.__version__}, "
        f"Stable-Baselines3 {stable_baselines3.__version__}",
        f"- Median of {reps} runs of about {seconds:g} s each, after a warm-up; not pinned",
        "- Environment creation and process start-up are excluded; no network is evaluated",
        "",
        "## Environment steps per second",
        "",
        "| Method | " + " | ".join(f"N={n}" for n in env_counts) + " |",
        "|---|" + "---:|" * len(env_counts),
    ]
    for method in methods:
        cells = [
            f"{results[method, n].median:,.0f}" if (method, n) in results else "–"
            for n in env_counts
        ]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")

    (worst_method, worst_n), worst = max(results.items(), key=lambda item: item[1].spread)
    lines += [
        "",
        f"Largest spread between repetitions, (max - min) / median: {100 * worst.spread:.0f}% "
        f"({worst_method}, N={worst_n}).",
        "",
        "Shared observations are overwritten by the next step and are not suitable for "
        "training with Stable-Baselines3 (see D-015).",
    ]

    if (subproc, TARGET_ENVS) in results:
        by_dummy = results[dummy, TARGET_ENVS].median
        by_subproc = results[subproc, TARGET_ENVS].median
        best = results.get((threaded, TARGET_ENVS), results[native, TARGET_ENVS]).median
        lines += [
            "",
            f"| Speedup at N={TARGET_ENVS} | over `DummyVecEnv` | over `SubprocVecEnv` |",
            "|---|---:|---:|",
        ]
        for method in (native, threaded):
            if (method, TARGET_ENVS) in results:
                speed = results[method, TARGET_ENVS].median
                lines.append(f"| {method} | {speed / by_dummy:.1f}x | {speed / by_subproc:.1f}x |")
        verdict = "met" if best >= TARGET_SPEEDUP * by_subproc else "NOT met"
        lines += [
            "",
            f"Target of at least {TARGET_SPEEDUP:g}x over `SubprocVecEnv`: {verdict}. "
            "A single step is so short that the communication between processes "
            "outweighs the work they share, so the faster of the two references, "
            "usually `DummyVecEnv`, is the more meaningful comparison.",
        ]

    lines += [
        "",
        "## Thread scaling of `VecWorld.step`",
        "",
        "Called from Python, without the Stable-Baselines3 layer. "
        "Efficiency is the speedup divided by the number of threads.",
        "",
        "| Environments | Threads | Env steps/s | Speedup | Efficiency |",
        "|---:|---:|---:|---:|---:|",
    ]
    for n, rates in scaling.items():
        for threads, rate in rates.items():
            speedup = rate.median / rates[1].median
            lines.append(f"| {n} | {threads} | {rate.median:,.0f} | {speedup:.2f}x "
                         f"| {100 * speedup / threads:.0f}% |")

    if args.plot:
        plot_path = Path(args.plot)
        if not plot_path.is_absolute():
            plot_path = ROOT / plot_path
        plot_scaling(scaling, plot_path)
        lines += ["", f"![Thread scaling]({plot_path.name})"]

    lines += [
        "",
        "## Machine",
        "",
        f"- CPU: {cpu_name()} ({hardware} logical processors)",
        f"- OS: {platform.platform()}",
        *([f"- Conditions: {args.note}"] if args.note else []),
        f"- Commit: {commit}",
        f"- Date: {time.strftime('%Y-%m-%d')}",
        "",
        "Reproduce with `python scripts/benchmark.py`.",
    ]
    report = "\n".join(lines) + "\n"
    print(report)

    if args.output:
        out = Path(args.output)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8", newline="\n")
        print(f"Report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
