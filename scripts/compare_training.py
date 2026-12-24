"""Compares training time and results between vectorized environments.

Reads ``runs/<name>/summary.json`` of runs made with ``scripts/train.py`` and
groups them by environment type and thread count.

Example:
    python scripts/compare_training.py --output docs/results/phase4_training.md \
        --runs p4-dummy-s0 p4-dummy-s1 p4-native-s0 p4-native-s1
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

from benchmark_env import cpu_name
from collect_results import ROOT, load_run, mean_std


def group_name(run_args: dict) -> str:
    if run_args["vec_env"] == "dummy":
        return "`DummyVecEnv`"
    threads = run_args["env_threads"]
    return f"Native, {threads} thread{'s' if threads > 1 else ''}"


def seconds(values: list[float]) -> str:
    text = f"{statistics.mean(values):.0f} s"
    if len(values) > 1:
        text += f" ± {statistics.stdev(values):.0f}"
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="run names under runs/")
    parser.add_argument("--note", type=str, default="", help="measurement conditions to record")
    parser.add_argument("--output", type=str, default="", help="write a Markdown report here")
    args = parser.parse_args()

    groups: dict[str, list[dict]] = {}
    for name in args.runs:
        summary = load_run(name)
        if "env_seconds" not in summary:
            raise SystemExit(f"run {name} has no time accounting; train it again")
        groups.setdefault(group_name(summary["args"]), []).append(summary)

    # Everything except the environment and the seed has to be equal.
    ignored = {"name", "seed", "vec_env", "env_threads"}
    settings = [
        {key: value for key, value in summary["args"].items() if key not in ignored}
        for group in groups.values() for summary in group
    ]
    if any(other != settings[0] for other in settings):
        raise SystemExit("the runs were trained with different settings")

    first = next(iter(groups.values()))[0]
    commits = sorted({s["commit"] for group in groups.values() for s in group})
    lines = [
        "# robotsim training time by environment type",
        "",
        f"- PPO, {settings[0]['timesteps']:,} steps per run, {settings[0]['envs']} environments, "
        "same hyperparameters for all runs",
        "- Mean ± standard deviation over seeds",
        "",
        "## Time",
        "",
        "| Environment | Seeds | Total | Stepping environments | Monitoring | Policy and learning "
        "| Steps/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in groups.items():
        total = [s["train_seconds"] for s in group]
        env = [s["env_seconds"] for s in group]
        monitoring = [s["monitoring_seconds"] for s in group]
        rest = [t - e - m for t, e, m in zip(total, env, monitoring)]
        rate = statistics.mean(s["steps_per_second"] for s in group)
        lines.append(f"| {name} | {len(group)} | {seconds(total)} | {seconds(env)} | "
                     f"{seconds(monitoring)} | {seconds(rest)} | {rate:,.0f} |")

    lines += [
        "",
        "Monitoring is the periodic evaluation on a single environment, which is the same for "
        "all runs.",
        "",
        "## Evaluation",
        "",
        "| Environment | Success | Collision | Timeout |",
        "|---|---:|---:|---:|",
    ]
    for name, group in groups.items():
        cells = [
            mean_std([s["final"][key] for s in group])
            for key in ("success_rate", "collision_rate", "timeout_rate")
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "`DummyVecEnv` and the native environment produce different episodes for the same seed, "
        "so their results are comparable on average but not run by run.",
        "",
        "## Machine",
        "",
        f"- CPU: {cpu_name()}",
        f"- OS: {first['platform']}",
        f"- Build: {first['build_info']}",
        f"- Python {first['python']}, torch {first['versions']['torch']}",
        *([f"- Conditions: {args.note}"] if args.note else []),
        f"- Commit: {', '.join(commits)}",
        f"- Date: {time.strftime('%Y-%m-%d')}",
        f"- Runs: {', '.join(args.runs)}",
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
