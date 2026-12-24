"""Checks that the Phase 3 training runs are reproducible bit for bit.

Without arguments, the committed models are compared with the recorded
checksums. New runs of ``scripts/train.py`` are compared with the record by
giving the path of the runs without the seed number:

    python scripts/check_reproduction.py --check runs/ppo-s

The record itself was written from several repetitions of the experiment:

    python scripts/check_reproduction.py --record \
        "first run=runs/ppo-s" "rerun=../robotsim-phase3-results/runs/ppo-s"

It consists of ``docs/results/phase3_runs.json``, which holds the complete
summary of every run, and ``docs/results/phase3_reproduction.md``. The exit code
is 0 only if everything matches. The checksum covers the policy weights as
stored by torch, so it is expected to match only with the pinned versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "docs" / "results" / "phase3_runs.json"
REPORT = ROOT / "docs" / "results" / "phase3_reproduction.md"
SEEDS = (0, 1, 2)


def policy_sha256(model_path: Path) -> str:
    """Checksum of the policy weights; the archive around them contains timestamps."""
    with zipfile.ZipFile(model_path) as archive:
        return hashlib.sha256(archive.read("policy.pth")).hexdigest()


def load_run(prefix: str, seed: int) -> dict:
    directory = Path(f"{prefix}{seed}")
    if not directory.is_absolute():
        directory = ROOT / directory
    summary_path = directory / "summary.json"
    model_path = directory / "final_model.zip"
    for path in (summary_path, model_path):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["args"]["seed"] != seed:
        raise SystemExit(f"{directory} was trained with seed {summary['args']['seed']}")
    return {"seed": seed, "policy_sha256": policy_sha256(model_path), "summary": summary}


def same_result(a: dict, b: dict) -> bool:
    return (
        a["policy_sha256"] == b["policy_sha256"]
        and a["summary"]["final"] == b["summary"]["final"]
    )


def read_reference() -> list[dict]:
    """The runs of the first recorded repetition."""
    if not RECORD.exists():
        raise SystemExit(f"missing {RECORD}")
    return json.loads(RECORD.read_text(encoding="utf-8"))["repetitions"][0]["runs"]


def record(specs: list[str]) -> bool:
    repetitions = []
    for spec in specs:
        label, separator, prefix = spec.partition("=")
        if not separator:
            raise SystemExit(f"expected LABEL=PATH, got {spec!r}")
        repetitions.append({"label": label, "runs": [load_run(prefix, s) for s in SEEDS]})

    reference = repetitions[0]["runs"]
    identical = all(
        same_result(run, expected)
        for repetition in repetitions
        for run, expected in zip(repetition["runs"], reference)
    )

    lines = [
        "# Reproducibility of the Phase 3 training runs",
        "",
        "Every row is one complete training run of 2,000,000 steps, followed by an evaluation "
        "on 1,000 held-out episodes. The checksum is the beginning of the SHA-256 of the policy "
        "weights.",
        "",
        "| Repetition | Started | Commit | Seed | Success | Collision | Timeout | Mean return "
        "| Policy weights |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for repetition in repetitions:
        for run in repetition["runs"]:
            summary, final = run["summary"], run["summary"]["final"]
            lines.append(
                f"| {repetition['label']} | {summary['started'][:10]} | {summary['commit']} | "
                f"{run['seed']} | {final['success_rate']:.1%} | {final['collision_rate']:.1%} | "
                f"{final['timeout_rate']:.1%} | {final['mean_return']:.4f} | "
                f"`{run['policy_sha256'][:16]}` |"
            )
    verdict = (
        "For every seed, all repetitions produced identical weights and evaluation results."
        if identical
        else "**The repetitions differ.**"
    )
    lines += [
        "",
        verdict,
        "",
        "Complete run summaries: [phase3_runs.json](phase3_runs.json). "
        "Check the committed models with `python scripts/check_reproduction.py`, and new runs "
        "with `python scripts/check_reproduction.py --check runs/ppo-s`.",
    ]

    RECORD.write_text(json.dumps({"repetitions": repetitions}, indent=2) + "\n",
                      encoding="utf-8", newline="\n")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return identical


def check_runs(prefix: str) -> bool:
    ok = True
    for expected in read_reference():
        run = load_run(prefix, expected["seed"])
        weights = run["policy_sha256"] == expected["policy_sha256"]
        results = run["summary"]["final"] == expected["summary"]["final"]
        print(f"seed {expected['seed']}: weights {'identical' if weights else 'DIFFERENT'}, "
              f"evaluation {'identical' if results else 'DIFFERENT'}")
        ok = ok and weights and results
    return ok


def check_models() -> bool:
    ok = True
    for expected in read_reference():
        path = ROOT / "models" / f"ppo-s{expected['seed']}.zip"
        matches = path.exists() and policy_sha256(path) == expected["policy_sha256"]
        print(f"models/{path.name}: {'matches the record' if matches else 'DOES NOT MATCH'}")
        ok = ok and matches
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", metavar="PATH", help="compare new runs with the record")
    group.add_argument("--record", nargs="+", metavar="LABEL=PATH", help="write the record")
    args = parser.parse_args()

    if args.record:
        ok = record(args.record)
    elif args.check:
        ok = check_runs(args.check)
    else:
        ok = check_models()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
