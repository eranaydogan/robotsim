# Reproducibility of the Phase 3 training runs

Every row is one complete training run of 2,000,000 steps, followed by an evaluation on 1,000 held-out episodes. The checksum is the beginning of the SHA-256 of the policy weights.

| Repetition | Started | Commit | Seed | Success | Collision | Timeout | Mean return | Policy weights |
|---|---|---|---:|---:|---:|---:|---:|---|
| first run | 2026-09-18 | 0f7758e (with uncommitted changes) | 0 | 89.1% | 5.7% | 5.2% | 12.4420 | `90f3c14b8594dd18` |
| first run | 2026-09-18 | 0f7758e (with uncommitted changes) | 1 | 83.3% | 9.0% | 7.7% | 11.2296 | `bd9d8529af55def6` |
| first run | 2026-09-18 | 0f7758e (with uncommitted changes) | 2 | 90.3% | 2.0% | 7.7% | 12.7270 | `ddb64436f13ee3a3` |
| rerun | 2026-10-28 | 42e2a33 | 0 | 89.1% | 5.7% | 5.2% | 12.4420 | `90f3c14b8594dd18` |
| rerun | 2026-10-28 | 42e2a33 | 1 | 83.3% | 9.0% | 7.7% | 11.2296 | `bd9d8529af55def6` |
| rerun | 2026-10-28 | 42e2a33 | 2 | 90.3% | 2.0% | 7.7% | 12.7270 | `ddb64436f13ee3a3` |
| regression check | 2026-12-24 | feb1156 | 0 | 89.1% | 5.7% | 5.2% | 12.4420 | `90f3c14b8594dd18` |
| regression check | 2026-12-24 | feb1156 | 1 | 83.3% | 9.0% | 7.7% | 11.2296 | `bd9d8529af55def6` |
| regression check | 2026-12-24 | feb1156 | 2 | 90.3% | 2.0% | 7.7% | 12.7270 | `ddb64436f13ee3a3` |

For every seed, all repetitions produced identical weights and evaluation results.

Complete run summaries: [phase3_runs.json](phase3_runs.json). Check the committed models with `python scripts/check_reproduction.py`, and new runs with `python scripts/check_reproduction.py --check runs/ppo-s`.
