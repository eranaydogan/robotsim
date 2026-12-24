# robotsim training time by environment type

- PPO, 2,000,000 steps per run, 8 environments, same hyperparameters for all runs
- Mean ± standard deviation over seeds

## Time

| Environment | Seeds | Total | Stepping environments | Monitoring | Policy and learning | Steps/s |
|---|---:|---:|---:|---:|---:|---:|
| `DummyVecEnv` | 3 | 165 s ± 1 | 35 s ± 0 | 18 s ± 0 | 112 s ± 1 | 12,138 |
| Native, 1 thread | 3 | 134 s ± 1 | 9 s ± 0 | 18 s ± 2 | 107 s ± 0 | 14,972 |
| Native, 8 threads | 1 | 161 s | 25 s | 17 s | 118 s | 12,457 |

Monitoring is the periodic evaluation on a single environment, which is the same for all runs.

## Evaluation

| Environment | Success | Collision | Timeout |
|---|---:|---:|---:|
| `DummyVecEnv` | 87.6% ± 3.7% | 5.6% ± 3.5% | 6.9% ± 1.4% |
| Native, 1 thread | 87.4% ± 1.0% | 5.8% ± 1.2% | 6.8% ± 0.3% |
| Native, 8 threads | 86.3% | 7.0% | 6.7% |

`DummyVecEnv` and the native environment produce different episodes for the same seed, so their results are comparable on average but not run by run.

## Machine

- CPU: 13th Gen Intel(R) Core(TM) i9-13900HX
- OS: Windows-11-10.0.26300-SP0
- Build: robotsim | MSVC 194435225 | C++ 201703 | 64-bit | Release
- Python 3.12.0, torch 2.14.0+cpu
- Conditions: Plugged in, vendor profile Performance, no other applications open
- Commit: feb1156
- Date: 2026-12-24
- Runs: p4-dummy-s0, p4-dummy-s1, p4-dummy-s2, p4-native-s0, p4-native-s1, p4-native-s2, p4-native8t-s0
