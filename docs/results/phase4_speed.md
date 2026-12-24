# robotsim vectorized environment benchmark

- Build: robotsim | MSVC 194435225 | C++ 201703 | 64-bit | Release
- Python 3.12.0, NumPy 2.5.3, Stable-Baselines3 2.9.0
- Median of 5 runs of about 1 s each, after a warm-up; not pinned
- Environment creation and process start-up are excluded; no network is evaluated

## Environment steps per second

| Method | N=1 | N=4 | N=8 | N=16 | N=64 |
|---|---:|---:|---:|---:|---:|
| Single env, Python loop | 136,231 | – | – | – | – |
| `DummyVecEnv` | 52,833 | 67,128 | 71,798 | 74,546 | 75,141 |
| `SubprocVecEnv` | 12,638 | 28,222 | 35,225 | 37,175 | – |
| Native, 1 thread | 105,667 | 264,237 | 330,810 | 374,155 | 408,611 |
| Native, 1 thread, shared observations | 110,901 | 267,801 | 333,890 | 379,653 | 412,894 |
| Native, up to 8 threads | – | 383,976 | 640,581 | 943,583 | 1,575,680 |

Largest spread between repetitions, (max - min) / median: 12% (`SubprocVecEnv`, N=1).

Shared observations are overwritten by the next step and are not suitable for training with Stable-Baselines3 (see D-015).

| Speedup at N=8 | over `DummyVecEnv` | over `SubprocVecEnv` |
|---|---:|---:|
| Native, 1 thread | 4.6x | 9.4x |
| Native, up to 8 threads | 8.9x | 18.2x |

Target of at least 5x over `SubprocVecEnv`: met. A single step is so short that the communication between processes outweighs the work they share, so the faster of the two references, usually `DummyVecEnv`, is the more meaningful comparison.

## Thread scaling of `VecWorld.step`

Called from Python, without the Stable-Baselines3 layer. Efficiency is the speedup divided by the number of threads.

| Environments | Threads | Env steps/s | Speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 64 | 1 | 462,662 | 1.00x | 100% |
| 64 | 2 | 895,481 | 1.94x | 97% |
| 64 | 4 | 1,649,898 | 3.57x | 89% |
| 64 | 8 | 2,960,396 | 6.40x | 80% |
| 64 | 16 | 3,580,247 | 7.74x | 48% |
| 64 | 32 | 4,667,880 | 10.09x | 32% |
| 256 | 1 | 444,321 | 1.00x | 100% |
| 256 | 2 | 871,453 | 1.96x | 98% |
| 256 | 4 | 1,644,672 | 3.70x | 93% |
| 256 | 8 | 3,084,027 | 6.94x | 87% |
| 256 | 16 | 3,951,493 | 8.89x | 56% |
| 256 | 32 | 6,230,041 | 14.02x | 44% |

![Thread scaling](phase4_scaling.png)

## Machine

- CPU: 13th Gen Intel(R) Core(TM) i9-13900HX (32 logical processors)
- OS: Windows-11-10.0.26300-SP0
- Conditions: Plugged in, vendor profile Performance, no other applications open
- Commit: ce79106
- Date: 2026-12-24

Reproduce with `python scripts/benchmark.py`.
