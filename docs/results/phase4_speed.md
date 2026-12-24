# robotsim vectorized environment benchmark

- Build: robotsim | MSVC 194435225 | C++ 201703 | 64-bit | Release
- Python 3.12.0, NumPy 2.5.3, Stable-Baselines3 2.9.0
- Median of 5 runs of about 1 s each, after a warm-up; not pinned
- Environment creation and process start-up are excluded; no network is evaluated

## Environment steps per second

| Method | N=1 | N=4 | N=8 | N=16 | N=64 |
|---|---:|---:|---:|---:|---:|
| Single env, Python loop | 169,132 | – | – | – | – |
| `DummyVecEnv` | 56,776 | 75,840 | 80,693 | 84,993 | 88,570 |
| `SubprocVecEnv` | 12,961 | 30,719 | 35,258 | 36,668 | – |
| Native, 1 thread | 126,754 | 424,204 | 637,920 | 863,129 | 1,203,092 |
| Native, 1 thread, shared observations | 131,171 | 430,322 | 651,865 | 878,567 | 1,219,839 |
| Native, up to 8 threads | – | 457,811 | 753,831 | 1,245,314 | 2,459,758 |

Largest spread between repetitions, (max - min) / median: 16% (`SubprocVecEnv`, N=4).

Shared observations are overwritten by the next step and are not suitable for training with Stable-Baselines3 (see D-015).

| Speedup at N=8 | over `DummyVecEnv` | over `SubprocVecEnv` |
|---|---:|---:|
| Native, 1 thread | 7.9x | 18.1x |
| Native, up to 8 threads | 9.3x | 21.4x |

Target of at least 5x over `SubprocVecEnv`: met. A single step is so short that the communication between processes outweighs the work they share, so the faster of the two references, usually `DummyVecEnv`, is the more meaningful comparison.

## Thread scaling of `VecWorld.step`

Called from Python, without the Stable-Baselines3 layer. Efficiency is the speedup divided by the number of threads.

| Environments | Threads | Env steps/s | Speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 64 | 1 | 1,762,323 | 1.00x | 100% |
| 64 | 2 | 3,245,297 | 1.84x | 92% |
| 64 | 4 | 5,561,197 | 3.16x | 79% |
| 64 | 8 | 8,975,598 | 5.09x | 64% |
| 64 | 16 | 8,611,884 | 4.89x | 31% |
| 64 | 32 | 9,763,483 | 5.54x | 17% |
| 256 | 1 | 1,752,533 | 1.00x | 100% |
| 256 | 2 | 3,425,032 | 1.95x | 98% |
| 256 | 4 | 6,324,530 | 3.61x | 90% |
| 256 | 8 | 10,971,326 | 6.26x | 78% |
| 256 | 16 | 11,637,853 | 6.64x | 42% |
| 256 | 32 | 15,657,229 | 8.93x | 28% |

![Thread scaling](phase4_scaling.png)

## Machine

- CPU: 13th Gen Intel(R) Core(TM) i9-13900HX (32 logical processors)
- OS: Windows-11-10.0.26300-SP0
- Conditions: Plugged in, vendor profile Performance, no other applications open
- Commit: 26c09f7
- Date: 2026-12-24

Reproduce with `python scripts/benchmark.py`.
