# robotsim C++ core benchmark

- Build: robotsim | MSVC 194435225 | C++ 201703 | 64-bit | Release
- Hardware threads: 32
- Configuration: default (36 LiDAR beams, 10 obstacles + 4 walls)
- Repetitions: 5 timed runs after one warm-up, single thread
- Thread pinned: logical processor 14 (efficiency class 1)

| Benchmark                  |  Iterations |    Median /s |       Min /s |       Max /s |
|----------------------------|-------------|--------------|--------------|--------------|
| reset                      |     1000000 |      8918292 |      8490557 |      8926754 |
| step                       |     5000000 |     15393999 |     15318552 |     15420862 |
| scan_lidar                 |     1000000 |      2105358 |      2098298 |      2106610 |
| step + write_observation   |     1000000 |      1762026 |      1761600 |      1762424 |

- Episodes in step + observation workload: 26723
- Checksum of rewards and observations: 17315309.817276 (0x1.0835edd139067p+24)

## Machine

- CPU: 13th Gen Intel(R) Core(TM) i9-13900HX
- Cores / logical processors: 24 / 32
- RAM: 31.7 GB
- OS: Microsoft Windows 11 Home Single Language
- Power plan: Dengeli; power mode (AC): Best performance; AC power: Online
- Note: Vendor profile: Performance
- Commit: 26c09f7
- Date: 2026-12-24

Reproduce with `.\scripts\run_cpp_benchmark.ps1`.
