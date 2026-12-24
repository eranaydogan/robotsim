// Thread scaling benchmark for VecWorld.
//
// Usage: robotsim_bench_vec [--quick] [--reps N]
//   --quick   run 20x fewer steps (smoke test for CI)
//   --reps N  number of timed repetitions per configuration (default 5)
//
// Every thread count runs the same seeded workload. The rewards are summed and
// compared across thread counts; a difference is an error, because it would mean
// that the threads changed the simulation. Threads are not pinned.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "robotsim/build_info.hpp"
#include "robotsim/config.hpp"
#include "robotsim/rng.hpp"
#include "robotsim/vec_world.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using robotsim::VecWorld;

// Runs the workload from a fixed seed and returns the sum of all rewards.
double run_workload(VecWorld& vec, const std::vector<std::vector<float>>& batches,
                    std::size_t steps) {
    vec.reset(1);
    double sum = 0.0;
    for (std::size_t t = 0; t < steps; ++t) {
        vec.step(batches[t % batches.size()].data());
        for (std::size_t i = 0; i < vec.num_envs(); ++i) {
            sum += static_cast<double>(vec.rewards()[i]);
        }
    }
    return sum;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    int reps = 5;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = std::max(1, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "usage: robotsim_bench_vec [--quick] [--reps N]\n");
            return 2;
        }
    }
    const std::size_t env_steps = quick ? 25000 : 500000;
    const std::size_t hardware = std::max(1u, std::thread::hardware_concurrency());

    std::printf("# robotsim VecWorld thread scaling\n\n");
    std::printf("- Build: %s\n", robotsim::build_info().c_str());
    std::printf("- Hardware threads: %zu\n", hardware);
    std::printf("- %zu environment steps per run, median of %d runs after one warm-up\n",
                env_steps, reps);

    bool consistent = true;
    for (const std::size_t num_envs : {std::size_t{8}, std::size_t{64}, std::size_t{256}}) {
        std::printf("\n## %zu environments\n\n", num_envs);
        std::printf("| Threads | Env steps/s |     Min /s |     Max /s | Speedup | Efficiency |\n");
        std::printf("|---------|-------------|------------|------------|---------|------------|\n");

        robotsim::Rng rng(5);
        std::vector<std::vector<float>> batches(64);
        for (std::vector<float>& batch : batches) {
            batch.resize(num_envs * VecWorld::kActionSize);
            for (float& a : batch) {
                a = static_cast<float>(rng.uniform(-1.0, 1.0));
            }
        }
        const std::size_t steps = env_steps / num_envs;

        double base_rate = 0.0;
        double base_sum = 0.0;
        for (std::size_t threads = 1; threads <= std::min(hardware, num_envs); threads *= 2) {
            VecWorld vec(robotsim::Config{}, num_envs, threads);
            const double sum = run_workload(vec, batches, steps);
            std::vector<double> rates;
            for (int r = 0; r < reps; ++r) {
                const auto start = Clock::now();
                consistent = run_workload(vec, batches, steps) == sum && consistent;
                const std::chrono::duration<double> elapsed = Clock::now() - start;
                rates.push_back(static_cast<double>(steps * num_envs) / elapsed.count());
            }
            std::sort(rates.begin(), rates.end());
            const double median = rates[rates.size() / 2];
            if (threads == 1) {
                base_rate = median;
                base_sum = sum;
            }
            consistent = consistent && sum == base_sum;
            const double speedup = median / base_rate;
            std::printf("| %7zu | %11.0f | %10.0f | %10.0f | %6.2fx | %9.0f%% |\n", threads, median,
                        rates.front(), rates.back(), speedup,
                        100.0 * speedup / static_cast<double>(threads));
            std::fflush(stdout);
        }
    }

    std::printf("\n- Results identical for all thread counts: %s\n", consistent ? "yes" : "NO");
    return consistent ? 0 : 1;
}
