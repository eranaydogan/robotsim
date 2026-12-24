#include <doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "robotsim/config.hpp"
#include "robotsim/rng.hpp"
#include "robotsim/vec_world.hpp"
#include "robotsim/world.hpp"

using robotsim::Config;
using robotsim::Rng;
using robotsim::StepResult;
using robotsim::VecWorld;
using robotsim::World;

namespace {

// Short episodes, so that random actions produce timeouts as well as collisions.
Config short_episodes() {
    Config cfg;
    cfg.max_steps = 40;
    return cfg;
}

std::vector<std::uint64_t> make_seeds(std::size_t n) {
    std::vector<std::uint64_t> seeds(n);
    for (std::size_t i = 0; i < n; ++i) {
        seeds[i] = 1000 + 17 * i;
    }
    return seeds;
}

// Slightly beyond [-1, 1], so that clipping is exercised too.
void fill_actions(Rng& rng, std::vector<float>& actions) {
    for (float& a : actions) {
        a = static_cast<float>(rng.uniform(-1.2, 1.2));
    }
}

bool same_bits(const float* a, const float* b, std::size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("VecWorld matches independent worlds bit for bit") {
    const Config cfg = short_episodes();
    const std::size_t n = 8;
    const std::vector<std::uint64_t> seeds = make_seeds(n);

    VecWorld vec(cfg, n);
    vec.reset(seeds);

    // Reference: plain worlds, reset by hand when an episode ends.
    std::vector<World> reference;
    for (std::size_t i = 0; i < n; ++i) {
        reference.emplace_back(cfg);
        reference.back().reset(seeds[i]);
    }

    const std::size_t size = vec.observation_size();
    int mismatches = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!same_bits(vec.observations() + i * size, reference[i].observation().data(), size)) {
            ++mismatches;
        }
    }
    CHECK(mismatches == 0);

    Rng rng(7);
    std::vector<float> actions(n * VecWorld::kActionSize);
    int successes = 0;
    int collisions = 0;
    int timeouts = 0;
    for (int t = 0; t < 20000; ++t) {
        fill_actions(rng, actions);
        vec.step(actions.data());

        for (std::size_t i = 0; i < n; ++i) {
            World& world = reference[i];
            const double a0 = std::clamp(static_cast<double>(actions[2 * i]), -1.0, 1.0);
            const double a1 = std::clamp(static_cast<double>(actions[2 * i + 1]), -1.0, 1.0);
            const StepResult r = world.step((a0 + 1.0) * 0.5 * cfg.v_max, a1 * cfg.omega_max);

            bool same = vec.rewards()[i] == static_cast<float>(r.reward) &&
                        (vec.terminated()[i] != 0) == r.terminated &&
                        (vec.truncated()[i] != 0) == r.truncated &&
                        (vec.success()[i] != 0) == r.is_success &&
                        (vec.collision()[i] != 0) == r.collision;
            if (world.done()) {
                same = same && same_bits(vec.final_observations() + i * size,
                                         world.observation().data(), size);
                world.reset();
            }
            same = same &&
                   same_bits(vec.observations() + i * size, world.observation().data(), size);
            if (!same) {
                ++mismatches;
            }

            successes += r.is_success ? 1 : 0;
            collisions += r.collision ? 1 : 0;
            timeouts += r.truncated ? 1 : 0;
        }
    }
    CHECK(mismatches == 0);
    // All three ways of ending an episode must have been covered.
    CHECK(successes > 0);
    CHECK(collisions > 0);
    CHECK(timeouts > 0);
}

TEST_CASE("VecWorld environments do not influence each other") {
    const Config cfg = short_episodes();
    const std::size_t n = 5;
    const std::size_t pick = 3;
    const std::vector<std::uint64_t> seeds = make_seeds(n);

    VecWorld many(cfg, n);
    VecWorld one(cfg, 1);
    many.reset(seeds);
    one.reset(std::vector<std::uint64_t>{seeds[pick]});

    Rng rng(11);
    std::vector<float> actions(n * VecWorld::kActionSize);
    const std::size_t size = many.observation_size();
    int mismatches = 0;
    for (int t = 0; t < 2000; ++t) {
        fill_actions(rng, actions);
        many.step(actions.data());
        one.step(actions.data() + pick * VecWorld::kActionSize);
        if (!same_bits(many.observations() + pick * size, one.observations(), size) ||
            many.rewards()[pick] != one.rewards()[0]) {
            ++mismatches;
        }
    }
    CHECK(mismatches == 0);
}

TEST_CASE("VecWorld results do not depend on the number of threads") {
    const Config cfg = short_episodes();
    // Not divisible by any of the thread counts, so the blocks differ in size.
    const std::size_t n = 13;
    const std::vector<std::uint64_t> seeds = make_seeds(n);

    for (const std::size_t threads : {std::size_t{2}, std::size_t{3}, std::size_t{8}}) {
        CAPTURE(threads);
        VecWorld single(cfg, n, 1);
        VecWorld parallel(cfg, n, threads);
        CHECK(parallel.num_threads() == threads);
        single.reset(seeds);
        parallel.reset(seeds);

        Rng rng(23);
        std::vector<float> actions(n * VecWorld::kActionSize);
        const std::size_t obs_values = n * single.observation_size();
        int mismatches = 0;
        for (int t = 0; t < 3000; ++t) {
            fill_actions(rng, actions);
            single.step(actions.data());
            parallel.step(actions.data());
            const bool same =
                same_bits(single.observations(), parallel.observations(), obs_values) &&
                same_bits(single.final_observations(), parallel.final_observations(),
                          obs_values) &&
                same_bits(single.rewards(), parallel.rewards(), n) &&
                std::memcmp(single.terminated(), parallel.terminated(), n) == 0 &&
                std::memcmp(single.truncated(), parallel.truncated(), n) == 0 &&
                std::memcmp(single.success(), parallel.success(), n) == 0 &&
                std::memcmp(single.collision(), parallel.collision(), n) == 0;
            if (!same) {
                ++mismatches;
            }
        }
        CHECK(mismatches == 0);
    }
}

TEST_CASE("VecWorld uses at most one thread per environment") {
    CHECK(VecWorld(Config{}, 3, 8).num_threads() == 3u);
    CHECK(VecWorld(Config{}, 3).num_threads() == 1u);
}

TEST_CASE("VecWorld base seed") {
    const Config cfg;
    const std::size_t n = 4;
    VecWorld a(cfg, n);
    VecWorld b(cfg, n);
    const std::size_t size = a.observation_size();

    a.reset(5);
    b.reset(5);
    CHECK(same_bits(a.observations(), b.observations(), n * size));

    // Neighbouring base seeds must not share any environment.
    b.reset(6);
    int shared = 0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (same_bits(a.observations() + i * size, b.observations() + j * size, size)) {
                ++shared;
            }
        }
    }
    CHECK(shared == 0);
}

TEST_CASE("VecWorld reset without a seed continues the random streams") {
    const Config cfg;
    const std::size_t n = 3;
    const std::vector<std::uint64_t> seeds = make_seeds(n);
    VecWorld vec(cfg, n);
    vec.reset(seeds);
    vec.step(std::vector<float>(n * VecWorld::kActionSize, 0.5f).data());
    vec.reset();

    const std::size_t size = vec.observation_size();
    for (std::size_t i = 0; i < n; ++i) {
        CAPTURE(i);
        World world(cfg);
        world.reset(seeds[i]);
        world.reset();
        CHECK(same_bits(vec.observations() + i * size, world.observation().data(), size));
        CHECK(vec.world(i).step_count() == 0);
        CHECK(vec.rewards()[i] == 0.0f);
    }
}

TEST_CASE("VecWorld rejects bad input without stepping") {
    const Config cfg;
    const std::size_t n = 3;
    CHECK_THROWS_AS(VecWorld(cfg, 0), std::invalid_argument);
    CHECK_THROWS_AS(VecWorld(cfg, n, 0), std::invalid_argument);

    VecWorld vec(cfg, n);
    CHECK_THROWS_AS(vec.reset(make_seeds(n + 1)), std::invalid_argument);

    // The bad value belongs to the last environment; the first ones must not
    // have moved either.
    std::vector<float> actions(n * VecWorld::kActionSize, 0.5f);
    actions.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS(vec.step(actions.data()), std::invalid_argument);
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(vec.world(i).step_count() == 0);
    }
}

TEST_CASE("VecWorld buffers keep their address") {
    const std::size_t n = 4;
    VecWorld vec(Config{}, n);
    const float* obs = vec.observations();
    const float* rewards = vec.rewards();

    const std::vector<float> actions(n * VecWorld::kActionSize, 0.3f);
    for (int t = 0; t < 200; ++t) {
        vec.step(actions.data());
    }
    vec.reset(1);
    CHECK(vec.observations() == obs);
    CHECK(vec.rewards() == rewards);
}