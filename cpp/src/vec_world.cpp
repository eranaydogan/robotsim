#include "robotsim/vec_world.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "robotsim/rng.hpp"

namespace robotsim {

VecWorld::VecWorld(const Config& cfg, std::size_t num_envs, std::size_t num_threads)
    : pool_(std::min(num_threads, std::max<std::size_t>(num_envs, 1))) {
    if (num_envs == 0) {
        throw std::invalid_argument("robotsim::VecWorld: num_envs must be positive");
    }
    worlds_.reserve(num_envs);
    for (std::size_t i = 0; i < num_envs; ++i) {
        worlds_.emplace_back(cfg);
    }
    obs_size_ = static_cast<std::size_t>(worlds_.front().observation_size());

    obs_.resize(num_envs * obs_size_);
    final_obs_.resize(num_envs * obs_size_);
    rewards_.resize(num_envs);
    terminated_.resize(num_envs);
    truncated_.resize(num_envs);
    success_.resize(num_envs);
    collision_.resize(num_envs);

    reset(0);
}

void VecWorld::reset(const std::vector<std::uint64_t>& seeds) {
    if (seeds.size() != worlds_.size()) {
        throw std::invalid_argument("robotsim::VecWorld::reset: expected one seed per environment");
    }
    for (std::size_t i = 0; i < worlds_.size(); ++i) {
        worlds_[i].reset(seeds[i]);
    }
    begin_episodes();
}

void VecWorld::reset() {
    for (World& world : worlds_) {
        world.reset();
    }
    begin_episodes();
}

void VecWorld::begin_episodes() {
    for (std::size_t i = 0; i < worlds_.size(); ++i) {
        worlds_[i].write_observation(obs_.data() + i * obs_size_);
    }
    std::fill(final_obs_.begin(), final_obs_.end(), 0.0f);
    std::fill(rewards_.begin(), rewards_.end(), 0.0f);
    std::fill(terminated_.begin(), terminated_.end(), std::uint8_t{0});
    std::fill(truncated_.begin(), truncated_.end(), std::uint8_t{0});
    std::fill(success_.begin(), success_.end(), std::uint8_t{0});
    std::fill(collision_.begin(), collision_.end(), std::uint8_t{0});
}

void VecWorld::reset(std::uint64_t base_seed) {
    // Using base_seed + i would make runs with neighbouring base seeds share
    // all but one of their environments, so the seeds are hashed instead.
    std::vector<std::uint64_t> seeds(worlds_.size());
    std::uint64_t state = base_seed;
    for (std::uint64_t& seed : seeds) {
        seed = splitmix64(state);
    }
    reset(seeds);
}

void VecWorld::step(const float* actions) {
    // Checked up front so that a bad value cannot leave the batch half stepped.
    const std::size_t count = worlds_.size() * kActionSize;
    for (std::size_t k = 0; k < count; ++k) {
        if (!std::isfinite(actions[k])) {
            throw std::invalid_argument("robotsim::VecWorld::step: actions must be finite");
        }
    }

    const std::size_t n = worlds_.size();
    const std::size_t threads = pool_.size();
    if (threads == 1) {
        step_range(actions, 0, n);
        return;
    }
    pool_.run([this, actions, n, threads](std::size_t index) {
        step_range(actions, n * index / threads, n * (index + 1) / threads);
    });
}

void VecWorld::step_range(const float* actions, std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
        World& world = worlds_[i];
        const Config& cfg = world.config();

        // Same arithmetic as RobotNavEnv.step, so both give identical results.
        const double a0 = std::clamp(static_cast<double>(actions[i * kActionSize]), -1.0, 1.0);
        const double a1 = std::clamp(static_cast<double>(actions[i * kActionSize + 1]), -1.0, 1.0);
        const StepResult result = world.step((a0 + 1.0) * 0.5 * cfg.v_max, a1 * cfg.omega_max);

        rewards_[i] = static_cast<float>(result.reward);
        terminated_[i] = static_cast<std::uint8_t>(result.terminated);
        truncated_[i] = static_cast<std::uint8_t>(result.truncated);
        success_[i] = static_cast<std::uint8_t>(result.is_success);
        collision_[i] = static_cast<std::uint8_t>(result.collision);

        if (world.done()) {
            world.write_observation(final_obs_.data() + i * obs_size_);
            world.reset();
        }
        world.write_observation(obs_.data() + i * obs_size_);
    }
}

}  // namespace robotsim