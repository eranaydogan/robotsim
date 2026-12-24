#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "robotsim/config.hpp"
#include "robotsim/thread_pool.hpp"
#include "robotsim/world.hpp"

namespace robotsim {

// N independent environments stepped by a single call.
//
// Results are written into buffers that are allocated once and keep their
// address for the lifetime of the object. Every call to step() or reset()
// overwrites them.
//
// Finished environments are reset within the same step. In that case the
// observation row already belongs to the new episode, and the last observation
// of the finished episode is stored in the final observation row.
//
// The environments are divided into contiguous blocks, one per thread. They
// share no mutable state, so the results do not depend on the thread count.
class VecWorld {
public:
    // Number of action values per environment.
    static constexpr std::size_t kActionSize = 2;

    // Uses at most one thread per environment, including the calling one.
    // Throws std::invalid_argument if num_envs or num_threads is zero or cfg is
    // invalid.
    VecWorld(const Config& cfg, std::size_t num_envs, std::size_t num_threads = 1);

    // The buffers are exposed by address, so the object must not be copied.
    VecWorld(const VecWorld&) = delete;
    VecWorld& operator=(const VecWorld&) = delete;

    // Starts a new episode in every environment. Environment i is seeded with
    // seeds[i]; throws std::invalid_argument if the number of seeds is wrong.
    void reset(const std::vector<std::uint64_t>& seeds);

    // Same, with one seed per environment derived from a single base seed.
    void reset(std::uint64_t base_seed);

    // Same, but every environment continues its own random stream.
    void reset();

    // Advances every environment by one time step. `actions` holds
    // num_envs() x kActionSize values in [-1, 1], row by row:
    //   actions[2 * i]      linear velocity, mapped to [0, v_max]
    //   actions[2 * i + 1]  angular velocity, mapped to [-omega_max, omega_max]
    // Values outside [-1, 1] are clipped. Throws std::invalid_argument if any
    // value is not finite; no environment has been advanced in that case.
    void step(const float* actions);

    std::size_t num_envs() const { return worlds_.size(); }
    std::size_t num_threads() const { return pool_.size(); }
    std::size_t observation_size() const { return obs_size_; }
    const World& world(std::size_t i) const { return worlds_.at(i); }

    // num_envs() x observation_size() values, row by row.
    const float* observations() const { return obs_.data(); }
    // Row i is only meaningful if environment i finished in the last step.
    const float* final_observations() const { return final_obs_.data(); }

    // num_envs() values each, describing the last step. Flags are 0 or 1.
    const float* rewards() const { return rewards_.data(); }
    const std::uint8_t* terminated() const { return terminated_.data(); }
    const std::uint8_t* truncated() const { return truncated_.data(); }
    const std::uint8_t* success() const { return success_.data(); }
    const std::uint8_t* collision() const { return collision_.data(); }

private:
    // Writes the first observation of every environment and clears the results
    // of the last step.
    void begin_episodes();

    // Steps environments [begin, end). Touches only their worlds and rows.
    void step_range(const float* actions, std::size_t begin, std::size_t end);

    std::vector<World> worlds_;
    std::size_t obs_size_ = 0;
    std::vector<float> obs_;
    std::vector<float> final_obs_;
    std::vector<float> rewards_;
    std::vector<std::uint8_t> terminated_;
    std::vector<std::uint8_t> truncated_;
    std::vector<std::uint8_t> success_;
    std::vector<std::uint8_t> collision_;

    // Declared last: destroyed first, before anything its threads may touch.
    ThreadPool pool_;
};

}  // namespace robotsim