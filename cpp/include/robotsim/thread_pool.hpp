#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace robotsim {

// A fixed group of threads that repeatedly runs one task in parallel.
//
// The calling thread takes part, so a pool of size T starts T - 1 workers.
// Between tasks the workers first spin for a short time and then sleep: a step
// of many small environments takes only tens of microseconds, which is about
// as long as waking a sleeping thread.
class ThreadPool {
public:
    // Throws std::invalid_argument if num_threads is zero.
    explicit ThreadPool(std::size_t num_threads);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Number of threads, including the calling one.
    std::size_t size() const { return errors_.size(); }

    // Calls task(index) once for every index in [0, size()), each on its own
    // thread, and returns when all calls have finished. If calls throw, the
    // exception of the lowest index is rethrown here.
    // Must not be called from two threads at once or from within a task.
    void run(const std::function<void(std::size_t)>& task);

private:
    void worker_loop(std::size_t index);
    void execute(std::size_t index) noexcept;
    void stop_and_join() noexcept;

    // Written by run() before generation_ is advanced, read by the workers after.
    const std::function<void(std::size_t)>* task_ = nullptr;
    bool stop_ = false;
    std::vector<std::exception_ptr> errors_;  // one slot per thread

    std::mutex mutex_;
    std::condition_variable start_cv_;
    std::condition_variable done_cv_;
    // On separate cache lines: the workers poll one while the other changes.
    alignas(64) std::atomic<std::uint64_t> generation_{0};  // advanced once per task
    alignas(64) std::atomic<std::size_t> pending_{0};       // workers still busy

    std::vector<std::thread> workers_;
};

}  // namespace robotsim
