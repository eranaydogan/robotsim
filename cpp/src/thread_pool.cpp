#include "robotsim/thread_pool.hpp"

#include <chrono>
#include <stdexcept>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace robotsim {

namespace {

// How long a waiting thread polls before it goes to sleep.
constexpr std::chrono::microseconds kSpinTime{50};

void cpu_relax() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// Polls until ready() returns true or kSpinTime has passed. Returns ready().
template <typename Ready>
bool spin_until(const Ready& ready) {
    const auto deadline = std::chrono::steady_clock::now() + kSpinTime;
    do {
        for (int i = 0; i < 32; ++i) {
            if (ready()) {
                return true;
            }
            cpu_relax();
        }
    } while (std::chrono::steady_clock::now() < deadline);
    return ready();
}

}  // namespace

ThreadPool::ThreadPool(std::size_t num_threads) {
    if (num_threads == 0) {
        throw std::invalid_argument("robotsim::ThreadPool: num_threads must be positive");
    }
    errors_.resize(num_threads);
    workers_.reserve(num_threads - 1);
    try {
        for (std::size_t index = 1; index < num_threads; ++index) {
            workers_.emplace_back(&ThreadPool::worker_loop, this, index);
        }
    } catch (...) {
        // The system refused a thread; the ones already running must be joined.
        stop_and_join();
        throw;
    }
}

ThreadPool::~ThreadPool() {
    stop_and_join();
}

void ThreadPool::stop_and_join() noexcept {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        generation_.fetch_add(1, std::memory_order_release);
    }
    start_cv_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

void ThreadPool::run(const std::function<void(std::size_t)>& task) {
    for (std::exception_ptr& error : errors_) {
        error = nullptr;
    }
    task_ = &task;
    pending_.store(workers_.size(), std::memory_order_relaxed);
    {
        // The lock closes the gap between a worker deciding to sleep and
        // actually sleeping; without it the notification could be lost.
        const std::lock_guard<std::mutex> lock(mutex_);
        generation_.fetch_add(1, std::memory_order_release);
    }
    start_cv_.notify_all();

    execute(0);

    const auto finished = [this] { return pending_.load(std::memory_order_acquire) == 0; };
    if (!spin_until(finished)) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, finished);
    }
    task_ = nullptr;

    for (const std::exception_ptr& error : errors_) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

void ThreadPool::execute(std::size_t index) noexcept {
    try {
        (*task_)(index);
    } catch (...) {
        errors_[index] = std::current_exception();
    }
}

void ThreadPool::worker_loop(std::size_t index) {
    std::uint64_t seen = 0;
    while (true) {
        const auto started = [this, seen] {
            return generation_.load(std::memory_order_acquire) != seen;
        };
        if (!spin_until(started)) {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, started);
        }
        // run() waits for every worker, so exactly one task has been added.
        ++seen;
        if (stop_) {
            return;
        }

        execute(index);

        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const std::lock_guard<std::mutex> lock(mutex_);
            done_cv_.notify_one();
        }
    }
}

}  // namespace robotsim
