#include <doctest.h>

#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "robotsim/thread_pool.hpp"

using robotsim::ThreadPool;

TEST_CASE("ThreadPool runs every index exactly once per call") {
    for (const std::size_t threads : {std::size_t{1}, std::size_t{2}, std::size_t{7}}) {
        CAPTURE(threads);
        ThreadPool pool(threads);
        REQUIRE(pool.size() == threads);

        // Plain integers: each index writes only its own element, and run()
        // must make those writes visible to the caller.
        std::vector<int> counts(threads, 0);
        int wrong = 0;
        for (int i = 1; i <= 5000; ++i) {
            pool.run([&counts](std::size_t index) { ++counts[index]; });
            for (const int count : counts) {
                if (count != i) {
                    ++wrong;
                }
            }
        }
        CHECK(wrong == 0);
    }
}

TEST_CASE("ThreadPool wakes workers that have gone to sleep") {
    ThreadPool pool(4);
    std::vector<int> counts(4, 0);
    for (int i = 0; i < 20; ++i) {
        // Much longer than the workers spin.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        pool.run([&counts](std::size_t index) { ++counts[index]; });
    }
    for (const int count : counts) {
        CHECK(count == 20);
    }
}

TEST_CASE("ThreadPool waits for slow workers") {
    ThreadPool pool(3);
    std::vector<int> finished(3, 0);
    pool.run([&finished](std::size_t index) {
        if (index != 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        finished[index] = 1;
    });
    for (const int flag : finished) {
        CHECK(flag == 1);
    }
}

TEST_CASE("ThreadPool passes exceptions to the caller and stays usable") {
    ThreadPool pool(4);
    std::vector<int> counts(4, 0);
    std::string message;
    try {
        pool.run([&counts](std::size_t index) {
            ++counts[index];
            if (index >= 2) {
                throw std::runtime_error("task " + std::to_string(index));
            }
        });
    } catch (const std::runtime_error& error) {
        message = error.what();
    }
    CHECK(message == "task 2");

    // An exception on the calling thread must not leave workers running.
    CHECK_THROWS_AS(pool.run([](std::size_t index) {
        if (index == 0) {
            throw std::logic_error("caller");
        }
    }),
                    std::logic_error);

    pool.run([&counts](std::size_t index) { ++counts[index]; });
    for (const int count : counts) {
        CHECK(count == 2);
    }
}

TEST_CASE("ThreadPool can be destroyed at any time") {
    CHECK_THROWS_AS(ThreadPool(0), std::invalid_argument);
    for (int i = 0; i < 200; ++i) {
        ThreadPool pool(4);
        if (i % 2 == 0) {
            pool.run([](std::size_t) {});
        }
    }
}
