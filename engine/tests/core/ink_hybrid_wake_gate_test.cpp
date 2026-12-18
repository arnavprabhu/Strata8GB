// engine/tests/core/ink_hybrid_wake_gate_test.cpp
// CPU-only stress and regression test for strata::inkling2::HybridWakeGate and
// strata::inkling2::hip::HybridCpuExpertPool (>64 threads + spin-to-sleep transitions).
// MIT License - Copyright (c) 2026 Strata contributors.

#define STRATA_INK_HIP_CPU_POOL_ONLY 1
#include "strata/inkling2/hybrid_wake_gate.hpp"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/quant/sk_codecs.hpp"
#include "hip/ink_hip_hybrid.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            ++g_failed;                                                                         \
        }                                                                                       \
    } while (0)

// Bounded watchdog for waiting on an atomic counter to reach target.
bool wait_until_count(const std::atomic<int>& counter, int target, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (counter.load(std::memory_order_acquire) < target) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

void test_wake_gate_spin_to_sleep_stress() {
    constexpr int kWorkers = 8;
    constexpr int kCycles = 4000;
    constexpr auto kWatchdog = std::chrono::seconds(15);

    strata::inkling2::HybridWakeGate gate;
    gate.reset();

    uint64_t payload = 0;
    std::atomic<int> done{0};
    std::vector<uint64_t> worker_sums(kWorkers, 0);
    std::vector<int> worker_bad_gen(kWorkers, 0);
    std::vector<std::thread> workers;
    workers.reserve(kWorkers);

    for (int t = 0; t < kWorkers; ++t) {
        workers.emplace_back([&, t]() {
            uint64_t seen = 0;
            uint64_t local_sum = 0;
            while (true) {
                uint64_t cur = gate.generation();
                if (cur == seen) {
                    // Vary spin counts (including 0) to hammer the spin-to-sleep boundary.
                    const int spins = static_cast<int>((seen + static_cast<uint64_t>(t)) % 32u);
                    for (int s = 0; s < spins; ++s) {
                        cur = gate.generation();
                        if (cur != seen || gate.stop_requested()) break;
                    }
                }
                if (cur == seen && !gate.stop_requested()) {
                    cur = gate.wait_for_generation(seen);
                }
                if (gate.stop_requested()) break;
                if (cur != seen + 1) {
                    worker_bad_gen[t] = 1;
                }
                seen = cur;
                local_sum += payload;
                done.fetch_add(1, std::memory_order_release);
            }
            worker_sums[t] = local_sum;
        });
    }

    uint64_t expected_sum = 0;
    bool timed_out = false;
    for (int c = 1; c <= kCycles; ++c) {
        // Periodically pause briefly so workers straddle and cross into cv_.wait().
        if (c % 29 == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        } else if (c % 7 == 0) {
            std::this_thread::yield();
        }
        payload = static_cast<uint64_t>(c) * 13u + 7u;
        expected_sum += payload;
        done.store(0, std::memory_order_relaxed);
        const uint64_t gen = gate.publish_and_wake();
        CHECK(gen == static_cast<uint64_t>(c));

        if (!wait_until_count(done, kWorkers, kWatchdog)) {
            std::fprintf(stderr, "FAIL: watchdog timed out on cycle %d (done=%d/%d, sleeping=%d)\n",
                         c, done.load(std::memory_order_acquire), kWorkers, gate.sleeping_count());
            ++g_failed;
            timed_out = true;
            break;
        }
    }

    gate.request_stop();
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }

    if (!timed_out) {
        for (int t = 0; t < kWorkers; ++t) {
            CHECK(worker_bad_gen[t] == 0);
            CHECK(worker_sums[t] == expected_sum);
        }
    }
    CHECK(gate.sleeping_count() == 0);
}

void test_wake_gate_stop_from_sleep_and_transition() {
    constexpr int kRounds = 40;
    constexpr int kWorkers = 4;
    for (int r = 0; r < kRounds; ++r) {
        strata::inkling2::HybridWakeGate gate;
        gate.reset();
        std::atomic<int> exited{0};
        std::vector<std::thread> workers;
        workers.reserve(kWorkers);
        for (int t = 0; t < kWorkers; ++t) {
            workers.emplace_back([&]() {
                uint64_t seen = 0;
                while (!gate.stop_requested()) {
                    const uint64_t cur = gate.wait_for_generation(seen);
                    if (gate.stop_requested()) break;
                    seen = cur;
                }
                exited.fetch_add(1, std::memory_order_release);
            });
        }
        if (r % 2 == 0) {
            // Let workers enter sleep.
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else {
            // Race shutdown against workers entering wait_for_generation().
            std::this_thread::yield();
        }
        gate.request_stop();
        const bool ok = wait_until_count(exited, kWorkers, std::chrono::seconds(10));
        CHECK(ok);
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        CHECK(gate.sleeping_count() == 0);
    }
}

void test_hip_pool_over_64_threads_and_sleep_wake() {
    using strata::inkling2::hip::HybridCpuExpertPool;
    using strata::quant::sk::SkCode;

    constexpr int kThreads = 72;  // > 64 to exercise dynamic thread_touched_
    constexpr int kB = 2;
    constexpr int kD = 64;
    constexpr int kInter = 64;
    constexpr int kJobs = 96;

    // Build a small deterministic MX8 expert body (D=64, inter=64).
    const size_t gu_bytes = static_cast<size_t>(2 * kInter) * kD + static_cast<size_t>(2 * kInter) * (kD / 32);
    const size_t dn_bytes = static_cast<size_t>(kD) * kInter + static_cast<size_t>(kD) * (kInter / 32);
    std::vector<uint8_t> body(gu_bytes + dn_bytes + 64, 0);
    std::mt19937 rng(4242u);
    for (size_t i = 0; i < gu_bytes + dn_bytes; ++i) {
        body[i] = static_cast<uint8_t>((rng() % 23u) + 1u);
    }
    // Set reasonable E8M0 scales (127 => 2^0 = 1.0, use 122 => 2^-5 so values stay moderate).
    const size_t gu_q_bytes = static_cast<size_t>(2 * kInter) * kD;
    const size_t gu_s_bytes = static_cast<size_t>(2 * kInter) * (kD / 32);
    std::memset(body.data() + gu_q_bytes, 122, gu_s_bytes);
    const size_t dn_q_bytes = static_cast<size_t>(kD) * kInter;
    const size_t dn_s_bytes = static_cast<size_t>(kD) * (kInter / 32);
    std::memset(body.data() + gu_bytes + dn_q_bytes, 122, dn_s_bytes);

    std::vector<float> x_in(static_cast<size_t>(kB * kD));
    for (size_t i = 0; i < x_in.size(); ++i) {
        x_in[i] = 0.05f * static_cast<float>((static_cast<int>(i % 11) - 5));
    }

    // Build 96 non-split jobs (tok_idx.size() == 2 forces the non-split path that writes thread_touched_[tid]).
    std::vector<HybridCpuExpertPool::CpuJob> jobs(kJobs);
    for (int j = 0; j < kJobs; ++j) {
        jobs[j].dir_idx = j;
        jobs[j].body = body.data();
        jobs[j].gu_code = static_cast<uint8_t>(SkCode::MX8);
        jobs[j].dn_code = static_cast<uint8_t>(SkCode::MX8);
        jobs[j].dn_offset = static_cast<uint32_t>(gu_bytes);
        jobs[j].tok_idx = {0, 1};
        const float w0 = 0.25f + 0.01f * static_cast<float>(j % 7);
        const float w1 = 0.50f + 0.01f * static_cast<float>(j % 5);
        jobs[j].tok_w = {w0, w1};
    }

    // Compute single-threaded reference output.
    std::vector<float> y_single(static_cast<size_t>(kB * kD), 0.0f);
    strata::inkling2::eval_inkling2_expert_batch(
        body.data(), SkCode::MX8, SkCode::MX8, static_cast<uint32_t>(gu_bytes),
        x_in.data(), kB, kD, kInter, y_single.data());
    std::vector<float> y_ref(static_cast<size_t>(kB * kD), 0.0f);
    for (const auto& job : jobs) {
        for (int b = 0; b < kB; ++b) {
            const float w = job.tok_w[b];
            for (int d = 0; d < kD; ++d) {
                y_ref[static_cast<size_t>(b) * kD + d] += w * y_single[static_cast<size_t>(b) * kD + d];
            }
        }
    }

    HybridCpuExpertPool pool;
    pool.init(kThreads);
    CHECK(pool.num_threads() == kThreads);

    std::vector<float> y_out(static_cast<size_t>(kB * kD), 0.0f);
    for (int round = 0; round < 6; ++round) {
        if (round % 2 == 1) {
            // Allow the 4000-iteration spin loop to finish so workers sleep on the wake gate.
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        pool.launch_async(&jobs, x_in.data(), y_out.data(), kB, kD, kInter);
        pool.wait_and_reduce();

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            const float diff = std::fabs(y_out[i] - y_ref[i]);
            if (diff > max_diff) max_diff = diff;
        }
        CHECK(std::isfinite(max_diff));
        CHECK(max_diff < 1e-2f);
    }

    pool.shutdown();
    CHECK(pool.num_threads() == 0);
}

}  // namespace

int main() {
    test_wake_gate_spin_to_sleep_stress();
    test_wake_gate_stop_from_sleep_and_transition();
    test_hip_pool_over_64_threads_and_sleep_wake();

    if (g_failed != 0) {
        std::fprintf(stderr, "ink_hybrid_wake_gate_test: %d failure(s)\n", g_failed);
        return 1;
    }
    std::fprintf(stdout, "ink_hybrid_wake_gate_test: PASS\n");
    return 0;
}
