// src/kernels/cpu/pool_range_test.cpp - ISA-independent correctness and park/wake stress test for ExpertPool::run_range.
//
// Runs real worker batches on any x86-64 (including AVX2-only CPUs) or ARM64 machine without requiring AVX-512 or
// model files:
//   1. Exact-once execution and deterministic output across batch sizes around the worker count (0, 1, 2, w-1, w, w+1,
//      2*w, 4*w+3), with both host_works=true and host_works=false, and multiple worker counts.
//   2. Repeated consecutive batches (250 iterations) to catch park/claim state corruption.
//   3. Mid-run worker sleep and wake cycles using STRATA_POOL_SPIN_US, guarded by a watchdog thread to fail fast on
//      any deadlock or lost wake-up.
#include "strata/kernels/cpu/pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

void unset_env(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr uint64_t kSentinel = 0xdeadbeefcafebabeULL;

struct RangeCtx {
    std::vector<std::atomic<int>>* hits = nullptr;
    std::vector<uint64_t>* out = nullptr;
    uint64_t salt = 0;
    int n_tasks = 0;
    std::atomic<int> oob{0};
};

void range_task(void* p, int id) {
    auto* c = static_cast<RangeCtx*>(p);
    if (id < 0 || id >= c->n_tasks) {
        c->oob.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    (*c->hits)[(size_t) id].fetch_add(1, std::memory_order_relaxed);
    // Small deterministic work so workers overlap rather than finishing in a few nanoseconds.
    uint64_t v = mix64(c->salt ^ (uint64_t) id);
    for (int k = 0; k < 16; ++k) v = mix64(v ^ (uint64_t) k);
    (*c->out)[(size_t) id] = v;
}

uint64_t expected_val(uint64_t salt, int id) {
    uint64_t v = mix64(salt ^ (uint64_t) id);
    for (int k = 0; k < 16; ++k) v = mix64(v ^ (uint64_t) k);
    return v;
}

bool run_and_verify(cpu::ExpertPool& pool, int n_tasks, uint64_t salt, const char* label) {
    const size_t total = (size_t) (n_tasks > 0 ? n_tasks : 0) + 2;  // 2 guard slots at the end
    std::vector<std::atomic<int>> hits(total);
    for (auto& h : hits) h.store(0, std::memory_order_relaxed);
    std::vector<uint64_t> out(total, kSentinel);

    RangeCtx ctx;
    ctx.hits = &hits;
    ctx.out = &out;
    ctx.salt = salt;
    ctx.n_tasks = n_tasks;

    pool.run_range(n_tasks, &range_task, &ctx);

    if (ctx.oob.load(std::memory_order_relaxed) != 0) {
        std::fprintf(stderr, "pool_range_test: %s (n=%d): %d out-of-bounds task ids\n",
                     label, n_tasks, ctx.oob.load());
        return false;
    }
    for (int i = 0; i < n_tasks; ++i) {
        const int h = hits[(size_t) i].load(std::memory_order_relaxed);
        if (h != 1) {
            std::fprintf(stderr, "pool_range_test: %s (n=%d): task %d ran %d times (expected 1)\n",
                         label, n_tasks, i, h);
            return false;
        }
        const uint64_t exp = expected_val(salt, i);
        if (out[(size_t) i] != exp) {
            std::fprintf(stderr, "pool_range_test: %s (n=%d): task %d output mismatch\n", label, n_tasks, i);
            return false;
        }
    }
    for (size_t i = (size_t) (n_tasks > 0 ? n_tasks : 0); i < total; ++i) {
        if (hits[i].load(std::memory_order_relaxed) != 0 || out[i] != kSentinel) {
            std::fprintf(stderr, "pool_range_test: %s (n=%d): guard slot %zu was touched\n", label, n_tasks, i);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    // 1. Batch sizes around the worker count, with host_works both on and off.
    long long total_batches = 0;
    for (bool host_works : {true, false}) {
        for (int req_workers : {1, 2, 4, 0}) {
            cpu::ExpertPool pool(req_workers, false, host_works);
            const int w = pool.workers();
            const int sizes[] = {0, 1, 2, w > 1 ? w - 1 : 1, w, w + 1, 2 * w, 4 * w + 3};
            for (int n : sizes) {
                const uint64_t salt = (uint64_t) total_batches * 1315423911ULL + (uint64_t) w + (host_works ? 1 : 0);
                if (!run_and_verify(pool, n, salt, "size-sweep")) return 1;
                ++total_batches;
            }
            // Null callback must be a safe no-op.
            pool.run_range(8, nullptr, nullptr);
        }
    }

    // 2. Repeated consecutive batches on one pool.
    {
        cpu::ExpertPool pool(0, false, true);
        const int w = pool.workers() > 0 ? pool.workers() : 2;
        for (int r = 0; r < 250; ++r) {
            const int n = 1 + (r % (3 * w + 2));
            if (!run_and_verify(pool, n, 0x10000ULL + (uint64_t) r, "consecutive")) return 1;
            ++total_batches;
        }
    }

    // 3. Mid-run worker sleep and wake cycles using STRATA_POOL_SPIN_US, with a hang watchdog.
    std::atomic<long long> beat{0};
    std::atomic<bool> finished{false};
    std::thread dog([&] {
        long long last = -1;
        auto since = std::chrono::steady_clock::now();
        while (!finished.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const long long b = beat.load(std::memory_order_relaxed);
            const auto now = std::chrono::steady_clock::now();
            if (b != last) {
                last = b;
                since = now;
                continue;
            }
            if (now - since > std::chrono::seconds(15)) {
                std::fprintf(stderr, "\npool_range_test: HANG - batch %lld did not return within 15 s\n", b);
                std::fflush(stderr);
                std::_Exit(3);
            }
        }
    });

    long long sleep_gaps = 0;
    std::mt19937 rng(2026);
    for (const char* spin_us : {"100", "0"}) {
        put_env("STRATA_POOL_SPIN_US", spin_us);
        for (bool host_works : {true, false}) {
            cpu::ExpertPool pool(0, false, host_works);
            const int max_n = (pool.workers() > 0 ? pool.workers() : 2) * 2 + 4;
            for (int iter = 0; iter < 200; ++iter) {
                const unsigned roll = rng() % 16;
                if (roll == 0) {
                    // Long enough for workers to transition from spin to sleep_cv_ wait.
                    std::this_thread::sleep_for(std::chrono::microseconds(400 + (int) (rng() % 600)));
                    ++sleep_gaps;
                } else if (roll < 5) {
                    // Short gap around the spin-to-sleep boundary to exercise late wake-up races.
                    std::this_thread::sleep_for(std::chrono::microseconds(20 + (int) (rng() % 120)));
                }
                const int n = (int) (rng() % (unsigned) (max_n + 1));
                if (!run_and_verify(pool, n, 0x90000ULL + (uint64_t) total_batches, "park-wake")) {
                    finished.store(true, std::memory_order_release);
                    dog.join();
                    unset_env("STRATA_POOL_SPIN_US");
                    return 1;
                }
                beat.fetch_add(1, std::memory_order_relaxed);
                ++total_batches;
            }
        }
    }
    unset_env("STRATA_POOL_SPIN_US");

    finished.store(true, std::memory_order_release);
    dog.join();

    std::printf("pool_range_test: %lld batches passed (%lld sleep-wake gaps)\n", total_batches, sleep_gaps);
    return 0;
}
