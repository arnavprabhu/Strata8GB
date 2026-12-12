// src/kernels/cpu/pool_range_test.cpp - ISA-independent ExpertPool::run_range correctness and park/wake stress test.
//
// Runs on any x86-64 (including AVX2-only) or ARM64 CPU without AVX-512 or model files:
//   1. Edge cases (n_tasks == 0, n_tasks == 1, null callback).
//   2. Exact-once execution and deterministic per-task output across host_works={false,true},
//      multiple worker counts, and batch sizes around the worker count (0, 1, 2, w-1, w, w+1, 2w, 3w+1, 64).
//   3. Repeated consecutive batches (200 back-to-back calls) on the same pool.
//   4. Mid-run worker sleep and wake stress cycles using STRATA_POOL_SPIN_US with a watchdog thread
//      so any park/claim hang fails immediately.
//   5. Epoch wraparound: the 32-bit batch epoch is seeded just below 2^32 so batches run across the wrap,
//      where 0 is a real epoch (a non-per-worker batch at epoch 0 must not be taken for a per-worker one).
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace strata::kernels::cpu {
// The test seam pool.hpp befriends.  Only for pools that never prefetch (wack_ is not reseeded).
struct ExpertPoolTestAccess {
    // Make the next published batch carry epoch `next`.  The host owns the epoch; with every worker parked a store is a
    // spurious wake at worst: a worker that sees it drains a batch whose head carries another epoch, claims nothing and parks.
    static void seed_next_epoch(ExpertPool& p, uint32_t next) {
        p.wait_parked("before an epoch seed (test)");
        p.epoch_.store(next - 1u, std::memory_order_seq_cst);
    }
    static uint32_t epoch(const ExpertPool& p) { return p.epoch_.load(std::memory_order_acquire); }
    static uint64_t tag(uint32_t e, bool per_worker) { return ExpertPool::per_worker_tag(e, per_worker); }
    static bool is_per_worker(uint64_t tag, uint32_t e) { return ExpertPool::is_per_worker(tag, e); }
};
}  // namespace strata::kernels::cpu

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

struct RangeCtx {
    std::atomic<int>* counts = nullptr;
    uint64_t* out = nullptr;
    uint64_t salt = 0;
};

uint64_t expected_val(uint64_t salt, int task_id) {
    uint64_t x = salt ^ (static_cast<uint64_t>(task_id + 1) * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

void range_cb(void* p, int task_id) {
    auto* c = static_cast<RangeCtx*>(p);
    c->counts[task_id].fetch_add(1, std::memory_order_relaxed);
    c->out[task_id] = expected_val(c->salt, task_id);
}

bool verify_batch(cpu::ExpertPool& pool, int n_tasks, uint64_t salt,
                  std::vector<std::atomic<int>>& counts, std::vector<uint64_t>& out,
                  const char* label) {
    constexpr uint64_t kSentinel = 0xdeadbeefcafebabeULL;
    for (int i = 0; i < n_tasks; ++i) {
        counts[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
        out[static_cast<size_t>(i)] = kSentinel;
    }
    RangeCtx ctx{counts.data(), out.data(), salt};
    pool.run_range(n_tasks, range_cb, &ctx);
    for (int i = 0; i < n_tasks; ++i) {
        const int c = counts[static_cast<size_t>(i)].load(std::memory_order_relaxed);
        if (c != 1) {
            std::fprintf(stderr, "pool_range_test: %s task %d ran %d times (expected 1, n_tasks=%d)\n",
                         label, i, c, n_tasks);
            return false;
        }
        const uint64_t exp = expected_val(salt, i);
        if (out[static_cast<size_t>(i)] != exp) {
            std::fprintf(stderr, "pool_range_test: %s task %d output mismatch (n_tasks=%d)\n",
                         label, i, n_tasks);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    constexpr int kMaxTasks = 64;
    std::vector<std::atomic<int>> counts(kMaxTasks);
    std::vector<uint64_t> out(kMaxTasks);

    // 1. Edge cases and batch sizes around the worker count across worker/host combinations
    for (bool host : {false, true}) {
        for (int req_workers : {1, 2, 4}) {
            cpu::ExpertPool pool(req_workers, /*pin=*/false, host, cpu::PoolAffinity::All);
            const int w = pool.workers();

            // Null callback and zero/negative task count must be safe no-ops
            pool.run_range(0, range_cb, nullptr);
            pool.run_range(-1, range_cb, nullptr);
            pool.run_range(4, nullptr, nullptr);

            const int sizes[] = {
                0, 1, 2,
                w > 1 ? w - 1 : 1,
                w,
                w + 1,
                2 * w,
                3 * w + 1,
                kMaxTasks
            };
            uint64_t salt = 1000ULL * static_cast<uint64_t>(req_workers) + (host ? 1ULL : 0ULL);
            for (int n : sizes) {
                if (n > kMaxTasks) continue;
                if (!verify_batch(pool, n, ++salt, counts, out, "sizes")) return 1;
            }

            // 2. Repeated consecutive batches on the same pool
            for (int rep = 0; rep < 200; ++rep) {
                const int n = 1 + (rep % (2 * w + 3));
                if (!verify_batch(pool, n <= kMaxTasks ? n : kMaxTasks, ++salt, counts, out, "repeated")) return 1;
            }
        }
    }

    // 3. Mid-run worker sleep and wake cycles using STRATA_POOL_SPIN_US with a hang watchdog
    for (const char* spin_us : {"0", "50"}) {
        put_env("STRATA_POOL_SPIN_US", spin_us);
        for (bool host : {false, true}) {
            cpu::ExpertPool pool(4, /*pin=*/false, host, cpu::PoolAffinity::All);
            const int w = pool.workers();

            std::atomic<long long> beat{0};
            std::atomic<bool> finished{false};
            std::thread dog([&] {
                long long last = -1;
                auto since = std::chrono::steady_clock::now();
                while (!finished.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    const long long b = beat.load(std::memory_order_acquire);
                    const auto now = std::chrono::steady_clock::now();
                    if (b != last) {
                        last = b;
                        since = now;
                        continue;
                    }
                    if (now - since > std::chrono::seconds(15)) {
                        std::fprintf(stderr, "\npool_range_test: HANG (spin_us=%s host=%d) at batch %lld\n",
                                     spin_us, host ? 1 : 0, b);
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                }
            });

            std::mt19937 rng(29u + (host ? 1u : 0u) + (spin_us[0] == '0' ? 0u : 10u));
            long long sleeps = 0;
            uint64_t salt = 0x12345678ULL;
            constexpr int kStressBatches = 400;
            for (int b = 0; b < kStressBatches; ++b) {
                if (b % 16 == 0) {
                    // Long enough for workers to park and sleep when STRATA_POOL_SPIN_US is 0 or 50 us
                    std::this_thread::sleep_for(std::chrono::microseconds(400 + static_cast<int>(rng() % 800)));
                    ++sleeps;
                } else if (b % 4 == 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 80));
                }
                int n = 0;
                const uint32_t pick = rng() % 8;
                if (pick < 4) n = static_cast<int>(pick);          // 0, 1, 2, 3 (tiny batches / late wake)
                else if (pick == 4) n = w > 1 ? w - 1 : 1;
                else if (pick == 5) n = w;
                else if (pick == 6) n = w + 1;
                else n = (std::min)(kMaxTasks, 4 * w);

                if (!verify_batch(pool, n, ++salt, counts, out, "sleep-wake")) {
                    finished.store(true, std::memory_order_release);
                    dog.join();
                    unset_env("STRATA_POOL_SPIN_US");
                    return 1;
                }
                beat.fetch_add(1, std::memory_order_release);
            }

            finished.store(true, std::memory_order_release);
            dog.join();
            std::printf("pool_range_test: spin_us=%s host=%d: %d batches (%lld sleep-wake cycles) OK\n",
                        spin_us, host ? 1 : 0, kStressBatches, sleeps);
        }
        unset_env("STRATA_POOL_SPIN_US");
    }

    // 4. Epoch wraparound.  The per-worker tag first (pure), then real run_range batches across 2^32 -> 0.
    {
        using A = cpu::ExpertPoolTestAccess;
        const uint32_t edges[] = {0u, 1u, 2u, 0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu};
        for (uint32_t e : edges) {
            for (uint32_t other : edges) {
                // a batch that is not per worker is never per worker, for any epoch a worker may hold (0 included)
                if (A::is_per_worker(A::tag(e, false), other)) {
                    std::fprintf(stderr, "pool_range_test: wrap: non-per-worker batch at epoch %u reads as per-worker for %u\n", e, other);
                    return 1;
                }
                // a per-worker batch is per worker for its own epoch only
                if (A::is_per_worker(A::tag(e, true), other) != (e == other)) {
                    std::fprintf(stderr, "pool_range_test: wrap: per-worker tag of epoch %u misread for %u\n", e, other);
                    return 1;
                }
            }
        }
        for (bool host : {false, true}) {
            for (int req_workers : {1, 2, 4}) {
                cpu::ExpertPool pool(req_workers, /*pin=*/false, host, cpu::PoolAffinity::All);
                const int w = pool.workers();
                if (w <= 0) continue;   // run_range runs inline without workers: no epoch to wrap
                constexpr uint32_t kStart = 0xfffffff0u;   // 16 batches below the wrap
                A::seed_next_epoch(pool, kStart);
                uint64_t salt = 0xabcdef00ULL + 10ULL * static_cast<uint64_t>(req_workers) + (host ? 1ULL : 0ULL);
                bool saw_zero = false;
                for (int b = 0; b < 40; ++b) {
                    const int n = 2 + (b % (2 * w + 3));   // >= 2: a single task runs inline and publishes nothing
                    if (!verify_batch(pool, (std::min)(n, kMaxTasks), ++salt, counts, out, "wrap")) {
                        std::fprintf(stderr, "pool_range_test: wrap: failed at epoch %u (workers=%d host=%d)\n",
                                     A::epoch(pool), w, host ? 1 : 0);
                        return 1;
                    }
                    if (A::epoch(pool) == 0u) saw_zero = true;
                }
                const uint32_t end = A::epoch(pool);
                if (!saw_zero || end != kStart + 39u) {   // 40 published batches from kStart, wrapped
                    std::fprintf(stderr, "pool_range_test: wrap: epoch ended at %u (saw 0: %d), expected %u\n",
                                 end, saw_zero ? 1 : 0, kStart + 39u);
                    return 1;
                }
            }
        }
        std::printf("pool_range_test: epoch wraparound (2^32 -> 0) OK\n");
    }

    std::printf("pool_range_test OK\n");
    return 0;
}
