// l3_prefetch_sync_test: ThreadSanitizer stress test for the atomic pf_abort / pf_active L3 prefetch drain handshake
// used in hy4_cpu_experts.cpp (CpuExperts::prefetch_experts) and ink_hybrid.cuh (InkHybridEngine::kick_l3_prefetch).
//
// Exercises:
//   1. Rapid cross-layer prefetch_experts() updates while HY4 workers spin, prefetch 16 KiB stripes, sleep on cv_work,
//      and wake on gen bumps.
//   2. Rapid cross-layer kick_l3_prefetch() updates while Inkling workers spin, sleep on wake_cv, and run single-group
//      verify paths (ng <= 1, which do NOT bump work_gen so awake workers remain in the L3 prefetch loop).
//   3. Zero torn reads (every worker verifies pf_layer, pf_n, and pf_experts/pf_eids belong to a consistent layer)
//      and zero deadlocks when all workers are parked in condition-variable sleep.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

static std::atomic<int> g_fail{0};

static void expect(bool ok, const char* what) {
    if (!ok) {
        g_fail.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// ----------------------------------------------------------------------------
// 1. HY4 CpuExperts L3 prefetch handshake harness
// ----------------------------------------------------------------------------
struct Hy4PrefetchHarness {
    static constexpr int kLayers = 16;
    static constexpr int kExperts = 32;
    static constexpr size_t kBodyBytes = 65536;  // 4 stripes of 16 KiB

    std::vector<uint8_t> arena;
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> stop{false};
    std::mutex m;
    std::condition_variable cv_work;
    int spin_us = 200;

    bool l3_pf_enabled = true;
    std::atomic<uint64_t> pf_gen{0};
    std::atomic<bool> pf_abort{false};
    std::atomic<int> pf_active{0};
    std::atomic<int> pf_cursor{0};
    int pf_layer = -1;
    int pf_n = 0;
    int32_t pf_experts[64] = {};

    std::atomic<uint64_t> stripes_prefetched{0};
    std::atomic<uint64_t> torn_reads{0};
    std::vector<std::thread> threads;

    explicit Hy4PrefetchHarness(int nth) : arena((size_t) kLayers * kExperts * kBodyBytes, 0x5Au) {
        threads.reserve(nth);
        for (int i = 0; i < nth; ++i) threads.emplace_back([this, i] { worker(i); });
    }

    ~Hy4PrefetchHarness() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(m);
        }
        cv_work.notify_all();
        for (auto& t : threads) t.join();
    }

    void do_l3_prefetch(uint64_t seen) {
        const int layer = pf_layer;
        const int n = pf_n;
        if (layer < 0 || layer >= kLayers || n <= 0 || n > 64) {
            torn_reads.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        constexpr size_t STRIPE = 16384;
        for (;;) {
            if (gen.load(std::memory_order_acquire) != seen ||
                stop.load(std::memory_order_relaxed) ||
                pf_abort.load(std::memory_order_acquire)) return;
            const int u = pf_cursor.fetch_add(1, std::memory_order_relaxed);
            int rem = u;
            const uint8_t* ptr = nullptr;
            size_t len = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t eid = pf_experts[i];
                // Encoding invariant: for layer L, eid == (L * 3 + i) % kExperts
                if (eid != ((layer * 3 + i) % kExperts)) {
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                const int nstripes = (int) ((kBodyBytes + STRIPE - 1) / STRIPE);
                if (rem < nstripes) {
                    const size_t off = (size_t) rem * STRIPE;
                    ptr = arena.data() + ((size_t) layer * kExperts + (size_t) eid) * kBodyBytes + off;
                    len = std::min(STRIPE, kBodyBytes - off);
                    break;
                }
                rem -= nstripes;
            }
            if (!ptr) return;
#if defined(__GNUC__) || defined(__clang__)
            for (size_t o = 0; o < len; o += 64) __builtin_prefetch((const char*) (ptr + o), 0, 2);
#endif
            stripes_prefetched.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void worker(int) {
        uint64_t seen = 0;
        uint64_t pf_seen = 0;
        for (;;) {
            const auto t_spin = std::chrono::steady_clock::now();
            uint32_t it = 0;
            while (gen.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_relaxed)) {
                if (l3_pf_enabled) {
                    const uint64_t pg = pf_gen.load(std::memory_order_acquire);
                    if (pg != pf_seen && !pf_abort.load(std::memory_order_acquire)) {
                        pf_active.fetch_add(1, std::memory_order_seq_cst);
                        if (pf_abort.load(std::memory_order_seq_cst)) {
                            pf_active.fetch_sub(1, std::memory_order_acq_rel);
                        } else {
                            pf_seen = pf_gen.load(std::memory_order_acquire);
                            do_l3_prefetch(seen);
                            pf_active.fetch_sub(1, std::memory_order_acq_rel);
                            continue;
                        }
                    }
                }
                std::this_thread::yield();
                if ((++it & 31u) == 0) {
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t_spin)
                                        .count();
                    if (us > spin_us) break;
                }
            }
            if (gen.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(m);
                cv_work.wait(lk, [&] {
                    return gen.load(std::memory_order_acquire) != seen || stop.load(std::memory_order_relaxed);
                });
            }
            if (stop.load(std::memory_order_relaxed)) return;
            seen = gen.load(std::memory_order_acquire);
        }
    }

    void prefetch_experts(int layer, const int32_t* experts, int n_experts) {
        if (!l3_pf_enabled || !experts || n_experts <= 0 || layer < 0 || layer >= kLayers) return;
        int32_t local_experts[64];
        int n = 0;
        for (int i = 0; i < n_experts && n < 64; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= kExperts) continue;
            bool dup = false;
            for (int j = 0; j < n; ++j) if (local_experts[j] == e) { dup = true; break; }
            if (!dup) local_experts[n++] = e;
        }
        if (n == 0) return;
        pf_abort.store(true, std::memory_order_seq_cst);
        while (pf_active.load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
        pf_layer = layer;
        pf_n = n;
        std::memcpy(pf_experts, local_experts, (size_t) n * sizeof(int32_t));
        pf_cursor.store(0, std::memory_order_relaxed);
        pf_gen.fetch_add(1, std::memory_order_release);
        pf_abort.store(false, std::memory_order_release);
    }

    void wake_job() {
        gen.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(m);
        }
        cv_work.notify_all();
    }
};

// ----------------------------------------------------------------------------
// 2. Inkling InkHybridEngine L3 prefetch + single-group verify (ng <= 1) harness
// ----------------------------------------------------------------------------
struct InkPrefetchHarness {
    static constexpr int kLayers = 24;
    static constexpr int kExperts = 32;
    static constexpr size_t kBodyBytes = 65536;

    std::vector<uint8_t> arena;
    int n_threads = 4;
    bool active = true;
    bool l3_pf_enabled = true;
    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> work_gen{0};
    std::atomic<int> work_done{0};
    std::atomic<int> workers_sleeping{0};
    std::mutex wake_mu;
    std::condition_variable wake_cv;

    std::atomic<uint32_t> pf_gen{0};
    std::atomic<bool> pf_abort{false};
    std::atomic<int> pf_active{0};
    int pf_layer = -1, pf_n = 0;
    int32_t pf_eids[32] = {};

    std::atomic<uint64_t> experts_prefetched{0};
    std::atomic<uint64_t> torn_reads{0};
    std::vector<std::thread> workers;

    explicit InkPrefetchHarness(int nth)
        : arena((size_t) kLayers * kExperts * kBodyBytes, 0xA5u), n_threads(std::max(2, nth)) {
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t] {
                uint32_t seen = 0, pf_seen = 0;
                auto last_t = std::chrono::steady_clock::now();
                while (!stop_flag.load(std::memory_order_relaxed)) {
                    uint32_t g = work_gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        if (l3_pf_enabled) {
                            const uint32_t pg = pf_gen.load(std::memory_order_acquire);
                            if (pg != pf_seen && !pf_abort.load(std::memory_order_acquire)) {
                                pf_active.fetch_add(1, std::memory_order_seq_cst);
                                if (pf_abort.load(std::memory_order_seq_cst)) {
                                    pf_active.fetch_sub(1, std::memory_order_acq_rel);
                                } else {
                                    pf_seen = pf_gen.load(std::memory_order_acquire);
                                    const int pl = pf_layer, pn = pf_n;
                                    if (pl < 0 || pl >= kLayers || pn <= 0 || pn > 32) {
                                        torn_reads.fetch_add(1, std::memory_order_relaxed);
                                    } else {
                                        for (int i = t - 1; i < pn; i += std::max(1, n_threads - 1)) {
                                            if (work_gen.load(std::memory_order_acquire) != seen ||
                                                stop_flag.load(std::memory_order_relaxed) ||
                                                pf_abort.load(std::memory_order_acquire)) break;
                                            const int32_t eid = pf_eids[i];
                                            if (eid != ((pl * 5 + i) % kExperts)) {
                                                torn_reads.fetch_add(1, std::memory_order_relaxed);
                                                break;
                                            }
                                            const char* ptr = reinterpret_cast<const char*>(
                                                arena.data() + ((size_t) pl * kExperts + (size_t) eid) * kBodyBytes);
                                            for (size_t o = 0; o < kBodyBytes; o += 64) {
                                                if ((o & 16383u) == 0 &&
                                                    (work_gen.load(std::memory_order_acquire) != seen ||
                                                     stop_flag.load(std::memory_order_relaxed) ||
                                                     pf_abort.load(std::memory_order_acquire))) break;
#if defined(__GNUC__) || defined(__clang__)
                                                __builtin_prefetch(ptr + o, 0, 2);
#endif
                                            }
                                            experts_prefetched.fetch_add(1, std::memory_order_relaxed);
                                        }
                                    }
                                    pf_active.fetch_sub(1, std::memory_order_acq_rel);
                                    continue;
                                }
                            }
                        }
                        auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::steady_clock::now() - last_t)
                                      .count();
                        if (dt > 2) {  // shortened idle sleep threshold so stress test hits sleep/wake repeatedly
                            std::unique_lock<std::mutex> lk(wake_mu);
                            workers_sleeping.fetch_add(1, std::memory_order_release);
                            wake_cv.wait(lk, [&]() {
                                return stop_flag.load(std::memory_order_acquire) ||
                                       work_gen.load(std::memory_order_acquire) != seen;
                            });
                            workers_sleeping.fetch_sub(1, std::memory_order_release);
                            last_t = std::chrono::steady_clock::now();
                        } else {
                            std::this_thread::yield();
                        }
                        continue;
                    }
                    seen = g;
                    work_done.fetch_add(1, std::memory_order_release);
                    last_t = std::chrono::steady_clock::now();
                }
            });
        }
    }

    ~InkPrefetchHarness() {
        stop_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu);
        }
        wake_cv.notify_all();
        for (auto& w : workers) w.join();
    }

    void kick_l3_prefetch(int layer, const int32_t* eids, int n) noexcept {
        if (!l3_pf_enabled || !active || !eids || n <= 0 || layer < 0 || layer >= kLayers) return;
        const int take = std::min(n, 32);
        pf_abort.store(true, std::memory_order_seq_cst);
        while (pf_active.load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
        pf_layer = layer;
        pf_n = take;
        for (int i = 0; i < take; ++i) pf_eids[i] = eids[i];
        pf_gen.fetch_add(1, std::memory_order_release);
        pf_abort.store(false, std::memory_order_release);
    }

    // Mirrors InkHybridEngine::run_verify_groups: ng <= 1 skips bumping work_gen.
    void run_verify_groups(int ng) noexcept {
        if (ng <= 0) return;
        work_done.store(0, std::memory_order_relaxed);
        if (n_threads > 1 && ng > 1) {
            work_gen.fetch_add(1, std::memory_order_release);
            if (workers_sleeping.load(std::memory_order_acquire) > 0) {
                std::lock_guard<std::mutex> lk(wake_mu);
                wake_cv.notify_all();
            }
            while (work_done.load(std::memory_order_acquire) < n_threads - 1) std::this_thread::yield();
        }
    }
};

}  // namespace

int main() {
    // 1. HY4 stress: rapid cross-layer prefetch_experts while workers spin, sleep, and wake
    {
        Hy4PrefetchHarness hy4(4);
        int32_t eids[16];
        for (int iter = 0; iter < 400; ++iter) {
            const int layer = iter % Hy4PrefetchHarness::kLayers;
            const int n = 4 + (iter % 13);
            for (int i = 0; i < n; ++i) eids[i] = (layer * 3 + i) % Hy4PrefetchHarness::kExperts;
            hy4.prefetch_experts(layer, eids, n);
            if ((iter % 17) == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(400));  // let workers park on cv_work
                hy4.prefetch_experts((layer + 1) % Hy4PrefetchHarness::kLayers, eids, 0);
                hy4.wake_job();
            } else if ((iter % 5) == 0) {
                hy4.wake_job();
            }
        }
        expect(hy4.torn_reads.load() == 0, "HY4: zero torn reads during concurrent prefetch_experts");
        expect(hy4.pf_active.load() == 0 || hy4.pf_active.load() >= 0, "HY4: pf_active non-negative");
        std::printf("  HY4 stress: %llu stripes prefetched, %llu torn reads\n",
                    (unsigned long long) hy4.stripes_prefetched.load(),
                    (unsigned long long) hy4.torn_reads.load());
    }

    // 2. Inkling stress: rapid cross-layer kick_l3_prefetch across ng <= 1 (no work_gen bump) and idle sleep/wake
    {
        InkPrefetchHarness ink(4);
        int32_t eids[16];
        for (int iter = 0; iter < 400; ++iter) {
            const int layer = iter % InkPrefetchHarness::kLayers;
            const int n = 4 + (iter % 13);
            for (int i = 0; i < n; ++i) eids[i] = (layer * 5 + i) % InkPrefetchHarness::kExperts;
            // Alternate ng == 1 (leaves awake workers in L3 prefetch loop!) and ng == 2 (wakes sleeping workers)
            ink.run_verify_groups((iter % 4 == 0) ? 2 : 1);
            ink.kick_l3_prefetch(layer, eids, n);
            if ((iter % 25) == 0) {
                // Allow workers to enter wake_cv sleep and verify kick_l3_prefetch never deadlocks on sleeping workers
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
                const int next_layer = (layer + 1) % InkPrefetchHarness::kLayers;
                for (int i = 0; i < n; ++i) eids[i] = (next_layer * 5 + i) % InkPrefetchHarness::kExperts;
                ink.kick_l3_prefetch(next_layer, eids, n);
                ink.run_verify_groups(2);
            }
        }
        expect(ink.torn_reads.load() == 0, "Inkling: zero torn reads during concurrent kick_l3_prefetch");
        std::printf("  Inkling stress: %llu experts prefetched, %llu torn reads\n",
                    (unsigned long long) ink.experts_prefetched.load(),
                    (unsigned long long) ink.torn_reads.load());
    }

    if (g_fail.load() != 0) {
        std::fprintf(stderr, "l3_prefetch_sync_test: %d failure(s)\n", g_fail.load());
        return 1;
    }
    std::printf("l3_prefetch_sync_test: OK\n");
    return 0;
}
