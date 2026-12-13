// CPU-only task partition parity. Optional real expert: pool_tasks_test GU_TYPE DOWN_TYPE BLOB_FILE
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace strata::kernels::cpu {
struct ExpertPoolTestAccess {
    static int64_t host_tasks(const ExpertPool& p) {
        return p.dg_w_[(size_t) p.n_].tasks.load(std::memory_order_relaxed);
    }
    static int64_t host_busy_ns(const ExpertPool& p) {
        return p.dg_w_[(size_t) p.n_].busy.load(std::memory_order_relaxed);
    }
    static int64_t worker_tasks(const ExpertPool& p) {
        int64_t s = 0;
        for (int i = 0; i < p.n_; ++i) s += p.dg_w_[(size_t) i].tasks.load(std::memory_order_relaxed);
        return s;
    }
    static int64_t worker_busy_ns(const ExpertPool& p) {
        int64_t s = 0;
        for (int i = 0; i < p.n_; ++i) s += p.dg_w_[(size_t) i].busy.load(std::memory_order_relaxed);
        return s;
    }
    static bool static_host_active(const ExpertPool& p) { return p.static_host_active(); }
    static int prefetch_slice_divisor(const ExpertPool& p) { return p.static_host_active() ? (p.n_ + 1) : p.n_; }
};
}  // namespace strata::kernels::cpu

static void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
// a synthetic Strata-form (s2) expert: random codes, fp16 scales ~0.004-0.016 (as expert_multi_test's)
static void make_s2_blob(uint8_t* b, std::mt19937& rng) {
    for (size_t i = 0; i < cpu::O_GU_SCALES; ++i) b[i] = (uint8_t) rng();
    for (size_t i = cpu::O_GU_SCALES; i < cpu::BLOB; i += 2) {
        const uint16_t h = (uint16_t) (0x1C00 + rng() % 0x0800);
        std::memcpy(b + i, &h, 2);
    }
}
static bool same_h(const float* a, const float* b) { return std::memcmp(a, b, (size_t) cpu::H * sizeof(float)) == 0; }
static void nan_h(float* a) { std::fill(a, a + cpu::H, std::numeric_limits<float>::quiet_NaN()); }
static void unset_env(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

struct ScopedEnv {
    const char* key;
    bool had;
    std::string val;
    explicit ScopedEnv(const char* k) : key(k) {
        const char* cur = std::getenv(k);
        had = cur != nullptr;
        if (had) val = cur;
    }
    ~ScopedEnv() {
        if (had) put_env(key, val.c_str());
        else unset_env(key);
    }
};

int main(int argc, char** argv) {
    if (argc != 1 && argc != 4) return 2;
    // its activation quantiser is the AVX one at least (act_quant_any): a CPU without AVX (Westmere) would stop on an illegal instruction
    if (!cpu::cpu_avx1_ok()) { std::printf("pool_tasks_test: no AVX on this CPU, skipped\n"); return 0; }
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(argc == 4 ? std::atoi(argv[1]) : GGML_TYPE_Q4_0,
                         argc == 4 ? std::atoi(argv[2]) : GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    if (argc == 4) {
        std::FILE* file = std::fopen(argv[3], "rb");
        if (!file) return 2;
        const size_t got = std::fread(blob.data(), 1, blob.size(), file);
        std::fclose(file);
        if (got != blob.size()) return 2;
    } else {
        std::vector<float> weights((size_t) cpu::H * cpu::FF);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.02f * std::sin((float) i * 0.17f);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data(), 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.up_off, 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.down_off, 0, cpu::H, cpu::FF, nullptr);
    }
    for (int tasks : {-1, cpu::ExpertPool::kMaxTasks + 1}) {
        try { cpu::ExpertPool invalid(1, false, true, cpu::PoolAffinity::All, tasks); return 1; }
        catch (const std::invalid_argument&) {}
    }
    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(cpu::MAXT);
    std::vector<float> x(cpu::H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) (i + 13 * t) * 0.031f);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::act_quant_any(x.data(), cpu::H, qact[t]);
    }
    int checks = 0, split_checks = 0, mixed_checks = 0;
    for (int n : {1, 7, cpu::ExpertPool::kMaxSplitMulti + 1}) {
        std::vector<cpu::ExpertJobMulti> jobs(n);
        std::vector<float> out((size_t) n * cpu::MAXT * cpu::H);
        for (int e = 0; e < n; ++e) {
            jobs[e].blob = blob.data();
            jobs[e].nt = e % 3 == 0 ? 1 : e % 3 == 1 ? 4 : cpu::MAXT;
            for (int t = 0; t < jobs[e].nt; ++t) {
                jobs[e].nact[t] = act[t].data();
                jobs[e].act[t] = &qact[t];
                jobs[e].out[t] = out.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
        { // The default partition is the arithmetic reference; inactive token slots remain zero.
            cpu::ExpertPool baseline(3, false);
            baseline.run_split_multi_native(f, jobs.data(), n);
        }
        const auto ref = out;
        for (float v : ref) if (!std::isfinite(v)) return 1;
        for (bool host : {false, true}) for (int workers : {1, 3})
            for (int tasks : {0, 1, 41, 128, 192, 256, cpu::ExpertPool::kMaxTasks}) {
                cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                for (int repeat = 0; repeat < 2; ++repeat) {
                    std::fill(out.begin(), out.end(), 0.0f);
                    for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                        std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                    pool.run_split_multi_native(f, jobs.data(), n);
                    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "mismatch n=%d workers=%d host=%d tasks=%d repeat=%d\n",
                                     n, workers, host, tasks, repeat);
                        return 1;
                    }
                    ++checks;
                }
            }
        { // Cross-mode parity: STRATA_POOL_DEP=0 (two-phase) and STRATA_POOL_DEP=1 (single-batch) match ref bit for bit.
            ScopedEnv saved_dep("STRATA_POOL_DEP");
            for (const char* dep_val : {"0", "1"}) {
                put_env("STRATA_POOL_DEP", dep_val);
                for (bool host : {false, true}) {
                    cpu::ExpertPool pool(3, false, host, cpu::PoolAffinity::All, 0);
                    std::fill(out.begin(), out.end(), 0.0f);
                    for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                        std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                    pool.run_split_multi_native(f, jobs.data(), n);
                    if (dep_val[0] == '0') {
                        if (!(pool.ms_multi_down > 0.0)) {
                            std::fprintf(stderr, "dep=0 did not take two-phase path n=%d host=%d\n", n, host);
                            return 1;
                        }
                    } else if (pool.ms_multi_q != 0.0 || pool.ms_multi_down != 0.0) {
                        std::fprintf(stderr, "dep=1 reverted to two-phase path n=%d host=%d\n", n, host);
                        return 1;
                    }
                    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "dep=%s mismatch n=%d workers=3 host=%d\n", dep_val, n, host);
                        return 1;
                    }
                    ++checks;
                }
            }
        }
        // STRATA_L3_PF's row slices, both dynamic (STRATA_POOL_STATIC=0) and static (STRATA_POOL_STATIC=1), alone
        // and with a prefetch still reading when the batch is published (the batch stops it), give the reference bits
        {
            const int ne = 64;
            std::vector<uint16_t> router((size_t) ne * cpu::H);
            for (size_t i = 0; i < router.size(); ++i) router[i] = (uint16_t) (0x3c00u + (uint16_t) ((i * 2654435761u) >> 24));
            std::vector<int32_t> res(ne, -1);
            for (int e = 0; e < ne; e += 3) res[(size_t) e] = 0;
            std::vector<float> px(2 * (size_t) cpu::H);
            for (size_t i = 0; i < px.size(); ++i) px[i] = std::cos((float) i * 0.017f);
            for (bool static_slices : {false, true})
            for (bool host : {false, true}) for (int workers : {2, 3, 5}) for (bool pf : {false, true}) {
                if (pf && !cpu::cpu_avx2_ok()) continue;
                cpu::ExpertPool pool(workers, false, host);
                pool.set_static_slices(static_slices);
                if (pool.static_slices() != static_slices) return 1;
                for (int repeat = 0; repeat < 3; ++repeat) {
                    std::fill(out.begin(), out.end(), 0.0f);
                    for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                        std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                    if (pf) {
                        cpu::ExpertPool::L3Prefetch q;
                        q.router = router.data();
                        q.n_embd = cpu::H;
                        q.n_expert = ne;
                        q.nt = 2;
                        q.k = 10;
                        q.top = 4;
                        q.fmt = f;
                        q.blob = [&](int) { return (const uint8_t*) blob.data(); };
                        pool.prefetch_next(q, px.data(), res.data());
                    }
                    pool.run_split_multi_native(f, jobs.data(), n);
                    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "l3-pf slice mismatch static=%d n=%d workers=%d host=%d prefetch=%d repeat=%d\n",
                                     (int) static_slices, n, workers, host, (int) pf, repeat);
                        return 1;
                    }
                    ++checks;
                }
            }
            // Decoupled L3 prefetch (static_slices() == false) under dynamic two-phase (STRATA_POOL_DEP=0)
            // and single-batch dependency mode (STRATA_POOL_DEP=1) must match the reference bits.
            if (cpu::cpu_avx2_ok()) {
                ScopedEnv saved_dep("STRATA_POOL_DEP");
                ScopedEnv saved_numa_pool("STRATA_NUMA_POOL");
                put_env("STRATA_NUMA_POOL", "0");
                for (const char* dep : {"0", "1"}) {
                    put_env("STRATA_POOL_DEP", dep);
                    for (bool host : {false, true}) for (int workers : {2, 3, 5}) {
                        cpu::ExpertPool pool(workers, false, host);
                        if (pool.static_slices()) {
                            std::fprintf(stderr, "decoupled prefetch pool unexpectedly had static_slices enabled\n");
                            return 1;
                        }
                        if (!pool.l3_prefetch_ready()) {
                            std::fprintf(stderr, "decoupled prefetch pool expected l3_prefetch_ready() (workers=%d host=%d)\n",
                                         workers, host);
                            return 1;
                        }
                        for (int repeat = 0; repeat < 3; ++repeat) {
                            std::fill(out.begin(), out.end(), 0.0f);
                            for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                                std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                            cpu::ExpertPool::L3Prefetch q;
                            q.router = router.data();
                            q.n_embd = cpu::H;
                            q.n_expert = ne;
                            q.nt = 2;
                            q.k = 10;
                            q.top = 4;
                            q.fmt = f;
                            q.blob = [&](int) { return (const uint8_t*) blob.data(); };
                            pool.prefetch_next(q, px.data(), res.data());
                            pool.run_split_multi_native(f, jobs.data(), n);
                            if (dep[0] == '0') {
                                if (!(pool.ms_multi_down > 0.0)) {
                                    std::fprintf(stderr, "decoupled dep=0 did not take two-phase path n=%d workers=%d host=%d\n",
                                                 n, workers, host);
                                    return 1;
                                }
                            } else if (pool.ms_multi_q != 0.0 || pool.ms_multi_down != 0.0) {
                                std::fprintf(stderr, "decoupled dep=1 reverted to two-phase path n=%d workers=%d host=%d\n",
                                             n, workers, host);
                                return 1;
                            }
                            if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                                std::fprintf(stderr, "decoupled-prefetch mismatch n=%d workers=%d host=%d dep=%s repeat=%d\n",
                                             n, workers, host, dep, repeat);
                                return 1;
                            }
                            ++checks;
                        }
                    }
                }
            }
            // Decoupled L3 prefetch stress (STRATA_POOL_SPIN_US=0, static_slices() == false): alternate
            // run_split_multi_native (mode 7) with prefetch_next (mode 9) while workers sleep between batches
            // so late-waking workers exercise the per-worker epoch tag (a stale worker never runs a newer batch's task).
            if (n == 7) {
                ScopedEnv saved_dep("STRATA_POOL_DEP");
                ScopedEnv saved_spin("STRATA_POOL_SPIN_US");
                put_env("STRATA_POOL_DEP", "1");
                put_env("STRATA_POOL_SPIN_US", "0");
                for (bool host : {false, true}) for (int workers : {2, 3, 5}) {
                    cpu::ExpertPool pool(workers, false, host);
                    if (pool.static_slices()) {
                        std::fprintf(stderr, "decoupled-prefetch stress pool unexpectedly had static_slices enabled\n");
                        return 1;
                    }
                    for (int repeat = 0; repeat < 16; ++repeat) {
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                            std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (pool.ms_multi_q != 0.0 || pool.ms_multi_down != 0.0) {
                            std::fprintf(stderr, "decoupled-prefetch stress reverted from mode 7 workers=%d host=%d repeat=%d\n",
                                         workers, host, repeat);
                            return 1;
                        }
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "decoupled-prefetch stress mismatch n=%d workers=%d host=%d repeat=%d\n",
                                         n, workers, host, repeat);
                            return 1;
                        }
                        ++checks;
                        cpu::ExpertPool::L3Prefetch q;
                        q.router = router.data();
                        q.n_embd = cpu::H;
                        q.n_expert = ne;
                        q.nt = 2;
                        q.k = 10;
                        q.top = 4;
                        q.fmt = f;
                        q.blob = [&](int) { return (const uint8_t*) blob.data(); };
                        pool.prefetch_next(q, px.data(), res.data());
                        if (repeat % 4 == 3)
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
            }
            // Destroying the pool while a prefetch is still active and workers sleep (STRATA_POOL_SPIN_US=0)
            // must abort the prefetch cleanly instead of deadlocking at pf_arrive_.
            if (n == 7) {
                {
                    ScopedEnv saved_spin("STRATA_POOL_SPIN_US");
                    put_env("STRATA_POOL_SPIN_US", "0");
                    for (int workers : {2, 3, 5}) {
                        for (int repeat = 0; repeat < 8; ++repeat) {
                            cpu::ExpertPool pool(workers, false, false);
                            if (repeat % 2 == 1)
                                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                            cpu::ExpertPool::L3Prefetch q;
                            q.router = router.data();
                            q.n_embd = cpu::H;
                            q.n_expert = ne;
                            q.nt = 2;
                            q.k = 10;
                            q.top = 4;
                            q.fmt = f;
                            q.blob = [&](int) { return (const uint8_t*) blob.data(); };
                            pool.prefetch_next(q, px.data(), res.data());
                        }
                    }
                }
                // Guard rejection: single-worker (workers == 1) and NUMA-split (STRATA_NUMA_SPLIT=test) pools
                // must treat prefetch_next as a no-op without invoking q.blob.
                {
                    ScopedEnv saved_split("STRATA_NUMA_SPLIT");
                    ScopedEnv saved_numa("STRATA_NUMA_POOL");
                    unset_env("STRATA_NUMA_SPLIT");
                    put_env("STRATA_NUMA_POOL", "0");
                    for (bool host : {false, true}) {
                        cpu::ExpertPool pool(1, false, host);
                        if (pool.numa_slices() != 0 || pool.workers() != 1 || pool.l3_prefetch_ready()) {
                            std::fprintf(stderr, "single-worker guard test got workers=%d numa_slices=%d ready=%d\n",
                                         pool.workers(), pool.numa_slices(), pool.l3_prefetch_ready());
                            return 1;
                        }
                        std::atomic<int> blob_calls{0};
                        cpu::ExpertPool::L3Prefetch q;
                        q.router = router.data();
                        q.n_embd = cpu::H;
                        q.n_expert = ne;
                        q.nt = 2;
                        q.k = 10;
                        q.top = 4;
                        q.fmt = f;
                        q.blob = [&](int) {
                            blob_calls.fetch_add(1, std::memory_order_relaxed);
                            return (const uint8_t*) blob.data();
                        };
                        pool.prefetch_next(q, px.data(), res.data());
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                            std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (blob_calls.load(std::memory_order_relaxed) != 0) {
                            std::fprintf(stderr, "single-worker prefetch_next invoked q.blob (%d times, host=%d)\n",
                                         blob_calls.load(std::memory_order_relaxed), host);
                            return 1;
                        }
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "single-worker prefetch_next parity mismatch host=%d\n", host);
                            return 1;
                        }
                        ++checks;
                    }
                    unset_env("STRATA_NUMA_POOL");
                    put_env("STRATA_NUMA_SPLIT", "test");
                    for (bool host : {false, true}) for (int workers : {2, 3, 5}) {
                        cpu::ExpertPool pool(workers, false, host);
                        if (pool.numa_slices() != 2 || pool.l3_prefetch_ready()) {
                            std::fprintf(stderr, "numa-split guard test expected 2 slices and !l3_prefetch_ready, got slices=%d ready=%d (workers=%d host=%d)\n",
                                         pool.numa_slices(), pool.l3_prefetch_ready(), workers, host);
                            return 1;
                        }
                        std::atomic<int> blob_calls{0};
                        cpu::ExpertPool::L3Prefetch q;
                        q.router = router.data();
                        q.n_embd = cpu::H;
                        q.n_expert = ne;
                        q.nt = 2;
                        q.k = 10;
                        q.top = 4;
                        q.fmt = f;
                        q.blob = [&](int) {
                            blob_calls.fetch_add(1, std::memory_order_relaxed);
                            return (const uint8_t*) blob.data();
                        };
                        pool.prefetch_next(q, px.data(), res.data());
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                            std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (blob_calls.load(std::memory_order_relaxed) != 0) {
                            std::fprintf(stderr, "numa-split prefetch_next invoked q.blob (%d times, workers=%d host=%d)\n",
                                         blob_calls.load(std::memory_order_relaxed), workers, host);
                            return 1;
                        }
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "numa-split prefetch_next parity mismatch workers=%d host=%d\n",
                                         workers, host);
                            return 1;
                        }
                        ++checks;
                    }
                }
                if (n == 7) {
                    // Regression: verify default-off behavior, opt-in STRATA_POOL_STATIC_HOST=1, opt-in
                    // STRATA_POOL_PARALLEL_QUANT=1, and prefetch slice divisor alignment.
                    ScopedEnv saved_diag("STRATA_DIAG_POOL");
                    ScopedEnv saved_numa("STRATA_NUMA_POOL");
                    ScopedEnv saved_split("STRATA_NUMA_SPLIT");
                    ScopedEnv saved_sh("STRATA_POOL_STATIC_HOST");
                    ScopedEnv saved_pq("STRATA_POOL_PARALLEL_QUANT");
                    put_env("STRATA_DIAG_POOL", "1");
                    put_env("STRATA_NUMA_POOL", "0");
                    unset_env("STRATA_NUMA_SPLIT");
                    using A = cpu::ExpertPoolTestAccess;
                    // 1. Default (unset) and invalid values keep both opt-ins off: host runs 0 static slices,
                    //    no parallel quant phase runs, and prefetch divides by n_ (100% worker coverage).
                    for (const char* bad : {static_cast<const char*>(nullptr), "", "0", "2", "yes", "1x"}) {
                        if (bad) { put_env("STRATA_POOL_STATIC_HOST", bad); put_env("STRATA_POOL_PARALLEL_QUANT", bad); }
                        else { unset_env("STRATA_POOL_STATIC_HOST"); unset_env("STRATA_POOL_PARALLEL_QUANT"); }
                        cpu::ExpertPool pool(3, false, /*host_works=*/true);
                        pool.set_static_slices(true);
                        if (!pool.static_slices() || A::static_host_active(pool) || A::prefetch_slice_divisor(pool) != 3) {
                            std::fprintf(stderr, "static-slice default-off state unexpected (val=%s)\n", bad ? bad : "<unset>");
                            return 1;
                        }
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "static-slice default-off mismatch (val=%s)\n", bad ? bad : "<unset>");
                            return 1;
                        }
                        const int64_t ht = A::host_tasks(pool), hb = A::host_busy_ns(pool);
                        const int64_t wt = A::worker_tasks(pool), wb = A::worker_busy_ns(pool);
                        if (ht != 0 || hb != 0 || wt != 2 * 3 || wb <= 0) {
                            std::fprintf(stderr, "static-slice default-off counters unexpected (val=%s): ht=%lld hb=%lld wt=%lld wb=%lld\n",
                                         bad ? bad : "<unset>", (long long) ht, (long long) hb, (long long) wt, (long long) wb);
                            return 1;
                        }
                        ++checks;
                    }
                    // 2. STRATA_POOL_STATIC_HOST=1 alone: host joins static slices, quant stays serial, and
                    //    decoupled prefetch (static_slices=false, i.e. STRATA_POOL_STATIC=0) still divides by n_.
                    put_env("STRATA_POOL_STATIC_HOST", "1");
                    unset_env("STRATA_POOL_PARALLEL_QUANT");
                    {
                        cpu::ExpertPool pool(3, false, /*host_works=*/true);
                        // Decoupled (STRATA_POOL_STATIC=0): static_slices=false -> prefetch divisor must stay n_.
                        if (A::static_host_active(pool) || A::prefetch_slice_divisor(pool) != 3) {
                            std::fprintf(stderr, "decoupled prefetch divisor unexpected with STRATA_POOL_STATIC_HOST=1\n");
                            return 1;
                        }
                        pool.set_static_slices(true);
                        if (!A::static_host_active(pool) || A::prefetch_slice_divisor(pool) != 4) {
                            std::fprintf(stderr, "coupled static-host prefetch divisor unexpected\n");
                            return 1;
                        }
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "static-host-only mismatch\n");
                            return 1;
                        }
                        const int64_t ht = A::host_tasks(pool), hb = A::host_busy_ns(pool);
                        const int64_t wt = A::worker_tasks(pool), wb = A::worker_busy_ns(pool);
                        if (ht != 2 || hb <= 0 || wt != 2 * 3 || wb <= 0) {
                            std::fprintf(stderr, "static-host-only counters unexpected: ht=%lld hb=%lld wt=%lld wb=%lld\n",
                                         (long long) ht, (long long) hb, (long long) wt, (long long) wb);
                            return 1;
                        }
                        ++checks;
                    }
                    // 3. STRATA_POOL_PARALLEL_QUANT=1 alone: quant runs in parallel, static slices stay worker-only.
                    unset_env("STRATA_POOL_STATIC_HOST");
                    put_env("STRATA_POOL_PARALLEL_QUANT", "1");
                    {
                        cpu::ExpertPool pool(3, false, /*host_works=*/true);
                        pool.set_static_slices(true);
                        if (A::static_host_active(pool) || A::prefetch_slice_divisor(pool) != 3) {
                            std::fprintf(stderr, "parallel-quant-only static_host state unexpected\n");
                            return 1;
                        }
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "parallel-quant-only mismatch\n");
                            return 1;
                        }
                        const int64_t ht = A::host_tasks(pool), wt = A::worker_tasks(pool);
                        // 2 static phases * 3 workers + 7 parallel quant tasks = 13 total tasks.
                        if (ht + wt != 2 * 3 + n) {
                            std::fprintf(stderr, "parallel-quant-only counters unexpected: ht=%lld wt=%lld\n",
                                         (long long) ht, (long long) wt);
                            return 1;
                        }
                        ++checks;
                    }
                    // 4. Both opt-ins enabled together (host_works=true, host_works=false, nb=1 nt={1,4}).
                    put_env("STRATA_POOL_STATIC_HOST", "1");
                    put_env("STRATA_POOL_PARALLEL_QUANT", "1");
                    {
                        cpu::ExpertPool pool(3, false, /*host_works=*/true);
                        pool.set_static_slices(true);
                        if (!pool.static_slices()) {
                            std::fprintf(stderr, "static-slice diag test: static_slices not enabled\n");
                            return 1;
                        }
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "static-slice diag host=1 mismatch\n");
                            return 1;
                        }
                        const int64_t ht = A::host_tasks(pool), hb = A::host_busy_ns(pool);
                        const int64_t wt = A::worker_tasks(pool), wb = A::worker_busy_ns(pool);
                        // 2 static phases * (3 workers + 1 host) + 7 parallel quant tasks = 15 total tasks; host runs at least 2 static slices.
                        if (ht < 2 || hb <= 0 || wt < 6 || wb <= 0 || ht + wt != 2 * 4 + n) {
                            std::fprintf(stderr, "static-slice diag host=1 counters unexpected: ht=%lld hb=%lld wt=%lld wb=%lld\n",
                                         (long long) ht, (long long) hb, (long long) wt, (long long) wb);
                            return 1;
                        }
                        ++checks;
                    }
                    {
                        cpu::ExpertPool pool(3, false, /*host_works=*/false);
                        pool.set_static_slices(true);
                        if (A::static_host_active(pool) || A::prefetch_slice_divisor(pool) != 3) {
                            std::fprintf(stderr, "static-slice host=0 prefetch divisor unexpected\n");
                            return 1;
                        }
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        pool.run_split_multi_native(f, jobs.data(), n);
                        if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "static-slice diag host=0 mismatch\n");
                            return 1;
                        }
                        const int64_t ht = A::host_tasks(pool), hb = A::host_busy_ns(pool);
                        const int64_t wt = A::worker_tasks(pool), wb = A::worker_busy_ns(pool);
                        // 2 static phases * 3 workers + 7 parallel quant tasks = 13 worker tasks; host runs 0.
                        if (ht != 0 || hb != 0 || wt != 2 * 3 + n || wb <= 0) {
                            std::fprintf(stderr, "static-slice diag host=0 counters unexpected: ht=%lld hb=%lld wt=%lld wb=%lld\n",
                                         (long long) ht, (long long) hb, (long long) wt, (long long) wb);
                            return 1;
                        }
                        ++checks;
                    }
                    {   // Single-expert single-token (nb=1, nt=1) runs quant inline; single-expert multi-token (nb=1, nt=4) runs quant in parallel.
                        for (int nt : {1, 4}) {
                            cpu::ExpertJobMulti j1 = jobs[0];
                            j1.nt = nt;
                            std::vector<float> o1((size_t) nt * cpu::H, 0.0f), r1((size_t) nt * cpu::H, 0.0f);
                            for (int t = 0; t < nt; ++t) {
                                j1.nact[t] = act[t].data();
                                j1.act[t] = &qact[t];
                                j1.out[t] = r1.data() + (size_t) t * cpu::H;
                            }
                            {
                                cpu::ExpertPool bp(3, false, true);
                                bp.run_split_multi_native(f, &j1, 1);
                            }
                            for (int t = 0; t < nt; ++t) {
                                j1.out[t] = o1.data() + (size_t) t * cpu::H;
                                nan_h(j1.out[t]);
                            }
                            cpu::ExpertPool pool(3, false, /*host_works=*/true);
                            pool.set_static_slices(true);
                            pool.run_split_multi_native(f, &j1, 1);
                            if (std::memcmp(r1.data(), o1.data(), o1.size() * sizeof(float)) != 0) {
                                std::fprintf(stderr, "static-slice nb=1 nt=%d mismatch\n", nt);
                                return 1;
                            }
                            const int64_t ht = A::host_tasks(pool), wt = A::worker_tasks(pool);
                            const int64_t expected_total = nt == 1 ? 2 * 4 : 2 * 4 + nt;
                            if (ht < 2 || ht + wt != expected_total) {
                                std::fprintf(stderr, "static-slice nb=1 nt=%d tasks unexpected: ht=%lld wt=%lld expected_total=%lld\n",
                                             nt, (long long) ht, (long long) wt, (long long) expected_total);
                                return 1;
                            }
                            ++checks;
                        }
                    }
                }
            }
        }
        // STRATA_NUMA_SPLIT=test: two slices without a real second node (thread j -> slice j % 2), every worker
        // sleeping between batches (spin 0) so the late-wake path of issue #29 runs constantly
        put_env("STRATA_NUMA_SPLIT", "test");
        put_env("STRATA_POOL_SPIN_US", "0");
        for (bool host : {false, true}) for (int workers : {1, 2, 3, 5})
            for (int tasks : {0, 1, 41, cpu::ExpertPool::kMaxTasks}) {
                cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                const int slices = workers + (host ? 1 : 0) >= 2 ? 2 : 0;
                if (pool.numa_slices() != slices || cpu::active_numa_split().on != (slices == 2) ||
                    (slices == 2 && !cpu::active_numa_split().test)) {
                    std::fprintf(stderr, "numa-split slices %d, expected %d (workers=%d host=%d)\n",
                                 pool.numa_slices(), slices, workers, host);
                    return 1;
                }
                for (int repeat = 0; repeat < 2; ++repeat) {
                    for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                        std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                    pool.run_split_multi_native(f, jobs.data(), n);
                    if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                        std::fprintf(stderr, "numa-split mismatch n=%d workers=%d host=%d tasks=%d repeat=%d\n",
                                     n, workers, host, tasks, repeat);
                        return 1;
                    }
                    ++split_checks;
                }
                pool.diag(stderr);
            }
        // The split with modes 0-4 between the native batches, on one pool: a mode-0..4 batch lives on `head_`, a
        // native one on the slice heads, so this alternates the two families of heads (a stale claim must fail on
        // the other family) and runs the per-slice `parked` through the non-native modes.  The Strata-form kernels
        // need AVX-512 VBMI, the oracle contract included (a Xeon Gold 6226 stops on vpmultishiftqb inside
        // s2_expert_vnni_q with the oracle on), so a CPU without it skips this part.
        // CBA: no coverage on a VBMI-free CPU (the 6226 box); a test-only kernel seam in the pool if it must have it.
        const cpu::CpuFeatures feat = cpu::cpu_features();
        if (n == 7 && feat.usable()) {
            std::mt19937 rng(7);
            std::vector<std::vector<uint8_t>> s2(3, std::vector<uint8_t>(cpu::BLOB));
            for (auto& b : s2) make_s2_blob(b.data(), rng);
            const int NJ = 5;   // single-token jobs: run() and run_split()
            std::vector<cpu::ExpertJob> sj(NJ);
            std::vector<float> sout((size_t) NJ * cpu::H), sref(sout.size());
            std::vector<cpu::ExpertJobMulti> mj(3);   // multi-token jobs: run_split_multi(), 1, 2 and 3 tokens
            std::vector<float> mout((size_t) 3 * cpu::MAXT * cpu::H), mref(mout.size());
            {   // the serial reference: run_split and run_split_multi are bitwise run's, token for token (pool.hpp)
                cpu::ExpertScratch ws;
                for (int j = 0; j < NJ; ++j) {
                    sj[j].blob = s2[(size_t) j % 3].data();
                    sj[j].act = &qact[(size_t) j % cpu::MAXT];
                    sj[j].out = sout.data() + (size_t) j * cpu::H;
                    sj[j].slot = j;
                    cpu::s2_expert_vnni_q(sj[j].blob, *sj[j].act, sref.data() + (size_t) j * cpu::H, ws);
                }
                for (int e = 0; e < 3; ++e) {
                    mj[e].blob = s2[(size_t) e].data();
                    mj[e].nt = e + 1;
                    for (int t = 0; t < mj[e].nt; ++t) {
                        mj[e].act[t] = &qact[(size_t) t];
                        mj[e].out[t] = mout.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
                        cpu::s2_expert_vnni_q(mj[e].blob, qact[(size_t) t], mref.data() + ((size_t) e * cpu::MAXT + t) * cpu::H, ws);
                    }
                }
            }
            for (float v : sref) if (!std::isfinite(v)) { std::fprintf(stderr, "s2 reference not finite\n"); return 1; }
            for (bool host : {false, true}) for (int workers : {1, 2, 3, 5})
                for (int tasks : {0, 41}) {
                    cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                    for (int repeat = 0; repeat < 3; ++repeat)
                        for (int step = 0; step < 6; ++step) {
                            bool ok = true;
                            if (step % 2 == 1) {   // the native batch between each pair
                                for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                                pool.run_split_multi_native(f, jobs.data(), n);
                                ok = std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) == 0;
                            } else if (step < 4) {   // 0: run (mode 0), 2: run_split (modes 1/2)
                                for (int j = 0; j < NJ; ++j) nan_h(sj[j].out);
                                if (step == 0) pool.run(sj.data(), NJ);
                                else pool.run_split(sj.data(), NJ);
                                for (int j = 0; j < NJ; ++j) ok = ok && same_h(sj[j].out, sref.data() + (size_t) j * cpu::H);
                            } else {   // 4: run_split_multi (modes 3/4)
                                for (const auto& job : mj) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                                pool.run_split_multi(mj.data(), 3);
                                for (int e = 0; e < 3; ++e) for (int t = 0; t < mj[e].nt; ++t)
                                    ok = ok && same_h(mj[e].out[t], mref.data() + ((size_t) e * cpu::MAXT + t) * cpu::H);
                            }
                            if (!ok) {
                                std::fprintf(stderr, "numa-split mixed-mode mismatch step=%d workers=%d host=%d tasks=%d "
                                                     "repeat=%d\n", step, workers, host, tasks, repeat);
                                return 1;
                            }
                            ++mixed_checks;
                        }
                    pool.diag(stderr);
                }
        } else if (n == 7) {
            std::printf("pool tasks: modes 0-4 interleaved under the split SKIPPED (%s)\n", feat.reason());
        }
        unset_env("STRATA_NUMA_SPLIT");
        unset_env("STRATA_POOL_SPIN_US");
        if (cpu::active_numa_split().on) { std::fprintf(stderr, "numa-split plan outlived its pool\n"); return 1; }
    }
    if (argc == 1) {
        // Q2_0/Q2_0 and mixed Q4_0/Q2_0: STRATA_POOL_DEP=1 must execute single-batch mode_ == 7
        // (zero two-phase quant/down timers) and match STRATA_POOL_DEP=0 bit for bit.
        std::vector<float> q2_weights((size_t) cpu::H * cpu::FF);
        for (size_t i = 0; i < q2_weights.size(); ++i) q2_weights[i] = 0.02f * std::sin((float) i * 0.17f);
        const std::pair<int, int> q2_pairs[] = {
            {GGML_TYPE_Q2_0, GGML_TYPE_Q2_0},
            {GGML_TYPE_Q4_0, GGML_TYPE_Q2_0},
        };
        ScopedEnv saved_dep("STRATA_POOL_DEP");
        put_env("STRATA_NUMA_POOL", "0");
        for (const auto& [gu_type, d_type] : q2_pairs) {
            cpu::NativeFmt qf;
            std::string qerr;
            if (!cpu::native_fmt(gu_type, d_type, cpu::H, cpu::FF, qf, qerr)) {
                std::fprintf(stderr, "q2 dep test format %d/%d: %s\n", gu_type, d_type, qerr.c_str());
                return 1;
            }
            std::vector<uint8_t> qblob(qf.bytes);
            ggml_quantize_chunk((ggml_type) gu_type, q2_weights.data(), qblob.data(), 0, cpu::FF, cpu::H, nullptr);
            ggml_quantize_chunk((ggml_type) gu_type, q2_weights.data(), qblob.data() + qf.up_off, 0, cpu::FF, cpu::H, nullptr);
            ggml_quantize_chunk((ggml_type) d_type, q2_weights.data(), qblob.data() + qf.down_off, 0, cpu::H, cpu::FF, nullptr);
            std::vector<std::vector<uint8_t>> qnact(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
            for (int t = 0; t < cpu::MAXT; ++t) {
                for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) (i + 13 * t) * 0.031f);
                cpu::native_quant_act(qf, x.data(), qnact[t].data());
            }
            for (int n : {1, 7, cpu::ExpertPool::kMaxSplitMulti + 1}) {
                std::vector<cpu::ExpertJobMulti> qjobs(n);
                std::vector<float> qout((size_t) n * cpu::MAXT * cpu::H, 0.0f);
                for (int e = 0; e < n; ++e) {
                    qjobs[e].blob = qblob.data();
                    qjobs[e].nt = e % 3 == 0 ? 1 : e % 3 == 1 ? 4 : cpu::MAXT;
                    for (int t = 0; t < qjobs[e].nt; ++t) {
                        qjobs[e].nact[t] = qnact[t].data();
                        qjobs[e].act[t] = &qact[t];
                        qjobs[e].out[t] = qout.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
                    }
                }
                put_env("STRATA_POOL_DEP", "0");
                {
                    cpu::ExpertPool ref_pool(3, false, true);
                    for (const auto& job : qjobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                    ref_pool.run_split_multi_native(qf, qjobs.data(), n);
                    if (!(ref_pool.ms_multi_down > 0.0)) {
                        std::fprintf(stderr, "q2 dep-off reference did not take two-phase path (%d/%d n=%d)\n",
                                     gu_type, d_type, n);
                        return 1;
                    }
                }
                const auto qref = qout;
                for (float v : qref) if (!std::isfinite(v)) {
                    std::fprintf(stderr, "q2 dep-off reference not finite (%d/%d n=%d)\n", gu_type, d_type, n);
                    return 1;
                }
                put_env("STRATA_POOL_DEP", "1");
                for (bool host : {false, true}) for (int workers : {2, 3})
                    for (int tasks : {0, 1, 41, 128}) {
                        cpu::ExpertPool dep_pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                        for (int repeat = 0; repeat < 2; ++repeat) {
                            std::fill(qout.begin(), qout.end(), 0.0f);
                            for (const auto& job : qjobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                            dep_pool.run_split_multi_native(qf, qjobs.data(), n);
                            if (dep_pool.ms_multi_q != 0.0 || dep_pool.ms_multi_down != 0.0) {
                                std::fprintf(stderr, "q2 dep-on reverted to two-phase path (%d/%d n=%d workers=%d host=%d tasks=%d)\n",
                                             gu_type, d_type, n, workers, host, tasks);
                                return 1;
                            }
                            if (std::memcmp(qref.data(), qout.data(), qout.size() * sizeof(float)) != 0) {
                                std::fprintf(stderr, "q2 dep mismatch (%d/%d n=%d workers=%d host=%d tasks=%d repeat=%d)\n",
                                             gu_type, d_type, n, workers, host, tasks, repeat);
                                return 1;
                            }
                            ++checks;
                        }
                    }
                // Q2_0 native parallel quantization parity in static-slice and NUMA-split modes (with opt-ins on).
                {
                    ScopedEnv saved_sh("STRATA_POOL_STATIC_HOST");
                    ScopedEnv saved_pq("STRATA_POOL_PARALLEL_QUANT");
                    put_env("STRATA_POOL_STATIC_HOST", "1");
                    put_env("STRATA_POOL_PARALLEL_QUANT", "1");
                    for (bool host : {false, true}) for (int workers : {2, 3}) {
                        cpu::ExpertPool sp(workers, false, host);
                        sp.set_static_slices(true);
                        std::fill(qout.begin(), qout.end(), 0.0f);
                        for (const auto& job : qjobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        sp.run_split_multi_native(qf, qjobs.data(), n);
                        if (std::memcmp(qref.data(), qout.data(), qout.size() * sizeof(float)) != 0) {
                            std::fprintf(stderr, "q2 static-slice mismatch (%d/%d n=%d workers=%d host=%d)\n",
                                         gu_type, d_type, n, workers, host);
                            return 1;
                        }
                        ++checks;
                    }
                    {
                        ScopedEnv saved_numa_pool("STRATA_NUMA_POOL");
                        ScopedEnv saved_numa_split("STRATA_NUMA_SPLIT");
                        unset_env("STRATA_NUMA_POOL");
                        put_env("STRATA_NUMA_SPLIT", "test");
                        for (bool host : {false, true}) for (int workers : {2, 3}) {
                            cpu::ExpertPool np(workers, false, host);
                            std::fill(qout.begin(), qout.end(), 0.0f);
                            for (const auto& job : qjobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                            np.run_split_multi_native(qf, qjobs.data(), n);
                            if (std::memcmp(qref.data(), qout.data(), qout.size() * sizeof(float)) != 0) {
                                std::fprintf(stderr, "q2 numa-split mismatch (%d/%d n=%d workers=%d host=%d)\n",
                                             gu_type, d_type, n, workers, host);
                                return 1;
                            }
                            ++checks;
                        }
                    }
                }
            }
        }
        unset_env("STRATA_NUMA_POOL");
    }
#if defined(__linux__)
    {   // the real split refuses STRATA_EXCHANGE_ROTATE=1 (experts move between slots, the slices need fixed ones)
        put_env("STRATA_NUMA_SPLIT", "1");
        put_env("STRATA_EXCHANGE_ROTATE", "1");
        bool refused = false;
        {
            cpu::ExpertPool pool(2, true, true);
            refused = !cpu::active_numa_split().on &&
                      cpu::active_numa_split().why.find("STRATA_EXCHANGE_ROTATE") != std::string::npos;
        }
        unset_env("STRATA_EXCHANGE_ROTATE");
        unset_env("STRATA_NUMA_SPLIT");
        if (!refused) { std::fprintf(stderr, "numa-split did not refuse STRATA_EXCHANGE_ROTATE=1\n"); return 1; }
    }
    {   // the real split on any host: on means two distinct nodes and cores on both slices, off always says why
        put_env("STRATA_NUMA_SPLIT", "1");
        bool ok = false;
        {
            cpu::ExpertPool pool(4, true, true);
            const auto& plan = cpu::active_numa_split();
            ok = plan.on ? plan.nodes[0] != plan.nodes[1] && !plan.cores[0].empty() && !plan.cores[1].empty()
                         : !plan.why.empty() && plan.nodes[0] == -1 && plan.nodes[1] == -1 && plan.cores[0].empty() &&
                           plan.cores[1].empty();
            std::printf("pool tasks: real split %s%s\n", plan.on ? "on" : "off: ", plan.why.c_str());
        }
        unset_env("STRATA_NUMA_SPLIT");
        if (!ok) { std::fprintf(stderr, "numa-split real-mode plan invariant broken\n"); return 1; }
        // the DEFAULT worker count under the split spans every socket (pool_plan.hpp span_packages): on a 2-socket
        // host the split must then be on, where 0.2.0's host-socket default alone would leave every thread on one node
        put_env("STRATA_NUMA_SPLIT", "1");
        {
            const int packages = (int) cpu::pool_plan_input(cpu::detect_cpu_topology(true, cpu::PoolAffinity::All))
                                     .cores_per_package.size();
            cpu::ExpertPool pool(0, true, true);
            const auto& plan = cpu::active_numa_split();
            std::printf("pool tasks: default pool under the split: %d workers on %d socket(s), split %s%s (%s)\n",
                        pool.workers(), packages, plan.on ? "on" : "off: ", plan.why.c_str(), pool.plan_limit());
            ok = packages != 2 || (plan.on && plan.cores[0].size() > 0 && plan.cores[1].size() > 0);
        }
        unset_env("STRATA_NUMA_SPLIT");
        if (!ok) { std::fprintf(stderr, "numa-split: the default pool on a 2-socket host did not span both nodes\n"); return 1; }
        // a value other than 1 / test is off, with the value in the reason; "0" and "" are off silently
        for (const char* v : {"off", "yes"}) {
            put_env("STRATA_NUMA_SPLIT", v);
            bool bad = false;
            {
                cpu::ExpertPool pool(2, true, true);
                bad = cpu::active_numa_split().on || cpu::active_numa_split().why.find(std::string("'") + v + "'") == std::string::npos;
            }
            unset_env("STRATA_NUMA_SPLIT");
            if (bad) { std::fprintf(stderr, "numa-split did not refuse STRATA_NUMA_SPLIT=%s\n", v); return 1; }
        }
    }
    {   // 0.2.2: STRATA_NUMA_POOL=0 is the off switch of the split, STRATA_NUMA_SPLIT=1 or test included; and with neither set the
        // plan is empty on a host with one NUMA node (the code path of the pool before the split) and, on two or more, on only
        // when it says why or says the nodes (the pool then runs as before)
        for (const char* v : {"1", "test"}) {
            put_env("STRATA_NUMA_POOL", "0");
            put_env("STRATA_NUMA_SPLIT", v);
            bool off = false;
            {
                cpu::ExpertPool pool(4, true, true);
                off = !cpu::active_numa_split().on && cpu::active_numa_split().why.empty() && pool.numa_slices() == 0;
            }
            unset_env("STRATA_NUMA_POOL");
            unset_env("STRATA_NUMA_SPLIT");
            if (!off) { std::fprintf(stderr, "STRATA_NUMA_POOL=0 did not switch the split off (STRATA_NUMA_SPLIT=%s)\n", v); return 1; }
        }
        unset_env("STRATA_NUMA_SPLIT");
        cpu::ExpertPool pool(4, true, true);
        const auto& plan = cpu::active_numa_split();
        std::printf("pool tasks: nothing set: split %s%s\n", plan.on ? "on" : "off", plan.why.empty() ? "" : (": " + plan.why).c_str());
        if (!plan.on && !plan.why.empty()) { std::fprintf(stderr, "an automatic split that did not run left a refusal reason\n"); return 1; }
    }
    {   // 0.2.2: a made-up two-node machine (STRATA_TEST_SYSFS_ROOT): the pool's own node lookup, the automatic split, its log lines
        const std::vector<int> cores = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All).worker_cores;
        const int host = cpu::detect_cpu_topology(true, cpu::PoolAffinity::All).host_core;
        if (cores.size() < 4 || host < 0) {
            std::printf("pool tasks: fake two-node machine SKIPPED (needs 4 worker cores and a host core)\n");
        } else {
            namespace fs = std::filesystem;
            const fs::path root = fs::temp_directory_path() / ("strata_pool_fake_sysfs_" + std::to_string((long long) std::time(nullptr)));
            // node k of worker core i: the workers alternate between the nodes, the host core is on node 0
            auto build = [&](int n_nodes) {
                fs::remove_all(root);
                fs::create_directories(root / "devices/system/node");
                std::vector<std::string> list((size_t) n_nodes);
                auto put = [&](int cpu, int node) {
                    fs::create_directories(root / "devices/system/cpu" / ("cpu" + std::to_string(cpu)) / ("node" + std::to_string(node)));
                    list[(size_t) node] += (list[(size_t) node].empty() ? "" : ",") + std::to_string(cpu);
                };
                put(host, 0);
                for (size_t i = 0; i < cores.size(); ++i) put(cores[i], (int) (i % (size_t) n_nodes));
                for (int k = 0; k < n_nodes; ++k) {
                    fs::create_directories(root / "devices/system/node" / ("node" + std::to_string(k)));
                    std::ofstream(root / "devices/system/node" / ("node" + std::to_string(k)) / "cpulist") << list[(size_t) k] << "\n";
                }
            };
            put_env("STRATA_TEST_SYSFS_ROOT", root.string().c_str());
            unset_env("STRATA_NUMA_SPLIT");
            unset_env("STRATA_NUMA_POOL");
            const int workers = (int) std::min<size_t>(cores.size(), 8) & ~1;   // even: the nodes get the same count

            build(2);   // two nodes, nothing set: the split runs by itself
            {
                cpu::ExpertPool pool(workers, true, true);
                const auto& plan = cpu::active_numa_split();
                const bool ok = plan.on && !plan.test && plan.nodes[0] == 0 && plan.nodes[1] == 1 && pool.numa_slices() == 2 &&
                                !plan.cores[0].empty() && !plan.cores[1].empty();
                std::printf("pool tasks: fake two nodes, nothing set: split %s (%zu + %zu cores)\n", plan.on ? "on" : "off",
                            plan.cores[0].size(), plan.cores[1].size());
                if (!ok) { std::fprintf(stderr, "the automatic split did not run on a two-node machine\n"); return 1; }
            }
            put_env("STRATA_NUMA_POOL", "0");   // the off switch
            {
                cpu::ExpertPool pool(workers, true, true);
                if (cpu::active_numa_split().on || pool.numa_slices() != 0) { std::fprintf(stderr, "STRATA_NUMA_POOL=0 did not switch the automatic split off\n"); return 1; }
            }
            unset_env("STRATA_NUMA_POOL");
            put_env("STRATA_EXCHANGE_ROTATE", "1");   // the split cannot run: the pool stays as it was, with no half-made plan
            {
                cpu::ExpertPool pool(workers, true, true);
                if (cpu::active_numa_split().on || pool.numa_slices() != 0 || !cpu::active_numa_split().why.empty()) {
                    std::fprintf(stderr, "an automatic split that cannot run left a plan or a reason behind\n");
                    return 1;
                }
            }
            unset_env("STRATA_EXCHANGE_ROTATE");
            for (int nodes : {1, 3}) {   // one node: the pool before the split; three: not supported, the pool as it was
                build(nodes);
                cpu::ExpertPool pool(workers, true, true);
                if (cpu::active_numa_split().on || pool.numa_slices() != 0) { std::fprintf(stderr, "split on a %d-node machine\n", nodes); return 1; }
            }
            {   // the default worker count and cores of a one-node machine do not depend on the split code at all
                build(1);
                cpu::ExpertPool a(0, true, true);
                const std::vector<int> a_cores = a.worker_cores();
                const int a_workers = a.workers();
                unset_env("STRATA_TEST_SYSFS_ROOT");
                // the real machine may have two NUMA nodes (a two-socket CPU, a container on one): then the automatic split
                // runs and gives the pool the cores of both nodes, which is not what this comparison is about
                put_env("STRATA_NUMA_POOL", "0");
                cpu::ExpertPool b(0, true, true);
                unset_env("STRATA_NUMA_POOL");
                if (a_workers != b.workers() || a_cores != b.worker_cores()) {
                    std::fprintf(stderr, "a one-node fake machine changed the pool's workers or cores\n");
                    return 1;
                }
                std::printf("pool tasks: one node: %d workers and the same cores as with no topology override\n", a_workers);
            }
            unset_env("STRATA_TEST_SYSFS_ROOT");
            fs::remove_all(root);
        }
    }
#endif
    std::printf("pool tasks: %d bitwise comparisons passed, %d of them in NUMA-split mode (%d with modes 0-4 "
                "interleaved)\n", checks + split_checks + mixed_checks, split_checks + mixed_checks, mixed_checks);
    return 0;
}
