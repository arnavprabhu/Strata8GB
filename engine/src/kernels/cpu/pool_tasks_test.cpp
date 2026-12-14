// CPU-only task partition parity. Optional real expert: pool_tasks_test GU_TYPE DOWN_TYPE BLOB_FILE
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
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
    bool strict = false;
    std::vector<const char*> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--strict") == 0) strict = true;
        else pos.push_back(argv[i]);
    }
    if (pos.size() != 0 && pos.size() != 3) return 2;
    const bool has_blob_arg = pos.size() == 3;
    int required_skips = 0;
    // its activation quantiser is the AVX one at least (act_quant_any): a CPU without AVX (Westmere) would stop on an illegal instruction
    if (!cpu::cpu_avx1_ok()) {
        std::printf("pool_tasks_test: no AVX on this CPU, skipped\n");
        return strict ? 1 : 0;
    }
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(has_blob_arg ? std::atoi(pos[0]) : GGML_TYPE_Q4_0,
                         has_blob_arg ? std::atoi(pos[1]) : GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    if (has_blob_arg) {
        std::FILE* file = std::fopen(pos[2], "rb");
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
            // Scalar BF16 router dot-product helper parity against bf16_rows_dot_multi on AVX2 hosts.
            if (n == 7 && cpu::cpu_avx2_ok()) {
                std::vector<uint16_t> finite_router((size_t) ne * cpu::H);
                for (size_t i = 0; i < finite_router.size(); ++i)
                    finite_router[i] = (uint16_t) (0x3c00u + (uint16_t) ((((uint32_t) i) * 2654435761u) >> 24));
                std::vector<float> out_avx2(2 * (size_t) ne, 0.0f);
                std::vector<float> out_scalar(2 * (size_t) ne, 0.0f);
                cpu::bf16_rows_dot_multi(finite_router.data(), ne, cpu::H, px.data(), 2, out_avx2.data());
                cpu::bf16_rows_dot_multi_scalar(finite_router.data(), ne, cpu::H, px.data(), 2, out_scalar.data());
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < out_avx2.size(); ++i) {
                    num += std::fabs((double) out_scalar[i] - (double) out_avx2[i]);
                    den += std::fabs((double) out_avx2[i]);
                }
                const double rel = num / (den + 1e-30);
                if (!(rel < 1e-5)) {
                    std::fprintf(stderr, "bf16_rows_dot_multi_scalar mismatch vs AVX2: rel=%.3e\n", rel);
                    return 1;
                }
                ++checks;
            }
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
            // Sweep both STRATA_POOL_DEP modes (0 and 1) and both static_slices settings (false and true).
            if (n == 7) {
                ScopedEnv saved_dep("STRATA_POOL_DEP");
                ScopedEnv saved_spin("STRATA_POOL_SPIN_US");
                ScopedEnv saved_numa("STRATA_NUMA_POOL");
                put_env("STRATA_POOL_SPIN_US", "0");
                put_env("STRATA_NUMA_POOL", "0");
                for (const char* dep : {"0", "1"}) {
                    put_env("STRATA_POOL_DEP", dep);
                    for (bool static_slices : {false, true})
                    for (bool host : {false, true}) for (int workers : {2, 3}) {
                        cpu::ExpertPool pool(workers, false, host);
                        pool.set_static_slices(static_slices);
                        if (pool.static_slices() != static_slices) {
                            std::fprintf(stderr, "sleeping prefetch parity pool static_slices mismatch (want=%d got=%d)\n",
                                         (int) static_slices, (int) pool.static_slices());
                            return 1;
                        }
                        for (int repeat = 0; repeat < 8; ++repeat) {
                            if (repeat % 2 == 1)
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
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
                            std::fill(out.begin(), out.end(), 0.0f);
                            for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                                std::fill(job.out[t], job.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
                            pool.run_split_multi_native(f, jobs.data(), n);
                            if (!static_slices) {
                                if (dep[0] == '0') {
                                    if (!(pool.ms_multi_down > 0.0)) {
                                        std::fprintf(stderr, "sleeping prefetch dep=0 did not take two-phase path workers=%d host=%d\n",
                                                     workers, host);
                                        return 1;
                                    }
                                } else if (pool.ms_multi_q != 0.0 || pool.ms_multi_down != 0.0) {
                                    std::fprintf(stderr, "sleeping prefetch dep=1 reverted from mode 7 workers=%d host=%d repeat=%d\n",
                                                 workers, host, repeat);
                                    return 1;
                                }
                            }
                            if (std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) != 0) {
                                std::fprintf(stderr, "sleeping prefetch parity mismatch dep=%s static=%d n=%d workers=%d host=%d repeat=%d\n",
                                             dep, (int) static_slices, n, workers, host, repeat);
                                return 1;
                            }
                            ++checks;
                        }
                    }
                }
            }
            // Deterministic L3 prefetch selection: nt = 10 (two 8-token chunks), mixed res_row (resident experts excluded),
            // and q.top = 20 (clamped at 16). Drain prefetch_next via run_range before asserting on recorded q.blob IDs.
            if (n == 7) {
                ScopedEnv saved_numa("STRATA_NUMA_POOL");
                ScopedEnv saved_split("STRATA_NUMA_SPLIT");
                put_env("STRATA_NUMA_POOL", "0");
                unset_env("STRATA_NUMA_SPLIT");
                constexpr int det_ne = 32;
                constexpr int det_nt = 10;
                constexpr int det_k = 10;
                constexpr int det_top = 20;
                auto f32_to_bf16 = [](float v) -> uint16_t {
                    uint32_t u = 0;
                    std::memcpy(&u, &v, sizeof(u));
                    return (uint16_t) (u >> 16);
                };
                std::vector<uint16_t> det_router((size_t) det_ne * cpu::H, 0);
                std::vector<float> det_x((size_t) det_nt * cpu::H, 0.0f);
                std::vector<int32_t> det_res(det_ne, -1);
                for (int e = 0; e < det_ne; e += 4) det_res[(size_t) e] = e / 4;
                for (int t = 0; t < det_nt; ++t) {
                    det_x[(size_t) t * cpu::H + (size_t) t] = 1.0f;
                    for (int e = 0; e < det_ne; ++e) {
                        const int dist = (e + det_ne - (t * 2) % det_ne) % det_ne;
                        det_router[(size_t) e * cpu::H + (size_t) t] = f32_to_bf16((float) (det_ne - dist));
                    }
                }
                // Compute exact expected top-16 non-resident picks using the same voting rule as pool.cpp.
                std::vector<int32_t> votes(det_ne, 0);
                std::vector<int32_t> order(det_ne);
                for (int t = 0; t < det_nt; ++t) {
                    for (int e = 0; e < det_ne; ++e) order[(size_t) e] = e;
                    auto logit = [&](int e) -> float {
                        const int dist = (e + det_ne - (t * 2) % det_ne) % det_ne;
                        return (float) (det_ne - dist);
                    };
                    std::partial_sort(order.begin(), order.begin() + det_k, order.end(), [&](int32_t a, int32_t b) {
                        return logit(a) > logit(b) || (logit(a) == logit(b) && a < b);
                    });
                    for (int r = 0; r < det_k; ++r)
                        if (det_res[(size_t) order[(size_t) r]] < 0) votes[(size_t) order[(size_t) r]] += det_k - r;
                }
                std::vector<int> expected_picks;
                for (int p = 0; p < 16; ++p) {
                    int best = -1;
                    for (int e = 0; e < det_ne; ++e)
                        if (votes[(size_t) e] > 0 && (best < 0 || votes[(size_t) e] > votes[(size_t) best])) best = e;
                    if (best < 0) break;
                    expected_picks.push_back(best);
                    votes[(size_t) best] = 0;
                }
                if (expected_picks.size() != 16) {
                    std::fprintf(stderr, "deterministic prefetch setup expected 16 picks, got %zu\n", expected_picks.size());
                    return 1;
                }
                for (int workers : {2, 3}) {
                    cpu::ExpertPool pool(workers, false, true);
                    std::vector<std::atomic<int>> seen(det_ne);
                    for (int e = 0; e < det_ne; ++e) seen[(size_t) e].store(0, std::memory_order_relaxed);
                    std::atomic<int> total_calls{0};
                    const int target_calls = (int) expected_picks.size() * workers;
                    cpu::ExpertPool::L3Prefetch q;
                    q.router = det_router.data();
                    q.n_embd = cpu::H;
                    q.n_expert = det_ne;
                    q.nt = det_nt;
                    q.k = det_k;
                    q.top = det_top;
                    q.fmt = f;
                    q.blob = [&](int e) -> const uint8_t* {
                        if (e >= 0 && e < det_ne) seen[(size_t) e].fetch_add(1, std::memory_order_relaxed);
                        total_calls.fetch_add(1, std::memory_order_release);
                        return blob.data();
                    };
                    pool.prefetch_next(q, det_x.data(), det_res.data());
                    const auto wait_t0 = std::chrono::steady_clock::now();
                    while (total_calls.load(std::memory_order_acquire) < target_calls &&
                           std::chrono::steady_clock::now() - wait_t0 < std::chrono::seconds(5)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                    // Drain prefetch_next via run_range so all workers have exited prefetch_task before asserting.
                    pool.run_range(2, [](void*, int) {}, nullptr);
                    std::vector<bool> is_expected(det_ne, false);
                    for (int e : expected_picks) is_expected[(size_t) e] = true;
                    for (int e = 0; e < det_ne; ++e) {
                        const int got = seen[(size_t) e].load(std::memory_order_relaxed);
                        const int want = is_expected[(size_t) e] ? workers : 0;
                        if (got != want) {
                            std::fprintf(stderr, "deterministic prefetch mismatch workers=%d expert=%d res=%d got=%d want=%d\n",
                                         workers, e, det_res[(size_t) e], got, want);
                            return 1;
                        }
                    }
                    ++checks;
                }
            }
            // NativeArithmetic::WindowInvariant through run_split_multi_native: every token in a multi-token batch
            // must match its solo (nt = 1) evaluation bit for bit across worker counts, host, tasks, static_slices, and dep modes.
            if (n == 7) {
                ScopedEnv saved_dep("STRATA_POOL_DEP");
                ScopedEnv saved_numa("STRATA_NUMA_POOL");
                put_env("STRATA_NUMA_POOL", "0");
                std::vector<std::vector<float>> solo_ref(cpu::MAXT, std::vector<float>(cpu::H, 0.0f));
                {
                    cpu::ExpertPool solo_pool(2, false, true);
                    for (int t = 0; t < cpu::MAXT; ++t) {
                        cpu::ExpertJobMulti sj;
                        sj.blob = blob.data();
                        sj.nt = 1;
                        sj.nact[0] = act[(size_t) t].data();
                        sj.act[0] = &qact[(size_t) t];
                        sj.out[0] = solo_ref[(size_t) t].data();
                        nan_h(sj.out[0]);
                        solo_pool.run_split_multi_native(f, &sj, 1, cpu::NativeArithmetic::WindowInvariant);
                        for (float v : solo_ref[(size_t) t]) {
                            if (!std::isfinite(v)) {
                                std::fprintf(stderr, "WindowInvariant solo_ref not finite for t=%d\n", t);
                                return 1;
                            }
                        }
                    }
                }
                for (const char* dep : {"0", "1"}) {
                    put_env("STRATA_POOL_DEP", dep);
                    for (bool host : {false, true}) for (int workers : {1, 3})
                    for (int tasks : {0, 1, 41}) for (bool static_slices : {false, true}) {
                        if (static_slices && workers <= 1) continue;
                        cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                        pool.set_static_slices(static_slices);
                        std::fill(out.begin(), out.end(), 0.0f);
                        for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                        pool.run_split_multi_native(f, jobs.data(), n, cpu::NativeArithmetic::WindowInvariant);
                        for (int e = 0; e < n; ++e) {
                            for (int t = 0; t < jobs[e].nt; ++t) {
                                if (!same_h(jobs[e].out[t], solo_ref[(size_t) t].data())) {
                                    std::fprintf(stderr, "WindowInvariant mismatch dep=%s workers=%d host=%d tasks=%d static=%d e=%d t=%d\n",
                                                 dep, workers, host, tasks, (int) static_slices, e, t);
                                    return 1;
                                }
                            }
                        }
                        ++checks;
                    }
                }
            }
            // run_range for 0, 1, and multi-task counts (including under STRATA_POOL_SPIN_US=0).
            if (n == 7) {
                ScopedEnv saved_spin("STRATA_POOL_SPIN_US");
                for (const char* spin : {"", "0"}) {
                    if (spin[0] == '\0') unset_env("STRATA_POOL_SPIN_US");
                    else put_env("STRATA_POOL_SPIN_US", spin);
                    for (bool host : {false, true}) for (int workers : {1, 3}) {
                        cpu::ExpertPool pool(workers, false, host);
                        for (int n_tasks : {0, 1, 2, 7, 64}) {
                            std::vector<std::atomic<int>> hits((size_t) (n_tasks > 0 ? n_tasks : 1));
                            for (auto& h : hits) h.store(0, std::memory_order_relaxed);
                            pool.run_range(n_tasks, [](void* ctx, int i) {
                                auto* arr = static_cast<std::atomic<int>*>(ctx);
                                arr[i].fetch_add(1, std::memory_order_relaxed);
                            }, hits.data());
                            if (n_tasks == 0) {
                                if (hits[0].load(std::memory_order_relaxed) != 0) {
                                    std::fprintf(stderr, "run_range(0) invoked callback (workers=%d host=%d)\n", workers, host);
                                    return 1;
                                }
                            } else {
                                for (int i = 0; i < n_tasks; ++i) {
                                    const int c = hits[(size_t) i].load(std::memory_order_relaxed);
                                    if (c != 1) {
                                        std::fprintf(stderr, "run_range(%d) task %d ran %d times (workers=%d host=%d spin=%s)\n",
                                                     n_tasks, i, c, workers, host, spin);
                                        return 1;
                                    }
                                }
                            }
                            ++checks;
                        }
                        // Null callback must be a safe no-op.
                        pool.run_range(4, nullptr, nullptr);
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
                            // drain_prefetch() when idle must be a safe no-op.
                            pool.drain_prefetch();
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
                // Draining an in-flight prefetch before freeing the router/blob buffers (as ~Drive() does
                // before ~ExpertPool() runs) must ensure no worker reads freed memory or invokes q.blob()
                // after drain_prefetch() returns.
                {
                    ScopedEnv saved_spin("STRATA_POOL_SPIN_US");
                    put_env("STRATA_POOL_SPIN_US", "0");
                    for (int workers : {2, 3, 5}) {
                        cpu::ExpertPool pool(workers, false, false);
                        for (int repeat = 0; repeat < 16; ++repeat) {
                            auto dyn_router = std::make_unique<uint16_t[]>((size_t) ne * cpu::H);
                            std::memcpy(dyn_router.get(), router.data(), (size_t) ne * cpu::H * sizeof(uint16_t));
                            auto dyn_blob = std::make_unique<uint8_t[]>(blob.size());
                            std::memcpy(dyn_blob.get(), blob.data(), blob.size());
                            std::atomic<bool> freed{false};
                            std::atomic<bool> uaf_detected{false};
                            cpu::ExpertPool::L3Prefetch q;
                            q.router = dyn_router.get();
                            q.n_embd = cpu::H;
                            q.n_expert = ne;
                            q.nt = 2;
                            q.k = 10;
                            q.top = 4;
                            q.fmt = f;
                            q.blob = [&freed, &uaf_detected, b = dyn_blob.get()](int) -> const uint8_t* {
                                if (freed.load(std::memory_order_acquire)) {
                                    uaf_detected.store(true, std::memory_order_release);
                                    return nullptr;
                                }
                                return b;
                            };
                            pool.prefetch_next(q, px.data(), res.data());
                            pool.drain_prefetch();
                            // Calling drain_prefetch() a second time while idle is a no-op.
                            pool.drain_prefetch();
                            freed.store(true, std::memory_order_release);
                            dyn_router.reset();
                            dyn_blob.reset();
                            if (uaf_detected.load(std::memory_order_acquire)) {
                                std::fprintf(stderr, "drain_prefetch did not stop workers before buffer free (workers=%d repeat=%d)\n",
                                             workers, repeat);
                                return 1;
                            }
                            ++checks;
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
        // Cross-head interleaving under NUMA split: native modes 5/6 live on the per-slice heads while
        // run_range() (mode 8) and modes 0-4 live on `head_`. Always alternate modes 5/6 with run_range()
        // on AVX2+ hosts, and also alternate modes 0-4 on AVX-512 VBMI hosts.
        const cpu::CpuFeatures feat = cpu::cpu_features();
        if (n == 7) {
            constexpr int kRangeTasks = 17;
            for (bool host : {false, true}) for (int workers : {1, 2, 3, 5})
                for (int tasks : {0, 41}) {
                    cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                    for (int repeat = 0; repeat < 3; ++repeat)
                        for (int step = 0; step < 4; ++step) {
                            bool ok = true;
                            if (step % 2 == 0) {   // mode 8 on `head_`
                                std::vector<std::atomic<int>> hits(kRangeTasks);
                                for (auto& h : hits) h.store(0, std::memory_order_relaxed);
                                pool.run_range(kRangeTasks, [](void* ctx, int i) {
                                    auto* arr = static_cast<std::atomic<int>*>(ctx);
                                    arr[i].fetch_add(1, std::memory_order_relaxed);
                                }, hits.data());
                                for (int i = 0; i < kRangeTasks; ++i)
                                    ok = ok && hits[(size_t) i].load(std::memory_order_relaxed) == 1;
                            } else {   // modes 5/6 on slice heads
                                for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                                pool.run_split_multi_native(f, jobs.data(), n);
                                ok = std::memcmp(ref.data(), out.data(), out.size() * sizeof(float)) == 0;
                            }
                            if (!ok) {
                                std::fprintf(stderr, "numa-split cross-head run_range mismatch step=%d workers=%d host=%d "
                                                     "tasks=%d repeat=%d\n", step, workers, host, tasks, repeat);
                                return 1;
                            }
                            ++mixed_checks;
                        }
                }
        }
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
            std::printf("pool tasks: cross-head run_range (mode 8) interleaved under the split; AVX-512 VBMI modes 0-4 unavailable (%s)\n", feat.reason());
        }
        unset_env("STRATA_NUMA_SPLIT");
        unset_env("STRATA_POOL_SPIN_US");
        if (cpu::active_numa_split().on) { std::fprintf(stderr, "numa-split plan outlived its pool\n"); return 1; }
    }
    if (!has_blob_arg) {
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
                // Q2_0 NativeArithmetic::WindowInvariant bitwise solo parity.
                if (n == 7) {
                    std::vector<std::vector<float>> qsolo_ref(cpu::MAXT, std::vector<float>(cpu::H, 0.0f));
                    {
                        cpu::ExpertPool solo_pool(2, false, true);
                        for (int t = 0; t < cpu::MAXT; ++t) {
                            cpu::ExpertJobMulti sj;
                            sj.blob = qblob.data();
                            sj.nt = 1;
                            sj.nact[0] = qnact[(size_t) t].data();
                            sj.act[0] = &qact[(size_t) t];
                            sj.out[0] = qsolo_ref[(size_t) t].data();
                            nan_h(sj.out[0]);
                            solo_pool.run_split_multi_native(qf, &sj, 1, cpu::NativeArithmetic::WindowInvariant);
                            for (float v : qsolo_ref[(size_t) t]) {
                                if (!std::isfinite(v)) {
                                    std::fprintf(stderr, "q2 WindowInvariant solo_ref not finite (%d/%d t=%d)\n",
                                                 gu_type, d_type, t);
                                    return 1;
                                }
                            }
                        }
                    }
                    for (const char* dep : {"0", "1"}) {
                        put_env("STRATA_POOL_DEP", dep);
                        for (bool host : {false, true}) for (int workers : {1, 3})
                        for (int tasks : {0, 1, 41}) for (bool static_slices : {false, true}) {
                            if (static_slices && workers <= 1) continue;
                            cpu::ExpertPool pool(workers, false, host, cpu::PoolAffinity::All, tasks);
                            pool.set_static_slices(static_slices);
                            std::fill(qout.begin(), qout.end(), 0.0f);
                            for (const auto& job : qjobs) for (int t = 0; t < job.nt; ++t) nan_h(job.out[t]);
                            pool.run_split_multi_native(qf, qjobs.data(), n, cpu::NativeArithmetic::WindowInvariant);
                            for (int e = 0; e < n; ++e) {
                                for (int t = 0; t < qjobs[e].nt; ++t) {
                                    if (!same_h(qjobs[e].out[t], qsolo_ref[(size_t) t].data())) {
                                        std::fprintf(stderr, "q2 WindowInvariant mismatch (%d/%d dep=%s workers=%d host=%d tasks=%d static=%d e=%d t=%d)\n",
                                                     gu_type, d_type, dep, workers, host, tasks, (int) static_slices, e, t);
                                        return 1;
                                    }
                                }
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
        if (cores.size() < 3 || host < 0) {
            std::printf("pool tasks: fake two-node machine SKIPPED (needs 3 worker cores and a host core)\n");
            ++required_skips;
        } else {
            namespace fs = std::filesystem;
            const fs::path root = fs::temp_directory_path() / ("strata_pool_fake_sysfs_" + std::to_string((long long) std::time(nullptr)));
            // Snapshot real topology files before overriding STRATA_TEST_SYSFS_ROOT so detect_cpu_topology
            // observes the exact same physical-core layout under the fake sysfs tree.
            struct SavedTopo { int cpu; long pkg; long core; };
            std::vector<SavedTopo> real_topo;
            for (const auto& l : cpu::logical_cpu_layout()) {
                auto read_sys = [](int c, const char* what) -> long {
                    char p[96];
                    std::snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/%s", c, what);
                    long v = -1;
                    if (std::FILE* fp = std::fopen(p, "r")) {
                        if (std::fscanf(fp, "%ld", &v) != 1) v = -1;
                        std::fclose(fp);
                    }
                    return v;
                };
                real_topo.push_back({l.cpu, read_sys(l.cpu, "physical_package_id"), read_sys(l.cpu, "core_id")});
            }
            // node k of worker core i: the workers alternate between the nodes, the host core is on node 0
            auto build = [&](int n_nodes) {
                fs::remove_all(root);
                fs::create_directories(root / "devices/system/node");
                for (const auto& st : real_topo) {
                    if (st.pkg >= 0 && st.core >= 0) {
                        const fs::path tdir = root / "devices/system/cpu" / ("cpu" + std::to_string(st.cpu)) / "topology";
                        fs::create_directories(tdir);
                        std::ofstream(tdir / "physical_package_id") << st.pkg << "\n";
                        std::ofstream(tdir / "core_id") << st.core << "\n";
                    }
                }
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
            if (!cpu::numa_slices_balanced(2, 1)) {
                std::fprintf(stderr, "numa_slices_balanced(2, 1) unexpectedly returned false\n");
                return 1;
            }
            const int workers = (int) std::min<size_t>(cores.size(), 8) & ~1;   // even: the nodes get the same count

            build(2);   // two nodes, nothing set: the split runs by itself (including balanced 2+1 with 2 workers + host)
            {
                cpu::ExpertPool pool(2, true, true);
                const auto& plan = cpu::active_numa_split();
                const bool ok = plan.on && !plan.test && plan.nodes[0] == 0 && plan.nodes[1] == 1 && pool.numa_slices() == 2 &&
                                plan.cores[0].size() == 2 && plan.cores[1].size() == 1 &&
                                cpu::numa_slices_balanced((int) plan.cores[0].size(), (int) plan.cores[1].size());
                std::printf("pool tasks: fake two nodes (2+1), nothing set: split %s (%zu + %zu cores)\n",
                            plan.on ? "on" : "off", plan.cores[0].size(), plan.cores[1].size());
                if (!ok) { std::fprintf(stderr, "the automatic 2+1 split did not run on a two-node machine\n"); return 1; }
            }
            {
                cpu::ExpertPool pool(workers, true, true);
                const auto& plan = cpu::active_numa_split();
                const bool ok = plan.on && !plan.test && plan.nodes[0] == 0 && plan.nodes[1] == 1 && pool.numa_slices() == 2 &&
                                !plan.cores[0].empty() && !plan.cores[1].empty() &&
                                cpu::numa_slices_balanced((int) plan.cores[0].size(), (int) plan.cores[1].size());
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
                const int w = nodes == 3 ? std::max(workers, 3) : workers;
                cpu::ExpertPool pool(w, true, true);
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
    if (mixed_checks == 0) ++required_skips;
    std::printf("pool tasks: %d bitwise comparisons passed, %d of them in NUMA-split mode (%d cross-head "
                "interleaved)\n", checks + split_checks + mixed_checks, split_checks + mixed_checks, mixed_checks);
    if (strict && required_skips > 0) {
        std::fprintf(stderr, "pool_tasks_test: strict mode failed (%d required sub-suite(s) skipped)\n", required_skips);
        return 1;
    }
    return 0;
}
