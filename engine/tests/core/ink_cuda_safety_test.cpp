// CPU-verifiable regression tests for Inkling2 CUDA backend safety fixes:
//   1. Top-k scratch allocation failure propagation (ink_topk_prepare_and_run / ink_topk_buffers_ready)
//      on both the chunked all_sf4_vram path and the main candidate emission path, ensuring unpack_cands
//      is never called with null h_out/h_fin buffers and errors propagate cleanly.
//   2. RAII MoE profiler hook registration (InkMoeHookGuard / ink_moe_mark) across init retry on
//      InkAllocFailure, cleanup/destructor teardown, and multi-runner isolation.
#include "strata/inkling2/ink_moe_hook.hpp"
#include "strata/inkling2/ink_topk_guard.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
    std::fprintf(stderr, "  ok: %s\n", label);
}

// Mirrors InkTopkScratch's allocation/free contract from engine/src/inkling2/cuda/ink_topk.cuh
// against tests/core/mock_cuda/cuda_runtime.h so we can deterministically inject OOM on any
// cudaMalloc or cudaMallocHost call without needing a GPU.
struct MockTopkScratch {
    static constexpr int kSlices = 128;
    static constexpr int kCand = 128;

    uint64_t* d_p1 = nullptr;
    uint64_t* d_p2 = nullptr;
    uint64_t* d_out = nullptr;
    int* d_fin = nullptr;
    uint64_t* h_out = nullptr;
    int* h_fin = nullptr;
    int cap = 0;

    ~MockTopkScratch() { free_all(); }

    void free_all() {
        if (d_p1) cudaFree(d_p1);
        if (d_p2) cudaFree(d_p2);
        if (d_out) cudaFree(d_out);
        if (d_fin) cudaFree(d_fin);
        if (h_out) cudaFreeHost(h_out);
        if (h_fin) cudaFreeHost(h_fin);
        d_p1 = d_p2 = d_out = nullptr;
        d_fin = nullptr;
        h_out = nullptr;
        h_fin = nullptr;
        cap = 0;
    }

    bool ensure(int rows) {
        if (rows <= cap) return true;
        free_all();
        const int c = rows < 64 ? 64 : rows;
        if (cudaMalloc(reinterpret_cast<void**>(&d_p1), (size_t)c * kSlices * kCand * 8) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_p2), (size_t)c * 8 * kCand * 8) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_out), (size_t)c * kCand * 8) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d_fin), (size_t)c * sizeof(int)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&h_out), (size_t)c * kCand * 8) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&h_fin), (size_t)c * sizeof(int)) != cudaSuccess) {
            cudaGetLastError();
            free_all();
            return false;
        }
        cap = c;
        return true;
    }
};

void reset_mock_cuda() {
    strata_mock_cuda::counters() = strata_mock_cuda::Counters{};
}

// Simulates both the chunked all_sf4_vram path and main path of emit_selected_logits.
bool run_emit_sim(
    MockTopkScratch& topk,
    bool all_sf4_vram,
    int n_cand,
    int n_full,
    bool fail_run,
    int& run_calls,
    int& unpack_calls,
    std::string& err) {
    const int n_tot = n_cand + n_full;
    if (n_tot == 0) return true;

    auto unpack_cands = [&](int /*c_off*/, int c_n) {
        // Must never be reached with null host staging pointers!
        check(topk.h_out != nullptr && topk.h_fin != nullptr, "unpack_cands sees non-null h_out and h_fin");
        check(c_n > 0, "unpack_cands sees positive c_n");
        ++unpack_calls;
    };

    if (all_sf4_vram && n_tot > 4) {
        for (int o0 = 0; o0 < n_tot; o0 += 4) {
            const int oc = std::min(4, n_tot - o0);
            const int c_n = (o0 < n_cand) ? std::min(oc, n_cand - o0) : 0;
            bool cands_ready = false;
            if (c_n > 0) {
                if (!strata::ink::ink_topk_prepare_and_run(
                        topk, c_n,
                        [&]() {
                            ++run_calls;
                            return !fail_run;
                        },
                        err)) {
                    return false;
                }
                cands_ready = true;
            }
            if (cands_ready && strata::ink::ink_topk_buffers_ready(topk, c_n)) {
                unpack_cands(o0, c_n);
            }
        }
        return true;
    }

    bool cands_ready = false;
    if (n_cand > 0) {
        if (!strata::ink::ink_topk_prepare_and_run(
                topk, n_cand,
                [&]() {
                    ++run_calls;
                    return !fail_run;
                },
                err)) {
            return false;
        }
        cands_ready = true;
    }
    if (cands_ready && strata::ink::ink_topk_buffers_ready(topk, n_cand)) {
        unpack_cands(0, n_cand);
    }
    return true;
}

void test_topk_alloc_failure_chunked_path() {
    std::fprintf(stderr, "[test_topk_alloc_failure_chunked_path]\n");
    reset_mock_cuda();
    // Fail the 1st cudaMallocHost inside InkTopkScratch::ensure (after 4 device allocs succeed)
    strata_mock_cuda::counters().fail_host_alloc_on = 1;

    MockTopkScratch topk;
    int run_calls = 0;
    int unpack_calls = 0;
    std::string err;

    const bool ok = run_emit_sim(topk, /*all_sf4_vram=*/true, /*n_cand=*/6, /*n_full=*/2,
                                 /*fail_run=*/false, run_calls, unpack_calls, err);
    check(!ok, "chunked all_sf4_vram path returns false on ensure() failure");
    check(!err.empty(), "chunked all_sf4_vram path sets non-empty err");
    check(run_calls == 0, "chunked all_sf4_vram path skips topk.run() when ensure() fails");
    check(unpack_calls == 0, "chunked all_sf4_vram path never calls unpack_cands when ensure() fails");
    check(topk.h_out == nullptr && topk.h_fin == nullptr && topk.cap == 0,
          "failed ensure() leaves topk host buffers null and cap 0");
    check(strata_mock_cuda::counters().live_device_allocs.empty(), "zero leaked device allocs");
    check(strata_mock_cuda::counters().live_host_allocs.empty(), "zero leaked host allocs");
}

void test_topk_alloc_failure_main_path() {
    std::fprintf(stderr, "[test_topk_alloc_failure_main_path]\n");
    reset_mock_cuda();
    // Fail the 3rd cudaMalloc inside InkTopkScratch::ensure
    strata_mock_cuda::counters().fail_device_alloc_on = 3;

    MockTopkScratch topk;
    int run_calls = 0;
    int unpack_calls = 0;
    std::string err;

    const bool ok = run_emit_sim(topk, /*all_sf4_vram=*/false, /*n_cand=*/8, /*n_full=*/0,
                                 /*fail_run=*/false, run_calls, unpack_calls, err);
    check(!ok, "main path returns false on ensure() failure");
    check(!err.empty(), "main path sets non-empty err");
    check(run_calls == 0, "main path skips topk.run() when ensure() fails");
    check(unpack_calls == 0, "main path never calls unpack_cands when ensure() fails");
    check(topk.h_out == nullptr && topk.h_fin == nullptr && topk.cap == 0,
          "failed ensure() leaves topk host buffers null and cap 0");
    check(strata_mock_cuda::counters().live_device_allocs.empty(), "zero leaked device allocs");
    check(strata_mock_cuda::counters().live_host_allocs.empty(), "zero leaked host allocs");
}

void test_topk_run_failure_and_null_guard() {
    std::fprintf(stderr, "[test_topk_run_failure_and_null_guard]\n");
    reset_mock_cuda();

    {
        MockTopkScratch topk;
        int run_calls = 0;
        int unpack_calls = 0;
        std::string err;

        const bool ok = run_emit_sim(topk, /*all_sf4_vram=*/false, /*n_cand=*/4, /*n_full=*/1,
                                     /*fail_run=*/true, run_calls, unpack_calls, err);
        check(!ok, "failed run returns false");
        check(!err.empty(), "failed run sets non-empty err");
        check(run_calls == 1, "run was attempted once");
        check(unpack_calls == 0, "unpack_cands not called when run fails");
    }

    {
        // Even if ensure() succeeds, a healthy run calls unpack_cands for every candidate chunk
        MockTopkScratch topk;
        int run_calls = 0;
        int unpack_calls = 0;
        std::string err;

        const bool ok = run_emit_sim(topk, /*all_sf4_vram=*/true, /*n_cand=*/6, /*n_full=*/2,
                                     /*fail_run=*/false, run_calls, unpack_calls, err);
        check(ok, "healthy chunked all_sf4_vram path returns true");
        check(err.empty(), "healthy chunked path leaves err empty");
        check(run_calls == 2, "6 candidate rows in chunks of 4 runs topk twice (4 + 2)");
        check(unpack_calls == 2, "unpack_cands called twice on healthy chunked path");
    }

    {
        // Defensive guard: if ensure() returns true but leaves h_out or h_fin null, reject safely
        struct BrokenScratch {
            uint64_t* h_out = nullptr;
            int* h_fin = nullptr;
            bool ensure(int) { return true; }
        } broken;
        std::string err;
        int run_calls = 0;
        const bool ok = strata::ink::ink_topk_prepare_and_run(
            broken, 1, [&]() { ++run_calls; return true; }, err);
        check(!ok, "broken scratch with null h_out/h_fin fails prepare_and_run");
        check(!err.empty(), "broken scratch sets non-empty err");
        check(run_calls == 0, "broken scratch never invokes run_fn");
    }

    check(strata_mock_cuda::counters().live_device_allocs.empty(), "zero leaked device allocs after scope");
    check(strata_mock_cuda::counters().live_host_allocs.empty(), "zero leaked host allocs after scope");
}

struct FakeRunner {
    bool alive = true;
    std::vector<int> tags;

    ~FakeRunner() { alive = false; }

    void prof_mark_end(int tag) {
        // Any call after destruction would fail immediately (and trigger ASan/UBSan on freed heap object)
        check(alive, "prof_mark_end only called on live runner");
        tags.push_back(tag);
    }
};

struct FakeAllocFailure : std::runtime_error {
    explicit FakeAllocFailure(const char* m) : std::runtime_error(m) {}
};

// Mirrors engine/src/inkling2/cuda/ink_moe_cuda.cuh:L4227-L4229
strata::ink::InkMoeHookFn g_test_moe_hook = nullptr;
void* g_test_moe_hook_ctx = nullptr;
void test_ink_moe_mark(int tag) {
    if (g_test_moe_hook) g_test_moe_hook(tag, g_test_moe_hook_ctx);
}

void fake_prof_hook(int tag, void* ctx) {
    static_cast<FakeRunner*>(ctx)->prof_mark_end(8 + tag);
}

void test_prof_hook_retry_lifecycle() {
    std::fprintf(stderr, "[test_prof_hook_retry_lifecycle]\n");
    g_test_moe_hook = nullptr;
    g_test_moe_hook_ctx = nullptr;

    std::unique_ptr<FakeRunner> runner;
    strata::ink::InkMoeHookGuard hook_guard;

    // Attempt 1: binds runner, then init throws FakeAllocFailure -> must clear globals before runner.reset()
    int attempt = 0;
    for (;;) {
        ++attempt;
        hook_guard.reset();
        runner = std::make_unique<FakeRunner>();
        hook_guard.bind(g_test_moe_hook, g_test_moe_hook_ctx, fake_prof_hook, runner.get());
        check(g_test_moe_hook == fake_prof_hook, "hook installed on attempt");
        check(g_test_moe_hook_ctx == runner.get(), "hook ctx points to current runner");

        try {
            if (attempt == 1) throw FakeAllocFailure("simulated OOM on chunk 512");
            break;
        } catch (const FakeAllocFailure&) {
            hook_guard.reset();
            check(g_test_moe_hook == nullptr, "catch resets g_ink_moe_hook before runner.reset()");
            check(g_test_moe_hook_ctx == nullptr, "catch resets g_ink_moe_hook_ctx before runner.reset()");
            runner.reset();
            // Must be a safe no-op after runner is destroyed
            test_ink_moe_mark(0);
        }
    }

    check(attempt == 2, "retried and succeeded on attempt 2");
    check(g_test_moe_hook_ctx == runner.get(), "hook ctx points to surviving runner");
    test_ink_moe_mark(1);
    check(runner->tags.size() == 1 && runner->tags[0] == 9, "ink_moe_mark routes to live runner on attempt 2");

    // Simulate cleanup(): reset guard before destroying runner
    hook_guard.reset();
    check(g_test_moe_hook == nullptr, "cleanup resets g_ink_moe_hook before runner.reset()");
    check(g_test_moe_hook_ctx == nullptr, "cleanup resets g_ink_moe_hook_ctx before runner.reset()");
    runner.reset();
    test_ink_moe_mark(0);
}

void test_prof_hook_destructor_and_multi_runner_isolation() {
    std::fprintf(stderr, "[test_prof_hook_destructor_and_multi_runner_isolation]\n");
    g_test_moe_hook = nullptr;
    g_test_moe_hook_ctx = nullptr;

    // Scope-exit RAII teardown: guard declared after runner is destroyed before runner
    {
        auto runner = std::make_unique<FakeRunner>();
        strata::ink::InkMoeHookGuard guard(g_test_moe_hook, g_test_moe_hook_ctx, fake_prof_hook, runner.get());
        check(guard.active(), "guard is active after construction");
        test_ink_moe_mark(2);
        check(runner->tags.size() == 1 && runner->tags[0] == 10, "hook invoked while guard alive");
    }
    check(g_test_moe_hook == nullptr, "destructor clears g_ink_moe_hook");
    check(g_test_moe_hook_ctx == nullptr, "destructor clears g_ink_moe_hook_ctx");
    test_ink_moe_mark(0);

    // Multi-runner isolation: destroying runner A must not disturb active runner B
    auto runner_a = std::make_unique<FakeRunner>();
    auto runner_b = std::make_unique<FakeRunner>();
    auto guard_a = std::make_unique<strata::ink::InkMoeHookGuard>(
        g_test_moe_hook, g_test_moe_hook_ctx, fake_prof_hook, runner_a.get());
    auto guard_b = std::make_unique<strata::ink::InkMoeHookGuard>(
        g_test_moe_hook, g_test_moe_hook_ctx, fake_prof_hook, runner_b.get());

    check(g_test_moe_hook_ctx == runner_b.get(), "runner B owns global hook");
    check(!guard_a->active() && guard_b->active(), "only guard B reports active");

    // Destroy runner A and its guard
    guard_a.reset();
    runner_a.reset();
    check(g_test_moe_hook == fake_prof_hook, "destroying runner A keeps runner B's hook");
    check(g_test_moe_hook_ctx == runner_b.get(), "destroying runner A keeps runner B's ctx");
    test_ink_moe_mark(3);
    check(runner_b->tags.size() == 1 && runner_b->tags[0] == 11, "runner B still receives marks");

    // Move semantics: moving guard B transfers ownership without clearing globals
    strata::ink::InkMoeHookGuard moved_b(std::move(*guard_b));
    guard_b.reset();
    check(g_test_moe_hook == fake_prof_hook, "destroying moved-from guard does not clear hook");
    check(g_test_moe_hook_ctx == runner_b.get(), "destroying moved-from guard does not clear ctx");

    moved_b.reset();
    check(g_test_moe_hook == nullptr, "resetting moved-to guard clears g_ink_moe_hook");
    check(g_test_moe_hook_ctx == nullptr, "resetting moved-to guard clears g_ink_moe_hook_ctx");
    runner_b.reset();
    test_ink_moe_mark(0);
}

}  // namespace

int main() {
    test_topk_alloc_failure_chunked_path();
    test_topk_alloc_failure_main_path();
    test_topk_run_failure_and_null_guard();
    test_prof_hook_retry_lifecycle();
    test_prof_hook_destructor_and_multi_runner_isolation();
    std::printf("ink_cuda_safety_test: OK (%d checks)\n", g_checks);
    return 0;
}
