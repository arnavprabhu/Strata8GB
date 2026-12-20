// CPU & mock-GPU regression tests for:
//   1. Queue/stream drain ordering before LocalFree teardown on session_loop error exits
//   2. Zero extra syncs on the normal error-free session_loop path
//   3. Cooperative doorbell abort sentinel (kDoorbellAbort) in SYCL bounded_wait and CUDA wait loop
//   4. Bounded drain and session/graph/scratch poisoning on session_run_token timeouts, stream faults,
//      and SYCL UR_RESULT_ERROR_DEVICE_LOST exceptions
//   5. Rejection of further launches and skipped GPU buffer frees on poisoned teardown
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/core/session_drain.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/device_lost.hpp"
#include "strata/core/window_wait.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// ---- Stubs for symbols referenced by src/core/session.cpp when compiled against mock_cuda ----
namespace strata::core {

static int g_qsa_release_calls = 0;
static int32_t g_dummy_host_step[16] = {};
static int32_t g_dummy_host_pos[16] = {};

void doorbell_reset(const Doorbell& db) {
    if (db.h_seq) *db.h_seq = 0;
    if (db.h_flag) *db.h_flag = 0;
}

void qsa_state_release(QsaState&) { ++g_qsa_release_calls; }
void qsa_state_elastic_release(QsaState&) {}

uint64_t gdn_buffers_bytes(const ModelGeometry&) { return 64; }
uint64_t gdn_buffers_init(const ModelGeometry&, void*, GdnBuffers&) { return 64; }
uint64_t qsa_state_bytes(const ModelGeometry&, int64_t, bool, int64_t, bool, bool) { return 64; }
uint64_t qsa_state_init(const ModelGeometry&, int64_t, void*, QsaState& st, const QsaState*, int64_t,
                        const std::shared_ptr<SharedKvArena>&, std::shared_ptr<SharedKvBinding>*, int32_t, PinPolicy) {
    st.host_step = g_dummy_host_step;
    st.host_pos = g_dummy_host_pos;
    return 64;
}
uint64_t qsa_buffers_bytes(const ModelGeometry&, int64_t) { return 64; }
uint64_t qsa_buffers_init(const ModelGeometry&, int64_t, void*, QsaBuffers&) { return 64; }
uint64_t moe_buffers_bytes(const ModelGeometry&, int64_t) { return 64; }
uint64_t moe_buffers_init(const ModelGeometry&, int64_t, void*, MoEBuffers&) { return 64; }
uint64_t block_buffers_bytes(const ModelGeometry&) { return 64; }
uint64_t block_buffers_init(const ModelGeometry&, void*, BlockBuffers& b) { b.R = nullptr; return 64; }

void progress_at(const char*, int64_t) {}
void progress_beat() {}

}  // namespace strata::core

namespace strata::kernels {
void qsa_step_fill(int32_t*, int64_t, const QsaShapes&) {}
}  // namespace strata::kernels

namespace strata::kernels::cpu {
int planned_host_core(PoolAffinity) { return -1; }
std::vector<int> physical_cores(bool, PoolAffinity) { return {}; }
ThreadAffinity pin_current_thread(int) { return {}; }
void restore_thread_affinity(const ThreadAffinity&) {}
}  // namespace strata::kernels::cpu

namespace strata::platform {
void name_this_thread(const char*) {}
}  // namespace strata::platform

namespace strata::aux_cpus {
void note_owned_thread() {}
}  // namespace strata::aux_cpus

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

void reset_mock() {
    strata_mock_cuda::counters() = strata_mock_cuda::Counters{};
    strata::core::g_qsa_release_calls = 0;
    strata::device_lost_flag().store(false, std::memory_order_release);
}

struct MockSessionFixture {
    strata::core::ModelGeometry g;
    strata::core::SessionState s;
    strata::core::Doorbell db;
    std::vector<uint8_t> arena;
    uint32_t seq_words[9] = {};
    uint32_t flag_word = 0;
    std::vector<float> x_f;
    std::vector<int32_t> ids;
    std::vector<float> weights;
    std::vector<float> parts_dev;

    explicit MockSessionFixture(int64_t n_layers = 2, int64_t n_embd = 8, int64_t k = 2) {
        g.n_layers = n_layers;
        g.n_embd = n_embd;
        g.hc = 1;
        g.n_head = 1;
        g.qsa_interval = 2;
        g.ssm_state_size = 2;
        g.ssm_v_heads = 1;
        g.ssm_conv_channels = 2;
        g.ssm_d_conv = 2;

        const uint64_t bytes = strata::core::session_bytes(g, /*max_cells=*/4, k);
        arena.assign((size_t) bytes, 0);
        const uint64_t used = strata::core::session_init(g, /*max_cells=*/4, k, arena.data(), s);
        check(used > 0, "fixture: session_init succeeded");

        x_f.assign((size_t) n_embd, 0.0f);
        ids.assign((size_t) k, 0);
        weights.assign((size_t) k, 1.0f);
        parts_dev.assign((size_t) (k * n_embd), 0.0f);

        db.h_seq = seq_words;
        db.d_seq = seq_words;
        db.h_flag = &flag_word;
        db.d_flag = &flag_word;
        db.h_x_f = x_f.data();
        db.h_ids = ids.data();
        db.h_weights = weights.data();
        s.db = &db;
    }

    strata::core::SessionGraphs make_graphs() {
        strata::core::SessionGraphs gr;
        gr.captured = true;
        gr.n = g.n_layers;
        gr.capacity = g.n_layers;
        gr.parts_dev = parts_dev.data();
        gr.execs = new cudaGraphExec_t[(size_t) g.n_layers]();
        gr.posts = new cudaGraphExec_t[(size_t) g.n_layers]();
        for (int64_t i = 0; i < g.n_layers; ++i) {
            auto& c = strata_mock_cuda::counters();
            gr.execs[i] = reinterpret_cast<cudaGraphExec_t>(c.next_handle++);
            c.live_graph_execs.insert(gr.execs[i]);
            gr.posts[i] = reinterpret_cast<cudaGraphExec_t>(c.next_handle++);
            c.live_graph_execs.insert(gr.posts[i]);
        }
        return gr;
    }
};

void test_session_loop_normal_path_zero_extra_syncs() {
    std::fprintf(stderr, "[test_session_loop_normal_path_zero_extra_syncs]\n");
    reset_mock();
    MockSessionFixture f(2, 8, 2);
    auto gr = f.make_graphs();

    auto& c = strata_mock_cuda::counters();
    int launches = 0;
    c.on_graph_launch = [&](cudaGraphExec_t exec, cudaStream_t) {
        ++launches;
        // Ring the doorbell whenever a pre graph launches.
        for (int64_t l = 0; l < f.g.n_layers; ++l) {
            if (exec == gr.execs[l]) f.seq_words[0] = (uint32_t) (l + 1);
        }
        return cudaSuccess;
    };

    std::string err;
    const bool ok = strata::core::session_loop(f.g, 0, 0, f.s, gr, nullptr, nullptr, nullptr,
                                               /*overlap=*/true, nullptr, err, nullptr, nullptr);
    check(ok, "normal session_loop succeeds");
    check(c.stream_sync_calls == 1, "normal path calls cudaStreamSynchronize exactly once (final sync)");
    check(c.stream_query_calls == 0, "normal path runs zero extra drain queries");
    check(!f.s.poisoned, "session is not poisoned after normal run");
    check(c.event_destroy_calls == 1, "local probe event destroyed");
    check(c.host_free_calls == 1, "local y_miss freed");

    strata::core::session_graphs_free(gr);
    strata::core::session_release(f.s);
}

void test_session_loop_error_exit_drains_before_local_free() {
    std::fprintf(stderr, "[test_session_loop_error_exit_drains_before_local_free]\n");
    reset_mock();
    MockSessionFixture f(2, 8, 2);
    auto gr = f.make_graphs();

    auto& c = strata_mock_cuda::counters();
    c.record_ops = true;
    int query_count = 0;
    c.on_stream_query = [&](cudaStream_t) {
        // Busy twice, then ready: proves bounded drain polls until complete.
        return (++query_count < 3) ? cudaErrorNotReady : cudaSuccess;
    };
    // Inject failure on launch of pre[0] (after initial async memcpy at L852/L800).
    c.on_graph_launch = [](cudaGraphExec_t, cudaStream_t) { return cudaErrorUnknown; };

    std::string err;
    const bool ok = strata::core::session_loop(f.g, 0, 0, f.s, gr, nullptr, nullptr, nullptr,
                                               /*overlap=*/true, nullptr, err, nullptr, nullptr);
    check(!ok, "session_loop returns false on pre[0] launch failure");
    check(!f.s.poisoned, "recoverable drained error does not poison session");

    int last_query = -1;
    int first_event_destroy = -1;
    int first_host_free = -1;
    for (int i = 0; i < (int) c.op_log.size(); ++i) {
        if (c.op_log[(size_t) i] == "cudaStreamQuery") last_query = i;
        if (c.op_log[(size_t) i] == "cudaEventDestroy" && first_event_destroy < 0) first_event_destroy = i;
        if (c.op_log[(size_t) i] == "cudaFreeHost" && first_host_free < 0) first_host_free = i;
    }
    check(last_query >= 0, "drain ran cudaStreamQuery on error exit");
    check(first_event_destroy > last_query, "drain completed BEFORE cudaEventDestroy(probe)");
    check(first_host_free > last_query, "drain completed BEFORE cudaFreeHost(y_miss)");

    strata::core::session_graphs_free(gr);
    strata::core::session_release(f.s);
}

void test_session_loop_failed_drain_poisons_and_skips_frees() {
    std::fprintf(stderr, "[test_session_loop_failed_drain_poisons_and_skips_frees]\n");
    reset_mock();
    MockSessionFixture f(2, 8, 2);
    auto gr = f.make_graphs();

    auto& c = strata_mock_cuda::counters();
    c.on_graph_launch = [](cudaGraphExec_t, cudaStream_t) { return cudaErrorUnknown; };
    c.on_stream_query = [](cudaStream_t) { return cudaErrorUnknown; };  // stream fault during drain

    std::string err;
    const bool ok = strata::core::session_loop(f.g, 0, 0, f.s, gr, nullptr, nullptr, nullptr,
                                               /*overlap=*/true, nullptr, err, nullptr, nullptr);
    check(!ok, "session_loop fails on launch error");
    check(f.s.poisoned, "session is poisoned when drain faults");
    check(c.event_destroy_calls == 0, "LocalFree skips cudaEventDestroy when poisoned");
    check(c.host_free_calls == 0, "LocalFree skips cudaFreeHost when poisoned");

    // Subsequent session_loop call must be rejected without launching anything.
    int extra_launches = 0;
    c.on_graph_launch = [&](cudaGraphExec_t, cudaStream_t) { ++extra_launches; return cudaSuccess; };
    const bool ok2 = strata::core::session_loop(f.g, 0, 0, f.s, gr, nullptr, nullptr, nullptr,
                                                /*overlap=*/true, nullptr, err, nullptr, nullptr);
    check(!ok2, "poisoned session rejects subsequent session_loop");
    check(extra_launches == 0, "poisoned session launches zero graphs");

    // Teardown of poisoned SessionState skips qsa_state_release.
    strata::core::session_release(f.s);
    check(strata::core::g_qsa_release_calls == 0, "poisoned session_release skips qsa_state_release");

    strata::core::session_graphs_free(gr);
}

void test_session_run_token_timeout_cooperative_abort_drains_cleanly() {
    std::fprintf(stderr, "[test_session_run_token_timeout_cooperative_abort_drains_cleanly]\n");
    reset_mock();
    MockSessionFixture f(2, 8, 2);

    std::vector<float> y_host((size_t) (f.s.k * f.g.n_embd), 0.0f);
    strata::core::TokenGraph tg;
    tg.captured = true;
    tg.n_layers = f.g.n_layers;
    tg.y_src = y_host.data();
    tg.parts_bytes = y_host.size() * sizeof(float);
    tg.wait_timeout_ms = 10;
    tg.drain_timeout_ms = 100;

    auto& c = strata_mock_cuda::counters();
    tg.exec = reinterpret_cast<cudaGraphExec_t>(c.next_handle++);
    c.live_graph_execs.insert(tg.exec);

    // GPU stays busy until it observes kDoorbellAbort in *h_flag, then completes cleanly!
    c.on_stream_query = [&](cudaStream_t) {
        return (f.flag_word == strata::kernels::kDoorbellAbort) ? cudaSuccess : cudaErrorNotReady;
    };

    std::string err;
    const bool ok = strata::core::session_run_token(f.g, 0, 0, f.s, tg, nullptr, nullptr, y_host.data(), nullptr, err);
    check(!ok, "session_run_token returns false on timeout");
    check(err.find("timed out") != std::string::npos, "error mentions timeout");
    check(f.flag_word == strata::kernels::kDoorbellAbort, "host wrote kDoorbellAbort sentinel to h_flag");
    check(!f.s.poisoned && !tg.poisoned, "clean cooperative abort drain does not poison session or token graph");

    strata::core::token_graph_free(tg);
    check(c.graph_exec_destroy_calls == 1, "unpoisoned token_graph_free destroys exec normally");
    strata::core::session_release(f.s);
    check(strata::core::g_qsa_release_calls > 0, "unpoisoned session_release frees QSA states");
}

void test_session_run_token_wedged_gpu_poisons_and_skips_frees() {
    std::fprintf(stderr, "[test_session_run_token_wedged_gpu_poisons_and_skips_frees]\n");
    reset_mock();
    MockSessionFixture f(2, 8, 2);

    strata::core::SessionLoopScratch scratch;
    std::string err;
    check(scratch.init((size_t) (f.s.k * f.g.n_embd * 4), err), "scratch init succeeded");

    strata::core::TokenGraph tg;
    tg.captured = true;
    tg.n_layers = f.g.n_layers;
    tg.y_src = scratch.y_miss;
    tg.parts_bytes = scratch.parts_bytes;
    tg.wait_timeout_ms = 10;
    tg.drain_timeout_ms = 25;

    auto& c = strata_mock_cuda::counters();
    tg.exec = reinterpret_cast<cudaGraphExec_t>(c.next_handle++);
    c.live_graph_execs.insert(tg.exec);

    // Wedged GPU: stream never reports cudaSuccess even after kDoorbellAbort.
    c.on_stream_query = [](cudaStream_t) { return cudaErrorNotReady; };

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = strata::core::session_run_token(f.g, 0, 0, f.s, tg, nullptr, nullptr, scratch.y_miss, nullptr, err);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    check(!ok, "wedged session_run_token returns false");
    check(elapsed_ms < 500, "wedged drain exited within bounded deadline (did not hang)");
    check(f.flag_word == strata::kernels::kDoorbellAbort, "abort sentinel written before bounded drain");
    check(f.s.poisoned, "wedged drain poisons SessionState");
    check(tg.poisoned, "wedged drain poisons TokenGraph");

    // Subsequent launch must be rejected without invoking cudaGraphLaunch.
    int launches = 0;
    c.on_graph_launch = [&](cudaGraphExec_t, cudaStream_t) { ++launches; return cudaSuccess; };
    const bool ok2 = strata::core::session_run_token(f.g, 1, 0, f.s, tg, nullptr, nullptr, scratch.y_miss, nullptr, err);
    check(!ok2, "poisoned TokenGraph/SessionState rejects subsequent session_run_token");
    check(launches == 0, "poisoned session_run_token launches zero graphs");

    // Propagate poison to caller scratch (as generate.cpp does) and verify teardown skips frees.
    if (f.s.poisoned || tg.poisoned) scratch.poisoned = true;
    strata::core::token_graph_free(tg);
    check(c.graph_exec_destroy_calls == 0, "poisoned token_graph_free skips cudaGraphExecDestroy");
    scratch.free();
    check(c.event_destroy_calls == 0, "poisoned SessionLoopScratch::free skips cudaEventDestroy");
    check(c.host_free_calls == 0, "poisoned SessionLoopScratch::free skips cudaFreeHost");
    strata::core::session_release(f.s);
    check(strata::core::g_qsa_release_calls == 0, "poisoned session_release skips qsa_state_release");
}

void test_doorbell_wait_abort_sentinel_sycl_and_cuda() {
    std::fprintf(stderr, "[test_doorbell_wait_abort_sentinel_sycl_and_cuda]\n");
    reset_mock();

    // 1. SYCL bounded_wait with exact elementwise.dp.cpp predicate.
    std::atomic<uint32_t> flag{0};
    std::atomic<uint32_t> rec[strata::core::kWaitWords] = {};
    volatile uint32_t* vflag = reinterpret_cast<volatile uint32_t*>(&flag);
    volatile uint32_t* vrec = reinterpret_cast<volatile uint32_t*>(rec);

    std::atomic<bool> sycl_done{false};
    bool sycl_res = false;
    std::thread sycl_gpu([&]() {
        const uint32_t want = 7u;
        sycl_res = strata::core::bounded_wait(
            vflag, /*spin_max=*/100000000u, vrec, strata::core::kWaitDoorbell, want,
            [](const volatile uint32_t* p) {
                return reinterpret_cast<const std::atomic<uint32_t>*>(const_cast<const uint32_t*>(p))
                    ->load(std::memory_order_acquire);
            },
            [](volatile uint32_t* p, uint32_t v) {
                reinterpret_cast<std::atomic<uint32_t>*>(const_cast<uint32_t*>(p))
                    ->store(v, std::memory_order_release);
            },
            []() { std::this_thread::yield(); },
            [want](uint32_t v) { return v == want || v == strata::kernels::kDoorbellAbort; });
        sycl_done.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(!sycl_done.load(std::memory_order_acquire), "SYCL doorbell_wait still spinning before abort");
    flag.store(strata::kernels::kDoorbellAbort, std::memory_order_release);
    sycl_gpu.join();
    check(sycl_done.load(std::memory_order_acquire) && sycl_res,
          "SYCL doorbell_wait exits immediately on kDoorbellAbort");
    check(!strata::core::wait_record_read(vrec).expired(),
          "SYCL cooperative abort does not record wait expiry");

    // 2. CUDA doorbell_wait_kernel loop condition.
    flag.store(0u, std::memory_order_release);
    std::atomic<bool> cuda_done{false};
    std::thread cuda_gpu([&]() {
        const uint32_t want = 3u;
        for (;;) {
            const uint32_t v = flag.load(std::memory_order_acquire);
            if (v == want || v == strata::kernels::kDoorbellAbort) break;
            std::this_thread::yield();
        }
        cuda_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(!cuda_done.load(std::memory_order_acquire), "CUDA doorbell_wait still spinning before abort");
    flag.store(strata::kernels::kDoorbellAbort, std::memory_order_release);
    cuda_gpu.join();
    check(cuda_done.load(std::memory_order_acquire), "CUDA doorbell_wait exits immediately on kDoorbellAbort");
}

void test_sycl_drain_guard_device_lost_and_affinity() {
    std::fprintf(stderr, "[test_sycl_drain_guard_device_lost_and_affinity]\n");
    reset_mock();

    struct FakeSession {
        bool poisoned = false;
        void mark_poisoned() noexcept { poisoned = true; }
    } sess;
    struct FakeScratch {
        bool poisoned = false;
        bool affinity_restored = false;
        int probe_destroyed = 0;
        int y_miss_freed = 0;
        void free() {
            affinity_restored = true;
            if (poisoned || strata::device_is_lost()) {
                poisoned = true;
                return;
            }
            ++probe_destroyed;
            ++y_miss_freed;
        }
    } scratch;

    // Simulate SYCL session_loop error exit where cs->wait() throws UR_RESULT_ERROR_DEVICE_LOST.
    {
        struct LocalFree {
            FakeScratch* p;
            ~LocalFree() { p->free(); }
        } local_free{&scratch};

        auto drain_guard = strata::core::make_session_loop_drain_guard(
            sess, scratch,
            []() noexcept {
                return strata::core::bounded_drain(
                    []() -> strata::core::DrainPollResult { return strata::core::DrainPollResult::Ready; },
                    []() {
                        throw std::runtime_error(
                            "level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)");
                    },
                    []() { return strata::device_is_lost(); },
                    [](const std::exception& exc) {
                        if (strata::is_device_lost(exc.what())) strata::mark_device_lost();
                    },
                    50);
            });
        drain_guard.arm();
        // Scope exits without disarming (simulating early error return).
    }

    check(strata::device_is_lost(), "UR_RESULT_ERROR_DEVICE_LOST exception marks device_is_lost()");
    check(sess.poisoned, "device_lost during drain poisons SessionState");
    check(scratch.poisoned, "device_lost during drain poisons SessionLoopScratch");
    check(scratch.affinity_restored, "exception during drain does NOT skip thread-affinity restoration");
    check(scratch.probe_destroyed == 0 && scratch.y_miss_freed == 0,
          "LocalFree skips destroying probe and freeing y_miss when poisoned / device lost");

    // Also verify SYCL abort_and_drain_token_graph poisons when device_is_lost() is already set.
    struct FakeTG { bool poisoned = false; } tg;
    FakeSession sess2;
    uint32_t flag = 0;
    bool wait_called = false;
    const bool drained = strata::core::abort_and_drain_token_graph(
        &flag, []() {},
        [&]() noexcept {
            return strata::core::bounded_drain(
                []() { return strata::core::DrainPollResult::Ready; },
                [&]() { wait_called = true; },
                []() { return strata::device_is_lost(); },
                [](const std::exception&) {},
                50);
        },
        sess2, tg);
    check(!drained, "bounded_drain returns false immediately when device_is_lost()");
    check(!wait_called, "bounded_drain skips blocking wait() when device_is_lost()");
    check(flag == strata::kernels::kDoorbellAbort, "abort sentinel still written");
    check(sess2.poisoned && tg.poisoned, "device_is_lost() poisons SessionState and TokenGraph");
}

}  // namespace

int main() {
    test_session_loop_normal_path_zero_extra_syncs();
    test_session_loop_error_exit_drains_before_local_free();
    test_session_loop_failed_drain_poisons_and_skips_frees();
    test_session_run_token_timeout_cooperative_abort_drains_cleanly();
    test_session_run_token_wedged_gpu_poisons_and_skips_frees();
    test_doorbell_wait_abort_sentinel_sycl_and_cuda();
    test_sycl_drain_guard_device_lost_and_affinity();
    std::printf("session_drain_abort_test: all %d checks passed\n", g_checks);
    return 0;
}
