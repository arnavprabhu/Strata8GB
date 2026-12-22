// CPU-verifiable regression tests for SessionGraphs capacity tracking, session_graphs_free bounds/null checks,
// and error-path rollback in session_capture (src/core/session.cpp) against tests/core/mock_cuda/cuda_runtime.h.
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

struct CallbackControl {
    int pre_calls = 0;
    int post_calls = 0;
    int fail_pre_on = -1;
    int fail_post_on = -1;
};

CallbackControl g_cb;

void reset_state() {
    strata_mock_cuda::counters() = strata_mock_cuda::Counters{};
    g_cb = CallbackControl{};
}

int g_checks = 0;
void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
    std::fprintf(stderr, "  ok: %s\n", label);
}

void check_no_leaks_or_bad_destroys(const char* prefix) {
    const auto& c = strata_mock_cuda::counters();
    std::string p(prefix);
    check(c.live_streams.empty(), (p + ": no leaked streams").c_str());
    check(c.active_captures.empty(), (p + ": no active captures").c_str());
    check(c.live_graphs.empty(), (p + ": no leaked graphs").c_str());
    check(c.live_graph_execs.empty(), (p + ": no leaked graph execs").c_str());
    check(c.null_stream_destroy_calls == 0, (p + ": zero null stream destroys").c_str());
    check(c.invalid_stream_destroy_calls == 0, (p + ": zero invalid stream destroys").c_str());
    check(c.null_graph_destroy_calls == 0, (p + ": zero null graph destroys").c_str());
    check(c.invalid_graph_destroy_calls == 0, (p + ": zero invalid graph destroys").c_str());
    check(c.null_graph_exec_destroy_calls == 0, (p + ": zero null graph exec destroys").c_str());
    check(c.invalid_graph_exec_destroy_calls == 0, (p + ": zero invalid graph exec destroys").c_str());
}

void check_graphs_reset(const strata::core::SessionGraphs& gr, const char* prefix) {
    std::string p(prefix);
    check(gr.execs == nullptr, (p + ": execs reset to nullptr").c_str());
    check(gr.posts == nullptr, (p + ": posts reset to nullptr").c_str());
    check(gr.preA == nullptr, (p + ": preA reset to nullptr").c_str());
    check(gr.preB == nullptr, (p + ": preB reset to nullptr").c_str());
    bool all_preP_null = true;
    for (int k = 0; k < 5; ++k) {
        if (gr.preP[k] != nullptr) all_preP_null = false;
    }
    check(all_preP_null, (p + ": preP[0..4] reset to nullptr").c_str());
    check(gr.parts_dev == nullptr, (p + ": parts_dev reset to nullptr").c_str());
    check(gr.n == 0, (p + ": n reset to 0").c_str());
    check(gr.capacity == 0, (p + ": capacity reset to 0").c_str());
    check(!gr.captured, (p + ": captured reset to false").c_str());
    check(!gr.split_captured, (p + ": split_captured reset to false").c_str());
}

struct TestEnv {
    strata::core::ModelGeometry g;
    strata::core::WeightTable wt;
    strata::core::SessionState s;
    std::vector<strata::core::QsaState> qsa_states;
    std::vector<float> gdn_state;
    float dummy_parts = 0.0f;

    explicit TestEnv(int64_t n_layers = 6, int64_t qsa_interval = 3) {
        g.n_layers = n_layers;
        g.qsa_interval = qsa_interval;
        g.ssm_state_size = 2;
        g.ssm_v_heads = 2;
        g.ssm_conv_channels = 2;
        g.ssm_d_conv = 2;

        const int64_t n_qsa = std::max<int64_t>(g.n_qsa_layers(), 1);
        qsa_states.resize((size_t) n_qsa);
        s.qsa_states = qsa_states.data();
        s.qsa_ord0 = 0;
        s.qsa_alloc = n_qsa;

        const uint64_t per_gdn =
            (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size +
            (uint64_t) g.ssm_conv_channels * (uint64_t) (g.ssm_d_conv - 1);
        gdn_state.resize((size_t) (per_gdn * (uint64_t) std::max<int64_t>(n_layers, 1)), 0.0f);
        s.gdn_state = gdn_state.data();
        s.gdn_ord0 = 0;
        s.gdn_alloc = n_layers;
    }

    void configure_range(int64_t layer_lo, int64_t layer_hi) {
        const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
        s.layer_lo = layer_lo;
        s.layer_hi = layer_hi;
        s.qsa_ord0 = layer_lo / I;
        int64_t gdn_before = 0;
        for (int64_t l = 0; l < layer_lo; ++l) {
            if (!strata::core::is_qsa_layer(g, l)) ++gdn_before;
        }
        s.gdn_ord0 = gdn_before;
    }
};

}  // namespace

namespace strata::core {

bool block_layer_pre(const WeightTable&, const ModelGeometry&, int64_t, int64_t, int32_t,
                     const GdnBuffers&, const QsaState&, const QsaBuffers&, const MoEBuffers&,
                     int64_t, const BlockBuffers&, void*, std::string& err, const Doorbell*,
                     const PleRun*, int, int) {
    ++g_cb.pre_calls;
    if (g_cb.fail_pre_on == g_cb.pre_calls) {
        err = "injected pre failure";
        return false;
    }
    return true;
}

bool block_layer_post(const WeightTable&, const ModelGeometry&, int64_t, int64_t,
                      const MoEBuffers&, const BlockBuffers&, const float*, void*,
                      std::string& err) {
    ++g_cb.post_calls;
    if (g_cb.fail_post_on == g_cb.post_calls) {
        err = "injected post failure";
        return false;
    }
    return true;
}

}  // namespace strata::core

namespace strata::kernels {

void* qsa_e12_decode_set_capture_key(void* key) {
    static thread_local void* cur = nullptr;
    void* prev = cur;
    cur = key;
    return prev;
}

bool qsa_e12_decode_prepare_scratch(int, void*, int64_t, int64_t) { return true; }

void qsa_e12_decode_release_scratch(int, void*) {}

}  // namespace strata::kernels

namespace {

using namespace strata::core;

void test_nonzero_layer_lo_nonsplit_and_double_free() {
    std::fprintf(stderr, "[test_nonzero_layer_lo_nonsplit_and_double_free]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(2, 5);
    SessionGraphs gr;
    std::string err;

    check(session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/false, 2, 5),
          "capture [2, 5) non-split succeeds");
    check(gr.captured, "gr.captured is true");
    check(gr.n == 3, "gr.n equals captured layer count (3)");
    check(gr.capacity == 6, "gr.capacity equals g.n_layers (6)");
    check(strata_mock_cuda::counters().live_graph_execs.size() == 6, "3 layers * 2 execs live");
    check(strata_mock_cuda::counters().live_streams.empty(), "no streams live after capture");
    check(strata_mock_cuda::counters().live_graphs.empty(), "no graphs live after capture");

    session_graphs_free(gr);
    check_graphs_reset(gr, "after first free");
    check_no_leaks_or_bad_destroys("after first free");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 6, "all 6 execs destroyed");

    session_graphs_free(gr);
    check_graphs_reset(gr, "after double free");
    check_no_leaks_or_bad_destroys("after double free");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 6, "double free destroys nothing");
}

void test_nonzero_layer_lo_split() {
    std::fprintf(stderr, "[test_nonzero_layer_lo_split]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(2, 5);
    SessionGraphs gr;
    std::string err;

    check(session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/true, 2, 5),
          "capture [2, 5) split succeeds");
    check(gr.captured && gr.split_captured, "gr.captured and gr.split_captured are true");
    check(gr.n == 3, "gr.n == 3");
    check(gr.capacity == 6, "gr.capacity == 6");
    check(strata_mock_cuda::counters().live_graph_execs.size() == 27, "3 layers * 9 execs live");

    session_graphs_free(gr);
    check_graphs_reset(gr, "split teardown");
    check_no_leaks_or_bad_destroys("split teardown");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 27, "all 27 execs destroyed");
}

void test_empty_layer_range() {
    std::fprintf(stderr, "[test_empty_layer_range]\n");
    for (int tc = 0; tc < 2; ++tc) {
        reset_state();
        TestEnv env(6, 3);
        const int64_t lo = tc == 0 ? 4 : 5;
        const int64_t hi = tc == 0 ? 4 : 3;
        SessionGraphs gr;
        std::string err;

        check(session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/true, lo, hi),
              "empty layer range capture succeeds");
        check(gr.captured && gr.n == 0 && gr.capacity == 6, "empty range sets n=0 and capacity=6");
        check(strata_mock_cuda::counters().live_graph_execs.empty(), "zero execs created for empty range");

        session_graphs_free(gr);
        check_graphs_reset(gr, "empty range free");
        check_no_leaks_or_bad_destroys("empty range free");
    }
}

void test_legacy_fallback_without_capacity() {
    std::fprintf(stderr, "[test_legacy_fallback_without_capacity]\n");
    reset_state();
    SessionGraphs gr;
    gr.n = 3;
    gr.capacity = 0;  // simulate caller populating SessionGraphs without setting capacity
    gr.execs = new cudaGraphExec_t[3]();
    gr.posts = new cudaGraphExec_t[3]();

    auto make_exec = [&]() -> cudaGraphExec_t {
        cudaStream_t cs = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamCreate(&cs) == cudaSuccess, "legacy helper stream create");
        check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "legacy helper begin");
        check(cudaStreamEndCapture(cs, &graph) == cudaSuccess, "legacy helper end");
        check(cudaStreamDestroy(cs) == cudaSuccess, "legacy helper stream destroy");
        check(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "legacy helper instantiate");
        check(cudaGraphDestroy(graph) == cudaSuccess, "legacy helper graph destroy");
        return exec;
    };

    gr.execs[0] = nullptr;  // verify null check in execs fallback path
    gr.execs[1] = make_exec();
    gr.execs[2] = make_exec();
    gr.posts[0] = make_exec();
    gr.posts[1] = nullptr;
    gr.posts[2] = nullptr;

    session_graphs_free(gr);
    check_graphs_reset(gr, "legacy fallback");
    check_no_leaks_or_bad_destroys("legacy fallback");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 3, "only non-null execs destroyed");
}

void test_begin_capture_failure() {
    std::fprintf(stderr, "[test_begin_capture_failure]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(2, 5);
    strata_mock_cuda::counters().fail_stream_begin_capture_on = 4;  // layer 3 post
    SessionGraphs gr;
    std::string err;

    check(!session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/false, 2, 5),
          "begin capture failure returns false");
    check(!err.empty(), "begin capture failure populates err");
    check_graphs_reset(gr, "begin capture failure");
    check_no_leaks_or_bad_destroys("begin capture failure");
    check(strata_mock_cuda::counters().stream_create_calls == 4, "4 streams created");
    check(strata_mock_cuda::counters().stream_destroy_calls == 4, "all 4 streams destroyed");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 3, "3 prior execs rolled back");
}

void test_mid_layer_pre_callback_failure() {
    std::fprintf(stderr, "[test_mid_layer_pre_callback_failure]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(1, 5);
    // In split mode, each layer makes 8 block_layer_pre calls (pre, preA, preB, preP[0..4]) and 1 post call.
    // Fail on the 11th pre call: layer 1 completes (8 pre, 1 post), layer 2 completes pre + post + preA, fails in preB.
    g_cb.fail_pre_on = 11;
    SessionGraphs gr;
    std::string err;

    check(!session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/true, 1, 5),
          "mid-layer pre callback failure returns false");
    check(err.find("injected pre failure") != std::string::npos, "err preserves callback message");
    check_graphs_reset(gr, "mid-layer pre callback failure");
    check_no_leaks_or_bad_destroys("mid-layer pre callback failure");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 12,
          "9 execs from layer 1 + 3 execs from layer 2 rolled back");
}

void test_mid_layer_post_callback_failure() {
    std::fprintf(stderr, "[test_mid_layer_post_callback_failure]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(2, 5);
    g_cb.fail_post_on = 2;  // layer 2 succeeds (2 execs), layer 3 pre succeeds (1 exec), layer 3 post fails
    SessionGraphs gr;
    std::string err;

    check(!session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/false, 2, 5),
          "mid-layer post callback failure returns false");
    check(err.find("injected post failure") != std::string::npos, "err preserves post callback message");
    check_graphs_reset(gr, "mid-layer post callback failure");
    check_no_leaks_or_bad_destroys("mid-layer post callback failure");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 3, "3 partial execs rolled back");
}

void test_end_capture_failure_with_nonnull_graph() {
    std::fprintf(stderr, "[test_end_capture_failure_with_nonnull_graph]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(2, 5);
    auto& c = strata_mock_cuda::counters();
    c.fail_stream_end_capture_on = 3;  // layer 3 pre
    c.end_capture_returns_graph_on_fail = true;
    SessionGraphs gr;
    std::string err;

    check(!session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/false, 2, 5),
          "end capture failure returns false");
    check(!err.empty(), "end capture failure populates err");
    check_graphs_reset(gr, "end capture failure");
    check_no_leaks_or_bad_destroys("end capture failure");
    check(c.graph_destroy_calls == 3, "2 prior graphs + 1 non-null error graph destroyed");
    check(c.graph_exec_destroy_calls == 2, "2 prior execs rolled back");
}

void test_instantiate_failure() {
    std::fprintf(stderr, "[test_instantiate_failure]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(2, 5);
    strata_mock_cuda::counters().fail_graph_instantiate_on = 4;  // layer 3 post
    SessionGraphs gr;
    std::string err;

    check(!session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/false, 2, 5),
          "instantiate failure returns false");
    check(!err.empty(), "instantiate failure populates err");
    check_graphs_reset(gr, "instantiate failure");
    check_no_leaks_or_bad_destroys("instantiate failure");
    check(strata_mock_cuda::counters().graph_destroy_calls == 4, "all 4 graphs destroyed");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 3, "3 prior execs rolled back");
}

void test_stream_create_failure() {
    std::fprintf(stderr, "[test_stream_create_failure]\n");
    reset_state();
    TestEnv env(6, 3);
    env.configure_range(2, 5);
    strata_mock_cuda::counters().fail_stream_create_on = 3;  // layer 3 pre
    SessionGraphs gr;
    std::string err;

    check(!session_capture(env.wt, env.g, env.s, &env.dummy_parts, gr, err, /*split=*/false, 2, 5),
          "stream create failure returns false");
    check(!err.empty(), "stream create failure populates err");
    check_graphs_reset(gr, "stream create failure");
    check_no_leaks_or_bad_destroys("stream create failure");
    check(strata_mock_cuda::counters().graph_exec_destroy_calls == 2, "2 prior execs rolled back");
}

}  // namespace

int main() {
    test_nonzero_layer_lo_nonsplit_and_double_free();
    test_nonzero_layer_lo_split();
    test_empty_layer_range();
    test_legacy_fallback_without_capacity();
    test_begin_capture_failure();
    test_mid_layer_pre_callback_failure();
    test_mid_layer_post_callback_failure();
    test_end_capture_failure_with_nonnull_graph();
    test_instantiate_failure();
    test_stream_create_failure();
    std::fprintf(stderr, "PASS: %d checks\n", g_checks);
    return 0;
}
