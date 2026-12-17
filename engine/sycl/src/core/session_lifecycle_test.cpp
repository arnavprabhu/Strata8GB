// src/core/session_lifecycle_test.cpp - host-only regression tests for SYCL session release and capture cleanup.
//
// Exercises strata::core::release_session_qsa_states, init_session_qsa_states, and capture_session_graph
// under standard g++ with stubbed RoPE, queue, and graph operations:
//   - multi-GPU offset release when qsa_ord0 >= qsa_alloc,
//   - idempotent double release and release on a default-constructed session,
//   - partial session_init failure after slot 0 (and at slot 0), including per-slot host cleanup
//     for both the successful slots and a partially allocated failed slot, plus idempotent double release,
//   - partial-range session_capture rollback and capacity-bounded graph freeing,
//   - session_capture happy path and every failure point (create_queue, begin_recording, layer capture,
//     end_recording with null or assigned graph, and finalize).
#include "session_lifecycle.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct FakeQsaState {
    float* cos_tab = nullptr;
    bool owns_rope = false;
    int32_t* host_step = nullptr;
    int32_t* host_pos = nullptr;
    uint8_t* host_kv_base = nullptr;
    size_t host_kv_bytes = 0;
};

struct FakeSessionState {
    FakeQsaState* qsa_states = nullptr;
    int64_t qsa_ord0 = 0;
    int64_t qsa_alloc = 0;
};

struct FakeQueue {
    int id = 0;
    bool destroyed = false;
};

struct FakeGraph {
    int id = 0;
    bool deleted = false;
};

struct FakeExec {
    int from_graph_id = 0;
};

int check(bool cond, const char* label, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[%s] FAILED: %s\n", label, msg);
        return 1;
    }
    return 0;
}

int test_offset_release_and_idempotent() {
    int fail = 0;
    const char* label = "offset_release";

    // Multi-GPU layer-split stage where qsa_ord0 (6) >= qsa_alloc (3) out of 12 total QSA layers.
    float dummy_cos_0 = 1.0f;
    float dummy_cos_6 = 2.0f;
    FakeSessionState s;
    s.qsa_ord0 = 6;
    s.qsa_alloc = 3;
    s.qsa_states = new FakeQsaState[12]();
    // Slot 0 is outside this stage's range; slot 6 is the primary owning slot for this stage.
    s.qsa_states[0].cos_tab = &dummy_cos_0;
    s.qsa_states[0].owns_rope = false;
    s.qsa_states[6].cos_tab = &dummy_cos_6;
    s.qsa_states[6].owns_rope = true;
    s.qsa_states[7].cos_tab = &dummy_cos_6;
    s.qsa_states[7].owns_rope = false;
    s.qsa_states[8].cos_tab = &dummy_cos_6;
    s.qsa_states[8].owns_rope = false;

    std::vector<const float*> released;
    auto release_rope = [&](const float* cos_tab) { released.push_back(cos_tab); };

    strata::core::release_session_qsa_states(s, release_rope);

    fail += check(released.size() == 1, label, "expected exactly one rope_table_release call");
    fail += check(!released.empty() && released[0] == &dummy_cos_6, label,
                  "expected rope_table_release on qsa_states[qsa_ord0].cos_tab");
    fail += check(s.qsa_states == nullptr, label, "expected qsa_states reset to nullptr");
    fail += check(s.qsa_alloc == 0, label, "expected qsa_alloc reset to 0");

    // Idempotent second release must be a safe no-op.
    strata::core::release_session_qsa_states(s, release_rope);
    fail += check(released.size() == 1, label, "second release must not call rope_table_release again");
    fail += check(s.qsa_states == nullptr && s.qsa_alloc == 0, label, "second release keeps null/zero state");

    // Default-constructed session with null qsa_states must be a safe no-op.
    FakeSessionState empty;
    empty.qsa_alloc = 4;
    strata::core::release_session_qsa_states(empty, release_rope);
    fail += check(released.size() == 1, label, "null qsa_states must not call rope_table_release");
    fail += check(empty.qsa_states == nullptr && empty.qsa_alloc == 0, label, "null release resets qsa_alloc");

    return fail;
}

int test_partial_session_init_failure() {
    int fail = 0;

    // Case A: failure on j == 1 after slot 0 registered RoPE at qsa_ord0 = 4.
    {
        const char* label = "init_fail_after_slot0";
        float dummy_cos = 3.0f;
        FakeSessionState s;
        s.qsa_ord0 = 4;
        s.qsa_alloc = 3;
        s.qsa_states = new FakeQsaState[12]();

        std::vector<const float*> released;
        int init_calls = 0;
        const bool ok = strata::core::init_session_qsa_states(
            s,
            [&](int64_t j, FakeQsaState& st, const FakeQsaState* share_rope) {
                ++init_calls;
                if (j == 0) {
                    if (share_rope != nullptr) return false;
                    st.cos_tab = &dummy_cos;
                    st.owns_rope = true;
                    return true;
                }
                if (j == 1) {
                    // Simulate pinned RAM failure on second slot.
                    return false;
                }
                return true;
            },
            [&](const float* cos_tab) { released.push_back(cos_tab); });

        fail += check(!ok, label, "init_session_qsa_states must return false on slot 1 failure");
        fail += check(init_calls == 2, label, "expected init attempts on slot 0 and slot 1 only");
        fail += check(released.size() == 1 && released[0] == &dummy_cos, label,
                      "rollback must release slot 0 RoPE table");
        fail += check(s.qsa_states == nullptr, label, "rollback must delete[] and null qsa_states");
        fail += check(s.qsa_alloc == 0, label, "rollback must reset qsa_alloc to 0");
    }

    // Case B: failure on j == 0 before RoPE registration still frees qsa_states.
    {
        const char* label = "init_fail_at_slot0";
        FakeSessionState s;
        s.qsa_ord0 = 2;
        s.qsa_alloc = 2;
        s.qsa_states = new FakeQsaState[8]();

        int released_count = 0;
        const bool ok = strata::core::init_session_qsa_states(
            s,
            [&](int64_t, FakeQsaState&, const FakeQsaState*) { return false; },
            [&](const float*) { ++released_count; });

        fail += check(!ok, label, "init_session_qsa_states must return false on slot 0 failure");
        fail += check(released_count == 0, label, "no RoPE release when slot 0 never registered");
        fail += check(s.qsa_states == nullptr && s.qsa_alloc == 0, label,
                      "rollback must still free qsa_states and reset qsa_alloc");
    }

    return fail;
}

int test_slot_host_cleanup_rollback_and_double_release() {
    int fail = 0;
    const char* label = "slot_host_release";

    float dummy_cos = 4.0f;
    uint64_t live_kv_bytes = 0;
    FakeSessionState s;
    s.qsa_ord0 = 4;
    s.qsa_alloc = 3;
    s.qsa_states = new FakeQsaState[12]();
    // A slot outside this stage's range must never be touched.
    int32_t* outside_step = new int32_t[1]{7};
    s.qsa_states[0].host_step = outside_step;

    int released_slots = 0;
    int freed_fragments = 0;
    bool outside_touched = false;
    auto release_slot = [&](FakeQsaState& st) {
        ++released_slots;
        if (&st == &s.qsa_states[0]) outside_touched = true;
        if (st.host_step != nullptr) {
            delete[] st.host_step;
            st.host_step = nullptr;
            ++freed_fragments;
        }
        if (st.host_pos != nullptr) {
            delete[] st.host_pos;
            st.host_pos = nullptr;
            ++freed_fragments;
        }
        if (st.host_kv_base != nullptr) {
            delete[] st.host_kv_base;
            st.host_kv_base = nullptr;
            live_kv_bytes -= st.host_kv_bytes;
            st.host_kv_bytes = 0;
            ++freed_fragments;
        }
    };
    auto release_rope = [](const float*) {};

    int init_calls = 0;
    const bool ok = strata::core::init_session_qsa_states(
        s,
        [&](int64_t j, FakeQsaState& st, const FakeQsaState* share_rope) {
            ++init_calls;
            if (j == 0) {
                if (share_rope != nullptr) return false;
                st.cos_tab = &dummy_cos;
                st.owns_rope = true;
                st.host_step = new int32_t[2]{1, 2};
                st.host_pos = new int32_t[2]{3, 4};
                st.host_kv_base = new uint8_t[16]();
                st.host_kv_bytes = 16;
                live_kv_bytes += 16;
                return true;
            }
            if (j == 1) {
                // Fail after allocating only host_step: the partial failed slot must be released too.
                st.host_step = new int32_t[2]{5, 6};
                return false;
            }
            return true;
        },
        release_rope,
        release_slot);

    fail += check(!ok, label, "init must fail on slot 1");
    fail += check(init_calls == 2, label, "must stop after failed slot 1");
    fail += check(released_slots == 3, label, "release_slot must run for every slot in the range");
    fail += check(freed_fragments == 4, label, "must free slot 0 step/pos/kv and failed slot 1 step");
    fail += check(live_kv_bytes == 0, label, "KV host accounting must return to zero");
    fail += check(!outside_touched, label, "slot outside range must be untouched");
    fail += check(s.qsa_states == nullptr && s.qsa_alloc == 0, label, "rollback must reset qsa array");
    delete[] outside_step;

    // A second release must be a no-op even with a stale qsa_alloc.
    s.qsa_alloc = 3;
    strata::core::release_session_qsa_states(s, release_rope, release_slot);
    fail += check(released_slots == 3, label, "double release must not invoke release_slot again");
    fail += check(s.qsa_states == nullptr && s.qsa_alloc == 0, label, "double release keeps null/zero");

    // Successful release frees host buffers on all slots in the range.
    {
        const char* label2 = "slot_host_success";
        FakeSessionState ok_s;
        ok_s.qsa_ord0 = 2;
        ok_s.qsa_alloc = 2;
        ok_s.qsa_states = new FakeQsaState[6]();
        for (int j = 2; j < 4; ++j) {
            ok_s.qsa_states[j].host_step = new int32_t[1]{1};
            ok_s.qsa_states[j].host_pos = new int32_t[1]{2};
        }
        int slot_calls = 0;
        int frees = 0;
        auto count_slot = [&](FakeQsaState& st) {
            ++slot_calls;
            if (st.host_step) { delete[] st.host_step; st.host_step = nullptr; ++frees; }
            if (st.host_pos) { delete[] st.host_pos; st.host_pos = nullptr; ++frees; }
        };
        strata::core::release_session_qsa_states(ok_s, release_rope, count_slot);
        fail += check(slot_calls == 2, label2, "success release invokes slot release per slot");
        fail += check(frees == 4, label2, "success release frees every slot's host buffers");
    }

    return fail;
}

struct FakeCaptureGraph {
    int id = 0;
    bool deleted = false;
};

struct FakeSessionGraphs {
    FakeCaptureGraph** execs = nullptr;
    FakeCaptureGraph** posts = nullptr;
    FakeCaptureGraph** preA = nullptr;
    FakeCaptureGraph** preB = nullptr;
    FakeCaptureGraph** preP[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t n = 0;
    int capacity = 0;
    bool captured = false;
    bool split_captured = false;
    const float* parts_dev = nullptr;
};

int test_partial_range_capture_rollback() {
    int fail = 0;

    // Partial-range capture (layer_lo = 4) that fails mid-layer 5 after allocating several graphs.
    {
        const char* label = "partial_range_capture_rollback";
        const int n_layers = 8;
        FakeSessionGraphs gr;
        gr.capacity = n_layers;
        gr.execs = new FakeCaptureGraph*[n_layers]();
        gr.posts = new FakeCaptureGraph*[n_layers]();
        gr.preA = new FakeCaptureGraph*[n_layers]();
        gr.preB = new FakeCaptureGraph*[n_layers]();
        for (int k = 0; k < 5; ++k) gr.preP[k] = new FakeCaptureGraph*[n_layers]();
        gr.split_captured = true;
        gr.parts_dev = nullptr;

        int allocated = 0;
        int deleted = 0;
        auto put = [&](FakeCaptureGraph** array, int idx) {
            array[idx] = new FakeCaptureGraph{++allocated, false};
        };
        // Layer 4 captured fully and counted in n.
        put(gr.execs, 4); put(gr.posts, 4); put(gr.preA, 4); put(gr.preB, 4);
        for (int k = 0; k < 5; ++k) put(gr.preP[k], 4);
        ++gr.n;
        // Layer 5 fails after pre/post were assigned; gr.n was not incremented yet.
        put(gr.execs, 5); put(gr.posts, 5);
        // Rollback on outer session_capture failure.
        strata::core::free_session_graph_arrays(gr, [&](FakeCaptureGraph* g) {
            g->deleted = true;
            ++deleted;
            delete g;
        });
        fail += check(allocated == 11, label, "expected 11 graphs allocated before failure");
        fail += check(deleted == allocated, label, "rollback must free every graph across capacity");
        fail += check(gr.execs == nullptr && gr.posts == nullptr && gr.preA == nullptr && gr.preB == nullptr,
                      label, "matrix arrays must be cleared");
        for (int k = 0; k < 5; ++k)
            fail += check(gr.preP[k] == nullptr, label, "prefix arrays must be cleared");
        fail += check(gr.n == 0 && gr.capacity == 0 && !gr.captured && !gr.split_captured &&
                          gr.parts_dev == nullptr, label, "rollback resets graph state");
        // Idempotent second free.
        strata::core::free_session_graph_arrays(gr, [&](FakeCaptureGraph* g) {
            ++deleted;
            delete g;
        });
        fail += check(deleted == allocated, label, "second graph free must be a no-op");
    }

    // Successful partial-range capture holds graphs at layer indices >= n; capacity-bounded free must get them.
    {
        const char* label = "partial_range_capture_success_free";
        const int n_layers = 8;
        FakeSessionGraphs gr;
        gr.capacity = n_layers;
        gr.execs = new FakeCaptureGraph*[n_layers]();
        gr.posts = new FakeCaptureGraph*[n_layers]();
        for (int l = 4; l < n_layers; ++l) {
            gr.execs[l] = new FakeCaptureGraph{l, false};
            gr.posts[l] = new FakeCaptureGraph{l, false};
            ++gr.n;
        }
        gr.captured = true;
        int deleted = 0;
        strata::core::free_session_graph_arrays(gr, [&](FakeCaptureGraph* g) {
            ++deleted;
            delete g;
        });
        fail += check(deleted == 8, label, "free must delete graphs at every layer index in capacity");
        fail += check(gr.execs == nullptr && gr.posts == nullptr && gr.n == 0 && gr.capacity == 0 &&
                          !gr.captured, label, "successful free resets state");
    }

    return fail;
}

struct CaptureHarness {
    bool fail_create_queue = false;
    bool fail_begin_recording = false;
    bool fail_record_layer = false;
    bool fail_end_recording = false;
    bool end_recording_assigns_graph_on_error = false;
    bool fail_finalize = false;

    int queues_created = 0;
    int queues_destroyed = 0;
    int begin_calls = 0;
    int record_calls = 0;
    int end_calls = 0;
    int finalize_calls = 0;
    int graphs_allocated = 0;
    int graphs_deleted = 0;
    std::vector<std::string> log;

    FakeQueue active_queue{1, false};
    FakeGraph* live_graph = nullptr;

    struct Ops {
        using queue_ptr = FakeQueue*;
        using graph_ptr = FakeGraph*;
        CaptureHarness* h;

        int create_queue(queue_ptr& cs) const {
            h->log.push_back("create_queue");
            if (h->fail_create_queue) return 999;
            ++h->queues_created;
            h->active_queue = FakeQueue{h->queues_created, false};
            cs = &h->active_queue;
            return 0;
        }
        void destroy_queue(queue_ptr cs) const {
            h->log.push_back("destroy_queue");
            if (cs != nullptr) cs->destroyed = true;
            ++h->queues_destroyed;
        }
        int begin_recording(queue_ptr) const {
            h->log.push_back("begin_recording");
            ++h->begin_calls;
            if (h->fail_begin_recording) return 999;
            h->live_graph = new FakeGraph{++h->graphs_allocated, false};
            return 0;
        }
        int end_recording(queue_ptr, graph_ptr* graph) const {
            h->log.push_back("end_recording");
            ++h->end_calls;
            if (h->fail_end_recording) {
                if (h->end_recording_assigns_graph_on_error) {
                    // Mirrors dpct/graph.hpp:L64-L66 where *graph is assigned before end_recording() throws.
                    *graph = h->live_graph;
                    h->live_graph = nullptr;
                } else if (h->live_graph != nullptr) {
                    // Simulate graph manager never handing out the graph pointer (e.g. queue not in map).
                    delete h->live_graph;
                    h->live_graph = nullptr;
                    ++h->graphs_deleted;
                }
                return 999;
            }
            *graph = h->live_graph;
            h->live_graph = nullptr;
            return 0;
        }
        bool record_layer(queue_ptr, std::string& err) const {
            h->log.push_back("record_layer");
            ++h->record_calls;
            if (h->fail_record_layer) {
                err = "kernel launch rejected";
                return false;
            }
            return true;
        }
        int finalize_graph(graph_ptr graph, FakeExec** out) const {
            h->log.push_back("finalize_graph");
            ++h->finalize_calls;
            if (h->fail_finalize) return 999;
            *out = new FakeExec{graph->id};
            return 0;
        }
        void delete_graph(graph_ptr graph) const {
            h->log.push_back("delete_graph");
            ++h->graphs_deleted;
            delete graph;
        }
        const char* error_string(int ce) const { return ce == 0 ? "no error" : "error"; }
    };

    Ops ops() { return Ops{this}; }
};

int test_capture_paths() {
    int fail = 0;

    // 1. Happy path.
    {
        const char* label = "capture_ok";
        CaptureHarness h;
        FakeExec* exec = nullptr;
        std::string err;
        const bool ok = strata::core::capture_session_graph(7, "pre", &exec, err, h.ops());
        fail += check(ok, label, "expected success");
        fail += check(exec != nullptr && exec->from_graph_id == 1, label, "expected finalized exec");
        fail += check(h.queues_created == 1 && h.queues_destroyed == 1, label, "queue must be destroyed");
        fail += check(h.graphs_allocated == 1 && h.graphs_deleted == 1, label, "graph must be deleted");
        fail += check(h.end_calls == 1 && h.finalize_calls == 1, label, "expected end_recording and finalize");
        delete exec;
    }

    // 2. create_queue failure.
    {
        const char* label = "capture_fail_create_queue";
        CaptureHarness h;
        h.fail_create_queue = true;
        FakeExec* exec = nullptr;
        std::string err;
        const bool ok = strata::core::capture_session_graph(3, "pre", &exec, err, h.ops());
        fail += check(!ok, label, "expected failure");
        fail += check(exec == nullptr, label, "exec must remain null");
        fail += check(h.queues_created == 0 && h.queues_destroyed == 0, label, "must not destroy uncreated queue");
        fail += check(h.begin_calls == 0 && h.end_calls == 0 && h.graphs_allocated == 0, label,
                      "must not begin/end recording on create_queue failure");
        fail += check(err == "session_capture: stream create failed", label, "unexpected error message");
    }

    // 3. begin_recording failure destroys queue.
    {
        const char* label = "capture_fail_begin";
        CaptureHarness h;
        h.fail_begin_recording = true;
        FakeExec* exec = nullptr;
        std::string err;
        const bool ok = strata::core::capture_session_graph(5, "pre", &exec, err, h.ops());
        fail += check(!ok, label, "expected failure");
        fail += check(h.queues_created == 1 && h.queues_destroyed == 1, label,
                      "begin_recording failure must destroy temporary queue");
        fail += check(h.record_calls == 0 && h.end_calls == 0 && h.finalize_calls == 0, label,
                      "must skip layer/end/finalize after begin failure");
        fail += check(err == "session_capture: begin failed at layer 5", label, "unexpected error message");
    }

    // 4. Layer capture failure calls end_recording, destroys queue, and deletes graph.
    {
        const char* label = "capture_fail_layer";
        CaptureHarness h;
        h.fail_record_layer = true;
        FakeExec* exec = nullptr;
        std::string err;
        const bool ok = strata::core::capture_session_graph(9, "post", &exec, err, h.ops());
        fail += check(!ok, label, "expected failure");
        fail += check(h.end_calls == 1, label, "layer failure must still call end_recording");
        fail += check(h.queues_created == 1 && h.queues_destroyed == 1, label,
                      "layer failure must destroy temporary queue");
        fail += check(h.graphs_allocated == 1 && h.graphs_deleted == 1, label,
                      "layer failure must delete modifiable graph");
        fail += check(h.finalize_calls == 0, label, "must not finalize after layer failure");
        fail += check(err == "session_capture: post layer 9: kernel launch rejected", label,
                      "layer failure must preserve layer error message");
    }

    // 5. end_recording failure when *graph was assigned before throwing (dpct/graph.hpp:L64-L66).
    {
        const char* label = "capture_fail_end_assigned_graph";
        CaptureHarness h;
        h.fail_end_recording = true;
        h.end_recording_assigns_graph_on_error = true;
        FakeExec* exec = nullptr;
        std::string err;
        const bool ok = strata::core::capture_session_graph(11, "pre", &exec, err, h.ops());
        fail += check(!ok, label, "expected failure");
        fail += check(h.queues_created == 1 && h.queues_destroyed == 1, label,
                      "end_recording failure must destroy queue");
        fail += check(h.graphs_allocated == 1 && h.graphs_deleted == 1, label,
                      "end_recording failure must delete non-null assigned graph");
        fail += check(h.finalize_calls == 0, label, "must not finalize after end_recording failure");
        fail += check(err.find("session_capture: pre layer 11: error") != std::string::npos, label,
                      "unexpected end_recording error message");
    }

    // 6. end_recording failure when *graph remains null.
    {
        const char* label = "capture_fail_end_null_graph";
        CaptureHarness h;
        h.fail_end_recording = true;
        h.end_recording_assigns_graph_on_error = false;
        FakeExec* exec = nullptr;
        std::string err;
        const bool ok = strata::core::capture_session_graph(12, "pre", &exec, err, h.ops());
        fail += check(!ok, label, "expected failure");
        fail += check(h.queues_created == 1 && h.queues_destroyed == 1, label,
                      "end_recording failure must destroy queue");
        fail += check(h.graphs_allocated == 1 && h.graphs_deleted == 1, label,
                      "no leaked graph when *graph stayed null");
        fail += check(h.finalize_calls == 0, label, "must not finalize after end_recording failure");
    }

    // 7. finalize failure deletes modifiable graph.
    {
        const char* label = "capture_fail_finalize";
        CaptureHarness h;
        h.fail_finalize = true;
        FakeExec* exec = nullptr;
        std::string err;
        const bool ok = strata::core::capture_session_graph(15, "preA", &exec, err, h.ops());
        fail += check(!ok, label, "expected failure");
        fail += check(exec == nullptr, label, "exec must remain null on finalize failure");
        fail += check(h.queues_created == 1 && h.queues_destroyed == 1, label, "queue must be destroyed");
        fail += check(h.graphs_allocated == 1 && h.graphs_deleted == 1, label,
                      "finalize failure must delete modifiable graph");
        fail += check(err == "session_capture: instantiate failed at layer 15", label,
                      "unexpected finalize error message");
    }

    return fail;
}

}  // namespace

int main() {
    int fail = 0;
    fail += test_offset_release_and_idempotent();
    fail += test_partial_session_init_failure();
    fail += test_slot_host_cleanup_rollback_and_double_release();
    fail += test_partial_range_capture_rollback();
    fail += test_capture_paths();
    if (fail != 0) {
        std::fprintf(stderr, "session_lifecycle_test: %d failure(s)\n", fail);
        return 1;
    }
    std::printf("session_lifecycle_test: ok\n");
    return 0;
}
