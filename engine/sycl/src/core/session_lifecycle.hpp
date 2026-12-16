// src/core/session_lifecycle.hpp - SYCL-free helpers for session QSA release and graph capture cleanup.
//
// Header-only and free of SYCL/DPCT headers so multi-GPU offset release, partial session_init rollback,
// and every session_capture error path can be unit-tested directly on the CPU.
#pragma once

#include <cstdint>
#include <string>
#include <type_traits>

namespace strata::core {

/// Releases any owning RoPE angle tables across the session's allocated QSA range `[qsa_ord0, qsa_ord0 + qsa_alloc)`,
/// frees `s.qsa_states`, and resets `s.qsa_states` / `s.qsa_alloc`. Safe to call twice or on a default-constructed
/// session whose `qsa_states` is null.
template <typename SessionT, typename ReleaseRopeFn>
void release_session_qsa_states(SessionT& s, ReleaseRopeFn&& release_rope) {
    if (s.qsa_states != nullptr) {
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            auto& st = s.qsa_states[s.qsa_ord0 + j];
            if (st.owns_rope) {
                release_rope(st.cos_tab);
                st.owns_rope = false;
            }
        }
        delete[] s.qsa_states;
        s.qsa_states = nullptr;
    }
    s.qsa_alloc = 0;
}

/// Initializes QSA slots `[qsa_ord0, qsa_ord0 + qsa_alloc)`. If any slot fails, rolls back via
/// `release_session_qsa_states` so earlier RoPE registrations and `s.qsa_states` are not leaked.
template <typename SessionT, typename InitSlotFn, typename ReleaseRopeFn>
bool init_session_qsa_states(SessionT& s, InitSlotFn&& init_slot, ReleaseRopeFn&& release_rope) {
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        if (!init_slot(j, s.qsa_states[s.qsa_ord0 + j],
                       j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0])) {
            release_session_qsa_states(s, release_rope);
            return false;
        }
    }
    return true;
}

/// Captures one layer graph with guaranteed cleanup on every exit path:
///   - `begin_recording` failure destroys the temporary queue `cs`.
///   - `record_layer` failure still calls `end_recording`, destroys `cs`, and deletes any non-null `graph`.
///   - `end_recording` failure destroys `cs` and deletes any non-null `graph` (e.g., assigned before throwing).
///   - `finalize_graph` failure deletes `graph`.
template <typename ExecPtr, typename Ops>
bool capture_session_graph(int64_t layer, const char* what, ExecPtr* out, std::string& err, Ops&& ops) {
    using QueuePtr = typename std::decay_t<Ops>::queue_ptr;
    using GraphPtr = typename std::decay_t<Ops>::graph_ptr;

    QueuePtr cs = nullptr;
    if (ops.create_queue(cs) != 0) {
        err = std::string("session_capture: stream create failed");
        return false;
    }
    if (ops.begin_recording(cs) != 0) {
        ops.destroy_queue(cs);
        err = "session_capture: begin failed at layer " + std::to_string(layer);
        return false;
    }

    err.clear();
    const bool ok = ops.record_layer(cs, err);

    GraphPtr graph = nullptr;
    const int ce = ops.end_recording(cs, &graph);
    ops.destroy_queue(cs);

    if (!ok) {
        if (graph != nullptr) ops.delete_graph(graph);
        err = "session_capture: " + std::string(what) + " layer " + std::to_string(layer) + ": " + err;
        return false;
    }
    if (ce != 0) {
        if (graph != nullptr) ops.delete_graph(graph);
        err = "session_capture: " + std::string(what) + " layer " + std::to_string(layer) + ": " +
              ops.error_string(ce) + " (a synchronous call in the layer?)";
        return false;
    }
    if (graph == nullptr) {
        err = "session_capture: instantiate failed at layer " + std::to_string(layer);
        return false;
    }

    const int ie = ops.finalize_graph(graph, out);
    ops.delete_graph(graph);
    if (ie != 0) {
        err = "session_capture: instantiate failed at layer " + std::to_string(layer);
        return false;
    }
    return true;
}

}  // namespace strata::core
