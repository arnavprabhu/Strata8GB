// ncx_pp_compact_guard.hpp - Host-side eligibility and fail-fast guard helpers for NCX_PP_COMPACT=1.
#pragma once

namespace ncx {

// Compact prefill scratch (NCX_PP_COMPACT=1) sets xs.a = nullptr and sizes xs.h/aq/as to the per-launch
// group cap instead of T * TOPK. Only launch_i8_chain() in ncx_expert_grouped_i8.inc supports compact
// indexing; BW mode (acfg.bw_experts / NCX_BW=1) bypasses launch_i8_chain() and must disable compact mode.
inline bool pp_compact_enabled(bool requested, bool grouped_prefill, int grouped_i8, bool f16tc, bool bw_experts) {
    return requested && grouped_prefill && grouped_i8 > 0 && !f16tc && !bw_experts;
}

// Returns true iff launch_expert_pairs_grouped() will dispatch to the compact-aware launch_i8_chain() path.
inline bool grouped_i8_can_run(bool bw_active, int grouped_i8, bool has_aq, bool has_as) {
    return !bw_active && grouped_i8 > 0 && has_aq && has_as;
}

// Non-compact fallback kernels (sm86q::launch_pairs_q, k_expert_w1/w2) index scratch by global pair id and
// must never execute when compact scratch is active.
inline bool compact_fallback_allowed(bool compact) {
    return !compact;
}

}  // namespace ncx
