// src/q4lite/q4_selective_logits.hpp - pure host-side helpers for per-row selective logit D2H copying in q4lite.
// Shared by Q4Engine::forward (q4_engine.cu), q4_serve_batch (q4_serve_batch.hpp), and CPU regression tests.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::q4lite {

struct LogitCopySpan {
    int src_row = 0;   // row index in device I.lg [0..n_logits)
    int dst_row = 0;   // packed row index in host logits [0..n_copy)
    int count = 0;     // contiguous rows to copy in one DMA transfer
};

// Returns 1 if a decoding slot needs its float32 logit row on the host (non-greedy sampling or penalties),
// or 0 if it can consume the GPU argmax token directly with zero logit D2H traffic.
inline uint8_t q4_slot_needs_logits(float temperature, bool has_penalty) noexcept {
    return (temperature > 0.0f || has_penalty) ? 1 : 0;
}

// Counts how many logit rows need to be copied D2H for a forward() call.
// When logits_copy_mask is null and want_logits is true, all n_logits rows are copied (legacy full-batch behavior).
inline int q4_count_copy_rows(int n_logits, bool want_logits, const uint8_t* logits_copy_mask) noexcept {
    if (n_logits <= 0 || !want_logits) return 0;
    if (!logits_copy_mask) return n_logits;
    int nc = 0;
    for (int r = 0; r < n_logits; ++r) nc += (logits_copy_mask[r] != 0);
    return nc;
}

// Plans coalesced contiguous D2H copy spans for rows where logits_copy_mask[r] != 0 (or all rows if mask is null).
// Returns the total number of packed rows (n_copy).
inline int q4_plan_copy_spans(int n_logits, const uint8_t* logits_copy_mask, std::vector<LogitCopySpan>& spans) {
    spans.clear();
    if (n_logits <= 0) return 0;
    if (!logits_copy_mask) {
        spans.push_back(LogitCopySpan{0, 0, n_logits});
        return n_logits;
    }
    int dst_row = 0;
    for (int r = 0; r < n_logits;) {
        if (!logits_copy_mask[r]) {
            ++r;
            continue;
        }
        int run_end = r + 1;
        while (run_end < n_logits && logits_copy_mask[run_end]) ++run_end;
        const int run_rows = run_end - r;
        spans.push_back(LogitCopySpan{r, dst_row, run_rows});
        dst_row += run_rows;
        r = run_end;
    }
    return dst_row;
}

}  // namespace strata::q4lite
