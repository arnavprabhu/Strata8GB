// include/strata/fork/ple_partial_hit.hpp - Strata8GB opt-in partial-hit PLE prefetch slot reuse.
#pragma once

#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::fork {

/// Cached runtime gate for partial-hit PLE slot reuse (STRATA_PLE_PARTIAL_HIT=1, default off).
bool ple_partial_hit_enabled() noexcept;

/// Non-owning view of PleTable::Impl's Direct-mode prefetch state. Caller MUST hold PleTable::Impl::mu.
struct PlePartialHitContext {
    size_t max_prefetch;
    size_t& n_prefetch;
    uint32_t (*prefetch_keys)[strata::kernels::PLE_N_HEADS];
    strata::ngram::PleReader::Ticket* prefetch_tickets;
    uint8_t (*prefetch_raw)[strata::kernels::PLE_N_HEADS * strata::kernels::PLE_ROW_BYTES_MAX];
    strata::ngram::PleReader& reader;
    uint32_t rb;
    uint64_t& bytes_read;
    const strata::kernels::PleFormatInfo* fmt;
    float scale;
    bool check_on;
    void (*check_row)(const void* impl, const char* where, uint32_t row, const uint8_t* raw, const float* out160);
    const void* impl;
};

/// Attempt to satisfy a PleIo::Direct gather_batch using any matching in-flight/completed prefetch slots,
/// issuing a reader ticket only for un-prefetched tokens. Caller MUST hold PleTable::Impl::mu.
/// Returns true if handled (out_ok reports whether I/O succeeded); returns false if no prefetch slot matched.
bool ple_try_partial_hit_gather(PlePartialHitContext& ctx, const uint32_t* rows, size_t n_tokens,
                                float* out, std::string& err, bool& out_ok);

}  // namespace strata::fork
