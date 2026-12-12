// src/fork/ple_partial_hit.cpp - Strata8GB opt-in partial-hit PLE prefetch slot reuse.
#include "strata/fork/ple_partial_hit.hpp"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::fork {

bool ple_partial_hit_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PLE_PARTIAL_HIT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

bool ple_try_partial_hit_gather(PlePartialHitContext& ctx, const uint32_t* rows, size_t n_tokens,
                                float* out, std::string& err, bool& out_ok) {
    using strata::kernels::PLE_HEAD_DIM;
    using strata::kernels::PLE_N_HEADS;
    static constexpr size_t kMaxPrefetchCap = 16;

    if (n_tokens == 0 || n_tokens > ctx.max_prefetch || n_tokens > kMaxPrefetchCap || ctx.n_prefetch == 0) {
        return false;
    }

    int matched[kMaxPrefetchCap];
    size_t n_miss_tok = 0;
    uint32_t miss_rows[kMaxPrefetchCap * PLE_N_HEADS];
    size_t miss_pos[kMaxPrefetchCap];
    for (size_t t = 0; t < n_tokens; ++t) {
        size_t i = 0;
        while (i < ctx.n_prefetch &&
               std::memcmp(ctx.prefetch_keys[i], rows + t * PLE_N_HEADS,
                           sizeof(uint32_t) * PLE_N_HEADS) != 0) ++i;
        if (i < ctx.n_prefetch) {
            matched[t] = (int) i;
        } else {
            matched[t] = -1;
            std::memcpy(miss_rows + n_miss_tok * PLE_N_HEADS, rows + t * PLE_N_HEADS,
                        sizeof(uint32_t) * PLE_N_HEADS);
            miss_pos[n_miss_tok++] = t;
        }
    }

    if (n_miss_tok >= n_tokens) return false;

    std::vector<uint8_t> miss_raw;
    strata::ngram::PleReader::Ticket miss_ticket{};
    if (n_miss_tok > 0) {
        miss_raw.resize(n_miss_tok * (size_t) PLE_N_HEADS * ctx.rb);
        miss_ticket = ctx.reader.issue(miss_rows, n_miss_tok * (size_t) PLE_N_HEADS, miss_raw.data());
    }
    bool collect_ok = true;
    for (size_t i = 0; i < ctx.n_prefetch; ++i) {
        std::string ignored;
        if (!ctx.reader.collect(ctx.prefetch_tickets[i], collect_ok ? err : ignored))
            collect_ok = false;
    }
    ctx.n_prefetch = 0;
    if (n_miss_tok > 0) {
        std::string ignored;
        if (!ctx.reader.collect(miss_ticket, collect_ok ? err : ignored)) collect_ok = false;
    }
    if (!collect_ok) {
        out_ok = false;
        return true;
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        if (matched[t] >= 0) {
            for (int h = 0; h < PLE_N_HEADS; ++h) {
                const uint8_t* src = ctx.prefetch_raw[matched[t]] + (size_t) h * ctx.rb;
                float* dst = out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM;
                ctx.fmt->dequant(src, ctx.scale, dst);
                if (ctx.check_on)
                    ctx.check_row(ctx.impl, "gather_batch (prefetched)", rows[t * PLE_N_HEADS + (size_t) h], src, dst);
            }
        }
    }
    for (size_t m = 0; m < n_miss_tok; ++m) {
        const size_t t = miss_pos[m];
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            const uint8_t* src = miss_raw.data() + (m * PLE_N_HEADS + (size_t) h) * ctx.rb;
            float* dst = out + (t * PLE_N_HEADS + (size_t) h) * PLE_HEAD_DIM;
            ctx.fmt->dequant(src, ctx.scale, dst);
            if (ctx.check_on)
                ctx.check_row(ctx.impl, "gather_batch (partial)", rows[t * PLE_N_HEADS + (size_t) h], src, dst);
        }
    }
    ctx.bytes_read += (uint64_t) (n_tokens * (size_t) PLE_N_HEADS) * ctx.rb;
    out_ok = true;
    return true;
}

}  // namespace strata::fork
