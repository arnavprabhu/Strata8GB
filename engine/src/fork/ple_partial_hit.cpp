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

    if (ctx.n_prefetch == 0) {
        return false;
    }
    if (n_tokens == 0) {
        for (size_t i = 0; i < ctx.n_prefetch; ++i) {
            ctx.reader.cancel(ctx.prefetch_tickets[i]);
        }
        ctx.n_prefetch = 0;
        out_ok = true;
        return true;
    }

    std::vector<int> matched(n_tokens, -1);
    std::vector<uint32_t> miss_rows;
    std::vector<size_t> miss_pos;
    std::vector<uint8_t> slot_used(ctx.n_prefetch, 0);
    for (size_t t = 0; t < n_tokens; ++t) {
        size_t i = 0;
        while (i < ctx.n_prefetch &&
               std::memcmp(ctx.prefetch_keys[i], rows + t * PLE_N_HEADS,
                           sizeof(uint32_t) * PLE_N_HEADS) != 0) ++i;
        if (i < ctx.n_prefetch) {
            matched[t] = (int) i;
            slot_used[i] = 1;
        } else {
            const uint32_t* tok_rows = rows + t * PLE_N_HEADS;
            miss_rows.insert(miss_rows.end(), tok_rows, tok_rows + PLE_N_HEADS);
            miss_pos.push_back(t);
        }
    }

    for (size_t i = 0; i < ctx.n_prefetch; ++i) {
        if (!slot_used[i]) ctx.reader.cancel(ctx.prefetch_tickets[i]);
    }

    const size_t n_miss_tok = miss_pos.size();
    if (n_miss_tok >= n_tokens) {
        ctx.n_prefetch = 0;
        return false;
    }

    std::vector<uint8_t> miss_raw;
    strata::ngram::PleReader::Ticket miss_ticket{};
    if (n_miss_tok > 0) {
        miss_raw.resize(n_miss_tok * (size_t) PLE_N_HEADS * ctx.rb);
        miss_ticket = ctx.reader.issue(
            miss_rows.data(), miss_rows.size(), miss_raw.data(),
            strata::ngram::PleReader::Priority::Urgent);
    }
    bool collect_ok = true;
    for (size_t i = 0; i < ctx.n_prefetch; ++i) {
        if (!slot_used[i]) continue;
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
