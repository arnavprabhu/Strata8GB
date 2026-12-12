#pragma once
// Host-testable bounds guards for Qwen3.6 MTP speculative decoding, warmup, and fallback KV flush
// (shared by src/qwen35/q36_engine.cu and tests/core/q36_mtp_bounds_test.cpp; no GPU required).
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::qwen35 {

/// Clamp the requested MTP draft count `D` inside `Engine::spec_step` so the verify window
/// `[x_tok, d1 .. dD]` (of size `T = D + 1`) never exceeds `k_verify` rows or writes past `ctx`.
/// Returns `0` when `pos >= ctx`, `D <= 0`, or `k_verify <= 1`.
inline int clamp_mtp_drafts(int D, int64_t pos, int64_t ctx, int k_verify) {
    if (pos >= ctx || D <= 0 || k_verify <= 1) return 0;
    const int64_t room = ctx - pos - 1;
    const int64_t max_d = std::min<int64_t>(static_cast<int64_t>(k_verify - 1), room);
    return static_cast<int>(std::min<int64_t>(static_cast<int64_t>(D), max_d));
}

/// Draft count after the hybrid-placement clamp in `Engine::spec_step`: drafts never cross a multiple of
/// `rebalance_every` (the slots follow the counts at exactly those positions).  At `pos % rebalance_every ==
/// rebalance_every - 1` this is 0: a zero-draft step that still redoes the pending `fix` rows.
inline int clamp_mtp_drafts_hybrid(int D, int64_t pos, int rebalance_every) {
    if (D <= 0 || rebalance_every <= 0 || pos < 0) return D < 0 ? 0 : D;
    const int64_t left = static_cast<int64_t>(rebalance_every) - pos % rebalance_every - 1;
    return static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(D, left)));
}

/// True when `Engine::spec_step` must wait for the stream before it writes the verify window's token and position into
/// the pinned staging (`hpin[16..]`, `hpin[1]`): the first MTP call's async host-to-device copies read those same words.
/// With drafts the first draft's read-back synchronizes the stream before the words are reused; with no drafts (the
/// context clamp near `ctx`, the hybrid clamp before a rebalance position) nothing does, and a copy still queued would
/// read the verify window's position (`pos`) instead of `pos - fix.size()`, writing MTP cells past the intended rows.
inline bool mtp_verify_staging_needs_drain(int D) { return D <= 0; }

/// True when there is enough context room at `pos` to run a full `mtp_d`-draft speculative step
/// (verify window of `mtp_d + 1` cells covering `[pos, pos + mtp_d]`).
inline bool mtp_has_room(int64_t pos, int mtp_d, int64_t ctx) {
    return mtp_d > 0 && pos >= 0 && pos + static_cast<int64_t>(mtp_d) + 1 <= ctx;
}

/// Number of pending `fix` rows safe to replay before `pos` during `Engine::flush_mtp`.
inline int64_t mtp_flush_fix_count(size_t fix_size, int64_t pos) {
    if (pos <= 0 || fix_size == 0) return 0;
    const int64_t n_fix = static_cast<int64_t>(fix_size);
    return n_fix < pos ? n_fix : pos;
}

}  // namespace strata::qwen35
