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

/// Parse `STRATA_Q36_MTP_SAMPLED`: false when unset, empty, or `"0"`; true otherwise.
inline bool mtp_sampled_enabled(const char* env) {
    return env != nullptr && env[0] != '\0' && (env[0] != '0' || env[1] != '\0');
}

/// True when an active batch slot at `pos` is eligible to verify a 1-draft (2-row) MTP proposal in
/// `Serve::window_mtp`: it must either be greedy or have `STRATA_Q36_MTP_SAMPLED=1`, and both rows
/// `[pos, pos + 1]` must fit inside `[0, ctx)`.
inline bool mtp_window_slot_eligible(bool needs_logits, bool mtp_sampled, int64_t pos, int64_t ctx) {
    return (!needs_logits || mtp_sampled) && mtp_has_room(pos, 1, ctx);
}

/// True when an active batch slot at `pos` needs an MTP KV write before its next main-model step
/// advances `pos` and overwrites `hlast`: it is a drafting slot (greedy, or sampled with
/// `STRATA_Q36_MTP_SAMPLED=1`), has not already written cell `pos` (`!draft_ready`), and `pos` is in `[0, ctx)`.
inline bool mtp_batch_slot_flushes(bool needs_logits, bool mtp_sampled, bool draft_ready, int64_t pos, int64_t ctx) {
    return (!needs_logits || mtp_sampled) && !draft_ready && pos >= 0 && pos < ctx;
}

/// True when a single-token fallback of the Serve loop runs `Engine::flush_mtp` before `E.process`: only for a request
/// that drafts (`spec`: greedy, or sampled with STRATA_Q36_MTP_SAMPLED=1) with the MTP block loaded and drafts on.  Its
/// fallbacks (beside batch slots, near ctx) keep the MTP cells below the position written for its own later steps.  A
/// request that never drafts (a sampled one without the switch: the default) skips it, as the release did: no stream
/// synchronize and no MTP forward per token.  Its MTP cells stay unwritten; a later drafting turn that resumes the
/// session reads them only through its drafts, which the main model verifies, so the text is unchanged.
inline bool mtp_fallback_flushes(bool spec, bool has_mtp, int mtp_d) { return spec && has_mtp && mtp_d > 0; }

/// Number of pending `fix` rows safe to replay before `pos` during `Engine::flush_mtp`.
inline int64_t mtp_flush_fix_count(size_t fix_size, int64_t pos) {
    if (pos <= 0 || fix_size == 0) return 0;
    const int64_t n_fix = static_cast<int64_t>(fix_size);
    return n_fix < pos ? n_fix : pos;
}

}  // namespace strata::qwen35
