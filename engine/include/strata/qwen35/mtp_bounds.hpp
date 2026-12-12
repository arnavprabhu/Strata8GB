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
