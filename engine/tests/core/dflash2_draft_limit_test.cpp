#include "strata/core/dflash2_draft_limit.hpp"

#include <cstdint>
#include <cstdlib>

int main(int argc, char** argv) {
    using strata::core::dflash2_effective_drafts;
    using strata::core::dflash2_env_max_drafts;
    using strata::core::dflash2_mask_outputs;

    constexpr int kDrafts = 7;

    if (argc > 1) {
        const int expected_env = std::atoi(argv[1]);
        const int got_env = dflash2_env_max_drafts();
        if (got_env != expected_env) return 16;
        // Cached static value must stay stable on repeated calls.
        if (dflash2_env_max_drafts() != got_env) return 17;
        const int expected_eff = (expected_env >= 1 && expected_env < kDrafts) ? expected_env : kDrafts;
        if (dflash2_effective_drafts(kDrafts, false, got_env) != expected_eff) return 18;
        if (dflash2_effective_drafts(kDrafts, true, got_env) != kDrafts) return 19;
    }

    // Unset / zero / negative cap keeps full ndraft.
    if (dflash2_effective_drafts(kDrafts, false, 0) != kDrafts ||
        dflash2_effective_drafts(kDrafts, false, -1) != kDrafts ||
        dflash2_effective_drafts(5, false, 0) != 5 ||
        dflash2_effective_drafts(kDrafts, true, 0) != kDrafts) {
        return 1;
    }

    // Trimmed cap applies in linear mode when 1 <= cap < ndraft.
    if (dflash2_effective_drafts(kDrafts, false, 1) != 1 ||
        dflash2_effective_drafts(kDrafts, false, 3) != 3 ||
        dflash2_effective_drafts(kDrafts, false, 6) != 6) {
        return 2;
    }

    // Cap >= ndraft keeps ndraft.
    if (dflash2_effective_drafts(kDrafts, false, kDrafts) != kDrafts ||
        dflash2_effective_drafts(4, false, 7) != 4 ||
        dflash2_effective_drafts(4, false, 4) != 4) {
        return 3;
    }

    // Tree mode ignores STRATA_DF2_MAX_DRAFTS cap.
    if (dflash2_effective_drafts(kDrafts, true, 1) != kDrafts ||
        dflash2_effective_drafts(kDrafts, true, 3) != kDrafts ||
        dflash2_effective_drafts(5, true, 2) != 5) {
        return 4;
    }

    // Trimmed output masking: sentinel -1 tokens and stale probabilities (e.g. left over
    // from a prior tree-mode round before set_tree_mode(false)) must be masked to 0 / 0.0f.
    {
        const int eff_draft = dflash2_effective_drafts(kDrafts, false, 3);
        if (eff_draft != 3) return 5;

        volatile int32_t raw_tok[kDrafts] = {101, 202, 303, -1, -1, -1, -1};
        volatile float raw_prob[kDrafts] = {0.91f, 0.82f, 0.73f, 0.64f, 0.55f, 0.46f, 0.37f};
        int32_t drafts[kDrafts] = {9, 9, 9, 9, 9, 9, 9};
        float probs[kDrafts] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

        dflash2_mask_outputs(kDrafts, eff_draft, raw_tok, raw_prob, drafts, probs);

        for (int i = 0; i < eff_draft; ++i) {
            if (drafts[i] != raw_tok[i] || probs[i] != raw_prob[i]) return 6;
        }
        for (int i = eff_draft; i < kDrafts; ++i) {
            if (drafts[i] != 0 || probs[i] != 0.0f) return 7;
        }
    }

    // Full-draft run (unset cap or tree mode) preserves all kDrafts slots bitwise.
    {
        const int eff_draft = dflash2_effective_drafts(kDrafts, true, 3);
        if (eff_draft != kDrafts) return 8;

        const int32_t raw_tok[kDrafts] = {11, 22, 33, 44, 55, 66, 77};
        const float raw_prob[kDrafts] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
        int32_t drafts[kDrafts] = {};
        float probs[kDrafts] = {};

        dflash2_mask_outputs(kDrafts, eff_draft, raw_tok, raw_prob, drafts, probs);

        for (int i = 0; i < kDrafts; ++i) {
            if (drafts[i] != raw_tok[i] || probs[i] != raw_prob[i]) return 9;
        }
    }

    // Null probs pointer is handled safely while still masking trimmed tokens.
    {
        const int32_t raw_tok[kDrafts] = {10, 20, -1, -1, -1, -1, -1};
        const float raw_prob[kDrafts] = {0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.05f, 0.01f};
        int32_t drafts[kDrafts] = {9, 9, 9, 9, 9, 9, 9};

        dflash2_mask_outputs(kDrafts, 2, raw_tok, raw_prob, drafts, nullptr);

        if (drafts[0] != 10 || drafts[1] != 20) return 10;
        for (int i = 2; i < kDrafts; ++i) {
            if (drafts[i] != 0) return 11;
        }
    }

    // Batched DFlash2 snapping must stay bounded by min(max_extra, eff_draft) for eff_draft 1..7,
    // both with snapping on and off, and never snap 0 upward.
    {
        using strata::core::dflash2_batch_snap_extra;

        for (int eff = 1; eff <= kDrafts; ++eff) {
            // extra == 0 never snaps upward regardless of eff_draft or max_extra.
            if (dflash2_batch_snap_extra(0, kDrafts, eff, true) != 0 ||
                dflash2_batch_snap_extra(0, kDrafts, eff, false) != 0 ||
                dflash2_batch_snap_extra(0, eff, eff, true) != 0 ||
                dflash2_batch_snap_extra(0, 0, eff, true) != 0) {
                return 12;
            }

            for (int max_extra = 0; max_extra <= kDrafts; ++max_extra) {
                const int cap = max_extra < eff ? max_extra : eff;
                for (int extra = 0; extra <= kDrafts; ++extra) {
                    // Snapping on: positive extras ceil-snap to {3, 7}, clamped to min(max_extra, eff).
                    const int expected_on = (extra <= 0 || cap <= 0)
                        ? 0
                        : ((extra <= 3 ? 3 : 7) < cap ? (extra <= 3 ? 3 : 7) : cap);
                    if (dflash2_batch_snap_extra(extra, max_extra, eff, true) != expected_on) {
                        return 13;
                    }

                    // Snapping off: extra is clamped to min(max_extra, eff).
                    const int expected_off = (extra <= 0 || cap <= 0)
                        ? 0
                        : (extra < cap ? extra : cap);
                    if (dflash2_batch_snap_extra(extra, max_extra, eff, false) != expected_off) {
                        return 14;
                    }
                }
            }
        }

        // Non-positive bounds or negative extras clamp cleanly to 0.
        if (dflash2_batch_snap_extra(-1, kDrafts, kDrafts, true) != 0 ||
            dflash2_batch_snap_extra(3, 0, 5, true) != 0 ||
            dflash2_batch_snap_extra(3, 5, 0, true) != 0 ||
            dflash2_batch_snap_extra(3, 5, -2, true) != 0 ||
            dflash2_batch_snap_extra(3, -1, 5, false) != 0) {
            return 15;
        }
    }

    return 0;
}
