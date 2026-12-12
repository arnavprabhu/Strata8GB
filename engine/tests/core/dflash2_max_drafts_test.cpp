#include "strata/core/dflash2_draft_limit.hpp"
#include "strata/spec/window_rule.hpp"

#include <algorithm>
#include <cstdint>

namespace {

int test_cap_clamping_and_fallback() {
    using strata::core::dflash2_effective_drafts;

    constexpr int kDrafts = 7;

    // Non-tree mode: 1 <= cap < ndraft trims effective drafts.
    if (dflash2_effective_drafts(kDrafts, false, 1) != 1 ||
        dflash2_effective_drafts(kDrafts, false, 3) != 3 ||
        dflash2_effective_drafts(kDrafts, false, 5) != 5 ||
        dflash2_effective_drafts(kDrafts, false, 6) != 6) {
        return 1;
    }

    // cap <= 0 or cap >= ndraft falls back to ndraft (e.g. --spec 6 sets ndraft = 5).
    if (dflash2_effective_drafts(kDrafts, false, 0) != kDrafts ||
        dflash2_effective_drafts(kDrafts, false, -2) != kDrafts ||
        dflash2_effective_drafts(kDrafts, false, kDrafts) != kDrafts ||
        dflash2_effective_drafts(kDrafts, false, kDrafts + 3) != kDrafts ||
        dflash2_effective_drafts(5, false, 5) != 5 ||
        dflash2_effective_drafts(5, false, 6) != 5 ||
        dflash2_effective_drafts(5, false, 7) != 5) {
        return 2;
    }

    // tree_mode_ ignores STRATA_DF2_MAX_DRAFTS and preserves full ndraft.
    if (dflash2_effective_drafts(kDrafts, true, 1) != kDrafts ||
        dflash2_effective_drafts(kDrafts, true, 4) != kDrafts ||
        dflash2_effective_drafts(5, true, 2) != 5) {
        return 3;
    }

    return 0;
}

int test_tree_mode_transition_zeroes_trailing_slots() {
    using strata::core::dflash2_effective_drafts;
    using strata::core::dflash2_mask_outputs;

    constexpr int kDrafts = 7;
    constexpr int env_cap = 3;

    // Simulate mapped host buffer h_out_ across a tree_mode_ -> linear transition (e.g. STRATA_UBTREE=2 after round 0).
    volatile int32_t h_tok[kDrafts] = {};
    volatile float h_prob[kDrafts] = {};
    int32_t drafts[kDrafts] = {};
    float probs[kDrafts] = {};

    // Round 0: tree_mode_ = true -> all kDrafts slots written by GPU.
    const int eff_round0 = dflash2_effective_drafts(kDrafts, /*tree_mode=*/true, env_cap);
    if (eff_round0 != kDrafts) return 10;
    for (int i = 0; i < eff_round0; ++i) {
        h_tok[i] = 100 + i;
        h_prob[i] = 0.95f - 0.05f * (float) i;
    }
    dflash2_mask_outputs(kDrafts, eff_round0, h_tok, h_prob, drafts, probs);
    for (int i = 0; i < kDrafts; ++i) {
        if (drafts[i] != 100 + i || probs[i] != h_prob[i]) return 11;
    }

    // Round 1: tree_mode_ = false -> draft_launch resets h_tok to -1 and h_prob to 0.0f;
    // GPU select kernels only write slots 0..eff_round1-1.
    const int eff_round1 = dflash2_effective_drafts(kDrafts, /*tree_mode=*/false, env_cap);
    if (eff_round1 != env_cap) return 12;
    for (int i = 0; i < kDrafts; ++i) {
        h_tok[i] = -1;
        h_prob[i] = 0.0f;
    }
    for (int i = 0; i < eff_round1; ++i) {
        h_tok[i] = 200 + i;
        h_prob[i] = 0.90f - 0.10f * (float) i;
    }
    dflash2_mask_outputs(kDrafts, eff_round1, h_tok, h_prob, drafts, probs);
    for (int i = 0; i < eff_round1; ++i) {
        if (drafts[i] != 200 + i || probs[i] != h_prob[i]) return 13;
    }
    for (int i = eff_round1; i < kDrafts; ++i) {
        if (drafts[i] != 0 || probs[i] != 0.0f) return 14;
    }

    // Even if stale probabilities remained in h_prob[eff_round1..kDrafts-1], draft_finish masking zeroes them.
    for (int i = eff_round1; i < kDrafts; ++i) {
        h_tok[i] = -1;
        h_prob[i] = 0.88f;
    }
    dflash2_mask_outputs(kDrafts, eff_round1, h_tok, h_prob, drafts, probs);
    for (int i = eff_round1; i < kDrafts; ++i) {
        if (drafts[i] != 0 || probs[i] != 0.0f) return 15;
    }

    return 0;
}

int test_choose_window_bounds_with_zero_thresholds() {
    using strata::core::dflash2_effective_drafts;
    using strata::spec::WindowRuleIn;
    using strata::spec::choose_window;

    constexpr int kDrafts = 7;
    constexpr int S_mtp = 8;
    constexpr int env_cap = 3;

    const int eff_draft = dflash2_effective_drafts(kDrafts, /*tree_mode=*/false, env_cap);
    const int df2_cap = std::min(S_mtp, eff_draft + 1);
    if (df2_cap != 4) return 20;

    const float probs[kDrafts] = {0.95f, 0.90f, 0.85f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Zero thresholds (spec_min_p == 0, draft_conf == 0): choose_window returns in.start,
    // which must be bounded by df2_cap so trailing slots never enter the verify window.
    {
        WindowRuleIn wr;
        wr.use_mtp = false;
        wr.draft_on = true;
        wr.df2_active = true;
        wr.spec_cost = false;
        wr.first_window = false;
        wr.cap = df2_cap;
        wr.start = df2_cap;
        wr.spec_min_p = 0.0;
        wr.draft_conf = 0.0;
        wr.dprob = probs;
        if (choose_window(wr) != df2_cap) return 21;
    }

    // Non-zero draft_conf with high probabilities on active slots and 0.0f on trailing slots:
    // stays bounded by df2_cap.
    {
        WindowRuleIn wr;
        wr.use_mtp = true;
        wr.draft_on = true;
        wr.df2_active = true;
        wr.spec_cost = true;
        wr.first_window = false;
        wr.chain_rows = 1;
        wr.cap = df2_cap;
        wr.start = df2_cap;
        wr.spec_min_p = 0.0;
        wr.draft_conf = 0.25;
        wr.dprob = probs;
        if (choose_window(wr) != df2_cap) return 22;
    }

    // Fallback when cap >= ndraft (e.g. --spec 6 -> S_mtp = 6, ndraft = 5, env_cap = 5):
    // df2_cap equals S_mtp and preserves full-width window behavior.
    {
        const int eff_full = dflash2_effective_drafts(5, /*tree_mode=*/false, 5);
        const int full_cap = std::min(6, eff_full + 1);
        if (full_cap != 6) return 23;

        const float full_probs[5] = {0.95f, 0.90f, 0.85f, 0.80f, 0.75f};
        WindowRuleIn wr;
        wr.draft_on = true;
        wr.df2_active = true;
        wr.cap = full_cap;
        wr.start = full_cap;
        wr.spec_min_p = 0.0;
        wr.draft_conf = 0.0;
        wr.dprob = full_probs;
        if (choose_window(wr) != 6) return 24;
    }

    return 0;
}

}  // namespace

int main() {
    if (int rc = test_cap_clamping_and_fallback(); rc != 0) return rc;
    if (int rc = test_tree_mode_transition_zeroes_trailing_slots(); rc != 0) return rc;
    if (int rc = test_choose_window_bounds_with_zero_thresholds(); rc != 0) return rc;
    return 0;
}
