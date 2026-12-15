// tests/core/dflash2_ple_prefetch_test.cpp - CPU unit tests for DFlash2 PLE prefetch window selection.
#include "strata/core/dflash2_ple_prefetch.hpp"
#include "strata/spec/window_rule.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace strata::core;
using strata::spec::WindowRuleIn;
using strata::spec::choose_window;

namespace {

int g_fails = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
            ++g_fails;                                                                 \
        }                                                                              \
    } while (0)

void check_choose_window_parity(const std::vector<float>& probs, int s_mtp,
                                double draft_conf, double spec_min_p) {
    WindowRuleIn wr;
    wr.use_mtp = false;
    wr.draft_on = true;
    wr.df2_active = true;
    wr.spec_cost = false;
    wr.first_window = false;
    wr.cap = s_mtp;
    wr.start = s_mtp;
    wr.spec_min_p = spec_min_p;
    wr.draft_conf = draft_conf;
    wr.dprob = probs.data();
    const int expected_pf = choose_window(wr) - 1;
    const int got_pf = dflash2_ple_prefetch_count(probs.data(), probs.size(), s_mtp, draft_conf, spec_min_p);
    CHECK(got_pf == expected_pf);
}

void test_ple_prefetch_window_selection() {
    // Chain-product draft_conf mode (takes precedence over spec_min_p).
    // Products: 0.9, 0.72, 0.504, 0.3024, 0.1512
    const std::vector<float> p = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f};
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 8, 0.35, 0.99) == 3);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 8, 0.95, 0.0) == 0);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 8, 0.10, 0.0) == 5);
    // S_mtp caps the window (S_mtp includes anchor, so max drafts = S_mtp - 1).
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 3, 0.10, 0.0) == 2);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 1, 0.10, 0.0) == 0);

    // Per-token spec_min_p mode when draft_conf <= 0.
    // 0.8 >= 0.5, 0.6 >= 0.5, 0.4 < 0.5 -> stops at 2 (does NOT multiply chain).
    const std::vector<float> q = {0.8f, 0.6f, 0.4f, 0.9f};
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 8, 0.0, 0.5) == 2);
    // With draft_conf = 0.5, chain is 0.8 -> 0.48 < 0.5 -> stops at 1.
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 8, 0.5, 0.5) == 1);

    // Both thresholds disabled: prefetches up to min(S_mtp, n_drafts + 1) - 1.
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 8, 0.0, 0.0) == 4);
    CHECK(dflash2_ple_prefetch_count(q.data(), q.size(), 3, 0.0, 0.0) == 2);

    // Edge cases: null or empty drafts.
    CHECK(dflash2_ple_prefetch_count(nullptr, 4, 8, 0.35, 0.1) == 0);
    CHECK(dflash2_ple_prefetch_count(p.data(), 0, 8, 0.35, 0.1) == 0);
    CHECK(dflash2_ple_prefetch_count(p.data(), p.size(), 0, 0.35, 0.1) == 0);
}

void test_ple_prefetch_nan_inf_and_choose_window_parity() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const float kNegInf = -std::numeric_limits<float>::infinity();

    // NaN at index 0 stops immediately in both draft_conf and spec_min_p modes.
    const std::vector<float> nan0 = {kNan, 0.9f, 0.9f, 0.9f};
    CHECK(dflash2_ple_prefetch_count(nan0.data(), nan0.size(), 5, 0.35, 0.0) == 0);
    CHECK(dflash2_ple_prefetch_count(nan0.data(), nan0.size(), 5, 0.0, 0.5) == 0);
    check_choose_window_parity(nan0, 5, 0.35, 0.0);
    check_choose_window_parity(nan0, 5, 0.0, 0.5);
    check_choose_window_parity(nan0, 5, 0.0, 0.0);

    // NaN mid-sequence stops right before the NaN element.
    const std::vector<float> nan2 = {0.9f, 0.8f, kNan, 0.95f};
    CHECK(dflash2_ple_prefetch_count(nan2.data(), nan2.size(), 5, 0.35, 0.0) == 2);
    CHECK(dflash2_ple_prefetch_count(nan2.data(), nan2.size(), 5, 0.0, 0.5) == 2);
    check_choose_window_parity(nan2, 5, 0.35, 0.0);
    check_choose_window_parity(nan2, 5, 0.0, 0.5);
    check_choose_window_parity(nan2, 5, 0.35, 0.5);

    // +Inf passes positive thresholds; -Inf stops immediately.
    const std::vector<float> infs = {0.9f, kInf, 0.8f, kNegInf, 0.9f};
    CHECK(dflash2_ple_prefetch_count(infs.data(), infs.size(), 6, 0.35, 0.0) == 3);
    CHECK(dflash2_ple_prefetch_count(infs.data(), infs.size(), 6, 0.0, 0.5) == 3);
    check_choose_window_parity(infs, 6, 0.35, 0.0);
    check_choose_window_parity(infs, 6, 0.0, 0.5);

    const std::vector<float> neg_inf0 = {kNegInf, 0.9f, 0.9f};
    CHECK(dflash2_ple_prefetch_count(neg_inf0.data(), neg_inf0.size(), 4, 0.35, 0.0) == 0);
    CHECK(dflash2_ple_prefetch_count(neg_inf0.data(), neg_inf0.size(), 4, 0.0, 0.5) == 0);
    check_choose_window_parity(neg_inf0, 4, 0.35, 0.0);
    check_choose_window_parity(neg_inf0, 4, 0.0, 0.5);

    // +Inf followed by 0.0 yields NaN in chain product (inf * 0 = NaN), stopping immediately.
    const std::vector<float> inf_zero = {kInf, 0.0f, 0.9f};
    CHECK(dflash2_ple_prefetch_count(inf_zero.data(), inf_zero.size(), 4, 0.35, 0.0) == 1);
    check_choose_window_parity(inf_zero, 4, 0.35, 0.0);
    check_choose_window_parity(inf_zero, 4, 0.0, 0.5);

    // Finite boundary and general parity checks across S_mtp = 1..6.
    const std::vector<float> finite = {0.9f, 0.8f, 0.5f, 0.6f, 0.5f};
    for (int s_mtp = 1; s_mtp <= 6; ++s_mtp) {
        check_choose_window_parity(finite, s_mtp, 0.35, 0.0);
        check_choose_window_parity(finite, s_mtp, 0.36, 0.99);
        check_choose_window_parity(finite, s_mtp, 0.0, 0.5);
        check_choose_window_parity(finite, s_mtp, 0.0, 0.0);
    }
}

}  // namespace

int main() {
    test_ple_prefetch_window_selection();
    test_ple_prefetch_nan_inf_and_choose_window_parity();
    if (g_fails == 0) std::printf("dflash2_ple_prefetch_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
