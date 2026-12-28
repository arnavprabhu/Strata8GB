// tests/q4lite/q4_spec_math_test.cpp - Host tests for q4_spec_math.hpp (top1_prob finite-check, normalization,
// clamping, and MTP confidence-gating safety). Runs on CPU with no GPU.
#include "q4_spec_math.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

namespace {

float ref_top1_prob_double(const std::vector<float>& lg) {
    if (lg.empty()) return 0.0f;
    double mx = -std::numeric_limits<double>::infinity();
    for (float x : lg) {
        if (!std::isfinite(x)) return 0.0f;
        mx = std::max(mx, static_cast<double>(x));
    }
    double sum = 0.0;
    for (float x : lg) sum += std::exp(static_cast<double>(x) - mx);
    if (!std::isfinite(sum) || !(sum > 0.0)) return 0.0f;
    const double p = 1.0 / sum;
    return static_cast<float>(std::clamp(p, 0.0, 1.0));
}

}  // namespace

int main() {
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // 1. q4_spec_is_finite checks.
    CHECK(q4_spec_is_finite(0.0f));
    CHECK(q4_spec_is_finite(-0.0f));
    CHECK(q4_spec_is_finite(FLT_MAX));
    CHECK(q4_spec_is_finite(-FLT_MAX));
    CHECK(!q4_spec_is_finite(pinf));
    CHECK(!q4_spec_is_finite(ninf));
    CHECK(!q4_spec_is_finite(qnan));
    CHECK(!q4_spec_is_finite(-qnan));

    // 2. q4_top1_prob_from_sum edge cases and clamping.
    CHECK(q4_top1_prob_from_sum(0, 1.0f, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(-4, 1.0f, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, 2.0f, true) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, 0.0f, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, -0.0f, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, -1.0f, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, pinf, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, ninf, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, qnan, false) == 0.0f);
    CHECK(q4_top1_prob_from_sum(16, 1.0f, false) == 1.0f);
    CHECK(q4_top1_prob_from_sum(16, 0.9999f, false) == 1.0f);
    CHECK(q4_top1_prob_from_sum(16, 0.5f, false) == 1.0f);
    CHECK(q4_top1_prob_from_sum(16, 1.0e-40f, false) == 1.0f);
    CHECK(std::fabs(q4_top1_prob_from_sum(16, 4.0f, false) - 0.25f) < 1e-7f);

    // 3. q4_top1_prob_row degenerate rows.
    CHECK(q4_top1_prob_row(nullptr, 10) == 0.0f);
    {
        const float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        CHECK(q4_top1_prob_row(v, 0) == 0.0f);
        CHECK(q4_top1_prob_row(v, -1) == 0.0f);
    }
    {
        const float all_ninf[4] = {ninf, ninf, ninf, ninf};
        CHECK(q4_top1_prob_row(all_ninf, 4) == 0.0f);
    }
    {
        const float mixed_ninf[4] = {1.0f, 2.0f, ninf, 0.5f};
        CHECK(q4_top1_prob_row(mixed_ninf, 4) == 0.0f);
    }
    {
        const float with_pinf[4] = {1.0f, pinf, 2.0f, 0.0f};
        CHECK(q4_top1_prob_row(with_pinf, 4) == 0.0f);
    }
    {
        const float with_nan[4] = {1.0f, 2.0f, qnan, 0.0f};
        CHECK(q4_top1_prob_row(with_nan, 4) == 0.0f);
    }
    {
        const float first_nan[2] = {qnan, 1.0f};
        CHECK(q4_top1_prob_row(first_nan, 2) == 0.0f);
    }

    // 4. Exact finite rows including extreme finite values.
    {
        const float s1[1] = {0.0f};
        const float s2[1] = {-FLT_MAX};
        const float s3[1] = {FLT_MAX};
        CHECK(q4_top1_prob_row(s1, 1) == 1.0f);
        CHECK(q4_top1_prob_row(s2, 1) == 1.0f);
        CHECK(q4_top1_prob_row(s3, 1) == 1.0f);
    }
    {
        const float uniform[8] = {3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f};
        CHECK(std::fabs(q4_top1_prob_row(uniform, 8) - 0.125f) < 1e-6f);
    }
    {
        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 4.0f);
        for (int n : {1, 2, 7, 32, 257, 4096}) {
            std::vector<float> lg(static_cast<size_t>(n));
            for (float& x : lg) x = nd(rng);
            const float got = q4_top1_prob_row(lg.data(), n);
            const float ref = ref_top1_prob_double(lg);
            CHECK(std::isfinite(got));
            CHECK(got >= 0.0f && got <= 1.0f);
            CHECK(std::fabs(got - ref) < 1e-5f);
        }
    }

    // 5. MTP confidence gating loop safety (q4_mtp.cu:L1698-L1704):
    // degenerate rows produce 0.0f -> cum * dconf[use] < tau -> gate keeps 1 safe draft with finite dconf.
    {
        const float deg_rows[4][4] = {
            {ninf, ninf, ninf, ninf},
            {1.0f, pinf, 0.0f, -1.0f},
            {0.0f, qnan, 1.0f, 2.0f},
            {0.0f, 1.0f, ninf, 2.0f},
        };
        float dconf[4] = {};
        for (int i = 0; i < 4; ++i) {
            dconf[i] = q4_top1_prob_row(deg_rows[i], 4);
            CHECK(std::isfinite(dconf[i]) && dconf[i] == 0.0f);
        }
        const float tau = 0.25f;
        float cum = 1.0f;
        int use = 0;
        while (use < 4 && cum * dconf[use] >= tau) cum *= dconf[use++];
        use = std::max<int>(1, use);
        CHECK(use == 1);
    }

    // 6. q4_screen_minp_continue direct edge cases.
    CHECK(q4_screen_minp_continue(0.5f, 0.5f, true, false) == 1);
    CHECK(q4_screen_minp_continue(0.499f, 0.5f, true, false) == 0);
    CHECK(q4_screen_minp_continue(0.0f, 0.0f, true, true) == 0);
    CHECK(q4_screen_minp_continue(0.0f, 0.0f, false, false) == 0);
    CHECK(q4_screen_minp_continue(1.0f, qnan, true, false) == 0);
    CHECK(q4_screen_minp_continue(1.0f, pinf, true, false) == 0);
    CHECK(q4_screen_minp_continue(1.0f, ninf, true, false) == 0);
    CHECK(q4_screen_minp_continue(qnan, 0.0f, true, false) == 0);

    // 7. q4_screen_top2_minp_row degenerate and edge-case inputs.
    {
        const float v[3] = {1.0f, 2.0f, 3.0f};
        const int ids[3] = {10, 20, 30};

        const Q4ScreenTop2GateResult r_null = q4_screen_top2_minp_row(nullptr, ids, 3, 0.0f);
        CHECK(r_null.top1_id == -1 && r_null.top2_id == -1 && r_null.top1_prob == 0.0f && r_null.cont == 0);

        const Q4ScreenTop2GateResult r_zero = q4_screen_top2_minp_row(v, ids, 0, 0.0f);
        CHECK(r_zero.top1_id == -1 && r_zero.top2_id == -1 && r_zero.top1_prob == 0.0f && r_zero.cont == 0);

        const Q4ScreenTop2GateResult r_neg = q4_screen_top2_minp_row(v, ids, -5, 0.0f);
        CHECK(r_neg.top1_id == -1 && r_neg.top2_id == -1 && r_neg.top1_prob == 0.0f && r_neg.cont == 0);
    }

    // Single candidate (n_screen == 1): top2_id must be -1 (never fabricated 0), top1_prob == 1.0f.
    {
        const float v1[1] = {-2.5f};
        const int ids1[1] = {42};
        const Q4ScreenTop2GateResult r_pass = q4_screen_top2_minp_row(v1, ids1, 1, 0.5f);
        CHECK(r_pass.top1_id == 42 && r_pass.top2_id == -1 && r_pass.top1_prob == 1.0f && r_pass.cont == 1);

        const Q4ScreenTop2GateResult r_fail = q4_screen_top2_minp_row(v1, ids1, 1, 1.1f);
        CHECK(r_fail.top1_id == 42 && r_fail.top2_id == -1 && r_fail.top1_prob == 1.0f && r_fail.cont == 0);

        const Q4ScreenTop2GateResult r_ident = q4_screen_top2_minp_row(v1, nullptr, 1, 0.0f);
        CHECK(r_ident.top1_id == 0 && r_ident.top2_id == -1 && r_ident.top1_prob == 1.0f && r_ident.cont == 1);
    }

    // n_screen == 2 with NUL token 188 masked: behaves as single valid candidate (no token 0 fabrication).
    {
        const float v2[2] = {10.0f, -1.5f};
        const int ids2[2] = {188, 77};
        const Q4ScreenTop2GateResult r = q4_screen_top2_minp_row(v2, ids2, 2, 0.0f);
        CHECK(r.top1_id == 77 && r.top2_id == -1 && r.top1_prob == 1.0f && r.cont == 1);

        // Masked token 188 with NaN logit does not poison valid unmasked candidate.
        const float v2_nan[2] = {qnan, -1.5f};
        const Q4ScreenTop2GateResult r_nan = q4_screen_top2_minp_row(v2_nan, ids2, 2, 0.0f);
        CHECK(r_nan.top1_id == 77 && r_nan.top2_id == -1 && r_nan.top1_prob == 1.0f && r_nan.cont == 1);

        // Only token 188 present -> no valid candidate -> (-1, -1, 0.0f, 0) even for min_p_thresh == 0.0f.
        const float v1_nul[1] = {5.0f};
        const int ids1_nul[1] = {188};
        const Q4ScreenTop2GateResult r_only_nul = q4_screen_top2_minp_row(v1_nul, ids1_nul, 1, 0.0f);
        CHECK(r_only_nul.top1_id == -1 && r_only_nul.top2_id == -1 && r_only_nul.top1_prob == 0.0f && r_only_nul.cont == 0);
    }

    // screen_ids == nullptr identity mapping: token 188 is NOT masked when screen_ids is null.
    {
        std::vector<float> lg(200, -10.0f);
        lg[188] = 5.0f;
        lg[12] = 4.0f;
        const Q4ScreenTop2GateResult r = q4_screen_top2_minp_row(lg.data(), nullptr, 200, 0.5f);
        CHECK(r.top1_id == 188 && r.top2_id == 12);
        CHECK(r.top1_prob > 0.7f && r.top1_prob <= 1.0f && r.cont == 1);
    }

    // Tie-breaking by lowest token ID.
    {
        const float v_tie[4] = {2.0f, 2.0f, 2.0f, 1.0f};
        const int ids_tie[4] = {90, 15, 45, 5};
        const Q4ScreenTop2GateResult r = q4_screen_top2_minp_row(v_tie, ids_tie, 4, 0.2f);
        CHECK(r.top1_id == 15 && r.top2_id == 45);
        CHECK(r.top1_prob > 0.25f && r.top1_prob < 0.35f && r.cont == 1);
    }

    // Extreme finite values below -3.0e38f (-FLT_MAX): must not fabricate token 0.
    {
        const float v_fmin_single[1] = {-FLT_MAX};
        const int ids_fmin_single[1] = {33};
        const Q4ScreenTop2GateResult r1 = q4_screen_top2_minp_row(v_fmin_single, ids_fmin_single, 1, 0.0f);
        CHECK(r1.top1_id == 33 && r1.top2_id == -1 && r1.top1_prob == 1.0f && r1.cont == 1);

        const float v_fmin_pair[2] = {-FLT_MAX, -FLT_MAX};
        const int ids_fmin_pair[2] = {88, 17};
        const Q4ScreenTop2GateResult r2 = q4_screen_top2_minp_row(v_fmin_pair, ids_fmin_pair, 2, 0.5f);
        CHECK(r2.top1_id == 17 && r2.top2_id == 88);
        CHECK(std::fabs(r2.top1_prob - 0.5f) < 1e-6f && r2.cont == 1);
    }

    // Non-finite logits (mixed NaN, mixed +Inf, mixed -Inf, all -Inf): prob == 0.0f and cont == 0 even at min_p_thresh == 0.0f.
    {
        const int ids[4] = {10, 20, 30, 40};

        const float v_nan[4] = {1.0f, qnan, 3.0f, 2.0f};
        const Q4ScreenTop2GateResult r_nan = q4_screen_top2_minp_row(v_nan, ids, 4, 0.0f);
        CHECK(r_nan.top1_id == 30 && r_nan.top2_id == 40 && r_nan.top1_prob == 0.0f && r_nan.cont == 0);

        const float v_pinf[4] = {1.0f, pinf, 3.0f, 2.0f};
        const Q4ScreenTop2GateResult r_pinf = q4_screen_top2_minp_row(v_pinf, ids, 4, 0.0f);
        CHECK(r_pinf.top1_id == 30 && r_pinf.top2_id == 40 && r_pinf.top1_prob == 0.0f && r_pinf.cont == 0);

        const float v_ninf[4] = {1.0f, ninf, 3.0f, 2.0f};
        const Q4ScreenTop2GateResult r_ninf = q4_screen_top2_minp_row(v_ninf, ids, 4, 0.0f);
        CHECK(r_ninf.top1_id == 30 && r_ninf.top2_id == 40 && r_ninf.top1_prob == 0.0f && r_ninf.cont == 0);

        const float v_all_ninf[4] = {ninf, ninf, ninf, ninf};
        const Q4ScreenTop2GateResult r_all_ninf = q4_screen_top2_minp_row(v_all_ninf, ids, 4, 0.0f);
        CHECK(r_all_ninf.top1_id == -1 && r_all_ninf.top2_id == -1 && r_all_ninf.top1_prob == 0.0f && r_all_ninf.cont == 0);

        // Single finite candidate + NaN: top2_id must stay -1 (no fabricated 0), prob == 0.0f, cont == 0.
        const float v_one_fin[2] = {qnan, 4.0f};
        const int ids2[2] = {10, 20};
        const Q4ScreenTop2GateResult r_one = q4_screen_top2_minp_row(v_one_fin, ids2, 2, 0.0f);
        CHECK(r_one.top1_id == 20 && r_one.top2_id == -1 && r_one.top1_prob == 0.0f && r_one.cont == 0);
    }

    // 8. Parity between scalar reference, 256-thread/8-warp reduction simulation, and double-precision reference.
    {
        auto sim_kernel_256 = [](const float* lg, const int* ids, int n, float min_p) -> Q4ScreenTop2GateResult {
            Q4ScreenTop2GateResult out{-1, -1, 0.0f, 0};
            if (n <= 0 || lg == nullptr) return out;
            const bool mask_nul = (ids != nullptr);
            Q4ScreenTop2State warp_top2[8];
            int warp_bad[8] = {};
            for (int w = 0; w < 8; ++w) {
                Q4ScreenTop2State lane_st[32];
                int lane_bad[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    lane_st[lane] = q4_screen_top2_empty();
                    const int tid = (w << 5) | lane;
                    for (int r = tid; r < n; r += 256) {
                        const int tok = ids ? ids[r] : r;
                        if (mask_nul && tok == 188) continue;
                        const float v = lg[r];
                        if (!q4_spec_is_finite(v)) {
                            lane_bad[lane] = 1;
                            continue;
                        }
                        q4_screen_top2_insert(lane_st[lane], v, tok);
                    }
                }
                for (int off = 16; off >= 1; off >>= 1) {
                    Q4ScreenTop2State next_st[32];
                    int next_bad[32] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        next_st[lane] = lane_st[lane];
                        q4_screen_top2_merge(next_st[lane], lane_st[lane ^ off]);
                        next_bad[lane] = lane_bad[lane] | lane_bad[lane ^ off];
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        lane_st[lane] = next_st[lane];
                        lane_bad[lane] = next_bad[lane];
                    }
                }
                warp_top2[w] = lane_st[0];
                warp_bad[w] = lane_bad[0];
            }
            Q4ScreenTop2State g = q4_screen_top2_empty();
            int gbad = 0;
            for (int w = 0; w < 8; ++w) {
                q4_screen_top2_merge(g, warp_top2[w]);
                gbad |= warp_bad[w];
            }
            const bool has_valid_top1 = (g.id1 >= 0 && q4_spec_is_finite(g.best1));
            const bool any_nonfinite = (gbad != 0) || !has_valid_top1;
            out.top1_id = g.id1;
            out.top2_id = g.id2;
            if (any_nonfinite) {
                out.top1_prob = 0.0f;
                out.cont = 0;
                return out;
            }
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) {
                float wsum = 0.0f;
                for (int lane = 0; lane < 32; ++lane) {
                    const int tid = (w << 5) | lane;
                    for (int r = tid; r < n; r += 256) {
                        const int tok = ids ? ids[r] : r;
                        if (mask_nul && tok == 188) continue;
                        wsum += std::exp(lg[r] - g.best1);
                    }
                }
                tot += wsum;
            }
            out.top1_prob = q4_top1_prob_from_sum(n, tot, false);
            out.cont = q4_screen_minp_continue(out.top1_prob, min_p, true, false);
            return out;
        };

        std::mt19937 rng(54321);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int n : {1, 2, 7, 32, 257, 1024}) {
            std::vector<float> lg(static_cast<size_t>(n));
            std::vector<int> ids(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                lg[static_cast<size_t>(i)] = nd(rng);
                ids[static_cast<size_t>(i)] = (i == 0 && n > 1) ? 188 : (1000 + (n - i) * 3);
            }
            const Q4ScreenTop2GateResult row_mapped = q4_screen_top2_minp_row(lg.data(), ids.data(), n, 0.1f);
            const Q4ScreenTop2GateResult sim_mapped = sim_kernel_256(lg.data(), ids.data(), n, 0.1f);
            CHECK(row_mapped.top1_id == sim_mapped.top1_id);
            CHECK(row_mapped.top2_id == sim_mapped.top2_id);
            CHECK(std::fabs(row_mapped.top1_prob - sim_mapped.top1_prob) < 1e-5f);
            CHECK(row_mapped.cont == sim_mapped.cont);
            if (n > 1) {
                CHECK(row_mapped.top1_id != 188 && row_mapped.top2_id != 188);
            }

            const Q4ScreenTop2GateResult row_ident = q4_screen_top2_minp_row(lg.data(), nullptr, n, 0.1f);
            const Q4ScreenTop2GateResult sim_ident = sim_kernel_256(lg.data(), nullptr, n, 0.1f);
            CHECK(row_ident.top1_id == sim_ident.top1_id);
            CHECK(row_ident.top2_id == sim_ident.top2_id);
            CHECK(std::fabs(row_ident.top1_prob - sim_ident.top1_prob) < 1e-5f);
            CHECK(row_ident.cont == sim_ident.cont);

            const float ref_p = ref_top1_prob_double(lg);
            CHECK(std::fabs(row_ident.top1_prob - ref_p) < 1e-5f);
        }
    }

    if (g_bad == 0) std::printf("q4_spec_math_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
