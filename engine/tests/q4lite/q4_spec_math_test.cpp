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

    if (g_bad == 0) std::printf("q4_spec_math_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
