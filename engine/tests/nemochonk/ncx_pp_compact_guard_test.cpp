// engine/tests/nemochonk/ncx_pp_compact_guard_test.cpp
//
// CPU unit tests for NCX_PP_COMPACT=1 eligibility, grouped INT8 dispatch eligibility,
// and fail-fast fallback guards in ncx_pp_compact_guard.hpp.

#include "ncx_pp_compact_guard.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

void test_pp_compact_eligibility() {
    // Valid grouped INT8 configs with BW mode off allow compact prefill.
    CHECK(ncx::pp_compact_enabled(true, true, 1, false, false));
    CHECK(ncx::pp_compact_enabled(true, true, 2, false, false));

    // Blackwell NCX_BW=1 sets bw_experts=true while grouped_i8 stays 1: compact must be disabled.
    CHECK(!ncx::pp_compact_enabled(true, true, 1, false, true));
    CHECK(!ncx::pp_compact_enabled(true, true, 2, false, true));

    // Unrequested (default path) stays disabled regardless of arch config.
    CHECK(!ncx::pp_compact_enabled(false, true, 1, false, false));
    CHECK(!ncx::pp_compact_enabled(false, true, 2, false, true));

    // Missing grouped prefill, non-positive grouped_i8, or f16tc active disable compact mode.
    CHECK(!ncx::pp_compact_enabled(true, false, 1, false, false));
    CHECK(!ncx::pp_compact_enabled(true, true, 0, false, false));
    CHECK(!ncx::pp_compact_enabled(true, true, -1, false, false));
    CHECK(!ncx::pp_compact_enabled(true, true, 1, true, false));

    // Exhaustive truth table check over all boolean inputs and grouped_i8 values.
    const int i8_vals[] = {-1, 0, 1, 2};
    for (int req = 0; req <= 1; ++req) {
        for (int gp = 0; gp <= 1; ++gp) {
            for (int i8 : i8_vals) {
                for (int f16 = 0; f16 <= 1; ++f16) {
                    for (int bw = 0; bw <= 1; ++bw) {
                        const bool expected = (req != 0) && (gp != 0) && (i8 > 0) && (f16 == 0) && (bw == 0);
                        CHECK(ncx::pp_compact_enabled(req != 0, gp != 0, i8, f16 != 0, bw != 0) == expected);
                    }
                }
            }
        }
    }
}

void test_grouped_i8_dispatch_guard() {
    // Active BW mode bypasses launch_i8_chain even when grouped_i8 > 0 and aq/as are present.
    CHECK(!ncx::grouped_i8_can_run(true, 1, true, true));
    CHECK(!ncx::grouped_i8_can_run(true, 2, true, true));

    // Valid grouped INT8 dispatch requires !bw, grouped_i8 > 0, and both aq and as buffers.
    CHECK(ncx::grouped_i8_can_run(false, 1, true, true));
    CHECK(ncx::grouped_i8_can_run(false, 2, true, true));

    CHECK(!ncx::grouped_i8_can_run(false, 0, true, true));
    CHECK(!ncx::grouped_i8_can_run(false, -1, true, true));
    CHECK(!ncx::grouped_i8_can_run(false, 1, false, true));
    CHECK(!ncx::grouped_i8_can_run(false, 1, true, false));
    CHECK(!ncx::grouped_i8_can_run(false, 1, false, false));
}

void test_compact_fallback_guard() {
    // Non-compact fallback is strictly forbidden when compact scratch is active.
    CHECK(!ncx::compact_fallback_allowed(true));
    // Non-compact scratch keeps existing fallback behavior.
    CHECK(ncx::compact_fallback_allowed(false));
}

}  // namespace

int main() {
    test_pp_compact_eligibility();
    test_grouped_i8_dispatch_guard();
    test_compact_fallback_guard();
    std::printf("ncx_pp_compact_guard_test: PASS\n");
    return 0;
}
