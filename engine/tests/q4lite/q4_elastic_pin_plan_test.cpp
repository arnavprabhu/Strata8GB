// q4_elastic_pin_plan_test: CPU-only regression test for ElasticExperts::init retry budget
// arithmetic (src/q4lite/q4_elastic_pin_plan.hpp). Requires no GPU, no model weights, and no network.
#include "q4_elastic_pin_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;

    // 1. Below 256 MiB floor: returns 0 (caller aborts).
    CHECK(elastic_retry_budget(0) == 0);
    CHECK(elastic_retry_budget(1) == 0);
    CHECK(elastic_retry_budget(128 * kMiB) == 0);
    CHECK(elastic_retry_budget(256 * kMiB - 1) == 0);

    // 2. [256 MiB, 512 MiB) previously underflowed uint64_t to ~18.4 EiB.
    for (uint64_t held : {256 * kMiB, 257 * kMiB, 300 * kMiB, 384 * kMiB, 511 * kMiB, 512 * kMiB - 1}) {
        const uint64_t next = elastic_retry_budget(held);
        CHECK(next > 0 && next < held);
        CHECK(next == held - held / 2);
    }

    // 3. Exactly 512 MiB previously wrapped to 0 (which init treats as unlimited RAM).
    CHECK(elastic_retry_budget(512 * kMiB) == 256 * kMiB);

    // 4. (512 MiB, 1024 MiB): shrinks by half without dropping near 0.
    for (uint64_t held : {513 * kMiB, 600 * kMiB, 768 * kMiB, 1024 * kMiB - 1}) {
        const uint64_t next = elastic_retry_budget(held);
        CHECK(next > 0 && next < held);
        CHECK(next == held - held / 2);
    }

    // 5. >= 1 GiB: identical to held - max(held / 6, 512 MiB).
    for (uint64_t held : {1 * kGiB, 1536 * kMiB, 2 * kGiB, 3 * kGiB, 6000 * kMiB, 16 * kGiB, 64 * kGiB}) {
        const uint64_t expected = held - std::max<uint64_t>(held / 6, 512 * kMiB);
        CHECK(elastic_retry_budget(held) == expected);
    }

    // 6. Repeated shrinkage from any starting value strictly decreases and terminates at 0.
    for (uint64_t start : {256 * kMiB, 384 * kMiB, 512 * kMiB, 2 * kGiB, 16 * kGiB}) {
        uint64_t cur = start;
        int steps = 0;
        while (true) {
            const uint64_t next = elastic_retry_budget(cur);
            if (next == 0) break;
            CHECK(next < cur);
            cur = next;
            ++steps;
            CHECK(steps < 64);
        }
        CHECK(cur < 256 * kMiB);
    }

    if (g_bad == 0) {
        std::printf("q4_elastic_pin_plan_test: ok\n");
    }
    return g_bad == 0 ? 0 : 1;
}
