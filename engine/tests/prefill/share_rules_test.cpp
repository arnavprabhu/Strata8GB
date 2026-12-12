// The default CPU share is not armed when every expert is resident (#1595): no GPU, no model.
#include <cstdio>
#include <string>

#include "strata/prefill/share_rules.hpp"

using strata::prefill::share_rules::default_share_has_work;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    const long long pairs = 48 * 512;
    CHECK(default_share_has_work(pairs - 1, pairs));       // one expert streams: the share has something to take
    CHECK(default_share_has_work(1500, pairs));            // a 12 GB card: most of them stream
    CHECK(!default_share_has_work(pairs, pairs));          // every expert resident: nothing to take
    CHECK(!default_share_has_work(pairs + 100, pairs));    // a cache with spare slots
    CHECK(default_share_has_work(0, pairs));               // empty cache
    CHECK(default_share_has_work(100000, 0));              // total unknown: keep today's behaviour
    static_assert(!default_share_has_work(10, 10), "constexpr");

    // BW-MEASURE E25: the default limit is 3,072 tokens, 1,024 for a class that keeps the old one
    CHECK(strata::prefill::share_rules::default_share_limit() == 3072);
    CHECK(strata::prefill::share_rules::default_share_limit(true) == strata::prefill::share_rules::kShareLimitNew);
    CHECK(strata::prefill::share_rules::default_share_limit(false) == 1024);
    CHECK(strata::prefill::share_rules::gfx12_share_limit(true) == 2304 && strata::prefill::share_rules::gfx12_share_limit(false) == 3072);   // AMD-Q
    static_assert(strata::prefill::share_rules::kShareLimitOld == 1024, "the old limit (the way back is STRATA_PREFILL_CPU_SHARE_MAX=1024)");

    // BW-F: the card layouts that arm the default share: one card as before, two cards (one later stage) by the switch's default, nothing else
    {
        using namespace strata::prefill::share_rules;
        CHECK(default_share_layout(0, false, -1) && default_share_layout(0, false, 0) && default_share_layout(0, false, 1));   // one card: STRATA_SPLIT_CPU_SHARE is not read
        CHECK(default_share_layout(1, true, -1) == kSplitShareDefault);                                                       // two cards, the switch unset
        CHECK(!default_share_layout(1, true, 0) && default_share_layout(1, true, 1));                                          // the switch both ways
        CHECK(!default_share_layout(2, true, -1) && !default_share_layout(2, true, 1) && !default_share_layout(3, true, 1));  // three and four cards: not measured, never armed by default
        CHECK(!default_share_layout(1, true, -1, false) && !default_share_layout(1, true, 1, false) && default_share_layout(0, false, -1, false));   // HIP / SYCL: the split stays off, one card as before
        CHECK(!default_share_layout(1, false, 1) && !default_share_layout(0, true, 1));                                        // helper caches (no layer split) and an inconsistent split: off
        CHECK(split_share_env_of(nullptr) == -1 && split_share_env_of("") == -1 && split_share_env_of("0") == 0 && split_share_env_of("1") == 1 && split_share_env_of("on") == 1);
        static_assert(default_share_layout(0, false, -1), "constexpr");
    }
    // H11: memory verdicts
    using namespace strata::prefill::share_rules;
    const uint64_t G = 1ull << 30;
    ShareMemory m;
    m.buffer_bytes = G / 3;
    CHECK(default_share_memory_verdict(m).arm);                                   // nothing known: today's behaviour
    m.avail_ram = 20 * G; m.avail_commit = 30 * G;
    CHECK(default_share_memory_verdict(m).arm);                                   // plenty of RAM and commit
    m.avail_ram = 3 * G;
    CHECK(!default_share_memory_verdict(m).arm);                                  // RAM below buffers + margin
    CHECK(default_share_memory_verdict(m).why.find("RAM is free") != std::string::npos);
    m.avail_ram = kShareRamMargin + m.buffer_bytes;
    CHECK(default_share_memory_verdict(m).arm);                                   // exactly enough
    m.avail_ram = kShareRamMargin + m.buffer_bytes - 1;
    CHECK(!default_share_memory_verdict(m).arm);                                  // one byte short
    m.avail_ram = 20 * G; m.avail_commit = 3 * G;
    {
        const ShareVerdict v = default_share_memory_verdict(m);
        CHECK(!v.arm);                                                            // Windows commit nearly used up
        CHECK(v.why.find("commit") != std::string::npos);
    }
    m.avail_commit = kUnknown;
    m.inplace_bytes = 18 * G;                                                     // file pages the RAM cannot keep
    {
        const ShareVerdict v = default_share_memory_verdict(m);
        CHECK(!v.arm);
        CHECK(v.why.find("file pages") != std::string::npos);
    }
    m.inplace_bytes = 10 * G;                                                     // they fit with the margin
    CHECK(default_share_memory_verdict(m).arm);
    m.avail_ram = kUnknown; m.inplace_bytes = 500 * G;
    CHECK(default_share_memory_verdict(m).arm);                                   // RAM unknown: never blocks
    // BW-H: the link-aware limit and expert width (RTX 5090, UD-Q4_K_XL: 24,576 experts of ~3.13 MB, 8,056 on the card)
    {
        LinkRuleIn in;
        in.pool_workers = 22; in.resident = 8056; in.total = 24576; in.blob_mb = 3.133;
        CHECK(!link_rule(in).arm);                                     // no probe: today's behaviour
        in.link_gbps = 28.3;                                           // PCIe 5.0 x8 (EPYC 9B14, 22 workers): the measured crossing is 8.8K tokens
        LinkRule r = link_rule(in);
        CHECK(r.arm && r.limit == 6144 && r.nt == kLinkNt);
        CHECK(r.floor_ms > 1800.0 && r.floor_ms < 1860.0);
        in.pool_workers = 8;                                           // a small pool takes less (8 workers: the crossing fell from 8.8K to 7.7K)
        CHECK(link_rule(in).limit == 5120 && link_rule(in).nt == kLinkNt);
        CHECK(link_pool_factor(0) == 1.0 && link_pool_factor(64) == 1.0 && link_pool_factor(22) == 1.0 && link_pool_factor(8) < link_pool_factor(16));
        in.link_gbps = 14.1; in.pool_workers = 32;                     // PCIe 4.0 x8 (Xeon 8352V, 32 workers): crossing 14.0K
        r = link_rule(in);
        CHECK(r.arm && r.limit == 12288 && r.nt == kLinkNtWide);
        in.link_gbps = 53.6; in.pool_workers = 15;                     // PCIe 5.0 x16 (Ryzen 9 9950X, 15 workers): crossing 4.2K, the default 3,072 stays
        r = link_rule(in);
        CHECK(r.arm && r.limit == kShareLimitNew && r.nt == 0);
        in.link_gbps = 3.6; in.pool_workers = 32;                      // PCIe 4.0 x2: the cap, 64-token experts
        r = link_rule(in);
        CHECK(r.arm && r.limit == kShareLimitMax && r.nt == kLinkNtWide);
        in.link_gbps = 1000.0;                                         // a link so fast the floor is tiny: never below the default
        CHECK(link_rule(in).limit == kShareLimitNew);
        in.link_gbps = 28.3; in.resident = 24576;                      // every expert resident: nothing to take
        CHECK(!link_rule(in).arm);
        in.resident = -1;
        CHECK(!link_rule(in).arm);                                     // the card's counts not known
        CHECK(env_state(nullptr) == -1 && env_state("") == -1 && env_state("1") == 1 && env_state("0") == 0 && env_state("auto") == 0);
        CHECK(link_rule_enabled(true, true, true, 12, 0, -1));         // sm_120: enabled by default
        CHECK(link_rule_enabled(true, true, true, 8, 6, -1));          // sm_86 (Ampere): enabled by default (Track 6A)
        CHECK(link_rule_enabled(true, true, true, 8, 9, -1));          // sm_89 (Ada): enabled by default (Track 6A)
        CHECK(!link_rule_enabled(true, true, true, 7, 5, -1));         // older Turing: not measured
        CHECK(link_rule_enabled(true, true, true, 7, 5, 1));           // =1 asks for it
        CHECK(!link_rule_enabled(true, true, true, 12, 0, 0));         // =0 is the way back
        CHECK(!link_rule_enabled(true, false, true, 12, 0, -1));       // an integrated card
        CHECK(!link_rule_enabled(true, true, false, 12, 0, 1));        // no probe: nothing to read the link from
        CHECK(!link_rule_enabled(false, true, true, 12, 0, 1));        // HIP
    }
    // CPU share staging buffer sizing and memory verdict alignment across chunk limits and expert widths
    {
        const int64_t n_expert = 512, n_embd = 2560, k_used = 10;
        const int64_t rows_max = kShareRowsMaxDefault;
        // Exact pinned staging bytes (scratch_reserve = 0) vs Prefill::init() formula:
        // cpu_x = ts * n_embd * 4, cpu_rows = rows * n_embd * 4, cpu_ones = rows * 4
        auto expected_pinned = [&](int64_t ts, int nt) -> uint64_t {
            const int64_t rows = std::min<int64_t>({ts * k_used, (int64_t) nt * n_expert, rows_max});
            return (uint64_t) ts * (uint64_t) n_embd * 4ull +
                   (uint64_t) rows * (uint64_t) n_embd * 4ull +
                   (uint64_t) rows * 4ull;
        };
        const int64_t limits[] = {1024, 3072, 20480};
        const int nts[] = {8, 32, 64};
        for (int64_t lim : limits) {
            for (int nt : nts) {
                const uint64_t pinned_exact = share_buffer_bytes(lim, nt, rows_max, n_expert, n_embd, 0, k_used);
                CHECK(pinned_exact == expected_pinned(lim, nt));
                const uint64_t total = share_buffer_bytes(lim, nt, rows_max, n_expert, n_embd, kShareScratchReserve, k_used);
                CHECK(total == pinned_exact + kShareScratchReserve);
            }
        }
        // Specific footprint checks:
        // 1,024 tokens, nt=8: cpu_x 10 MiB + cpu_rows 40 MiB + cpu_ones 16 KiB + 256 MiB scratch
        const uint64_t b_1k_8 = share_buffer_bytes(1024, 8, rows_max, n_expert, n_embd, kShareScratchReserve, k_used);
        CHECK(b_1k_8 == (10ull << 20) + (40ull << 20) + (16ull << 10) + kShareScratchReserve);
        // 3,072 tokens, nt=32: cpu_x 30 MiB + cpu_rows 160 MiB + cpu_ones 64 KiB + 256 MiB scratch
        const uint64_t b_3k_32 = share_buffer_bytes(3072, 32, rows_max, n_expert, n_embd, kShareScratchReserve, k_used);
        CHECK(b_3k_32 == (30ull << 20) + (160ull << 20) + (64ull << 10) + kShareScratchReserve);
        // 20,480 tokens, nt=64: cpu_x 200 MiB + cpu_rows 160 MiB (capped at 16,384 rows) + cpu_ones 64 KiB + 256 MiB scratch
        const uint64_t b_20k_64 = share_buffer_bytes(20480, 64, rows_max, n_expert, n_embd, kShareScratchReserve, k_used);
        CHECK(b_20k_64 == (200ull << 20) + (160ull << 20) + (64ull << 10) + kShareScratchReserve);
        // Without n_expert_used, link-rule pairs (1024/8, 3072/8, 3072/32, 20480/64) match identically
        CHECK(share_buffer_bytes(1024, 8, rows_max, n_expert, n_embd) == b_1k_8);
        CHECK(share_buffer_bytes(3072, 32, rows_max, n_expert, n_embd) == b_3k_32);
        CHECK(share_buffer_bytes(20480, 64, rows_max, n_expert, n_embd) == b_20k_64);
        static_assert(share_buffer_bytes(20480, 64, kShareRowsMaxDefault, 512, 2560) >
                      share_buffer_bytes(1024, 8, kShareRowsMaxDefault, 512, 2560), "constexpr");

        // Tight-RAM verdict: 3.45 GiB available passed under the old 1,024-token estimate (~306 MiB + 3 GiB = 3.30 GiB),
        // but MUST be rejected for the 20,480-token / nt=64 allocation (~616 MiB + 3 GiB = 3.60 GiB).
        const uint64_t tight_ram = kShareRamMargin + (450ull << 20);
        ShareMemory old_est;
        old_est.avail_ram = tight_ram;
        old_est.buffer_bytes = b_1k_8;
        CHECK(default_share_memory_verdict(old_est).arm);

        ShareMemory scaled_est;
        scaled_est.avail_ram = tight_ram;
        scaled_est.buffer_bytes = b_20k_64;
        const ShareVerdict sv = default_share_memory_verdict(scaled_est);
        CHECK(!sv.arm);
        CHECK(sv.why.find("RAM is free") != std::string::npos);
    }
    if (failed == 0) std::printf("share_rules_test: ok\n");
    return failed ? 1 : 0;
}
