// mtp_draft_head_row_cap and prune_draft_vocab (include/strata/core/mtp_head_rule.hpp).  No GPU.
#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

#include "strata/core/mtp_head_rule.hpp"

using strata::core::draft_vocab_special_tail_start;
using strata::core::kDraftVocabSpecialTailMax;
using strata::core::mtp_draft_head_row_cap;
using strata::core::prune_draft_vocab;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static bool contains_id(const std::vector<int32_t>& v, int32_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

static size_t count_id(const std::vector<int32_t>& v, int32_t id) {
    return static_cast<size_t>(std::count(v.begin(), v.end(), id));
}

static std::vector<int32_t> make_vocab(int64_t model_vocab_size, int64_t count) {
    std::vector<int32_t> v;
    v.reserve(static_cast<size_t>(count));
    for (int64_t i = 0; i < count && i < model_vocab_size; ++i) {
        v.push_back(static_cast<int32_t>(i));
    }
    return v;
}

int main() {
    const int64_t n = 2560;
    const int64_t iq4_xs = n / 256 * 136;   // 1360
    const int64_t q4_0 = n / 32 * 18;       // 1440
    const int64_t q6_k = n / 256 * 210;     // 2100
    const int64_t q8_0 = n / 32 * 34;       // 2720
    CHECK(iq4_xs == 1360 && q4_0 == 1440);
    // #5841: an IQ4_XS head rewritten as Q4_0 needs the Q4_0 row: 106,299 rows x 80 bytes = 8.1 MiB more than the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, true) == q4_0);
    CHECK(106299 * (mtp_draft_head_row_cap(iq4_xs, n, true) - iq4_xs) == 106299 * 80);
    // --mtp-q4 off: the head's own row, as before
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, false) == iq4_xs);
    // formats at least as wide as Q4_0: unchanged
    CHECK(mtp_draft_head_row_cap(q6_k, n, true) == q6_k);
    CHECK(mtp_draft_head_row_cap(q8_0, n, true) == q8_0);
    CHECK(mtp_draft_head_row_cap(q4_0, n, true) == q4_0);
    // an n_embd that is no multiple of 32 has no Q4_0 row: the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, 2564, true) == iq4_xs);

    // ---- Vocabulary-relative special tail start across model families ----
    CHECK(draft_vocab_special_tail_start(0) == std::numeric_limits<int64_t>::max());
    CHECK(draft_vocab_special_tail_start(-1) == std::numeric_limits<int64_t>::max());
    CHECK(draft_vocab_special_tail_start(32000) == 32000 - 500);
    CHECK(draft_vocab_special_tail_start(128256) == 128256 - kDraftVocabSpecialTailMax);
    CHECK(draft_vocab_special_tail_start(152064) == 152064 - kDraftVocabSpecialTailMax);
    // Qwen4 248,320 preserves the exact legacy 247,000 threshold.
    CHECK(draft_vocab_special_tail_start(248320) == 247000);
    CHECK(draft_vocab_special_tail_start(256000) == 256000 - kDraftVocabSpecialTailMax);

    // ---- Cap boundary no-op behavior ----
    {
        const std::vector<int32_t> small = {10, 20, 30, 40, 50};
        CHECK(prune_draft_vocab(small, 0, 32000) == small);
        CHECK(prune_draft_vocab(small, -16, 32000) == small);
        CHECK(prune_draft_vocab(small, 5, 32000) == small);
        CHECK(prune_draft_vocab(small, 100, 32000) == small);
        const std::vector<int32_t> empty;
        CHECK(prune_draft_vocab(empty, 49152, 248320).empty());
    }

    // ---- 32K vocabulary (e.g. Llama-2 / Mistral) ----
    {
        const auto v32 = make_vocab(32000, 32000);
        const auto p32 = prune_draft_vocab(v32, 16384, 32000);
        CHECK(p32.size() == 16384 + 500);
        CHECK(contains_id(p32, 0));
        CHECK(contains_id(p32, 16383));
        CHECK(!contains_id(p32, 16384));
        CHECK(!contains_id(p32, 31499));
        CHECK(contains_id(p32, 31500));
        CHECK(contains_id(p32, 31999));
    }

    // ---- 128K vocabulary (e.g. Llama-3 128,256; specials at 128000..128255) ----
    {
        const auto v128 = make_vocab(128256, 128256);
        const auto p128 = prune_draft_vocab(v128, 49152, 128256);
        CHECK(p128.size() == 49152 + static_cast<size_t>(kDraftVocabSpecialTailMax));
        CHECK(contains_id(p128, 128000));
        CHECK(contains_id(p128, 128255));
        CHECK(!contains_id(p128, 49152));
        CHECK(!contains_id(p128, 126935));
    }

    // ---- 152K vocabulary (e.g. Qwen2.5 152,064; specials at 151643..151665) ----
    {
        const auto v152 = make_vocab(152064, 152064);
        const auto p152 = prune_draft_vocab(v152, 49152, 152064);
        CHECK(p152.size() == 49152 + static_cast<size_t>(kDraftVocabSpecialTailMax));
        CHECK(contains_id(p152, 151643));
        CHECK(contains_id(p152, 151665));
        CHECK(contains_id(p152, 152063));
        CHECK(!contains_id(p152, 150000));
    }

    // ---- 248K vocabulary (Qwen4 248,320): exact parity with legacy id >= 247000 ----
    {
        std::vector<int32_t> v248;
        v248.reserve(60000);
        for (int32_t i = 0; i < 55000; ++i) v248.push_back(i);
        for (int32_t i = 246990; i < 248320; ++i) v248.push_back(i);
        std::vector<int32_t> legacy;
        for (int32_t id : v248) {
            if (static_cast<int>(legacy.size()) < 49152 || id >= 247000) legacy.push_back(id);
        }
        const auto p248_mtp = prune_draft_vocab(v248, 49152, 248320);
        const auto p248_df2 = prune_draft_vocab(v248, 49152, 248320, {248071});
        CHECK(p248_mtp == legacy);
        CHECK(p248_df2 == legacy);
        // DFlash2/MTP parity preserves DF-05 head sharing.
        CHECK(p248_df2 == p248_mtp);
    }

    // ---- 256K vocabulary (e.g. Gemma 256,000): bounded L3 tail, not 9,000 extra tokens ----
    {
        const auto v256 = make_vocab(256000, 256000);
        const auto p256 = prune_draft_vocab(v256, 49152, 256000);
        CHECK(p256.size() == 49152 + static_cast<size_t>(kDraftVocabSpecialTailMax));
        CHECK(!contains_id(p256, 247000));
        CHECK(!contains_id(p256, 254679));
        CHECK(contains_id(p256, 254680));
        CHECK(contains_id(p256, 255999));
    }

    // ---- Required special tokens & deduplication ----
    {
        std::vector<int32_t> v = make_vocab(128256, 60000);
        // Add a mid-vocab required special token past cap and below tail_start, plus a duplicate of an early token.
        v.push_back(5);       // duplicate of id 5 already in prefix
        v.push_back(77777);   // required special outside prefix and below tail_start
        v.push_back(77777);   // duplicate of required special in suffix
        v.push_back(128001);  // special in tail
        const auto p = prune_draft_vocab(v, 49152, 128256, {5, 77777, -1, 128256});
        CHECK(count_id(p, 5) == 1);
        CHECK(count_id(p, 77777) == 1);
        CHECK(count_id(p, 128001) == 1);
        CHECK(p.size() == 49152 + 2);  // prefix + 77777 + 128001
        // Prefix-resident mask token keeps exact DFlash2/MTP parity.
        const auto p_mtp = prune_draft_vocab(v, 49152, 128256);
        const auto p_df2_prefix_mask = prune_draft_vocab(v, 49152, 128256, {5});
        CHECK(p_df2_prefix_mask == p_mtp);
    }

    if (failed) { std::fprintf(stderr, "mtp_head_rule_test: %d failed\n", failed); return 1; }
    std::printf("mtp_head_rule_test: ok\n");
    return 0;
}
