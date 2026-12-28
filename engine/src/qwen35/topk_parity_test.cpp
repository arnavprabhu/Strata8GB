// CPU parity test for Qwen3.5/Qwen3.6 GPU top-128 candidate extraction, candidate-row sampling/spec_row,
// and flat-hash apply_penalties() at V = 248,320 (header-only sampling.hpp, no GPU required).
#include "strata/qwen35/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <vector>

using namespace strata::qwen35;

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++failures;
    }
}

// Exact CPU mirror of q36_engine.cu's 3-pass bitonic top-128 GPU kernel (k_q36_topk_pass1 / merge / final).
constexpr int kSlices = 128;
constexpr int kSortN = 2048;

void bitonic_sort_2048(uint64_t* a) {
    for (int k = 2; k <= kSortN; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = 0; i < kSortN; ++i) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t x = a[i], y = a[ixj];
                    const bool desc = ((i & k) == 0);
                    if (desc ? (x < y) : (x > y)) {
                        a[i] = y;
                        a[ixj] = x;
                    }
                }
            }
        }
    }
}

std::vector<Candidate> gpu_topk_sim(const std::vector<float>& lg) {
    const int V = (int) lg.size();
    const int S = (V + kSlices - 1) / kSlices;
    std::vector<uint64_t> p1((size_t) kSlices * kTopkCand, 0ull);
    std::vector<uint64_t> buf(kSortN, 0ull);
    // Pass 1: 128 slices -> 128 sorted lists of 128 keys
    for (int slice = 0; slice < kSlices; ++slice) {
        const int base = slice * S;
        for (int i = 0; i < kSortN; ++i) {
            const int g = base + i;
            buf[(size_t) i] = (i < S && g < V) ? topk_encode_key(lg[(size_t) g], g) : 0ull;
        }
        bitonic_sort_2048(buf.data());
        for (int i = 0; i < kTopkCand; ++i) p1[(size_t) slice * kTopkCand + (size_t) i] = buf[(size_t) i];
    }
    // Pass 2: 8 groups of 16 lists -> 8 sorted lists of 128 keys
    std::vector<uint64_t> p2((size_t) 8 * kTopkCand, 0ull);
    for (int g = 0; g < 8; ++g) {
        const uint64_t* src = p1.data() + (size_t) g * 16 * kTopkCand;
        for (int i = 0; i < kSortN; ++i) buf[(size_t) i] = src[i];
        bitonic_sort_2048(buf.data());
        for (int i = 0; i < kTopkCand; ++i) p2[(size_t) g * kTopkCand + (size_t) i] = buf[(size_t) i];
    }
    // Pass 3: 1 group of 8 lists (1024 keys, padded to 2048) -> top 128 Candidates
    for (int i = 0; i < kSortN; ++i) buf[(size_t) i] = (i < 8 * kTopkCand) ? p2[(size_t) i] : 0ull;
    bitonic_sort_2048(buf.data());
    const int out_n = std::min(V, kTopkCand);
    std::vector<Candidate> out((size_t) out_n);
    for (int i = 0; i < out_n; ++i) out[(size_t) i] = topk_decode_key(buf[(size_t) i]);
    return out;
}

bool cand_matches_top_ids(const std::vector<float>& lg, const std::vector<Candidate>& cand, const std::vector<int>& ids) {
    if (cand.size() != ids.size()) return false;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (cand[i].id != ids[i]) return false;
        const float want = lg[(size_t) ids[i]];
        const float got = cand[i].logit;
        if (std::isnan(want)) {
            if (!std::isnan(got)) return false;
        } else if (want == 0.0f) {
            if (got != 0.0f) return false;
        } else {
            uint32_t wb = 0, gb = 0;
            std::memcpy(&wb, &want, 4);
            std::memcpy(&gb, &got, 4);
            if (wb != gb) return false;
        }
    }
    return true;
}

void map_penalties_ref(std::vector<float>& lg, const Sampling& s, const int32_t* h, size_t n) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        if (h == nullptr || n == 0) return;
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= n ? 0 : n - (size_t) s.last_n;
        for (size_t i = from; i < n; ++i) ++cnt[h[i]];
        for (const auto& [id, c] : cnt) {
            if (id < 0 || (size_t) id >= lg.size()) continue;
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
}

}  // namespace

int main() {
    constexpr int V_FULL = 248320;
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    std::mt19937_64 g(20260401);

    // 1. Routing predicate can_use_candidates()
    {
        Sampling s;
        s.temperature = 0.7f; s.top_k = 40;
        check(s.can_use_candidates(128), "non-penalized top_k=40 uses GPU candidates");
        s.top_k = 0;   // effective 64 <= 128
        check(s.can_use_candidates(128), "non-penalized top_k=0 (effective 64) uses GPU candidates");
        s.top_k = 128;
        check(s.can_use_candidates(128), "non-penalized top_k=128 uses GPU candidates");
        s.top_k = 129;
        check(!s.can_use_candidates(128), "top_k=129 falls back to full logits");
        s.top_k = 40; s.repeat = 1.1f; s.last_n = 64;
        check(!s.can_use_candidates(128), "repeat penalty with last_n>0 falls back to full logits");
        s.last_n = 0;
        check(s.can_use_candidates(128), "repeat penalty with last_n=0 (inactive) still uses GPU candidates");
        s.repeat = 1.f; s.freq = 0.1f; s.last_n = -1;
        check(!s.can_use_candidates(128), "freq penalty with last_n=-1 falls back to full logits");
        s.freq = 0.f; s.present = 0.5f; s.last_n = 32;
        check(!s.can_use_candidates(128), "present penalty with last_n>0 falls back to full logits");
    }

    // 2. GPU 3-pass top-128 vs CPU top_ids() bit-for-bit across random, ties, -0/+0, +/-Inf, NaNs at V = 248,320
    {
        std::normal_distribution<float> nd(0.f, 3.f);

        // (a) Random logits at V = 248,320
        {
            std::vector<float> lg(V_FULL);
            for (float& x : lg) x = nd(g);
            const auto cand = gpu_topk_sim(lg);
            std::vector<int> ids;
            top_ids(lg, kTopkCand, true, ids);
            check(cand_matches_top_ids(lg, cand, ids), "V=248320 random logits: GPU top-128 == CPU top_ids bit-for-bit");
        }

        // (b) Heavy ties (only 5 distinct values across 248,320 entries)
        {
            std::vector<float> lg(V_FULL);
            for (int i = 0; i < V_FULL; ++i) lg[(size_t) i] = (float) ((i * 17 + 3) % 5) - 2.0f;
            const auto cand = gpu_topk_sim(lg);
            std::vector<int> ids;
            top_ids(lg, kTopkCand, true, ids);
            check(cand_matches_top_ids(lg, cand, ids), "V=248320 heavy ties: GPU top-128 == CPU top_ids bit-for-bit");
        }

        // (c) Negative zeros (-0.0f) and positive zeros (+0.0f) mixed with negative values
        {
            std::vector<float> lg(V_FULL, -5.0f);
            for (int i = 0; i < V_FULL; i += 997) lg[(size_t) i] = (i % 2 == 0) ? -0.0f : 0.0f;
            const auto cand = gpu_topk_sim(lg);
            std::vector<int> ids;
            top_ids(lg, kTopkCand, true, ids);
            check(cand_matches_top_ids(lg, cand, ids), "V=248320 -0.0f/+0.0f ties: GPU top-128 == CPU top_ids bit-for-bit");
        }

        // (d) +Inf, -Inf, finite, and NaN mixed at V = 248,320
        {
            std::vector<float> lg(V_FULL);
            for (int i = 0; i < V_FULL; ++i) {
                if (i % 50000 == 7) lg[(size_t) i] = kInf;
                else if (i % 1000 == 3) lg[(size_t) i] = -kInf;
                else if (i % 700 == 0) lg[(size_t) i] = kNaN;
                else lg[(size_t) i] = nd(g);
            }
            const auto cand = gpu_topk_sim(lg);
            std::vector<int> ids;
            top_ids(lg, kTopkCand, true, ids);
            check(cand_matches_top_ids(lg, cand, ids), "V=248320 +Inf/-Inf/NaN/finite: GPU top-128 == CPU top_ids bit-for-bit");
        }

        // (e) Mostly NaN + sparse -Inf (verifies -Inf strictly beats NaN and NaNs tie-break by smaller id)
        {
            std::vector<float> lg(V_FULL, kNaN);
            lg[123456] = -kInf;
            lg[42] = -kInf;
            lg[248319] = -kInf;
            const auto cand = gpu_topk_sim(lg);
            std::vector<int> ids;
            top_ids(lg, kTopkCand, true, ids);
            check(cand_matches_top_ids(lg, cand, ids), "V=248320 sparse -Inf + NaN: GPU top-128 == CPU top_ids bit-for-bit");
            check(cand[0].id == 42 && cand[1].id == 123456 && cand[2].id == 248319 && cand[3].id == 0 &&
                      std::isnan(cand[3].logit),
                  "V=248320 sparse -Inf + NaN: -Inf beats NaN and NaN ties pick smallest ids");
        }

        // (f) All NaN at V = 248,320
        {
            std::vector<float> lg(V_FULL, kNaN);
            const auto cand = gpu_topk_sim(lg);
            std::vector<int> ids;
            top_ids(lg, kTopkCand, true, ids);
            check(cand_matches_top_ids(lg, cand, ids), "V=248320 all-NaN: GPU top-128 == CPU top_ids bit-for-bit");
            check(cand[0].id == 0 && cand[127].id == 127, "V=248320 all-NaN: ids are 0..127");
        }

        // (g) Edge vocab sizes V = 1, 7, 128, 129, 2048
        bool small_ok = true;
        for (int Vs : {1, 7, 128, 129, 2048}) {
            std::vector<float> lg((size_t) Vs);
            for (int i = 0; i < Vs; ++i) lg[(size_t) i] = (i % 11 == 0) ? kNaN : nd(g);
            const auto cand = gpu_topk_sim(lg);
            std::vector<int> ids;
            top_ids(lg, std::min(Vs, kTopkCand), true, ids);
            small_ok &= cand_matches_top_ids(lg, cand, ids);
        }
        check(small_ok, "small vocab edge sizes (1, 7, 128, 129, 2048): GPU top-128 == CPU top_ids bit-for-bit");
    }

    // 3. Candidate-row sample_candidates() and spec_row_candidates() parity with full-row sample() and spec_row()
    {
        struct Cfg { float T, top_p, min_p; int top_k; };
        const Cfg cfgs[] = {
            {0.7f, 1.0f, 0.0f, 20},
            {0.6f, 0.95f, 0.0f, 40},
            {1.0f, 0.8f, 0.05f, 64},
            {0.8f, 0.9f, 0.02f, 0},     // top_k=0 -> effective 64
            {1.2f, 0.99f, 0.0f, 128},   // full 128 candidates
            {0.3f, 0.5f, 0.1f, 1},      // top_k=1
            {0.0f, 1.0f, 0.0f, 20},     // temperature=0 greedy fallback
        };
        std::normal_distribution<float> nd(0.f, 2.5f);
        bool sample_ok = true, spec_ok = true;
        Dist d_full, d_cand;
        for (int trial = 0; trial < 28; ++trial) {
            const Cfg& c = cfgs[trial % 7];
            Sampling s;
            s.temperature = c.T; s.top_p = c.top_p; s.min_p = c.min_p; s.top_k = c.top_k;
            const int V = (trial < 7) ? V_FULL : 512;
            std::vector<float> lg((size_t) V);
            for (int i = 0; i < V; ++i) lg[(size_t) i] = nd(g);
            if (trial % 7 == 2) { lg[0] = kNaN; lg[17] = kNaN; }
            if (trial % 7 == 4) { lg[5] = kInf; lg[19] = kInf; }
            if (trial % 7 == 5) { for (int i = 0; i < std::min(V, 20); ++i) lg[(size_t) i] = 3.5f; }
            const auto cand = gpu_topk_sim(lg);

            // sample() vs sample_candidates()
            std::vector<float> lg_s = lg;
            std::mt19937_64 r1(5000 + trial), r2(5000 + trial);
            const int t_full = sample(lg_s, s, {}, r1, d_full);
            const int t_cand = sample_candidates(cand.data(), cand.size(), s, r2, d_cand);
            sample_ok &= (t_full == t_cand && r1() == r2());

            // spec_row() vs spec_row_candidates() for draft = top candidate, mid candidate, outside, and -1 (bonus)
            const int drafts[] = {-1, cand[0].id, cand[std::min<size_t>(3, cand.size() - 1)].id, V - 1};
            for (int dr : drafts) {
                std::vector<float> lg_sp = lg;
                std::mt19937_64 rs1(9000 + trial * 10 + dr + 2), rs2(9000 + trial * 10 + dr + 2);
                const int sp_full = spec_row(lg_sp, s, nullptr, 0, dr, rs1, d_full);
                const int sp_cand = spec_row_candidates(cand.data(), cand.size(), s, dr, rs2, d_cand);
                spec_ok &= (sp_full == sp_cand && rs1() == rs2());
            }
        }
        check(sample_ok, "sample_candidates() == sample() (token and mt19937_64 RNG state) including V=248320");
        check(spec_ok, "spec_row_candidates() == spec_row() (token and mt19937_64 RNG state) including V=248320");
    }

    // 4. Flat-hash apply_penalties() parity with std::map reference across repeated calls & V = 248,320
    {
        std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<float> base(V_FULL);
        for (float& x : base) x = nd(g);
        PenaltyScratch scratch;
        bool pen_ok = true;
        for (int it = 0; it < 10; ++it) {
            std::vector<int32_t> hist(4096);
            for (int i = 0; i < 4096; ++i) {
                if (i % 251 == 0) hist[(size_t) i] = -3;              // negative out-of-range
                else if (i % 257 == 0) hist[(size_t) i] = V_FULL + i; // past-vocab out-of-range
                else hist[(size_t) i] = (int32_t) (g() % V_FULL);
            }
            Sampling s;
            s.repeat = (it % 2 == 0) ? 1.15f : 1.0f;
            s.freq = 0.1f * (float) (it % 3);
            s.present = 0.25f;
            s.last_n = (it % 3 == 0) ? -1 : (it % 3 == 1 ? 64 : 4096);
            std::vector<float> a = base, b = base;
            apply_penalties(a, s, hist.data(), hist.size(), scratch);
            map_penalties_ref(b, s, hist.data(), hist.size());
            pen_ok &= (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        }
        check(pen_ok, "flat-hash apply_penalties() == std::map reference bit-for-bit across 10 reused calls at V=248320");
    }

    std::printf("qwen35_topk_parity_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
