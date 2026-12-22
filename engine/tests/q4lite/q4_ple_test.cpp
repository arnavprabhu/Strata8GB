// tests/q4lite/q4_ple_test.cpp - Parity tests for q4lite::PleHash::rows against strata::kernels::ngram_rows.
// Covers normal sequences (including token 0), EOS boundaries, negative sentinel tokens, and streaming equivalence.
// Runs on CPU with no GPU or model weights.
#include "strata/kernels/ngram.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace K = strata::kernels;
using strata::q4lite::PleHash;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

namespace {

// Build the per-token predecessor table `prev[n][NGRAM_SIZE - 1]` (oldest first) expected by ngram_rows
// from a contiguous batch `tok[0..n)` preceded by `ctx[0..NGRAM_SIZE-1)`.
std::vector<int32_t> build_prev_matrix(const std::vector<int32_t>& tok, const int32_t ctx[K::NGRAM_SIZE - 1]) {
    const int n = static_cast<int>(tok.size());
    constexpr int n_prev = K::NGRAM_SIZE - 1;
    std::vector<int32_t> hist(static_cast<size_t>(n_prev + n));
    for (int i = 0; i < n_prev; ++i) hist[i] = ctx[i];
    for (int i = 0; i < n; ++i) hist[n_prev + i] = tok[i];
    std::vector<int32_t> prev(static_cast<size_t>(n) * n_prev);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n_prev; ++j) {
            prev[static_cast<size_t>(i) * n_prev + j] = hist[i + j];
        }
    }
    return prev;
}

K::PleConsts to_ple_consts(const PleHash& h) {
    K::PleConsts c{};
    for (int i = 0; i < K::NGRAM_SIZE; ++i) c.mult[i] = h.mult[i];
    for (int i = 0; i < K::PLE_N_HEADS; ++i) {
        c.vocab[i] = h.vocab[i];
        c.offset[i] = h.offset[i];
    }
    return c;
}

void verify_sequence(const char* name, const PleHash& h, const K::PleConsts& c,
                     const std::vector<int32_t>& tok, const int32_t ctx[K::NGRAM_SIZE - 1]) {
    const int n = static_cast<int>(tok.size());
    std::vector<uint32_t> got(static_cast<size_t>(n) * K::PLE_N_HEADS, 0);
    std::vector<uint32_t> ref(static_cast<size_t>(n) * K::PLE_N_HEADS, 0);

    h.rows(tok.data(), n, ctx, got.data());
    const std::vector<int32_t> prev = build_prev_matrix(tok, ctx);
    K::ngram_rows(tok.data(), prev.data(), n, c, ref.data());

    for (int i = 0; i < n; ++i) {
        for (int hd = 0; hd < K::PLE_N_HEADS; ++hd) {
            const size_t idx = static_cast<size_t>(i) * K::PLE_N_HEADS + hd;
            if (got[idx] != ref[idx]) {
                std::printf("FAIL %s tok[%d]=%d head=%d: got=%u ref=%u\n",
                            name, i, tok[i], hd, got[idx], ref[idx]);
                ++g_bad;
                return;
            }
            CHECK(got[idx] >= h.offset[hd] && got[idx] < h.offset[hd] + h.vocab[hd]);
        }
    }

    // Also verify single-token streaming calls match the batched call bit-for-bit.
    int32_t cur_ctx[K::NGRAM_SIZE - 1] = {ctx[0], ctx[1]};
    for (int i = 0; i < n; ++i) {
        uint32_t step_out[K::PLE_N_HEADS] = {};
        h.rows(&tok[i], 1, cur_ctx, step_out);
        for (int hd = 0; hd < K::PLE_N_HEADS; ++hd) {
            const size_t idx = static_cast<size_t>(i) * K::PLE_N_HEADS + hd;
            if (step_out[hd] != got[idx]) {
                std::printf("FAIL %s streaming step %d head=%d: got=%u batch=%u\n",
                            name, i, hd, step_out[hd], got[idx]);
                ++g_bad;
                return;
            }
        }
        cur_ctx[0] = cur_ctx[1];
        cur_ctx[1] = tok[i];
    }
}

}  // namespace

int main() {
    const int32_t eos = K::PLE_EOS_TOKEN_ID;
    const K::PleConsts artifact = K::ple_artifact_consts();

    // 1. PleHash initialized via init() with Qwen4 GGUF parameters.
    PleHash h_init;
    h_init.init(K::NGRAM_SIZE, K::HEADS_PER_NGRAM, 20000003, 248320, 42, 0, eos);
    CHECK(h_init.ngram == K::NGRAM_SIZE);
    CHECK(h_init.heads_per == K::HEADS_PER_NGRAM);
    CHECK(h_init.n_heads == K::PLE_N_HEADS);
    CHECK(h_init.eos == eos);
    CHECK(h_init.mult.size() == static_cast<size_t>(K::NGRAM_SIZE));
    CHECK(h_init.vocab.size() == static_cast<size_t>(K::PLE_N_HEADS));
    CHECK(h_init.offset.size() == static_cast<size_t>(K::PLE_N_HEADS));
    CHECK(h_init.total_rows > 0);
    const K::PleConsts c_init = to_ple_consts(h_init);

    // 2. PleHash populated with exact artifact constants to verify direct parity with ple_artifact_consts().
    PleHash h_art = h_init;
    h_art.mult.assign(artifact.mult, artifact.mult + K::NGRAM_SIZE);
    h_art.vocab.assign(artifact.vocab, artifact.vocab + K::PLE_N_HEADS);
    h_art.offset.assign(artifact.offset, artifact.offset + K::PLE_N_HEADS);
    h_art.total_rows = 0;
    for (int i = 0; i < K::PLE_N_HEADS; ++i) h_art.total_rows += artifact.vocab[i];

    auto run_suite = [&](const char* tag, const PleHash& h, const K::PleConsts& c) {
        const int32_t ctx_eos[2] = {eos, eos};
        const int32_t ctx_neg[2] = {-1, -1};
        const int32_t ctx_mixed_neg_old[2] = {-1, 42};
        const int32_t ctx_mixed_neg_new[2] = {42, -1};
        const int32_t ctx_mixed_eos_old[2] = {eos, 42};
        const int32_t ctx_mixed_eos_new[2] = {42, eos};
        const int32_t ctx_norm[2] = {10, 20};
        const int32_t ctx_zero[2] = {0, 0};

        // Normal sequence including token 0 (token 0 is real, NOT a sentinel).
        verify_sequence(tag, h, c, {0, 1, 2, 0, 100, 248043, 248045, 7, 7, 7}, ctx_norm);
        verify_sequence(tag, h, c, {0, 15, 0, 31}, ctx_zero);

        // EOS boundaries: start of sequence, partial context, mid-sequence EOS, consecutive EOS.
        verify_sequence(tag, h, c, {10, 20, 30, eos, 40, 50, eos, eos, 60}, ctx_eos);
        verify_sequence(tag, h, c, {10, 20, 30}, ctx_mixed_eos_old);
        verify_sequence(tag, h, c, {10, 20, 30}, ctx_mixed_eos_new);

        // Negative sentinel tokens: TOKEN_NULL (-1), arbitrary negatives, INT32_MIN.
        verify_sequence(tag, h, c, {10, 20, 30}, ctx_neg);
        verify_sequence(tag, h, c, {10, 20, 30}, ctx_mixed_neg_old);
        verify_sequence(tag, h, c, {10, 20, 30}, ctx_mixed_neg_new);
        verify_sequence(tag, h, c,
                        {5, -1, 10, 20, -42, 30, std::numeric_limits<int32_t>::min(), 0, 1, 2},
                        ctx_norm);

        // Negative sentinel in ctx[1] must cut ctx[0] identically to EOS in ctx[1].
        {
            const int32_t tok_single[1] = {1234};
            uint32_t out_neg[K::PLE_N_HEADS] = {};
            uint32_t out_eos[K::PLE_N_HEADS] = {};
            h.rows(tok_single, 1, ctx_mixed_neg_new, out_neg);
            h.rows(tok_single, 1, ctx_mixed_eos_new, out_eos);
            for (int hd = 0; hd < K::PLE_N_HEADS; ++hd) CHECK(out_neg[hd] == out_eos[hd]);
        }

        // Randomized fuzz mixing normal tokens, 0, EOS, and negative sentinels.
        std::mt19937 rng(2026);
        std::uniform_int_distribution<int32_t> tok_dist(0, 248319);
        std::uniform_int_distribution<int> kind_dist(0, 9);
        std::vector<int32_t> fuzz(256);
        for (int32_t& t : fuzz) {
            const int k = kind_dist(rng);
            if (k == 0) t = -1;
            else if (k == 1) t = -7;
            else if (k == 2) t = eos;
            else if (k == 3) t = 0;
            else t = tok_dist(rng);
        }
        verify_sequence(tag, h, c, fuzz, ctx_neg);
        verify_sequence(tag, h, c, fuzz, ctx_norm);
    };

    run_suite("ple_init", h_init, c_init);
    run_suite("ple_artifact", h_art, artifact);

    if (g_bad == 0) std::printf("q4_ple_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
