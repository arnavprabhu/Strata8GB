#pragma once
// The qwen35 engine's host sampler (settings, repeat / frequency / presence penalties, top-k / min-p / top-p filtering,
// single-token sample(), and exact speculative sampling spec_row()), header-only so unit tests
// (src/qwen35/sampling_test.cpp, src/qwen35/spec_sample_test.cpp) can run them without a GPU.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "strata/kernels/sampler.hpp"   // penalty_counts_prompt (declarations only; no GPU needed)

namespace strata::qwen35 {

constexpr int kTopkCand = 128;

struct Candidate {
    float logit = 0.f;
    int32_t id = 0;
};

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
    bool has_penalties() const { return last_n != 0 && (repeat != 1.f || freq != 0.f || present != 0.f); }
    int effective_top_k() const { return top_k > 0 ? top_k : 64; }
    bool can_use_candidates(int max_cand = kTopkCand) const {
        return !has_penalties() && effective_top_k() <= max_cand;
    }
};

/// Reusable open-addressed flat hash table for token frequency counting in apply_penalties().
/// Only valid in-range token ids (>= 0) are inserted, so -1 is a guaranteed empty sentinel and
/// resetting only clears slots recorded in `touched` (O(unique) per token, zero per-token allocations).
struct PenaltyScratch {
    std::vector<int32_t> keys;
    std::vector<int32_t> vals;
    std::vector<uint32_t> touched;

    void ensure(size_t max_unique) {
        const size_t need = std::max<size_t>(64, max_unique <= (SIZE_MAX >> 1) ? max_unique * 2 : max_unique);
        if (keys.size() >= need) return;
        size_t cap = keys.empty() ? 64 : keys.size();
        while (cap < need && cap <= (SIZE_MAX >> 1)) cap <<= 1;
        keys.assign(cap, -1);
        vals.resize(cap);
    }
};

inline PenaltyScratch& default_penalty_scratch() {
    thread_local PenaltyScratch scratch;
    return scratch;
}

/// The penalties on the logit row `lg[0..V)` for the last `s.last_n` (all when < 0) of the `n` history tokens in `h`.
/// A row can be shorter than the vocabulary (the MTP draft head picks among the first N token ids only, --draft-vocab N):
/// a history token that is not in the row (id < 0 or >= V) is not in it and takes no penalty - it used to index past the
/// row (#3911).
inline void apply_penalties(float* lg, size_t V, const Sampling& s, const int32_t* h, size_t n, PenaltyScratch& scratch) {
    if (!s.has_penalties()) return;
    if (lg == nullptr || V == 0 || h == nullptr || n == 0) return;
    const size_t from = s.last_n < 0 || (size_t) s.last_n >= n ? 0 : n - (size_t) s.last_n;
    const size_t win = n - from;
    scratch.ensure(std::min(win, V));
    const size_t mask = scratch.keys.size() - 1;
    int32_t* const keys = scratch.keys.data();
    int32_t* const vals = scratch.vals.data();
    scratch.touched.clear();
    for (size_t i = from; i < n; ++i) {
        const int32_t id = h[i];
        if (id < 0 || (size_t) id >= V) continue;
        size_t slot = ((uint32_t) id * 2654435761u) & mask;
        while (keys[slot] != id && keys[slot] != -1) slot = (slot + 1) & mask;
        if (keys[slot] == -1) {
            keys[slot] = id;
            vals[slot] = 1;
            scratch.touched.push_back((uint32_t) slot);
        } else {
            ++vals[slot];
        }
    }
    for (uint32_t slot : scratch.touched) {
        const int32_t id = keys[slot];
        const int32_t c = vals[slot];
        keys[slot] = -1;
        float& v = lg[(size_t) id];
        if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
        v -= (float) c * s.freq + s.present;
    }
}

inline void apply_penalties(float* lg, size_t V, const Sampling& s, const int32_t* h, size_t n) {
    apply_penalties(lg, V, s, h, n, default_penalty_scratch());
}

inline void apply_penalties(std::vector<float>& lg, const Sampling& s, const int32_t* h, size_t n,
                            PenaltyScratch& scratch) {
    apply_penalties(lg.data(), lg.size(), s, h, n, scratch);
}

inline void apply_penalties(std::vector<float>& lg, const Sampling& s, const int32_t* h, size_t n) {
    apply_penalties(lg.data(), lg.size(), s, h, n, default_penalty_scratch());
}

inline void apply_penalties(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist) {
    apply_penalties(lg.data(), lg.size(), s, hist.data(), hist.size(), default_penalty_scratch());
}

/// #4590: the history the penalties start from for one request.  By default only the current reply counts: the history starts
/// at the last prompt token (the one the first decode step feeds in) and grows with the tokens written, so the prompt's own
/// numbers and a quoted earlier answer are not penalised.  `counts_prompt` (STRATA_PENALTY_PROMPT=1) is the old window, the
/// whole prompt.  Same window as src/program/generate.cpp.
inline std::vector<int32_t> penalty_history_start(const std::vector<int32_t>& prompt, bool counts_prompt) {
    if (counts_prompt || prompt.empty()) return prompt;
    return std::vector<int32_t>(1, prompt.back());
}

/// The token distribution of a sampled request (temperature > 0) after the penalties: the `kk` highest logits (idx, by
/// descending logit), their weights exp((l - l_max) / T) in p, the first `keep` of them surviving min_p and top_p, and
/// tot = the sum of those `keep` weights.  The probability of token idx[i] is p[i] / tot for i < keep, 0 for any other.
/// fast: pick the kk with one pass and a heap (the order of equal logits is by token id) instead of a partial sort of
/// all ids; the same set of kept tokens and weights, but for the order among equal logits.
struct Dist {
    std::vector<int> idx;
    std::vector<double> p;
    size_t keep = 0;
    double tot = 0;
    PenaltyScratch pen;
};

/// Strict weak ordering for logits: non-NaN beats NaN; among non-NaN, larger value first.
inline bool logit_gt(float x, float y) {
    const bool nx = std::isnan(x), ny = std::isnan(y);
    if (nx != ny) return !nx;
    return x > y;
}

/// Total ordering for (logit, id) pairs: `logit_gt` first, then smaller token id wins ties (including -0/+0 and NaNs).
inline bool logit_pair_gt(float x, int a, float y, int b) {
    if (logit_gt(x, y)) return true;
    if (logit_gt(y, x)) return false;
    return a < b;
}

/// Order-preserving 64-bit key encoding matching the GPU top-K pass in q36_engine.cu:
///   - padding (out-of-range): 0ull
///   - NaN: (1ull << 32) | (0xFFFFFFFFu - id)  (strictly below -Inf's 0x007FFFFFu, strictly above padding, smaller id first)
///   - non-NaN: canonicalize -0.0f -> +0.0f, flip float bits into [0x007FFFFFu, 0xFF800000u], pack with (0xFFFFFFFFu - id)
inline uint64_t topk_encode_key(float v, int32_t id) {
    const uint32_t id_key = 0xFFFFFFFFu - (uint32_t) id;
    if (std::isnan(v)) return (1ull << 32) | (uint64_t) id_key;
    if (v == 0.0f) v = 0.0f;
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    b ^= (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ((uint64_t) b << 32) | (uint64_t) id_key;
}

inline Candidate topk_decode_key(uint64_t key) {
    const uint32_t hi = (uint32_t) (key >> 32);
    const int32_t id = (int32_t) (0xFFFFFFFFu - (uint32_t) (key & 0xFFFFFFFFu));
    if (hi == 1u) return {std::numeric_limits<float>::quiet_NaN(), id};
    const uint32_t b = hi ^ ((hi & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
    float v = 0.f;
    std::memcpy(&v, &b, sizeof(v));
    return {v, id};
}

/// NaN-safe argmax matching std::max_element on finite logits (first index wins ties; returns 0 if empty or all-NaN).
inline int argmax_logit(const float* lg, size_t V) {
    if (lg == nullptr || V == 0) return 0;
    size_t best = 0;
    for (size_t i = 1; i < V; ++i) {
        const float v = lg[i], b = lg[best];
        if (!std::isnan(v) && (std::isnan(b) || v > b)) best = i;
    }
    return (int) best;
}

inline int argmax_logit(const std::vector<float>& lg) {
    return argmax_logit(lg.data(), lg.size());
}

inline void top_ids(const float* lg, size_t V, int kk, bool fast, std::vector<int>& idx) {
    if (lg == nullptr || V == 0 || kk <= 0) {
        idx.clear();
        return;
    }
    if ((size_t) kk > V) kk = (int) V;
    if (!fast) {
        idx.resize(V);
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
        std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                          [&](int a, int b) { return logit_gt(lg[(size_t) a], lg[(size_t) b]); });
        idx.resize((size_t) kk);
        return;
    }
    idx.resize((size_t) kk);
    for (int i = 0; i < kk; ++i) idx[(size_t) i] = i;
    const auto above = [&](int a, int b) { return logit_pair_gt(lg[(size_t) a], a, lg[(size_t) b], b); };
    std::make_heap(idx.begin(), idx.end(), above);   // the worst kept (lowest logit, largest id on tie) on top
    float thr = lg[(size_t) idx[0]];
    bool thr_nan = std::isnan(thr);
    for (size_t i = (size_t) kk; i < V; ++i) {
        // Because i > idx[0] strictly, an equal logit (or NaN vs NaN) can never beat idx[0] under logit_pair_gt.
        // When !thr_nan, IEEE-754 `v > thr` is false for NaN `v`, matching `logit_gt(v, thr)` identically.
        const float v = lg[i];
        if (!thr_nan) {
            if (!(v > thr)) continue;
        } else {
            if (std::isnan(v)) continue;
        }
        std::pop_heap(idx.begin(), idx.end(), above);
        idx.back() = (int) i;
        std::push_heap(idx.begin(), idx.end(), above);
        thr = lg[(size_t) idx[0]];
        thr_nan = std::isnan(thr);
    }
    std::sort(idx.begin(), idx.end(), above);
}

inline void top_ids(const std::vector<float>& lg, int kk, bool fast, std::vector<int>& idx) {
    top_ids(lg.data(), lg.size(), kk, fast, idx);
}

namespace detail {
template <typename GetLogit>
inline void filter_dist_sorted(size_t kk, GetLogit&& get_logit, const Sampling& s, Dist& d) {
    std::vector<double>& p = d.p;
    p.resize(kk);
    const double mx = get_logit(0);
    double sum = 0;
    if (!(s.temperature > 0.f)) {
        std::fill(p.begin(), p.end(), 0.0);
        p[0] = 1.0;
        d.keep = 1;
        d.tot = 1.0;
        return;
    }
    if (std::isinf(mx) && mx > 0.0) {
        for (size_t i = 0; i < kk; ++i) {
            const float v = get_logit(i);
            p[i] = (std::isinf(v) && v > 0.f) ? 1.0 : 0.0;
            sum += p[i];
        }
    } else if (!std::isfinite(mx)) {
        std::fill(p.begin(), p.end(), 0.0);
        p[0] = 1.0;
        sum = 1.0;
    } else {
        for (size_t i = 0; i < kk; ++i) {
            const float v = get_logit(i);
            const double w = std::isnan(v) ? 0.0 : std::exp(((double) v - mx) / s.temperature);
            p[i] = std::isfinite(w) ? w : 0.0;
            sum += p[i];
        }
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        std::fill(p.begin(), p.end(), 0.0);
        p[0] = 1.0;
        sum = 1.0;
    }
    size_t keep = kk;
    double cum = 0;
    for (size_t i = 0; i < kk; ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    d.keep = std::max<size_t>(1, keep);
    d.tot = 0;
    for (size_t i = 0; i < d.keep; ++i) d.tot += p[i];
    if (!(d.tot > 0.0) || !std::isfinite(d.tot)) {
        std::fill(p.begin(), p.end(), 0.0);
        p[0] = 1.0;
        d.keep = 1;
        d.tot = 1.0;
    }
}
}  // namespace detail

inline void filter_dist(const float* lg, size_t V, const Sampling& s, bool fast, Dist& d) {
    if (lg == nullptr || V == 0) {
        d.idx.clear();
        d.p.clear();
        d.keep = 0;
        d.tot = 0;
        return;
    }
    const int kk = std::max(1, std::min(s.effective_top_k(), (int) V));
    top_ids(lg, V, kk, fast, d.idx);
    detail::filter_dist_sorted(d.idx.size(), [&](size_t i) { return lg[(size_t) d.idx[i]]; }, s, d);
}

inline void filter_dist(const std::vector<float>& lg, const Sampling& s, bool fast, Dist& d) {
    filter_dist(lg.data(), lg.size(), s, fast, d);
}

/// Filter a pre-sorted top-K candidate row (best first under `logit_pair_gt`, as produced by the GPU top-K pass)
/// into `d`, using the exact same temperature, min_p, top_p, and NaN/Inf rules as `filter_dist`.
inline void filter_dist_candidates(const Candidate* cand, size_t n_cand, const Sampling& s, Dist& d) {
    if (cand == nullptr || n_cand == 0) {
        d.idx.clear();
        d.p.clear();
        d.keep = 0;
        d.tot = 0;
        return;
    }
    const size_t kk = std::max<size_t>(1, std::min<size_t>((size_t) s.effective_top_k(), n_cand));
    d.idx.resize(kk);
    for (size_t i = 0; i < kk; ++i) d.idx[i] = cand[i].id;
    detail::filter_dist_sorted(kk, [&](size_t i) { return cand[i].logit; }, s, d);
}

inline int draw_from_dist(const Dist& d, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(0.0, d.tot);
    double r = u(rng);
    for (size_t i = 0; i < d.keep; ++i) {
        if ((r -= d.p[i]) <= 0) return d.idx[i];
    }
    return d.idx[d.keep - 1];
}

inline int spec_draw_from_dist(const Dist& d, int draft, std::mt19937_64& rng) {
    double pd = 0;   // the draft's weight in p
    for (size_t i = 0; i < d.keep && draft >= 0; ++i)
        if (d.idx[i] == draft) { pd = d.p[i]; break; }
    if (draft >= 0) {
        std::uniform_real_distribution<double> acc(0.0, 1.0);
        if (acc(rng) * d.tot < pd) return draft;
    }
    const double rest = d.tot - pd;
    if (draft >= 0 && !(rest > d.tot * 1e-12)) return draft;   // nothing else has weight (a rounding edge): keep the draft
    std::uniform_real_distribution<double> u(0.0, rest);
    double r = u(rng);
    int last = -1;
    for (size_t i = 0; i < d.keep; ++i) {
        if (d.idx[i] == draft) continue;
        last = d.idx[i];
        if ((r -= d.p[i]) <= 0) return last;
    }
    return last;
}

inline int sample_candidates(const Candidate* cand, size_t n_cand, const Sampling& s, std::mt19937_64& rng, Dist& d) {
    if (cand == nullptr || n_cand == 0) return 0;
    if (!(s.temperature > 0.f)) return cand[0].id;
    filter_dist_candidates(cand, n_cand, s, d);
    return draw_from_dist(d, rng);
}

inline int spec_row_candidates(const Candidate* cand, size_t n_cand, const Sampling& s, int draft,
                               std::mt19937_64& rng, Dist& d) {
    if (cand == nullptr || n_cand == 0) return 0;
    if (!(s.temperature > 0.f)) return cand[0].id;
    filter_dist_candidates(cand, n_cand, s, d);
    return spec_draw_from_dist(d, draft, rng);
}

inline int sample(float* lg, size_t V, const Sampling& s, const int32_t* h, size_t n, std::mt19937_64& rng, Dist& d) {
    if (lg == nullptr || V == 0) return 0;
    apply_penalties(lg, V, s, h, n, d.pen);
    if (!(s.temperature > 0.f)) return argmax_logit(lg, V);
    filter_dist(lg, V, s, true, d);
    return draw_from_dist(d, rng);
}

inline int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng,
                  Dist& d) {
    return sample(lg.data(), lg.size(), s, hist.data(), hist.size(), rng, d);
}

inline int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    thread_local Dist d;
    return sample(lg.data(), lg.size(), s, hist.data(), hist.size(), rng, d);
}

/// One row of a speculative step (STRATA_Q36_MTP_SAMPLED=1), temperature > 0.  The draft is the point mass at `draft`
/// (the MTP head's argmax), so the exact rule is: accept it with probability p(draft), where p is the row's distribution
/// that sample() would draw from (same penalties over h[0 .. n), same top_k / min_p / top_p); on a rejection draw the
/// replacement from p with the draft removed (p renormalized over the rest), which is never the draft.  With draft < 0
/// (the row after the last draft) it is a plain draw from p.  Together: every returned token, accepted or replaced, is
/// distributed as p, and a returned token equals `draft` exactly when the draft is accepted.
inline int spec_row(float* lg, size_t V, const Sampling& s, const int32_t* h, size_t n, int draft,
                    std::mt19937_64& rng, Dist& d) {
    if (lg == nullptr || V == 0) return 0;
    apply_penalties(lg, V, s, h, n, d.pen);
    if (!(s.temperature > 0.f)) return argmax_logit(lg, V);
    filter_dist(lg, V, s, true, d);
    return spec_draw_from_dist(d, draft, rng);
}

inline int spec_row(std::vector<float>& lg, const Sampling& s, const int32_t* h, size_t n, int draft,
                    std::mt19937_64& rng, Dist& d) {
    return spec_row(lg.data(), lg.size(), s, h, n, draft, rng, d);
}

}  // namespace strata::qwen35
