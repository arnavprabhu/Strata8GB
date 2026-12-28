// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): the MTP head drafts deterministically (its argmax), so the draft
// distribution q is one-hot at the draft d. Standard speculative sampling accepts d with probability
// min(1, p(d) / q(d)) = p(d) and on rejection samples from normalize(max(0, p - q)), which is p with d removed. Then
// P(out = d) = p(d) and, for x != d, P(out = x) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x): every emitted token is
// distributed exactly as plain sampling from p would be, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return and their normalized weights (summing to total).
// ids[0] is always the argmax token. When top_k or top_p truncation is active, ids are sorted by descending logit
// (ties broken by ascending token id); when neither truncation is active (top_k <= 0 && top_p >= 1.0f), ids[0] is
// the argmax token and the remaining surviving tokens are stored unsorted.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    if (!logits || V <= 0) return 0;
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

namespace detail {

struct NcWeightedCand {
    float logit;
    int id;
    double w;
};

inline bool nc_cand_gt(const std::pair<float, int>& a, const std::pair<float, int>& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
}

inline bool nc_wcand_gt(const NcWeightedCand& a, const NcWeightedCand& b) {
    return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
}

// Partitions `v` in-place so the prefix v[0..m) contains the highest-logit entries (under nc_wcand_gt)
// whose cumulative weight is at least `need` (or all entries if total weight < need).
inline size_t nc_weighted_quickselect(std::vector<NcWeightedCand>& v, double need) {
    size_t l = 0, r = v.size();
    double acc = 0.0;
    while (l < r && acc < need) {
        size_t mid = l + (r - l) / 2;
        if (nc_wcand_gt(v[mid], v[l])) std::swap(v[mid], v[l]);
        if (nc_wcand_gt(v[r - 1], v[l])) std::swap(v[r - 1], v[l]);
        if (nc_wcand_gt(v[r - 1], v[mid])) std::swap(v[r - 1], v[mid]);
        const NcWeightedCand pivot = v[mid];
        std::swap(v[mid], v[r - 1]);
        size_t store = l;
        double left_w = 0.0;
        for (size_t i = l; i < r - 1; ++i) {
            if (nc_wcand_gt(v[i], pivot)) {
                std::swap(v[i], v[store]);
                left_w += v[store].w;
                ++store;
            }
        }
        std::swap(v[store], v[r - 1]);
        if (acc + left_w >= need) {
            r = store;
        } else if (acc + left_w + pivot.w >= need) {
            acc += left_w + pivot.w;
            l = store + 1;
            break;
        } else {
            acc += left_w + pivot.w;
            l = store + 1;
        }
    }
    return l;
}

}  // namespace detail

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    if (!logits || V <= 0) return;
    auto set_greedy = [&](int best_id) {
        d.ids.assign(1, best_id);
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(nc_argmax_logits(logits, V)); return; }

    int best_id = 0;
    float max_l = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            best_id = i;
        }
    }
    const float inv_t = 1.0f / sp.temp;

    const bool has_min_p = (sp.min_p > 0.0f && sp.min_p < 1.0f);
    const float min_logit_cut = has_min_p ? (max_l + sp.temp * std::log(sp.min_p)) : -1e30f;
    if (!(logits[best_id] >= min_logit_cut) || !std::isfinite(max_l)) {
        set_greedy(best_id);
        return;
    }

    const bool has_top_k = (sp.top_k > 0 && sp.top_k < V);
    const bool has_top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f);

    // Path 1: Bounded top-k selection (avoid full-vocabulary sort and exp on discarded tokens)
    if (has_top_k) {
        const int K = sp.top_k;
        std::vector<std::pair<float, int>> cands;
        constexpr int HEAP_K_LIMIT = 4096;
        if (K <= HEAP_K_LIMIT) {
            cands.reserve((size_t)K);
            int i = 0;
            for (; i < V && (int)cands.size() < K; ++i) {
                if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
            }
            if (cands.empty()) { set_greedy(best_id); return; }
            if ((int)cands.size() == K) {
                std::make_heap(cands.begin(), cands.end(), detail::nc_cand_gt);
                float thr = cands[0].first;
                for (; i < V; ++i) {
                    const float v = logits[i];
                    if (v < min_logit_cut || v <= thr) continue;
                    std::pop_heap(cands.begin(), cands.end(), detail::nc_cand_gt);
                    cands.back() = {v, i};
                    std::push_heap(cands.begin(), cands.end(), detail::nc_cand_gt);
                    thr = cands[0].first;
                }
            }
        } else {
            cands.reserve(has_min_p ? 4096 : (size_t)V);
            for (int i = 0; i < V; ++i) {
                if (logits[i] >= min_logit_cut) cands.push_back({logits[i], i});
            }
            if (cands.empty()) { set_greedy(best_id); return; }
            if ((int)cands.size() > K) {
                std::nth_element(cands.begin(), cands.begin() + K, cands.end(), detail::nc_cand_gt);
                cands.resize((size_t)K);
            }
        }
        std::sort(cands.begin(), cands.end(), detail::nc_cand_gt);

        double sum = 0.0;
        std::vector<double> probs(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            const float z = (cands[i].first - max_l) * inv_t;
            probs[i] = (z < -45.0f) ? 0.0 : std::exp((double)z);
            sum += probs[i];
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) { set_greedy(best_id); return; }
        const double inv_sum = 1.0 / sum;
        for (auto& p : probs) p *= inv_sum;

        size_t keep = probs.size();
        if (has_top_p) {
            double cum = 0.0;
            for (size_t i = 0; i < probs.size(); ++i) {
                cum += probs[i];
                if (cum >= (double)sp.top_p) { keep = i + 1; break; }
            }
        }
        d.ids.resize(keep);
        d.w.resize(keep);
        for (size_t i = 0; i < keep; ++i) {
            d.ids[i] = cands[i].second;
            d.w[i] = probs[i];
            d.total += probs[i];
        }
        return;
    }

    // Values below exp(-45) (~2.86e-20) add zero ULPs to sum >= 1.0 in IEEE-754 double.
    const float exp_cut = std::max(min_logit_cut, max_l - 45.0f * sp.temp);

    // Path 2: Progressive top-p selection (no top-k truncation)
    if (has_top_p) {
        const float soft_cut = std::max(exp_cut, max_l + sp.temp * std::log(1e-4f));
        std::vector<detail::NcWeightedCand> hi;
        hi.reserve(256);
        double sum = 0.0;
        double hi_sum = 0.0;
        size_t lo_count = 0;
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v < exp_cut) continue;
            const double w = std::exp((double)((v - max_l) * inv_t));
            sum += w;
            if (v >= soft_cut) {
                hi.push_back({v, i, w});
                hi_sum += w;
            } else {
                ++lo_count;
            }
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) { set_greedy(best_id); return; }
        const double inv_sum = 1.0 / sum;
        const double target_safe = std::min(sum, (double)sp.top_p * sum * (1.0 + 1e-12));

        if (hi_sum >= target_safe || lo_count == 0) {
            if (hi.size() > 1024 && hi_sum >= target_safe) {
                const size_t m = detail::nc_weighted_quickselect(hi, target_safe);
                hi.resize(m);
            }
            std::sort(hi.begin(), hi.end(), detail::nc_wcand_gt);
            d.ids.reserve(hi.size());
            d.w.reserve(hi.size());
            for (const auto& c : hi) {
                const double p = c.w * inv_sum;
                d.ids.push_back(c.id);
                d.w.push_back(p);
                d.total += p;
                if (d.total >= (double)sp.top_p) break;
            }
            return;
        }

        // High-logit subset fell short (flat or high-temperature distribution): collect remaining candidates
        // in [exp_cut, soft_cut) and partition with weighted quickselect so only the surviving prefix is sorted.
        std::vector<detail::NcWeightedCand> lo;
        lo.reserve(lo_count);
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v < exp_cut || v >= soft_cut) continue;
            lo.push_back({v, i, std::exp((double)((v - max_l) * inv_t))});
        }
        const double rem_need = std::max(0.0, target_safe - hi_sum);
        const size_t m = detail::nc_weighted_quickselect(lo, rem_need);
        lo.resize(m);
        std::sort(hi.begin(), hi.end(), detail::nc_wcand_gt);
        std::sort(lo.begin(), lo.end(), detail::nc_wcand_gt);

        d.ids.reserve(hi.size() + lo.size());
        d.w.reserve(hi.size() + lo.size());
        bool done = false;
        for (const auto& c : hi) {
            const double p = c.w * inv_sum;
            d.ids.push_back(c.id);
            d.w.push_back(p);
            d.total += p;
            if (d.total >= (double)sp.top_p) { done = true; break; }
        }
        if (!done) {
            for (const auto& c : lo) {
                const double p = c.w * inv_sum;
                d.ids.push_back(c.id);
                d.w.push_back(p);
                d.total += p;
                if (d.total >= (double)sp.top_p) break;
            }
        }
        return;
    }

    // Path 3: Untruncated full-softmax (top_k <= 0 and top_p >= 1.0f): skip sorting completely,
    // place argmax at d.ids[0], and store surviving weights directly.
    d.ids.reserve(has_min_p ? 256 : (size_t)V);
    d.w.reserve(has_min_p ? 256 : (size_t)V);
    d.ids.push_back(best_id);
    d.w.push_back(1.0);
    double sum = 1.0;
    for (int i = 0; i < V; ++i) {
        if (i == best_id) continue;
        const float v = logits[i];
        if (v < exp_cut) continue;
        const double w = std::exp((double)((v - max_l) * inv_t));
        d.ids.push_back(i);
        d.w.push_back(w);
        sum += w;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) { set_greedy(best_id); return; }
    const double inv_sum = 1.0 / sum;
    for (double& w : d.w) {
        w *= inv_sum;
        d.total += w;
    }
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// Verifies a chain of deterministic drafts by speculative sampling. target_logits(i) returns the target model's
// logits (V floats) for the position that follows drafts[0..i), for i = 0..drafts.size(), or nullptr on failure.
// Appends the accepted drafts to out_tokens, then the replacement for the first rejected draft or, when every draft
// was accepted, a bonus token sampled from the last position. Returns the number of accepted drafts, -1 on failure.
template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        const float* lg = target_logits((int)i);
        if (!lg) return -1;
        nc_sampling_dist(lg, V, sp, d);
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    const float* lg = target_logits((int)drafts.size());
    if (!lg) return -1;
    nc_sampling_dist(lg, V, sp, d);
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

}  // namespace strata::nemochonk
