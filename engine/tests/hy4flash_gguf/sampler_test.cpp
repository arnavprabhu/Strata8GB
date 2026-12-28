#include "strata/hy4flash_gguf/sampler.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <set>
#include <unordered_set>
#include <vector>

namespace {

std::uint64_t ref_next_u64(std::uint64_t& s) {
    s += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

float ref_next_unit(std::uint64_t& s) {
    return (float) ((double) (ref_next_u64(s) >> 11) * (1.0 / 9007199254740992.0));
}

// Reference implementation matching the original unordered_set full-vocab scan.
std::int64_t ref_pick(const strata::hy4_flash::SamplerConfig& cfg, std::uint64_t& state,
                      const float* logits, std::int64_t n_vocab,
                      const std::vector<std::int32_t>& history) {
    if (logits == nullptr || n_vocab <= 0) return -1;
    std::int64_t best = cfg.excluded_token == 0 ? 1 : 0;
    if (best >= n_vocab) return -1;
    for (std::int64_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(logits[v])) return -1;
        if (v != cfg.excluded_token && logits[v] > logits[best]) best = v;
    }
    if (cfg.greedy() && cfg.repeat_penalty == 1.f) return best;

    std::vector<std::pair<float, std::int32_t>> cand;
    cand.reserve((std::size_t) n_vocab);
    for (std::int64_t v = 0; v < n_vocab; ++v)
        if (v != cfg.excluded_token) cand.emplace_back(logits[v], (std::int32_t) v);

    if (cfg.repeat_penalty != 1.0f && cfg.repeat_last > 0 && !history.empty()) {
        const std::size_t from =
            history.size() > (std::size_t) cfg.repeat_last ? history.size() - (std::size_t) cfg.repeat_last : 0;
        std::unordered_set<std::int32_t> seen(history.begin() + (long) from, history.end());
        for (auto& c : cand) {
            if (seen.count(c.second) != 0) {
                c.first = c.first > 0.0f ? c.first / cfg.repeat_penalty : c.first * cfg.repeat_penalty;
            }
        }
    }

    if (cfg.greedy()) {
        return std::max_element(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        })->second;
    }

    const float temp = cfg.temperature <= 0.0f ? 1.0f : cfg.temperature;
    if (temp != 1.0f)
        for (auto& c : cand) c.first /= temp;

    const std::size_t k = cfg.top_k > 0 ? std::min<std::size_t>((std::size_t) cfg.top_k, cand.size()) : cand.size();
    const auto order = [](const std::pair<float, std::int32_t>& a, const std::pair<float, std::int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (k == cand.size()) std::sort(cand.begin(), cand.end(), order);
    else std::partial_sort(cand.begin(), cand.begin() + (long) k, cand.end(), order);
    cand.resize(k);

    float mx = cand[0].first;
    double sum = 0.0;
    for (auto& c : cand) {
        c.first = std::exp(c.first - mx);
        sum += (double) c.first;
    }
    if (!(sum > 0.0)) return best;
    for (auto& c : cand) c.first = (float) ((double) c.first / sum);

    if (cfg.top_p < 1.0f) {
        double acc = 0.0;
        std::size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            acc += (double) cand[keep].first;
            if (acc >= (double) cfg.top_p) { ++keep; break; }
        }
        if (keep == 0) keep = 1;
        cand.resize(keep);
        double renorm = 0.0;
        for (const auto& c : cand) renorm += (double) c.first;
        if (!(renorm > 0.0)) return best;
        for (auto& c : cand) c.first = (float) ((double) c.first / renorm);
    }

    const float u = ref_next_unit(state);
    double acc = 0.0;
    for (const auto& c : cand) {
        acc += (double) c.first;
        if ((double) u < acc) return c.second;
    }
    return cand.back().second;
}

}  // namespace

int main() {
    using namespace strata::hy4_flash;
    const float logits[]={0.f,0.1f,0.2f};
    SamplerConfig c;c.seed=42;c.temperature=1.f;
    Sampler random(c);std::set<int64_t> seen;
    for(int i=0;i<100;++i)seen.insert(random.pick(logits,3,{}));
    if(seen.size()!=3)return 1;
    c.temperature=0;c.top_p=0.9f;
    Sampler greedy(c);
    for(int i=0;i<100;++i)if(greedy.pick(logits,3,{})!=2)return 2;
    SamplerConfig masked = c;
    masked.excluded_token = 2;
    if (Sampler(masked).pick(logits, 3, {}) != 1) return 7;
    masked.temperature = 1;
    Sampler masked_draw(masked);
    for (int i = 0; i < 100; ++i) if (masked_draw.pick(logits, 3, {}) == 2) return 8;
    c.repeat_penalty=4;
    Sampler penalty(c);
    if(penalty.pick(logits,3,{2})!=1)return 3;

    // Speculative sample-and-match must draw exactly once per committed row,
    // retaining the rejection token. No extra RNG draw for drafts or rejection.
    c.temperature=.7f;c.repeat_penalty=1;c.top_p=1;
    Sampler plain(c), speculative(c);
    int accepted=0,rejected=0;
    for(int window=0;window<1000;++window) {
        for(int row=0;row<4;++row) {
            auto a=plain.pick(logits,3,{}), b=speculative.pick(logits,3,{});
            if(a!=b)return 4;
            const int draft=(window+row)%3;
            if(row==3)break;
            if(b!=draft){++rejected;break;}
            ++accepted;
        }
    }
    if(!accepted||!rejected)return 5;

    // Positive, negative, and zero logits under repetition penalty.
    {
        SamplerConfig pc;
        pc.temperature = 0.0f;
        pc.repeat_penalty = 2.0f;
        pc.repeat_last = 8;
        Sampler s(pc);

        // Positive logit: 2.0 / 2.0 = 1.0 < 1.5
        const float pos[] = {1.5f, 2.0f, 0.5f};
        if (s.pick(pos, 3, {1}) != 0) return 10;

        // Negative logit: -1.0 * 2.0 = -2.0 < -1.5
        const float neg[] = {-1.5f, -1.0f, -3.0f};
        if (s.pick(neg, 3, {1}) != 0) return 11;

        // Zero logits (+0.0f and -0.0f): stay 0.0f, beating -0.1f and losing to +0.1f.
        const float zero_win[] = {-0.1f, 0.0f, -0.0f};
        if (s.pick(zero_win, 3, {1, 2}) != 1) return 12;
        const float zero_lose[] = {-0.1f, 0.0f, 0.1f};
        if (s.pick(zero_lose, 3, {1}) != 2) return 13;
    }

    // Duplicate history entries must be penalized only once, and repeat_last window must be respected.
    {
        SamplerConfig pc;
        pc.temperature = 0.0f;
        pc.repeat_penalty = 2.0f;
        pc.repeat_last = 4;
        Sampler s(pc);

        // Token 0 appears 4 times: 4.0 / 2.0 = 2.0 > 1.5 (if penalized twice it would be 1.0 < 1.5).
        const float dup_logits[] = {4.0f, 1.5f, 0.0f};
        if (s.pick(dup_logits, 3, {0, 0, 0, 0}) != 0) return 14;

        // Token 0 is outside the repeat_last=4 window, so it must not be penalized.
        const float win_logits[] = {2.0f, 1.5f, 0.0f};
        if (s.pick(win_logits, 3, {0, 2, 2, 2, 2}) != 0) return 15;

        // repeat_last = 0 disables repetition penalty even when repeat_penalty != 1.0f.
        pc.repeat_last = 0;
        Sampler no_win(pc);
        if (no_win.pick(win_logits, 3, {0}) != 0) return 16;
    }

    // Out-of-range history IDs and excluded_token index shifting (both greedy and stochastic).
    {
        const float l[] = {1.0f, 3.0f, 2.0f, 4.0f, 2.5f};
        const std::vector<std::int32_t> noisy_history = {-100, -1, 0, 2, 3, 5, 999, 3, 2};

        SamplerConfig pc;
        pc.temperature = 0.0f;
        pc.repeat_penalty = 2.0f;
        pc.repeat_last = 16;
        pc.excluded_token = 1;  // token 1 excluded; token 3 penalized 4.0->2.0, token 2 penalized 2.0->1.0 -> token 4 (2.5) wins
        if (Sampler(pc).pick(l, 5, noisy_history) != 4) return 17;

        // excluded_token == 0 shifts every valid token index by -1 in cand_.
        pc.excluded_token = 0;
        pc.temperature = 0.0f;
        // token 0 excluded; token 1 unpenalized (3.0) beats token 3 penalized (2.0) and token 4 (2.5)
        if (Sampler(pc).pick(l, 5, noisy_history) != 1) return 18;

        // History containing only out-of-range and excluded IDs produces empty repeat_ids_.
        if (Sampler(pc).pick(l, 5, {-5, 0, 5, 100}) != 3) return 19;
    }

    // Greedy tie-breaking: smallest token ID must win before and after penalty, including when first_valid is penalized.
    {
        SamplerConfig pc;
        pc.temperature = 0.0f;
        pc.repeat_penalty = 2.0f;
        pc.repeat_last = 8;
        Sampler s(pc);

        // Token 0 penalized: 4.0 / 2.0 = 2.0, ties with token 2 (2.0) -> smallest ID (0) wins.
        const float tie1[] = {4.0f, 1.0f, 2.0f};
        if (s.pick(tie1, 3, {0}) != 0) return 20;

        // Token 2 penalized: 4.0 / 2.0 = 2.0, ties with token 0 (2.0) -> smallest ID (0) wins.
        const float tie2[] = {2.0f, 1.0f, 4.0f};
        if (s.pick(tie2, 3, {2}) != 0) return 21;

        // first_valid (token 0) penalized: 2.0 / 2.0 = 1.0, loses to token 1 (1.5).
        const float first_loses[] = {2.0f, 1.5f, 0.5f};
        if (s.pick(first_loses, 3, {0}) != 1) return 22;

        // With excluded_token = 0, first_valid is token 1; token 1 penalized 2.0->1.0 loses to token 2 (1.5).
        pc.excluded_token = 0;
        const float first_loses_excl0[] = {9.0f, 2.0f, 1.5f};
        if (Sampler(pc).pick(first_loses_excl0, 3, {1}) != 2) return 23;
    }

    // Non-finite logits must return -1 in both greedy-with-penalty and stochastic-with-penalty modes,
    // including when the non-finite value is at excluded_token.
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        const float ninf_v = -std::numeric_limits<float>::infinity();

        for (float temp : {0.0f, 0.8f}) {
            SamplerConfig pc;
            pc.seed = 7;
            pc.temperature = temp;
            pc.repeat_penalty = 1.5f;
            pc.repeat_last = 8;
            pc.excluded_token = 1;
            Sampler s(pc);

            const float bad_normal[] = {1.0f, 2.0f, nan_v};
            const float bad_excluded_nan[] = {1.0f, nan_v, 2.0f};
            const float bad_excluded_inf[] = {1.0f, inf_v, 2.0f};
            const float bad_excluded_ninf[] = {1.0f, ninf_v, 2.0f};
            if (s.pick(bad_normal, 3, {0}) != -1) return 24;
            if (s.pick(bad_excluded_nan, 3, {0, 2}) != -1) return 25;
            if (s.pick(bad_excluded_inf, 3, {0, 2}) != -1) return 26;
            if (s.pick(bad_excluded_ninf, 3, {0, 2}) != -1) return 27;
        }
    }

    // Bit-for-bit greedy and stochastic parity against the reference unordered_set implementation
    // across excluded_token positions, top-k/top-p settings, and multi-step buffer reuse.
    {
        constexpr std::int64_t V = 64;
        std::vector<float> row((std::size_t) V);
        for (std::int64_t i = 0; i < V; ++i) {
            if (i % 17 == 0) row[(std::size_t) i] = 0.0f;
            else row[(std::size_t) i] = -3.0f + 6.0f * (float) ((i * 37 + 11) % 29) / 28.0f;
        }

        const std::int32_t excluded_cases[] = {-1, 0, 17, (std::int32_t) (V - 1), (std::int32_t) (V + 3)};
        const float temp_cases[] = {0.0f, 0.7f, 1.0f};
        const int topk_cases[] = {0, 8};
        const float topp_cases[] = {1.0f, 0.85f};
        const float pen_cases[] = {1.0f, 1.35f};

        for (std::int32_t excl : excluded_cases) {
            for (float temp : temp_cases) {
                for (int topk : topk_cases) {
                    for (float topp : topp_cases) {
                        for (float pen : pen_cases) {
                            SamplerConfig pc;
                            pc.seed = 123456789ull;
                            pc.temperature = temp;
                            pc.top_k = topk;
                            pc.top_p = topp;
                            pc.repeat_penalty = pen;
                            pc.repeat_last = 12;
                            pc.excluded_token = excl;

                            Sampler sampler(pc);
                            std::uint64_t ref_state = pc.seed;
                            std::vector<std::int32_t> hist = {-3, 0, 17, 63, 64, 17, 5, 5};
                            for (int step = 0; step < 25; ++step) {
                                const std::int64_t got = sampler.pick(row.data(), V, hist);
                                const std::int64_t exp = ref_pick(pc, ref_state, row.data(), V, hist);
                                if (got != exp) {
                                    std::fprintf(stderr,
                                                 "parity mismatch: excl=%d temp=%.2f topk=%d topp=%.2f pen=%.2f step=%d got=%lld exp=%lld\n",
                                                 excl, (double) temp, topk, (double) topp, (double) pen, step,
                                                 (long long) got, (long long) exp);
                                    return 28;
                                }
                                hist.push_back((std::int32_t) got);
                            }
                        }
                    }
                }
            }
        }
    }

    std::puts("PASS temperature, greedy penalties, speculative RNG continuity, direct repeat penalty parity");
}
