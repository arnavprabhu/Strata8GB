// CPU-only test of include/strata/qwen35/sampling.hpp (no GPU, no model):
//   1. sample() draws what the pre-refactor code drew (same rng stream, same token), also with penalties;
//   2. the fast top-k selection keeps the same tokens and weights as the partial sort;
//   3. spec_row(): over many draws with random logits and random drafts, the token it returns is distributed as the
//      direct sampler's distribution, for several temperature / top_k / top_p / min_p / penalty settings, and it equals
//      the draft exactly when the draft is accepted (the acceptance rate is p(draft));
//   4. a whole speculative loop (D = 1 .. 3 drafts per step, the accept chain of q36_engine.cu's spec_step) writes
//      sequences distributed as one token at a time, on a Markov "model" whose row logits depend on the previous token;
//   5. #3911 bounds safety on spec_row() and sample() with negative / out-of-range history ids;
//   6. penalized greedy (temperature <= 0) speculative verification with rolling history + #4590 penalty_history_start()
//      matches one-token-at-a-time decoding token for token for D = 1 .. 3;
//   7. batch D = 1 speculative verification (Serve::window_mtp: host sample row 0, accept iff y0 == draft, host sample
//      bonus row 1 with updated history) matches one-token-at-a-time sequence distribution.
#include "strata/qwen35/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <vector>

using namespace strata::qwen35;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// the code of q36_engine.cu's sample() before it moved into sampling.hpp, verbatim (with #3911 bounds guard)
int sample_ref(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            if (id < 0 || (size_t) id >= lg.size()) continue;
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

std::vector<float> random_logits(std::mt19937_64& g, int V, float spread) {
    std::normal_distribution<float> n(0.f, spread);
    std::vector<float> v((size_t) V);
    for (float& x : v) x = n(g);
    return v;
}

// the exact distribution sample() draws from: the kept tokens' weights over tot, others 0
std::vector<double> exact_p(std::vector<float> lg, const Sampling& s, const std::vector<int32_t>& h) {
    apply_penalties(lg, s, h.data(), h.size());
    Dist d;
    filter_dist(lg, s, false, d);
    std::vector<double> p(lg.size(), 0.0);
    for (size_t i = 0; i < d.keep; ++i) p[(size_t) d.idx[i]] = d.p[i] / d.tot;
    return p;
}

struct Cfg { float T, top_p, min_p; int top_k; float rep, freq, pres; int last_n; };

}  // namespace

int main() {
    std::mt19937_64 g(12345);
    const Cfg cfgs[] = {
        {0.7f, 1.0f, 0.0f, 20, 1.f, 0.f, 0.f, 0},          // temperature and top_k only
        {0.6f, 0.95f, 0.0f, 20, 1.f, 0.f, 0.f, 0},         // + top_p
        {1.0f, 0.8f, 0.05f, 40, 1.f, 0.f, 0.f, 0},         // + min_p
        {0.7f, 0.95f, 0.0f, 0, 1.1f, 0.2f, 1.5f, 64},      // top_k 0 (the sampler's 64) and every penalty
        {1.3f, 1.0f, 0.0f, 5, 1.f, 0.f, 1.5f, -1},         // presence penalty over the whole history, small top_k
        {0.3f, 0.5f, 0.1f, 8, 1.f, 0.f, 0.f, 0},          // a sharp one: draft often outside the kept set
    };
    const int V = 40;

    // 1 + 2: the refactored sample() against the old code; fast against slow selection
    {
        bool same = true, same_set = true;
        for (int it = 0; it < 3000; ++it) {
            const Cfg& c = cfgs[it % 6];
            Sampling s;
            s.temperature = c.T; s.top_p = c.top_p; s.min_p = c.min_p; s.top_k = c.top_k;
            s.repeat = c.rep; s.freq = c.freq; s.present = c.pres; s.last_n = c.last_n;
            std::vector<float> lg = random_logits(g, V, 2.f), lg2 = lg, lg3 = lg;
            std::vector<int32_t> h;
            for (int i = 0; i < 100; ++i) h.push_back((int32_t) (g() % V));
            std::mt19937_64 r1(it), r2(it);
            same &= sample(lg, s, h, r1) == sample_ref(lg2, s, h, r2) && r1() == r2();
            Dist a, b;
            apply_penalties(lg3, s, h.data(), h.size());
            filter_dist(lg3, s, false, a);
            filter_dist(lg3, s, true, b);
            same_set &= a.keep == b.keep && a.tot == b.tot && a.idx == b.idx && a.p == b.p;
        }
        check(same, "sample() == the pre-refactor code (token and rng state), 3000 random cases");
        check(same_set, "fast top-k selection == partial sort (ids, weights, keep, tot), 3000 random cases");
    }

    // 3: one row: spec_row's token is distributed as the sampler's, whatever the draft
    for (size_t ci = 0; ci < 6; ++ci) {
        const Cfg& c = cfgs[ci];
        Sampling s;
        s.temperature = c.T; s.top_p = c.top_p; s.min_p = c.min_p; s.top_k = c.top_k;
        s.repeat = c.rep; s.freq = c.freq; s.present = c.pres; s.last_n = c.last_n;
        double worst = 0, worst_acc = 0;
        bool iff = true;
        for (int trial = 0; trial < 6; ++trial) {
            const std::vector<float> lg = random_logits(g, V, 2.f);
            std::vector<int32_t> h;
            for (int i = 0; i < 30; ++i) h.push_back((int32_t) (g() % V));
            const std::vector<double> p = exact_p(lg, s, h);
            int draft;   // trial 0: the argmax of p; 1: a token outside the kept set if there is one; else random
            if (trial == 0) draft = (int) (std::max_element(p.begin(), p.end()) - p.begin());
            else if (trial == 1) { draft = 0; for (int i = 0; i < V; ++i) if (p[(size_t) i] == 0.0) { draft = i; break; } }
            else draft = (int) (g() % V);
            const int N = 400000;
            std::vector<double> cnt((size_t) V, 0.0);
            double acc = 0;
            Dist d;
            std::mt19937_64 rng(1000 + trial);
            for (int i = 0; i < N; ++i) {
                std::vector<float> l = lg;
                const int t = spec_row(l, s, h.data(), h.size(), draft, rng, d);
                cnt[(size_t) t] += 1;
                acc += t == draft;
                if (t != draft && p[(size_t) t] == 0.0) iff = false;   // a token outside the kept set
            }
            for (int t = 0; t < V; ++t) {
                const double sd = std::sqrt(std::max(p[(size_t) t], 1e-9) * (1 - p[(size_t) t]) / N);
                worst = std::max(worst, std::fabs(cnt[(size_t) t] / N - p[(size_t) t]) / sd);
                if (p[(size_t) t] == 0.0 && cnt[(size_t) t] > 0) worst = 1e9;
            }
            worst_acc = std::max(worst_acc, std::fabs(acc / N - p[(size_t) draft]) /
                                                 std::sqrt(std::max(p[(size_t) draft] * (1 - p[(size_t) draft]), 1e-9) / N));
        }
        char buf[200];
        std::snprintf(buf, sizeof buf, "config %zu: spec_row token ~ p (worst deviation %.1f sigma), acceptance = p(draft) "
                      "(%.1f sigma), no token outside the kept set", ci, worst, worst_acc);
        check(worst < 5.0 && worst_acc < 5.0 && iff, buf);
    }
    // no draft (the bonus row) is a plain draw
    {
        Sampling s; s.temperature = 0.7f; s.top_p = 0.95f; s.top_k = 20;
        const std::vector<float> lg = random_logits(g, V, 2.f);
        const std::vector<int32_t> h;
        const std::vector<double> p = exact_p(lg, s, h);
        std::vector<double> cnt((size_t) V, 0.0);
        std::mt19937_64 rng(7);
        Dist d;
        const int N = 400000;
        for (int i = 0; i < N; ++i) { std::vector<float> l = lg; cnt[(size_t) spec_row(l, s, h.data(), 0, -1, rng, d)] += 1; }
        double worst = 0;
        for (int t = 0; t < V; ++t)
            worst = std::max(worst, std::fabs(cnt[(size_t) t] / N - p[(size_t) t]) / std::sqrt(std::max(p[(size_t) t], 1e-9) * (1 - p[(size_t) t]) / N));
        char buf[120];
        std::snprintf(buf, sizeof buf, "bonus row (no draft) ~ p (worst deviation %.1f sigma)", worst);
        check(worst < 5.0, buf);
    }

    // 4: a whole speculative loop against one token at a time, on a small Markov "model" (V = 5, row logits = L[last token]);
    // the draft of a step is G[last token] (the row's argmax, but a random guess for the last token); sequences of 4
    {
        const int Vc = 5, LEN = 4;
        std::vector<std::vector<float>> L((size_t) Vc);
        for (auto& r : L) r = random_logits(g, Vc, 2.2f);
        std::vector<int> G((size_t) Vc);
        for (int t = 0; t < Vc; ++t) {
            const int am = (int) (std::max_element(L[(size_t) t].begin(), L[(size_t) t].end()) - L[(size_t) t].begin());
            G[(size_t) t] = t != Vc - 1 ? am : (int) (g() % Vc);
        }
        Sampling s; s.temperature = 0.8f; s.top_k = 4; s.top_p = 0.97f;
        auto row = [&](int last) { return L[(size_t) last]; };
        const int start = 0;
        auto code = [&](const std::vector<int>& q) { int c = 0; for (int x : q) c = c * Vc + x; return c; };
        int ncode = 1;
        for (int i = 0; i < LEN; ++i) ncode *= Vc;
        // exact: product of the one-token-at-a-time probabilities
        std::vector<double> pe((size_t) ncode, 0.0);
        for (int c = 0; c < ncode; ++c) {
            std::vector<int> q((size_t) LEN);
            int cc = c;
            for (int i = LEN - 1; i >= 0; --i) { q[(size_t) i] = cc % Vc; cc /= Vc; }
            double pr = 1;
            int last = start;
            for (int i = 0; i < LEN; ++i) { pr *= exact_p(row(last), s, {})[(size_t) q[(size_t) i]]; last = q[(size_t) i]; }
            pe[(size_t) c] = pr;
        }
        const int N = 1000000;
        for (int D = 1; D <= 3; ++D) {
            std::vector<double> cnt((size_t) ncode, 0.0);
            std::mt19937_64 rng(99 + D);
            Dist d;
            double accepted = 0, offered = 0;
            for (int it = 0; it < N; ++it) {
                std::vector<int> out;
                int last = start;
                while ((int) out.size() < LEN) {   // one step: drafts from the draft model, rows from the target model
                    std::vector<int> dr;
                    int prev = last;
                    for (int j = 0; j < D; ++j) { dr.push_back(G[(size_t) prev]); prev = dr.back(); }
                    int a = 0, tok;
                    for (;;) {   // spec_step's loop: row a follows x and drafts 0 .. a - 1
                        std::vector<float> l = row(a == 0 ? last : dr[(size_t) a - 1]);
                        tok = spec_row(l, s, nullptr, 0, a < D ? dr[(size_t) a] : -1, rng, d);
                        if (a == D || tok != dr[(size_t) a]) break;
                        ++a;
                    }
                    accepted += a; offered += D;
                    for (int j = 0; j < a; ++j) out.push_back(dr[(size_t) j]);
                    out.push_back(tok);
                    last = tok;
                }
                out.resize((size_t) LEN);
                cnt[(size_t) code(out)] += 1;
            }
            double worst = 0;
            for (int c = 0; c < ncode; ++c) {
                const double sd = std::sqrt(std::max(pe[(size_t) c], 1e-9) * (1 - pe[(size_t) c]) / N);
                worst = std::max(worst, std::fabs(cnt[(size_t) c] / N - pe[(size_t) c]) / sd);
                if (pe[(size_t) c] == 0.0 && cnt[(size_t) c] > 0) worst = 1e9;
            }
            char buf[160];
            std::snprintf(buf, sizeof buf, "speculative loop, D = %d: 4-token sequences ~ one token at a time (%d outcomes, worst "
                          "%.1f sigma; drafts accepted %.0f%%)", D, ncode, worst, 100.0 * accepted / offered);
            check(worst < 5.0, buf);
        }
    }

    // 5: #3911 bounds safety in spec_row() and sample() when history has negative or out-of-range token ids
    {
        Sampling s;
        s.temperature = 0.7f; s.top_p = 0.95f; s.top_k = 10;
        s.repeat = 1.2f; s.freq = 0.3f; s.present = 1.5f; s.last_n = -1;
        std::vector<float> l_dirty(128, 9.f);
        l_dirty.resize(16);
        for (int i = 0; i < 16; ++i) l_dirty[(size_t) i] = (float) (i % 5) - 1.f;
        std::vector<float> l_clean(l_dirty.begin(), l_dirty.end());
        const std::vector<int32_t> dirty_hist = {-5, 2, 16, 17, 99999, 2, 15, -1};
        const std::vector<int32_t> clean_hist = {2, 2, 15};
        std::mt19937_64 r1(42), r2(42);
        Dist d1, d2;
        const int t_dirty = spec_row(l_dirty, s, dirty_hist.data(), dirty_hist.size(), 2, r1, d1);
        const int t_clean = spec_row(l_clean, s, clean_hist.data(), clean_hist.size(), 2, r2, d2);
        bool guard_intact = true;
        for (int i = 16; i < 128; ++i) guard_intact &= (l_dirty.data()[i] == 9.f);
        check(guard_intact && t_dirty == t_clean && d1.idx == d2.idx && d1.p == d2.p,
              "#3911 bounds safety: spec_row() ignores out-of-range history ids without out-of-bounds writes");
    }

    // 6: penalized greedy (temperature == 0) speculative verification with rolling history + #4590 penalty_history_start()
    // matches one-token-at-a-time penalized greedy decoding token for token for D = 1 .. 3
    {
        const int Vg = 12, LEN = 32;
        std::vector<std::vector<float>> L((size_t) Vg);
        for (auto& r : L) r = random_logits(g, Vg, 2.0f);
        std::vector<int> G((size_t) Vg);
        for (int t = 0; t < Vg; ++t)
            G[(size_t) t] = (int) (std::max_element(L[(size_t) t].begin(), L[(size_t) t].end()) - L[(size_t) t].begin());
        const std::vector<int32_t> prompt = {1, 4, 4, 7, 2};
        Sampling s;
        s.temperature = 0.f; s.repeat = 1.15f; s.freq = 0.25f; s.present = 1.5f; s.last_n = 64;
        for (bool counts_prompt : {false, true}) {
            // one-token-at-a-time baseline
            std::vector<int32_t> ref_hist = penalty_history_start(prompt, counts_prompt);
            std::vector<int32_t> ref_out;
            int last = prompt.back();
            std::mt19937_64 rng_ref(1);
            for (int step = 0; step < LEN; ++step) {
                std::vector<float> l = L[(size_t) last];
                const int tok = sample(l, s, ref_hist, rng_ref);
                ref_out.push_back(tok);
                ref_hist.push_back(tok);
                last = tok;
            }
            for (int D = 1; D <= 3; ++D) {
                std::vector<int32_t> hist = penalty_history_start(prompt, counts_prompt);
                std::vector<int32_t> out;
                int x = prompt.back();
                while ((int) out.size() < LEN) {
                    std::vector<int32_t> drafts;
                    int prev = x;
                    for (int j = 0; j < D; ++j) { drafts.push_back(G[(size_t) prev]); prev = drafts.back(); }
                    std::vector<int32_t> spec_h = hist;
                    spec_h.insert(spec_h.end(), drafts.begin(), drafts.end());
                    int a = 0, tok = 0;
                    for (;;) {
                        std::vector<float> l = L[(size_t) (a == 0 ? x : drafts[(size_t) a - 1])];
                        apply_penalties(l, s, spec_h.data(), hist.size() + (size_t) a);
                        tok = argmax_logit(l);
                        if (a == D || tok != drafts[(size_t) a]) break;
                        ++a;
                    }
                    for (int j = 0; j < a && (int) out.size() < LEN; ++j) {
                        out.push_back(drafts[(size_t) j]);
                        hist.push_back(drafts[(size_t) j]);
                    }
                    if ((int) out.size() < LEN) {
                        out.push_back(tok);
                        hist.push_back(tok);
                    }
                    x = tok;
                }
                char buf[160];
                std::snprintf(buf, sizeof buf, "penalized greedy spec loop (D = %d, counts_prompt = %d) == one-token-at-a-time",
                              D, (int) counts_prompt);
                check(out == ref_out, buf);
            }
        }
    }

    // 7: batch D = 1 speculative verification (Serve::window_mtp): sample row 0 with hist, accept iff y0 == draft,
    // sample bonus row 1 with hist + y0; verify exact sequence distribution with penalties against one-token-at-a-time
    {
        const int Vb = 5, LEN = 3;
        std::vector<std::vector<float>> L((size_t) Vb);
        for (auto& r : L) r = random_logits(g, Vb, 2.0f);
        std::vector<int> G((size_t) Vb);
        for (int t = 0; t < Vb; ++t)
            G[(size_t) t] = (int) (std::max_element(L[(size_t) t].begin(), L[(size_t) t].end()) - L[(size_t) t].begin());
        Sampling s;
        s.temperature = 0.8f; s.top_k = 4; s.top_p = 0.95f; s.present = 1.2f; s.last_n = -1;
        const int start = 0;
        auto code = [&](const std::vector<int32_t>& q) { int c = 0; for (int x : q) c = c * Vb + x; return c; };
        int ncode = 1;
        for (int i = 0; i < LEN; ++i) ncode *= Vb;
        std::vector<double> pe((size_t) ncode, 0.0);
        for (int c = 0; c < ncode; ++c) {
            std::vector<int32_t> q((size_t) LEN);
            int cc = c;
            for (int i = LEN - 1; i >= 0; --i) { q[(size_t) i] = cc % Vb; cc /= Vb; }
            double pr = 1.0;
            std::vector<int32_t> h = {start};
            int last = start;
            for (int i = 0; i < LEN; ++i) {
                pr *= exact_p(L[(size_t) last], s, h)[(size_t) q[(size_t) i]];
                last = q[(size_t) i];
                h.push_back(last);
            }
            pe[(size_t) c] = pr;
        }
        const int N = 400000;
        std::vector<double> cnt((size_t) ncode, 0.0);
        std::mt19937_64 rng(777);
        for (int it = 0; it < N; ++it) {
            std::vector<int32_t> hist = {start}, out;
            int x = start;
            while ((int) out.size() < LEN) {
                const int draft = G[(size_t) x];
                std::vector<float> l0 = L[(size_t) x];
                const int y0 = sample(l0, s, hist, rng);
                out.push_back(y0);
                hist.push_back(y0);
                if (y0 == draft && (int) out.size() < LEN) {
                    std::vector<float> l1 = L[(size_t) draft];
                    const int y1 = sample(l1, s, hist, rng);
                    out.push_back(y1);
                    hist.push_back(y1);
                    x = y1;
                } else {
                    x = y0;
                }
            }
            cnt[(size_t) code(out)] += 1;
        }
        double worst = 0;
        for (int c = 0; c < ncode; ++c) {
            const double sd = std::sqrt(std::max(pe[(size_t) c], 1e-9) * (1 - pe[(size_t) c]) / N);
            worst = std::max(worst, std::fabs(cnt[(size_t) c] / N - pe[(size_t) c]) / sd);
            if (pe[(size_t) c] == 0.0 && cnt[(size_t) c] > 0) worst = 1e9;
        }
        char buf[160];
        std::snprintf(buf, sizeof buf, "batch window_mtp D = 1 with penalties: 3-token sequences ~ one token at a time "
                      "(%d outcomes, worst %.1f sigma)", ncode, worst);
        check(worst < 5.0, buf);
    }

    // 8: D = 1 .. 3 penalized spec_row() speculative loop with rolling history (matching q36_engine.cu repick_s)
    // matches exact one-token-at-a-time sequence distribution for both penalty_history_start modes
    {
        const int Vp = 5, LEN = 3;
        std::vector<std::vector<float>> L((size_t) Vp);
        for (auto& r : L) r = random_logits(g, Vp, 2.0f);
        std::vector<int> G((size_t) Vp);
        for (int t = 0; t < Vp; ++t) {
            const int am = (int) (std::max_element(L[(size_t) t].begin(), L[(size_t) t].end()) - L[(size_t) t].begin());
            G[(size_t) t] = t != Vp - 1 ? am : (int) (g() % Vp);
        }
        const std::vector<int32_t> prompt = {1, 3, 3, 2, 0};
        Sampling s;
        s.temperature = 0.8f; s.top_k = 4; s.top_p = 0.95f; s.min_p = 0.05f;
        s.repeat = 1.15f; s.freq = 0.25f; s.present = 1.2f; s.last_n = 64;
        auto code = [&](const std::vector<int32_t>& q) { int c = 0; for (int x : q) c = c * Vp + x; return c; };
        int ncode = 1;
        for (int i = 0; i < LEN; ++i) ncode *= Vp;
        const int N = 100000;
        for (bool counts_prompt : {false, true}) {
            const std::vector<int32_t> init_hist = penalty_history_start(prompt, counts_prompt);
            std::vector<double> pe((size_t) ncode, 0.0);
            for (int c = 0; c < ncode; ++c) {
                std::vector<int32_t> q((size_t) LEN);
                int cc = c;
                for (int i = LEN - 1; i >= 0; --i) { q[(size_t) i] = cc % Vp; cc /= Vp; }
                double pr = 1.0;
                std::vector<int32_t> h = init_hist;
                int last = prompt.back();
                for (int i = 0; i < LEN; ++i) {
                    pr *= exact_p(L[(size_t) last], s, h)[(size_t) q[(size_t) i]];
                    last = q[(size_t) i];
                    h.push_back(last);
                }
                pe[(size_t) c] = pr;
            }
            for (int D = 1; D <= 3; ++D) {
                std::vector<double> cnt((size_t) ncode, 0.0);
                std::mt19937_64 rng(2000 + (counts_prompt ? 10 : 0) + D);
                Dist d;
                for (int it = 0; it < N; ++it) {
                    std::vector<int32_t> hist = init_hist, out;
                    int x = prompt.back();
                    while ((int) out.size() < LEN) {
                        std::vector<int32_t> drafts;
                        int prev = x;
                        for (int j = 0; j < D; ++j) { drafts.push_back(G[(size_t) prev]); prev = drafts.back(); }
                        std::vector<int32_t> spec_h = hist;
                        spec_h.insert(spec_h.end(), drafts.begin(), drafts.end());
                        int a = 0, tok = 0;
                        for (;;) {
                            std::vector<float> l = L[(size_t) (a == 0 ? x : drafts[(size_t) a - 1])];
                            tok = spec_row(l, s, spec_h.data(), hist.size() + (size_t) a,
                                           a < D ? drafts[(size_t) a] : -1, rng, d);
                            if (a == D || tok != drafts[(size_t) a]) break;
                            ++a;
                        }
                        for (int j = 0; j < a && (int) out.size() < LEN; ++j) {
                            out.push_back(drafts[(size_t) j]);
                            hist.push_back(drafts[(size_t) j]);
                        }
                        if ((int) out.size() < LEN) {
                            out.push_back(tok);
                            hist.push_back(tok);
                        }
                        x = tok;
                    }
                    cnt[(size_t) code(out)] += 1;
                }
                double worst = 0;
                for (int c = 0; c < ncode; ++c) {
                    const double sd = std::sqrt(std::max(pe[(size_t) c], 1e-9) * (1 - pe[(size_t) c]) / N);
                    worst = std::max(worst, std::fabs(cnt[(size_t) c] / N - pe[(size_t) c]) / sd);
                    if (pe[(size_t) c] == 0.0 && cnt[(size_t) c] > 0) worst = 1e9;
                }
                char buf[180];
                std::snprintf(buf, sizeof buf,
                              "penalized spec_row rolling-history loop (D = %d, counts_prompt = %d): 3-token sequences ~ "
                              "one token at a time (%d outcomes, worst %.1f sigma)",
                              D, (int) counts_prompt, ncode, worst);
                check(worst < 5.0, buf);
            }
        }
    }

    // 9: defensive numerical guards in spec_row(), sample(), and filter_dist(): temperature <= 0 and NaN / Inf logits
    {
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        std::mt19937_64 rng(999);
        Dist d;

        // temperature <= 0 (0.f, -0.5f, NaN) returns greedy argmax matching sample(), with and without penalties
        {
            const std::vector<float> base = {0.5f, 3.2f, 2.8f, -1.0f, 3.1f};
            const std::vector<int32_t> hist = {1, 1};
            bool ok = true;
            for (float T : {0.f, -0.5f, kNaN}) {
                for (bool pen : {false, true}) {
                    Sampling s;
                    s.temperature = T;
                    if (pen) { s.present = 1.0f; s.freq = 0.5f; s.last_n = -1; }
                    std::vector<float> l_ref = base;
                    const int want = sample(l_ref, s, hist, rng);
                    for (int draft : {-1, 0, 1, 2, 4}) {
                        std::vector<float> l = base;
                        const int got = spec_row(l, s, hist.data(), hist.size(), draft, rng, d);
                        ok &= (got == want && got >= 0 && got < (int) base.size());
                    }
                    // direct filter_dist with temperature <= 0 keeps finite positive tot
                    std::vector<float> l_fd = base;
                    Dist df;
                    filter_dist(l_fd, s, true, df);
                    ok &= (df.keep >= 1 && std::isfinite(df.tot) && df.tot > 0.0);
                }
            }
            check(ok, "spec_row() and filter_dist() guard temperature <= 0 / NaN (greedy argmax, finite positive tot)");
        }

        // non-finite logits: finite + NaN, all NaN, single +Inf, multiple +Inf, all -Inf, -Inf + NaN
        {
            Sampling s_pos; s_pos.temperature = 0.7f; s_pos.top_k = 4; s_pos.top_p = 0.95f; s_pos.min_p = 0.05f;
            Sampling s_zero; s_zero.temperature = 0.f;

            // (a) mix of NaN (including index 0) and finite logits
            {
                const std::vector<float> lg = {kNaN, -2.f, kNaN, 4.0f, 1.0f, kNaN};
                bool ok = true;
                for (int draft : {-1, 0, 3, 4}) {
                    std::vector<float> l = lg;
                    const int t = spec_row(l, s_pos, nullptr, 0, draft, rng, d);
                    ok &= (t == 1 || t == 3 || t == 4);
                    ok &= (d.keep >= 1 && std::isfinite(d.tot) && d.tot > 0.0);
                }
                std::vector<float> l0 = lg, l1 = lg;
                ok &= (sample(l0, s_zero, {}, rng) == 3 && spec_row(l1, s_zero, nullptr, 0, 0, rng, d) == 3);
                check(ok, "non-finite guard: mixed NaN + finite logits avoid NaN tokens and keep d.tot finite > 0");
            }

            // (b) all NaN logits
            {
                const std::vector<float> lg = {kNaN, kNaN, kNaN, kNaN};
                bool ok = true;
                for (int draft : {-1, 0, 2}) {
                    std::vector<float> l = lg;
                    const int t = spec_row(l, s_pos, nullptr, 0, draft, rng, d);
                    ok &= (t >= 0 && t < (int) lg.size() && d.keep >= 1 && std::isfinite(d.tot) && d.tot > 0.0);
                }
                std::vector<float> l0 = lg, l1 = lg;
                const int ts = sample(l0, s_pos, {}, rng);
                const int tg = spec_row(l1, s_zero, nullptr, 0, -1, rng, d);
                ok &= (ts >= 0 && ts < (int) lg.size() && tg >= 0 && tg < (int) lg.size());
                check(ok, "non-finite guard: all-NaN logits return valid in-range token with finite positive d.tot");
            }

            // (c) single +Inf mixed with finite, -Inf, NaN
            {
                const std::vector<float> lg = {kNaN, -kInf, 2.0f, kInf, 5.0f};
                bool ok = true;
                for (int draft : {-1, 0, 2, 3}) {
                    std::vector<float> l = lg;
                    const int t = spec_row(l, s_pos, nullptr, 0, draft, rng, d);
                    ok &= (t == 3 && d.keep >= 1 && std::isfinite(d.tot) && d.tot > 0.0);
                }
                std::vector<float> l0 = lg;
                ok &= (sample(l0, s_pos, {}, rng) == 3);
                check(ok, "non-finite guard: single +Inf logit selects +Inf token with finite positive d.tot");
            }

            // (d) multiple +Inf logits
            {
                const std::vector<float> lg = {1.0f, kInf, kNaN, kInf, -kInf};
                bool ok = true;
                for (int draft : {-1, 0, 1, 3}) {
                    std::vector<float> l = lg;
                    const int t = spec_row(l, s_pos, nullptr, 0, draft, rng, d);
                    ok &= ((t == 1 || t == 3) && d.keep >= 1 && std::isfinite(d.tot) && d.tot > 0.0);
                }
                check(ok, "non-finite guard: multiple +Inf logits select a +Inf token with finite positive d.tot");
            }

            // (e) all -Inf and -Inf + NaN
            {
                const std::vector<float> lg1 = {-kInf, -kInf, -kInf};
                const std::vector<float> lg2 = {kNaN, -kInf, kNaN, -kInf};
                bool ok = true;
                for (const auto& lg : {lg1, lg2}) {
                    for (int draft : {-1, 0, 1}) {
                        std::vector<float> l = lg;
                        const int t = spec_row(l, s_pos, nullptr, 0, draft, rng, d);
                        ok &= (t >= 0 && t < (int) lg.size() && d.keep >= 1 && std::isfinite(d.tot) && d.tot > 0.0);
                    }
                    std::vector<float> l0 = lg;
                    const int ts = sample(l0, s_pos, {}, rng);
                    ok &= (ts >= 0 && ts < (int) lg.size());
                }
                check(ok, "non-finite guard: all -Inf / -Inf+NaN logits return valid token with finite positive d.tot");
            }

            // (f) penalized greedy repick_g parity with sample() when logits contain NaN (especially at index 0)
            {
                Sampling sp;
                sp.temperature = 0.f;
                sp.repeat = 1.2f;
                sp.freq = 0.3f;
                sp.present = 1.0f;
                sp.last_n = -1;
                const std::vector<int32_t> h = {3, 3, 1};
                bool ok = true;
                for (const std::vector<float>& lg : {
                         std::vector<float>{kNaN, 1.5f, 2.0f, 3.0f, kNaN},
                         std::vector<float>{kNaN, -kInf, kNaN, 0.5f, 0.4f},
                         std::vector<float>{kNaN, kNaN, kNaN, kNaN},
                         std::vector<float>{kNaN, 2.0f, kInf, 3.0f, -1.0f},
                     }) {
                    std::vector<float> l_sample = lg, l_repick = lg;
                    const int want = sample(l_sample, sp, h, rng);
                    apply_penalties(l_repick, sp, h.data(), h.size());
                    const int got = argmax_logit(l_repick);
                    ok &= (got == want && got >= 0 && got < (int) lg.size());
                }
                // rolling-history penalized greedy speculative loop with NaN at index 0 matches sample() token-for-token
                const int LENn = 12;
                std::vector<std::vector<float>> Ln = {
                    {kNaN, 2.5f, 1.0f, 3.2f, kNaN, 0.5f},
                    {kNaN, 0.2f, 3.5f, 1.1f, 2.9f, -1.0f},
                    {kNaN, 3.0f, 0.1f, kNaN, 2.8f, 1.5f},
                    {kNaN, 1.2f, 2.4f, 0.8f, 3.1f, 2.7f},
                    {kNaN, 2.1f, kNaN, 2.9f, 0.3f, 3.4f},
                    {kNaN, 3.3f, 2.2f, 1.4f, 0.9f, kNaN},
                };
                std::vector<int32_t> ref_hist = {2, 3}, ref_out;
                int last = 3;
                for (int step = 0; step < LENn; ++step) {
                    std::vector<float> l = Ln[(size_t) last];
                    const int tok = sample(l, sp, ref_hist, rng);
                    ref_out.push_back(tok);
                    ref_hist.push_back(tok);
                    last = tok;
                }
                for (int D = 1; D <= 3; ++D) {
                    std::vector<int32_t> hist = {2, 3}, out;
                    int x = 3;
                    while ((int) out.size() < LENn) {
                        std::vector<int32_t> drafts;
                        int prev = x;
                        for (int j = 0; j < D; ++j) {
                            drafts.push_back(argmax_logit(Ln[(size_t) prev]));
                            prev = drafts.back();
                        }
                        std::vector<int32_t> spec_h = hist;
                        spec_h.insert(spec_h.end(), drafts.begin(), drafts.end());
                        int a = 0, tok = 0;
                        for (;;) {
                            std::vector<float> l = Ln[(size_t) (a == 0 ? x : drafts[(size_t) a - 1])];
                            apply_penalties(l, sp, spec_h.data(), hist.size() + (size_t) a);
                            tok = argmax_logit(l);
                            if (a == D || tok != drafts[(size_t) a]) break;
                            ++a;
                        }
                        for (int j = 0; j < a && (int) out.size() < LENn; ++j) {
                            out.push_back(drafts[(size_t) j]);
                            hist.push_back(drafts[(size_t) j]);
                        }
                        if ((int) out.size() < LENn) {
                            out.push_back(tok);
                            hist.push_back(tok);
                        }
                        x = tok;
                    }
                    ok &= (out == ref_out);
                }
                check(ok, "penalized greedy NaN parity: repick_g (argmax_logit) matches sample() with NaN at index 0");
            }
        }
    }

    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
