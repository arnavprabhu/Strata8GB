// Regression test for per-row selective logit D2H in q4lite:
//   1. q4_selective_logits.hpp copy-row counting and coalesced span planning
//   2. Mixed-batch decode parity (greedy + sampled + penalized slots, B = 16, 32, 64)
//      comparing packed [n_copy, V] D2H + GPU argmax against full [B, V] logits for fixed seeds
//   3. Non-finite detection (stride 97) and exact packed D2H row count assertions (fails if all B rows copied)
#include "q4_selective_logits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Mirror of GenReq + finite_row + apply_penalties + pick from q4_serve.hpp (identical formulas & tie-breaking)
struct TestGenReq {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

bool finite_row_97(const float* lg, int V) {
    for (int i = 0; i < V; i += 97)
        if (!std::isfinite(lg[i])) return false;
    return true;
}

void apply_penalties_ref(float* lg, int V, const TestGenReq& q, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!q.has_penalty() || q.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

int pick_ref(const float* lg, int V, const TestGenReq& q, std::mt19937_64& rng) {
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

// Simulated device-side Q4Engine::forward_batch (populates device I.lg, computes GPU argmax for all B rows,
// and executes the exact q4_plan_copy_spans selective D2H copy into packed host `logits`).
struct MockQ4Device {
    int V = 512;
    int total_d2h_rows = 0;
    int total_d2h_transfers = 0;

    void forward_batch(
        int B,
        const std::vector<float>& dev_lg,  // [B, V]
        std::vector<float>* logits_out,
        std::vector<int>& argmax_out,
        const uint8_t* logits_copy_mask) {
        argmax_out.resize(static_cast<size_t>(B));
        for (int r = 0; r < B; ++r) {
            const float* row = dev_lg.data() + static_cast<size_t>(r) * V;
            int best = 0;
            for (int i = 1; i < V; ++i) if (row[i] > row[best]) best = i;
            argmax_out[static_cast<size_t>(r)] = best;
        }
        const int n_copy = strata::q4lite::q4_count_copy_rows(B, logits_out != nullptr, logits_copy_mask);
        if (!logits_out) return;
        logits_out->resize(static_cast<size_t>(n_copy) * V);
        if (n_copy == 0) return;
        std::vector<strata::q4lite::LogitCopySpan> spans;
        const int planned = strata::q4lite::q4_plan_copy_spans(B, logits_copy_mask, spans);
        check(planned == n_copy, "planned rows == n_copy");
        for (const auto& sp : spans) {
            std::memcpy(logits_out->data() + static_cast<size_t>(sp.dst_row) * V,
                        dev_lg.data() + static_cast<size_t>(sp.src_row) * V,
                        static_cast<size_t>(sp.count) * V * sizeof(float));
            total_d2h_rows += sp.count;
            ++total_d2h_transfers;
        }
    }
};

void synth_dev_logits(uint64_t seed, int B, int V, int nonfinite_row, std::vector<float>& dev_lg) {
    dev_lg.resize(static_cast<size_t>(B) * V);
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ull;
    for (int r = 0; r < B; ++r) {
        for (int i = 0; i < V; ++i) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            const uint64_t v = x * 0x2545F4914F6CDD1Dull;
            dev_lg[static_cast<size_t>(r) * V + i] = static_cast<float>(static_cast<int>((v >> 32) % 65) - 32) * 0.25f;
        }
        if (r == nonfinite_row && V > 97) {
            dev_lg[static_cast<size_t>(r) * V + 97] = NAN;
        }
    }
}

void test_copy_span_planner() {
    using namespace strata::q4lite;
    std::vector<LogitCopySpan> spans;

    // Null mask -> all rows in 1 span
    check(q4_count_copy_rows(8, true, nullptr) == 8, "null mask counts all rows");
    check(q4_count_copy_rows(8, false, nullptr) == 0, "null logits counts 0 rows");
    check(q4_plan_copy_spans(8, nullptr, spans) == 8 && spans.size() == 1 && spans[0].src_row == 0 && spans[0].count == 8, "null mask -> 1 contiguous span");

    // All-zero mask -> 0 rows, 0 spans
    const uint8_t zmask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    check(q4_count_copy_rows(8, true, zmask) == 0, "all-zero mask -> 0 rows");
    check(q4_plan_copy_spans(8, zmask, spans) == 0 && spans.empty(), "all-zero mask -> 0 spans");

    // Single row in middle -> 1 span of count 1
    const uint8_t smask[8] = {0, 0, 0, 1, 0, 0, 0, 0};
    check(q4_count_copy_rows(8, true, smask) == 1, "single row mask -> 1 row");
    check(q4_plan_copy_spans(8, smask, spans) == 1 && spans.size() == 1 && spans[0].src_row == 3 && spans[0].dst_row == 0 && spans[0].count == 1, "single row span");

    // Multiple contiguous runs -> coalesced spans
    const uint8_t mmask[8] = {1, 1, 0, 0, 1, 0, 1, 1};
    check(q4_plan_copy_spans(8, mmask, spans) == 5, "multi-run total 5 rows");
    check(spans.size() == 3, "multi-run coalesced to 3 spans");
    check(spans[0].src_row == 0 && spans[0].dst_row == 0 && spans[0].count == 2, "span 0");
    check(spans[1].src_row == 4 && spans[1].dst_row == 2 && spans[1].count == 1, "span 1");
    check(spans[2].src_row == 6 && spans[2].dst_row == 3 && spans[2].count == 2, "span 2");
}

void test_mixed_batch_parity(int B, int n_non_greedy, int steps, int nonfinite_row = -1, int nonfinite_step = -1) {
    const int V = 512;
    MockQ4Device dev_sel{V}, dev_full{V};

    struct Slot {
        TestGenReq q;
        std::mt19937_64 rng;
        std::vector<int> tok;
        bool alive = true;
    };
    std::vector<Slot> ss(B), sf(B);
    for (int r = 0; r < B; ++r) {
        TestGenReq q;
        if (r < n_non_greedy) {
            if (r % 2 == 0) {
                // Sampled + penalized
                q.temperature = 0.8f;
                q.top_k = 40;
                q.top_p = 0.9f;
                q.min_p = 0.05f;
                q.pen_repeat = 1.15f;
                q.pen_freq = 0.05f;
                q.pen_present = 0.02f;
            } else {
                // Greedy + penalized
                q.temperature = 0.0f;
                q.pen_repeat = 1.2f;
                q.pen_present = 0.1f;
            }
        } else {
            // Greedy unpenalized (zero logit D2H!)
            q.temperature = 0.0f;
        }
        ss[r].q = q;
        sf[r].q = q;
        ss[r].rng.seed(5000ull + static_cast<uint64_t>(r) * 7919ull);
        sf[r].rng.seed(5000ull + static_cast<uint64_t>(r) * 7919ull);
    }

    std::vector<int> cnt_s, cnt_f;
    for (int step = 0; step < steps; ++step) {
        std::vector<float> dev_lg;
        synth_dev_logits(9001ull + static_cast<uint64_t>(step) * 31337ull + static_cast<uint64_t>(B), B, V,
                         (step == nonfinite_step) ? nonfinite_row : -1, dev_lg);

        // Selective path (mirrors q4_serve_batch.hpp)
        std::vector<uint8_t> lg_mask(static_cast<size_t>(B), 0);
        int n_need_lg = 0;
        for (int r = 0; r < B; ++r) {
            if (!ss[r].alive) continue;
            lg_mask[static_cast<size_t>(r)] = strata::q4lite::q4_slot_needs_logits(ss[r].q.temperature, ss[r].q.has_penalty());
            n_need_lg += lg_mask[static_cast<size_t>(r)];
        }
        std::vector<float> lg_sel, lg_full;
        std::vector<int> am_sel, am_full;
        dev_sel.forward_batch(B, dev_lg, n_need_lg > 0 ? &lg_sel : nullptr, am_sel, n_need_lg > 0 ? lg_mask.data() : nullptr);
        // Legacy full-logits path (copies all B rows whenever n_need_lg > 0)
        dev_full.forward_batch(B, dev_lg, n_need_lg > 0 ? &lg_full : nullptr, am_full, nullptr);

        int lg_idx = 0;
        for (int r = 0; r < B; ++r) {
            check(ss[r].alive == sf[r].alive, "q4 alive state matches");
            if (!ss[r].alive) continue;

            int next_s = am_sel[static_cast<size_t>(r)];
            bool ok_s = true;
            if (lg_mask[static_cast<size_t>(r)]) {
                float* row = lg_sel.data() + static_cast<size_t>(lg_idx++) * V;
                if (!finite_row_97(row, V)) {
                    ss[r].alive = false;
                    ok_s = false;
                } else {
                    apply_penalties_ref(row, V, ss[r].q, ss[r].tok, cnt_s);
                    next_s = pick_ref(row, V, ss[r].q, ss[r].rng);
                }
            }

            int next_f = am_full[static_cast<size_t>(r)];
            bool ok_f = true;
            if (n_need_lg > 0 && (sf[r].q.temperature > 0.0f || sf[r].q.has_penalty())) {
                float* row = lg_full.data() + static_cast<size_t>(r) * V;
                if (!finite_row_97(row, V)) {
                    sf[r].alive = false;
                    ok_f = false;
                } else {
                    apply_penalties_ref(row, V, sf[r].q, sf[r].tok, cnt_f);
                    next_f = pick_ref(row, V, sf[r].q, sf[r].rng);
                }
            }

            check(ok_s == ok_f, "q4 finite_row result matches");
            if (ok_s) {
                if (next_s != next_f) {
                    std::fprintf(stderr, "Q4 TOKEN MISMATCH B=%d n_non_greedy=%d step=%d row=%d got=%d want=%d\n", B, n_non_greedy, step, r, next_s, next_f);
                    ++g_fail;
                }
                ss[r].tok.push_back(next_s);
                sf[r].tok.push_back(next_f);
            }
        }
    }

    if (nonfinite_row < 0) {
        const int expected_copy = n_non_greedy * steps;
        check(dev_sel.total_d2h_rows == expected_copy, "q4 exact packed D2H row count n_copy");
        if (n_non_greedy > 0) {
            check(dev_sel.total_d2h_rows < B * steps, "q4 must not copy all B rows in mixed batch");
            check(dev_full.total_d2h_rows == B * steps, "q4 legacy full path copied all B rows");
        } else {
            check(dev_sel.total_d2h_rows == 0, "q4 all-greedy batch copies 0 logit rows");
        }
    }
}

}  // namespace

int main() {
    test_copy_span_planner();

    for (int B : {16, 32, 64}) {
        test_mixed_batch_parity(B, 0, 12);       // all-greedy baseline
        test_mixed_batch_parity(B, 1, 16);       // 1 non-greedy/penalized slot
        test_mixed_batch_parity(B, B / 4, 16);   // 25% non-greedy/penalized slots
    }

    // Non-finite detection on a masked (penalized/sampled) row
    test_mixed_batch_parity(16, 2, 10, 0, 4);

    std::printf("q4_mixed_logits_test: %s (%d failures)\n", g_fail == 0 ? "OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
