// Regression test for per-row selective logit output in inkling2:
//   1. StepBatch want_full_logits contract and backward compatibility
//   2. InkBackend::forward_batch_mixed default fallback (non-mixed backends)
//   3. End-to-end run_serve_loop parity with a mock InkBackend across mixed batches of
//      greedy, sampled, and penalized slots (fixed seeds): bit-for-bit identical token
//      streams, non-finite detection (stride 67), and exact packed full-row counts (n_full).
#include "ink_serve.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Deterministic synthetic logits generator: produces a rich distribution with occasional ties
// so both greedy tie-breaking and top-k/top-p/min-p + penalties are thoroughly exercised.
void synth_logits(uint64_t state, int V, bool inject_nonfinite_67, float* out) {
    uint64_t x = state ^ 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < V; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const uint64_t r = x * 0x2545F4914F6CDD1Dull;
        // Quantized to 0.25 increments in [-8, +8] so ties occur naturally
        const int q = static_cast<int>((r >> 32) % 65) - 32;
        out[i] = static_cast<float>(q) * 0.25f;
    }
    // Never let EOS (V - 1) win accidentally unless desired
    out[V - 1] = -30.0f;
    if (inject_nonfinite_67 && V > 67) {
        out[67] = INFINITY;
    }
}

class MockSelectiveBackend final : public ink2::InkBackend {
public:
    int vocab = 512;
    bool enable_cand = true;
    bool enable_mixed = true;
    int nonfinite_slot = -1;
    int nonfinite_pos = -1;

    // Instrumentation counters
    int full_calls = 0;
    int cand_calls = 0;
    int mixed_calls = 0;
    int total_wanted_rows = 0;
    int total_full_rows_copied = 0;
    int total_cand_rows_extracted = 0;
    std::vector<int> step_wanted;
    std::vector<int> step_full;
    std::vector<int> step_cand;
    bool saw_sampled_rows_flag = false;

    std::vector<uint64_t> state;
    std::vector<int> position;

    const char* backend_name() const noexcept override { return "mock-selective"; }
    std::string device_info() const override { return "mock"; }
    ink2::BackendStats stats() const override { return {}; }

    bool init(const ink2::InkModelFile& m, const ink2::BackendOpts& opts, std::string&) override {
        vocab = m.m.c.vocab_unpadded;
        state.assign(static_cast<size_t>(std::max(1, opts.parallel)), 0);
        position.assign(static_cast<size_t>(std::max(1, opts.parallel)), 0);
        return true;
    }
    bool alloc_slot(int s, int, ink2::KvDtype, std::string&) override {
        if (s >= static_cast<int>(state.size())) {
            state.resize(static_cast<size_t>(s + 1), 0);
            position.resize(static_cast<size_t>(s + 1), 0);
        }
        reset_slot(s);
        return true;
    }
    void free_slot(int s) override { reset_slot(s); }
    void reset_slot(int s) override {
        if (s >= 0 && s < static_cast<int>(state.size())) {
            state[static_cast<size_t>(s)] = 0;
            position[static_cast<size_t>(s)] = 0;
        }
    }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}
    bool selfcheck(std::string&) override { return true; }

    bool supports_candidates() const noexcept override { return enable_cand; }
    bool supports_mixed_logits() const noexcept override { return enable_mixed; }

    void advance_token(int s, int p, int32_t tok) {
        if (s >= static_cast<int>(state.size())) {
            state.resize(static_cast<size_t>(s + 1), 0);
            position.resize(static_cast<size_t>(s + 1), 0);
        }
        state[static_cast<size_t>(s)] = state[static_cast<size_t>(s)] * 1315423911ull + static_cast<uint64_t>(tok + 17) + static_cast<uint64_t>(p) * 31ull + static_cast<uint64_t>(s) * 997ull;
        position[static_cast<size_t>(s)] = p + 1;
    }

    bool forward_batch(const ink2::StepBatch& b, float* logits_out, ink2::TapCapture*, std::string&) override {
        ++full_calls;
        if (b.sampled_rows) saw_sampled_rows_flag = true;
        int row = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            const int s = b.slot_ids[static_cast<size_t>(i)];
            const int p = b.pos[static_cast<size_t>(i)];
            advance_token(s, p, b.token_ids[static_cast<size_t>(i)]);
            if (b.want_logits[static_cast<size_t>(i)]) {
                const bool nf = (s == nonfinite_slot && p == nonfinite_pos);
                synth_logits(state[static_cast<size_t>(s)], vocab, nf, logits_out + static_cast<size_t>(row) * vocab);
                ++row;
            }
        }
        total_wanted_rows += row;
        total_full_rows_copied += row;
        step_wanted.push_back(row);
        step_full.push_back(row);
        step_cand.push_back(0);
        return true;
    }

    bool forward_batch_cand(const ink2::StepBatch& b, ink2::CandRows& out, std::string&) override {
        ++cand_calls;
        if (b.sampled_rows) saw_sampled_rows_flag = true;
        const int n_want = b.count_logits();
        const int kc = std::min(kInkCandidates, vocab);
        out.rows = n_want;
        out.k = kc;
        out.val.assign(static_cast<size_t>(n_want) * kInkCandidates, 0.0f);
        out.idx.assign(static_cast<size_t>(n_want) * kInkCandidates, 0);
        out.finite.assign(static_cast<size_t>(n_want), 1);

        std::vector<float> tmp(static_cast<size_t>(vocab));
        std::vector<int> top_ids;
        int wi = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            const int s = b.slot_ids[static_cast<size_t>(i)];
            const int p = b.pos[static_cast<size_t>(i)];
            advance_token(s, p, b.token_ids[static_cast<size_t>(i)]);
            if (b.want_logits[static_cast<size_t>(i)]) {
                const bool nf = (s == nonfinite_slot && p == nonfinite_pos);
                synth_logits(state[static_cast<size_t>(s)], vocab, nf, tmp.data());
                out.finite[static_cast<size_t>(wi)] = ink2::finite_logits(tmp.data(), vocab) ? 1 : 0;
                ink2::ink_top_k_ids(tmp.data(), vocab, kc, top_ids);
                for (int j = 0; j < kc; ++j) {
                    out.idx[static_cast<size_t>(wi) * kInkCandidates + j] = top_ids[static_cast<size_t>(j)];
                    out.val[static_cast<size_t>(wi) * kInkCandidates + j] = tmp[static_cast<size_t>(top_ids[static_cast<size_t>(j)])];
                }
                ++wi;
            }
        }
        total_wanted_rows += wi;
        total_cand_rows_extracted += wi;
        step_wanted.push_back(wi);
        step_full.push_back(0);
        step_cand.push_back(wi);
        return true;
    }

    bool forward_batch_mixed(
        const ink2::StepBatch& b,
        ink2::CandRows& cand_out,
        float* full_logits_out,
        bool& all_full_out,
        std::string& err) override {
        if (!enable_mixed) {
            return InkBackend::forward_batch_mixed(b, cand_out, full_logits_out, all_full_out, err);
        }
        ++mixed_calls;
        if (b.sampled_rows) saw_sampled_rows_flag = true;
        const int n_want = b.count_logits();
        const int n_full = b.count_full_logits();
        const int n_cand = n_want - n_full;
        if (n_cand <= 0) {
            all_full_out = (n_want > 0);
            return forward_batch(b, n_want > 0 ? full_logits_out : nullptr, nullptr, err);
        }
        const int kc = std::min(kInkCandidates, vocab);
        cand_out.rows = n_want;
        cand_out.k = kc;
        cand_out.val.assign(static_cast<size_t>(n_want) * kInkCandidates, -1e38f);
        cand_out.idx.assign(static_cast<size_t>(n_want) * kInkCandidates, 0);
        cand_out.finite.assign(static_cast<size_t>(n_want), 1);
        all_full_out = false;

        std::vector<float> tmp(static_cast<size_t>(vocab));
        std::vector<int> top_ids;
        int wi = 0;
        int fi = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            const int s = b.slot_ids[static_cast<size_t>(i)];
            const int p = b.pos[static_cast<size_t>(i)];
            advance_token(s, p, b.token_ids[static_cast<size_t>(i)]);
            if (b.want_logits[static_cast<size_t>(i)]) {
                const bool nf = (s == nonfinite_slot && p == nonfinite_pos);
                synth_logits(state[static_cast<size_t>(s)], vocab, nf, tmp.data());
                if (b.row_wants_full_logits(i)) {
                    std::memcpy(full_logits_out + static_cast<size_t>(fi) * vocab, tmp.data(), static_cast<size_t>(vocab) * sizeof(float));
                    ++fi;
                } else {
                    cand_out.finite[static_cast<size_t>(wi)] = ink2::finite_logits(tmp.data(), vocab) ? 1 : 0;
                    ink2::ink_top_k_ids(tmp.data(), vocab, kc, top_ids);
                    for (int j = 0; j < kc; ++j) {
                        cand_out.idx[static_cast<size_t>(wi) * kInkCandidates + j] = top_ids[static_cast<size_t>(j)];
                        cand_out.val[static_cast<size_t>(wi) * kInkCandidates + j] = tmp[static_cast<size_t>(top_ids[static_cast<size_t>(j)])];
                    }
                }
                ++wi;
            }
        }
        check(fi == n_full, "packed full row count matches n_full");
        total_wanted_rows += wi;
        total_full_rows_copied += fi;
        total_cand_rows_extracted += (wi - fi);
        step_wanted.push_back(wi);
        step_full.push_back(fi);
        step_cand.push_back(wi - fi);
        return true;
    }
};

void test_step_batch_and_default_fallback() {
    ink2::StepBatch b;
    b.push(0, 0, 10, true, -1, false);
    b.push(1, 0, 11, true, -1, true);
    b.push(2, 0, 12, false, -1, true);  // want_logits == false -> must not count as full
    b.push(3, 0, 13, true);             // default full_logits == false
    check(b.count_logits() == 3, "StepBatch count_logits == 3");
    check(b.count_full_logits() == 1, "StepBatch count_full_logits == 1");
    check(!b.row_wants_full_logits(0), "row 0 candidate-eligible");
    check(b.row_wants_full_logits(1), "row 1 wants full logits");
    check(!b.row_wants_full_logits(2), "row 2 not wanted");
    check(!b.row_wants_full_logits(3), "row 3 default candidate-eligible");

    // Legacy batch with empty want_full_logits
    ink2::StepBatch legacy;
    legacy.n_tokens = 2;
    legacy.slot_ids = {0, 1};
    legacy.pos = {0, 0};
    legacy.token_ids = {5, 6};
    legacy.img_embed_idx = {-1, -1};
    legacy.want_logits = {1, 1};
    check(legacy.count_full_logits() == 0, "legacy empty want_full_logits -> 0 full");

    // Non-mixed backend fallback: n_full == 0 -> forward_batch_cand; n_full > 0 -> forward_batch
    ink2::InkModelFile mf;
    mf.m.c.vocab_unpadded = 256;
    ink2::BackendOpts bopts;
    bopts.parallel = 4;
    std::string err;

    MockSelectiveBackend fb;
    fb.enable_cand = true;
    fb.enable_mixed = false;
    fb.init(mf, bopts, err);

    ink2::CandRows cand;
    bool all_full = true;
    check(fb.forward_batch_mixed(legacy, cand, nullptr, all_full, err), "default fallback n_full==0 succeeds");
    check(!all_full, "default fallback n_full==0 sets all_full=false");
    check(fb.cand_calls == 1 && fb.full_calls == 0, "default fallback n_full==0 delegates to forward_batch_cand");

    std::vector<float> full_buf(static_cast<size_t>(b.count_logits()) * 256);
    check(fb.forward_batch_mixed(b, cand, full_buf.data(), all_full, err), "default fallback n_full>0 succeeds");
    check(all_full, "default fallback n_full>0 sets all_full=true");
    check(fb.full_calls == 1, "default fallback n_full>0 delegates to forward_batch");
}

// Direct parity test simulating run_serve_loop's exact per-row routing across B slots
void test_mixed_batch_parity(int B, int n_penalized, int steps, int nonfinite_slot = -1, int nonfinite_step = -1) {
    const int V = 512;
    ink2::InkModelFile mf;
    mf.m.c.vocab_unpadded = V;
    ink2::BackendOpts bopts;
    bopts.parallel = B;
    std::string err;

    MockSelectiveBackend be_mixed;
    be_mixed.enable_cand = true;
    be_mixed.enable_mixed = true;
    be_mixed.nonfinite_slot = nonfinite_slot;
    be_mixed.nonfinite_pos = nonfinite_step;
    be_mixed.init(mf, bopts, err);

    MockSelectiveBackend be_full;
    be_full.enable_cand = false;
    be_full.enable_mixed = false;
    be_full.nonfinite_slot = nonfinite_slot;
    be_full.nonfinite_pos = nonfinite_step;
    be_full.init(mf, bopts, err);

    struct SlotState {
        ink2::SampleOpts s;
        std::mt19937_64 rng;
        std::vector<int32_t> hist;
        int32_t next_tok = 1;
        bool alive = true;
    };
    std::vector<SlotState> sm(B), sf(B);
    for (int s = 0; s < B; ++s) {
        ink2::SampleOpts opt;
        if (s < n_penalized) {
            // Penalized slot (mix of greedy+penalties and sampled+penalties)
            opt.temperature = (s % 2 == 0) ? 0.8f : 0.0f;
            opt.top_k = 64;
            opt.top_p = 0.9f;
            opt.min_p = 0.05f;
            opt.rep = 1.15f;
            opt.freq = 0.08f;
            opt.pres = 0.05f;
            opt.last_n = 32;
        } else if (s % 3 == 0) {
            // Greedy unpenalized
            opt.temperature = 0.0f;
        } else {
            // Sampled unpenalized
            opt.temperature = 0.7f + 0.1f * static_cast<float>(s % 4);
            opt.top_k = (s % 2 == 0) ? 40 : 128;
            opt.top_p = 0.92f;
            opt.min_p = 0.04f;
        }
        sm[s].s = opt;
        sf[s].s = opt;
        sm[s].rng.seed(10000ull + static_cast<uint64_t>(s) * 1337ull);
        sf[s].rng.seed(10000ull + static_cast<uint64_t>(s) * 1337ull);
        sm[s].next_tok = 1 + (s % 29);
        sf[s].next_tok = 1 + (s % 29);
    }

    for (int step = 0; step < steps; ++step) {
        ink2::StepBatch bm, bf;
        std::vector<int> active_slots;
        for (int s = 0; s < B; ++s) {
            check(sm[s].alive == sf[s].alive, "alive state matches");
            if (!sm[s].alive) continue;
            bm.push(s, step, sm[s].next_tok, true, -1, sm[s].s.penalties());
            bf.push(s, step, sf[s].next_tok, true, -1, sf[s].s.penalties());
            active_slots.push_back(s);
        }
        const int n_want = bm.count_logits();
        const int n_full = bm.count_full_logits();
        const int n_cand = n_want - n_full;

        // Mixed path (mirrors ink_serve.h)
        ink2::CandRows cand;
        std::vector<float> mixed_full_buf(static_cast<size_t>(std::max(1, n_full)) * V);
        bool all_full = false;
        check(be_mixed.forward_batch_mixed(bm, cand, n_full > 0 ? mixed_full_buf.data() : nullptr, all_full, err), "mixed forward succeeds");
        check(!all_full || n_cand == 0, "mixed path must not fall back to all_full when n_cand > 0");

        // Full reference path
        std::vector<float> ref_buf(static_cast<size_t>(std::max(1, n_want)) * V);
        check(be_full.forward_batch(bf, ref_buf.data(), nullptr, err), "full reference forward succeeds");

        int full_idx = 0;
        for (int wi = 0; wi < n_want; ++wi) {
            const int s = active_slots[static_cast<size_t>(wi)];
            const bool row_full = all_full || sm[s].s.penalties();
            float* lg_m = row_full ? (mixed_full_buf.data() + static_cast<size_t>(all_full ? wi : full_idx++) * V) : nullptr;
            float* lg_f = ref_buf.data() + static_cast<size_t>(wi) * V;

            const bool fin_m = !row_full ? (cand.finite[static_cast<size_t>(wi)] != 0) : ink2::finite_logits(lg_m, V);
            const bool fin_f = ink2::finite_logits(lg_f, V);
            check(fin_m == fin_f, "finite check matches between mixed and full paths");
            if (!fin_m) {
                sm[s].alive = false;
                sf[s].alive = false;
                continue;
            }
            const int32_t tok_m = !row_full
                ? ink2::sample_candidates(cand.val.data() + static_cast<size_t>(wi) * ink2::InkBackend::kInkCandidates,
                                          cand.idx.data() + static_cast<size_t>(wi) * ink2::InkBackend::kInkCandidates, V, sm[s].s, sm[s].rng)
                : ink2::sample_logits(lg_m, V, sm[s].s, sm[s].hist, sm[s].rng);
            const int32_t tok_f = ink2::sample_logits(lg_f, V, sf[s].s, sf[s].hist, sf[s].rng);
            if (tok_m != tok_f) {
                std::fprintf(stderr, "TOKEN MISMATCH B=%d n_pen=%d step=%d slot=%d got=%d want=%d\n", B, n_penalized, step, s, tok_m, tok_f);
                ++g_fail;
            }
            sm[s].hist.push_back(tok_m);
            sf[s].hist.push_back(tok_f);
            sm[s].next_tok = tok_m;
            sf[s].next_tok = tok_f;
        }
    }

    // Assert exact packed D2H row counts (fails if code reverts to copying all B rows)
    if (nonfinite_slot < 0) {
        const int expected_full = n_penalized * steps;
        const int expected_cand = (B - n_penalized) * steps;
        check(be_mixed.total_full_rows_copied == expected_full, "exact packed full row count n_full");
        check(be_mixed.total_cand_rows_extracted == expected_cand, "exact candidate row count n_cand");
        check(be_mixed.total_full_rows_copied < B * steps, "must not copy all B full rows in mixed batch");
    }
}

// End-to-end test driving the real ink2::run_serve_loop with BGEN commands on a mixed batch
void test_run_serve_loop_mixed_end_to_end() {
    const int V = 256;
    const int P = 8;
    const int gen_tokens = 12;

    auto run_loop = [&](bool enable_mixed, std::map<int, std::vector<int>>& out_tokens, int& out_full_rows, int& out_cand_rows, bool& out_sampled_flag) {
        ink2::InkModelFile mf;
        mf.m.c.vocab_unpadded = V;
        mf.m.c.eos_token_id = V - 1;
        mf.m.c.eot_token_id = V - 1;

        ink2::ServeConfig cfg;
        cfg.bopts.parallel = P;
        cfg.bopts.chunk = 64;
        cfg.bopts.max_ctx = 1024;
        cfg.draft_mode = "off";
        cfg.anti_loop = false;

        // Build BGEN commands for 8 slots:
        //   slot 0: penalized + sampled
        //   slot 1: penalized + greedy
        //   slots 2, 4, 6: greedy unpenalized
        //   slots 3, 5, 7: sampled unpenalized
        std::ostringstream cmd;
        cmd << "BGEN 0 " << gen_tokens << " temperature=0.8 top_k=40 top_p=0.9 penalty_repeat=1.2 penalty_freq=0.1 seed=101 1,2,3,4\n";
        cmd << "BGEN 1 " << gen_tokens << " temperature=0.0 penalty_present=0.2 seed=102 2,3,4,5\n";
        for (int s = 2; s < P; ++s) {
            if (s % 2 == 0) {
                cmd << "BGEN " << s << " " << gen_tokens << " temperature=0.0 seed=" << (100 + s) << " " << (s + 1) << "," << (s + 2) << "," << (s + 3) << "," << (s + 4) << "\n";
            } else {
                cmd << "BGEN " << s << " " << gen_tokens << " temperature=0.7 top_k=64 top_p=0.9 min_p=0.05 seed=" << (100 + s) << " " << (s + 1) << "," << (s + 2) << "," << (s + 3) << "," << (s + 4) << "\n";
            }
        }

        std::istringstream iss(cmd.str());
        std::cin.clear();
        std::streambuf* old_cin = std::cin.rdbuf(iss.rdbuf());

        // Capture stdout into a temporary file so we can parse emitted tokens per slot
        FILE* tmp = std::tmpfile();
        check(tmp != nullptr, "tmpfile for stdout capture");
        std::fflush(stdout);
        int saved_stdout = -1;
#if !defined(_WIN32)
        saved_stdout = dup(fileno(stdout));
        dup2(fileno(tmp), fileno(stdout));
#endif

        MockSelectiveBackend be;
        be.enable_cand = enable_mixed;
        be.enable_mixed = enable_mixed;
        std::string init_err;
        check(be.init(mf, cfg.bopts, init_err), "mock backend init");
        const int rc = ink2::run_serve_loop(cfg, mf, be);

        std::fflush(stdout);
#if !defined(_WIN32)
        if (saved_stdout >= 0) {
            dup2(saved_stdout, fileno(stdout));
            close(saved_stdout);
        }
#endif
        std::cin.rdbuf(old_cin);
        std::cin.clear();
        check(rc == 0, "run_serve_loop returned 0");

        out_full_rows = be.total_full_rows_copied;
        out_cand_rows = be.total_cand_rows_extracted;
        out_sampled_flag = be.saw_sampled_rows_flag;

        // Parse T / BT / BADM lines from captured output
        if (tmp) {
            std::rewind(tmp);
            char buf[512];
            int last_admit_tok = -1;
            while (std::fgets(buf, sizeof(buf), tmp)) {
                int slot = -1, tok = -1, cont = 0;
                if (std::sscanf(buf, "T %d", &tok) == 1) {
                    last_admit_tok = tok;
                } else if (std::sscanf(buf, "BADM %d %d", &slot, &cont) == 2) {
                    out_tokens[slot].push_back(last_admit_tok);
                } else if (std::sscanf(buf, "BT %d %d", &slot, &tok) == 2) {
                    out_tokens[slot].push_back(tok);
                }
            }
            std::fclose(tmp);
        }
    };

    std::map<int, std::vector<int>> toks_mixed, toks_full;
    int full_rows_mixed = 0, cand_rows_mixed = 0;
    int full_rows_ref = 0, cand_rows_ref = 0;
    bool sampled_flag_mixed = false, sampled_flag_ref = false;

    run_loop(true, toks_mixed, full_rows_mixed, cand_rows_mixed, sampled_flag_mixed);
    run_loop(false, toks_full, full_rows_ref, cand_rows_ref, sampled_flag_ref);

    // Verify exact packed full-row count in real run_serve_loop:
    // 2 penalized slots * gen_tokens == 24 full rows; 6 unpenalized slots * gen_tokens == 72 candidate rows.
    check(full_rows_mixed == 2 * gen_tokens, "run_serve_loop mixed: exact n_full == 2 * gen_tokens");
    check(cand_rows_mixed == 6 * gen_tokens, "run_serve_loop mixed: exact n_cand == 6 * gen_tokens");
    check(full_rows_ref == P * gen_tokens, "run_serve_loop full ref: n_full == P * gen_tokens");
    check(sampled_flag_mixed, "run_serve_loop preserves batch.sampled_rows for HIP R9700");

#if !defined(_WIN32)
    check(static_cast<int>(toks_mixed.size()) == P, "all P slots produced tokens");
    for (int s = 0; s < P; ++s) {
        check(static_cast<int>(toks_mixed[s].size()) == gen_tokens, "slot generated exact gen_tokens");
        if (toks_mixed[s] != toks_full[s]) {
            std::fprintf(stderr, "RUN_SERVE_LOOP TOKEN MISMATCH on slot %d\n", s);
            ++g_fail;
        }
    }
#endif
}

}  // namespace

int main() {
    test_step_batch_and_default_fallback();

    // Mixed batch parity across B = 16, 32, 64 with 1 penalized slot and 25% penalized slots
    for (int B : {16, 32, 64}) {
        test_mixed_batch_parity(B, 1, 16);
        test_mixed_batch_parity(B, B / 4, 16);
    }

    // Non-finite detection parity for both a candidate slot (slot 5) and a penalized slot (slot 0)
    test_mixed_batch_parity(16, 2, 10, 5, 4);
    test_mixed_batch_parity(16, 2, 10, 0, 4);

    // End-to-end real ink2::run_serve_loop test
    test_run_serve_loop_mixed_end_to_end();

    std::printf("ink_mixed_logits_test: %s (%d failures)\n", g_fail == 0 ? "OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
