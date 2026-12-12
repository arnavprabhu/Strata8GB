// Host-only unit tests for Qwen3.6 MTP draft-count clamping near ctx, kVerify and the hybrid rebalance positions,
// warmup/CLI/Serve context-room guards, flush_mtp fix-row clamping, and the pinned-staging reuse of a zero-draft
// speculative step (a deferred-copy model of the stream; no GPU).
#include "strata/qwen35/mtp_bounds.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <vector>

using strata::qwen35::clamp_mtp_drafts;
using strata::qwen35::clamp_mtp_drafts_hybrid;
using strata::qwen35::mtp_flush_fix_count;
using strata::qwen35::mtp_has_room;
using strata::qwen35::mtp_verify_staging_needs_drain;

namespace {
int g_fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

// A stream whose work runs only at a synchronize: the worst legal schedule of cudaMemcpyAsync from pinned memory, where
// a copy reads its host source when the stream reaches it, not when it is queued.
struct DeferredStream {
    std::vector<std::function<void()>> q;
    void h2d(int32_t* dst, const int32_t* src, int n) {
        q.push_back([=] { std::memcpy(dst, src, (size_t) n * sizeof(int32_t)); });
    }
    void d2h(int32_t* dst, const int32_t* src, int n) { h2d(dst, src, n); }
    void launch(std::function<void()> f) { q.push_back(std::move(f)); }
    void sync() {
        for (auto& f : q) f();
        q.clear();
    }
};

struct Call {
    int32_t pos0 = -1;
    std::vector<int32_t> toks;
};
struct StepLog {
    int D = -1;
    Call mtp;      // the first MTP call (the fix rows, then x)
    Call verify;   // the verify window [x, d1 .. dD]
};

// The pinned-staging order of Engine::spec_step (src/qwen35/q36_engine.cu): the first MTP call stages its tokens in
// hpin[16..] and its position in hpin[1]; the verify window restages the same words.  `drain` applies the engine's
// zero-draft synchronize (mtp_verify_staging_needs_drain); false is the order before the fix.
StepLog spec_step_model(int32_t x_tok, const std::vector<int32_t>& fix, int D, int64_t pos, int64_t ctx, bool hybrid,
                        bool drain) {
    constexpr int kVerify = 8, kRebalanceEvery = 32;
    int32_t hpin[64] = {};
    int32_t tok_m[kVerify] = {}, pos0_m = 0, pick_m = 0, tok[kVerify] = {}, pos0 = 0;
    DeferredStream st;
    StepLog log;
    D = clamp_mtp_drafts(D, pos, ctx, kVerify);
    if (hybrid) D = clamp_mtp_drafts_hybrid(D, pos, kRebalanceEvery);
    log.D = D;
    const int T0 = (int) fix.size() + 1;
    st.sync();
    for (int i = 0; i < (int) fix.size(); ++i) hpin[16 + i] = fix[(size_t) i];
    hpin[16 + fix.size()] = x_tok;
    hpin[1] = (int32_t) (pos - (int64_t) fix.size());
    st.h2d(tok_m, hpin + 16, T0);
    st.h2d(&pos0_m, hpin + 1, 1);
    st.launch([&, T0] {   // forward_mtp reads its rows from the device copies
        log.mtp.pos0 = pos0_m;
        log.mtp.toks.assign(tok_m, tok_m + T0);
        pick_m = 900 + pos0_m;
    });
    std::vector<int32_t> drafts((size_t) D, 0);
    if (D > 0) {
        st.d2h(hpin + 2, &pick_m, 1);
        st.sync();
        drafts[0] = hpin[2];
    } else if (drain && mtp_verify_staging_needs_drain(D)) {
        st.sync();
    }
    for (int d = 1; d < D; ++d) {
        hpin[0] = drafts[(size_t) d - 1];
        hpin[1] = (int32_t) (pos + d);
        st.h2d(tok_m, hpin, 1);
        st.h2d(&pos0_m, hpin + 1, 1);
        st.launch([&] { pick_m = 900 + pos0_m; });
        st.d2h(hpin + 2, &pick_m, 1);
        st.sync();
        drafts[(size_t) d] = hpin[2];
    }
    const int T = D + 1;
    hpin[16] = x_tok;
    for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
    hpin[1] = (int32_t) pos;
    st.h2d(tok, hpin + 16, T);
    st.h2d(&pos0, hpin + 1, 1);
    st.launch([&, T] {
        log.verify.pos0 = pos0;
        log.verify.toks.assign(tok, tok + T);
    });
    st.sync();
    return log;
}

bool same(const std::vector<int32_t>& a, std::initializer_list<int32_t> b) {
    return a == std::vector<int32_t>(b);
}
}  // namespace

int main() {
    constexpr int kVerify = 8;

    // Normal in-bounds draft count is preserved.
    check(clamp_mtp_drafts(3, 10, 1024, kVerify) == 3, "in-bounds D=3 unchanged");
    check(clamp_mtp_drafts(7, 10, 1024, kVerify) == 7, "in-bounds D=kVerify-1 unchanged");

    // Clamp to kVerify - 1 even when plenty of context remains.
    check(clamp_mtp_drafts(8, 10, 1024, kVerify) == 7, "D=kVerify clamped to kVerify-1");
    check(clamp_mtp_drafts(16, 10, 1024, kVerify) == 7, "D>kVerify clamped to kVerify-1");

    // Clamp to ctx - pos - 1 near context boundary.
    check(clamp_mtp_drafts(4, 95, 100, kVerify) == 4, "exact room pos+D+1==ctx allows D");
    check(clamp_mtp_drafts(4, 96, 100, kVerify) == 3, "room=3 clamps D=4 to 3");
    check(clamp_mtp_drafts(4, 98, 100, kVerify) == 1, "room=1 clamps D=4 to 1");
    check(clamp_mtp_drafts(4, 99, 100, kVerify) == 0, "room=0 (pos==ctx-1) clamps D to 0");

    // pos >= ctx returns 0.
    check(clamp_mtp_drafts(4, 100, 100, kVerify) == 0, "pos==ctx returns 0");
    check(clamp_mtp_drafts(4, 120, 100, kVerify) == 0, "pos>ctx returns 0");

    // Both kVerify and ctx tight simultaneously: smaller limit wins.
    check(clamp_mtp_drafts(12, 97, 100, kVerify) == 2, "tighter ctx room beats kVerify-1");
    check(clamp_mtp_drafts(12, 50, 100, 4) == 3, "tighter kVerify-1 beats ctx room");

    // Degenerate inputs.
    check(clamp_mtp_drafts(0, 10, 100, kVerify) == 0, "D=0 returns 0");
    check(clamp_mtp_drafts(-2, 10, 100, kVerify) == 0, "D<0 returns 0");
    check(clamp_mtp_drafts(3, 10, 100, 1) == 0, "kVerify<=1 returns 0");

    // Warmup / CLI / Serve room check: pos + mtp_d + 1 <= ctx.
    check(mtp_has_room(1, 3, 5), "warmup room exact fit: pos=1, mtp_d=3, ctx=5");
    check(!mtp_has_room(1, 3, 4), "short ctx < mtp_d + 2 skips speculative warmup");
    check(!mtp_has_room(97, 3, 100), "CLI near ctx falls back when pos+mtp_d+1 > ctx");
    check(mtp_has_room(96, 3, 100), "CLI runs spec_step when pos+mtp_d+1 == ctx");
    check(!mtp_has_room(100, 3, 100), "at ctx returns false");
    check(!mtp_has_room(0, 0, 100), "mtp_d==0 returns false");

    // flush_mtp pending fix count clamping.
    check(mtp_flush_fix_count(0, 10) == 0, "empty fix returns 0");
    check(mtp_flush_fix_count(3, 10) == 3, "in-bounds fix preserved");
    check(mtp_flush_fix_count(5, 2) == 2, "fix larger than pos clamped to pos");
    check(mtp_flush_fix_count(3, 0) == 0, "pos==0 clamps fix to 0");

    // Hybrid rebalance clamp (kRebalanceEvery = 32): drafts stop before the next multiple; 0 just before it.
    check(clamp_mtp_drafts_hybrid(3, 64, 32) == 3, "hybrid: far from a rebalance position keeps D");
    check(clamp_mtp_drafts_hybrid(3, 93, 32) == 2, "hybrid: pos 93 leaves 2 drafts before 96");
    check(clamp_mtp_drafts_hybrid(3, 95, 32) == 0, "hybrid: pos % 32 == 31 gives a zero-draft step");
    check(clamp_mtp_drafts_hybrid(0, 10, 32) == 0 && clamp_mtp_drafts_hybrid(-1, 10, 32) == 0, "hybrid: D <= 0 is 0");

    // Only a zero-draft step needs the extra drain; with drafts the first read-back already synchronizes.
    check(mtp_verify_staging_needs_drain(0), "D == 0 drains before restaging");
    for (int d = 1; d < kVerify; ++d) check(!mtp_verify_staging_needs_drain(d), "D > 0 adds no synchronize");

    // Zero drafts at the end of the context (ctx 256, pos 255, two accepted drafts to redo): the MTP replay is
    // [253, 256).  Without the drain the deferred copies read the verify window's staging: [255, 258), past ctx.
    {
        const StepLog bad = spec_step_model(13, {11, 12}, 3, 255, 256, false, false);
        check(bad.D == 0, "ctx 256 pos 255 clamps D to 0");
        check(bad.mtp.pos0 == 255 && bad.mtp.pos0 + (int) bad.mtp.toks.size() == 258,
              "model reproduces the undrained replay [255, 258)");
        const StepLog ok = spec_step_model(13, {11, 12}, 3, 255, 256, false, true);
        check(ok.D == 0, "drained: D == 0");
        check(ok.mtp.pos0 == 253 && same(ok.mtp.toks, {11, 12, 13}), "drained: MTP replays [253, 256) with fix, x");
        check(ok.mtp.pos0 + (int64_t) ok.mtp.toks.size() <= 256, "drained: MTP rows stay inside ctx");
        check(ok.verify.pos0 == 255 && same(ok.verify.toks, {13}), "drained: verify window is [x] at 255");
    }

    // Zero drafts before a hybrid rebalance position (pos 95, three accepted drafts to redo): replay [92, 96).
    {
        const StepLog bad = spec_step_model(40, {41, 42, 43}, 3, 95, 1024, true, false);
        check(bad.D == 0 && bad.mtp.pos0 != 92, "model reproduces the undrained hybrid replay");
        const StepLog ok = spec_step_model(40, {41, 42, 43}, 3, 95, 1024, true, true);
        check(ok.D == 0, "hybrid pos 95: D == 0");
        check(ok.mtp.pos0 == 92 && same(ok.mtp.toks, {41, 42, 43, 40}), "hybrid drained: MTP replays [92, 96)");
        check(ok.verify.pos0 == 95 && same(ok.verify.toks, {40}), "hybrid drained: verify window is [x] at 95");
    }

    // Zero drafts with nothing to redo: the replay is [x] at pos either way, but the drain still runs.
    {
        const StepLog ok = spec_step_model(7, {}, 3, 255, 256, false, true);
        check(ok.D == 0 && ok.mtp.pos0 == 255 && same(ok.mtp.toks, {7}), "no fix: MTP row x at 255");
    }

    // With drafts nothing changes: the first read-back drains the copies before the staging is reused.
    {
        const StepLog ok = spec_step_model(20, {21}, 3, 100, 1024, false, false);
        check(ok.D == 3, "normal step keeps D == 3");
        check(ok.mtp.pos0 == 99 && same(ok.mtp.toks, {21, 20}), "normal step: MTP replays [99, 101)");
        check(ok.verify.pos0 == 100 && ok.verify.toks.size() == 4 && ok.verify.toks[0] == 20,
              "normal step: verify window [x, d1 .. d3] at 100");
        const StepLog near = spec_step_model(20, {21, 22}, 3, 253, 256, true, false);
        check(near.D == 2 && near.mtp.pos0 == 251 && same(near.mtp.toks, {21, 22, 20}),
              "clamped D > 0 near ctx needs no extra drain");
        check(near.verify.pos0 + (int64_t) near.verify.toks.size() <= 256, "clamped verify window inside ctx");
    }

    if (g_fails == 0) std::printf("q36_mtp_bounds_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
