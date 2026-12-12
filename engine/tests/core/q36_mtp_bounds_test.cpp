// Host-only unit tests for Qwen3.6 MTP draft-count clamping near ctx, kVerify and the hybrid rebalance positions,
// warmup/CLI/Serve context-room guards, flush_mtp fix-row clamping, which Serve fallbacks flush the MTP cache, and the
// pinned-staging reuse of a zero-draft speculative step (a deferred-copy model of the stream; no GPU).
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
using strata::qwen35::mtp_fallback_flushes;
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
    bool staged = true;   // false: the merged guard returned before the first staging
    Call mtp;             // the first MTP call (the fix rows, then x)
    Call verify;          // the verify window [x, d1 .. dD]
};

// The pinned-staging order of Engine::spec_step (src/qwen35/q36_engine.cu): the first MTP call stages its tokens in
// hpin[16..] and its position in hpin[1]; the verify window restages the same words.  `drain` applies the engine's
// zero-draft synchronize (mtp_verify_staging_needs_drain); false is the order before the fix.  `guard` models the
// merged early return before the clamps and the staging (pos >= ctx).
StepLog spec_step_model(int32_t x_tok, const std::vector<int32_t>& fix, int D, int64_t pos, int64_t ctx, bool hybrid,
                        bool drain, bool guard = false) {
    constexpr int kVerify = 8, kRebalanceEvery = 32;
    int32_t hpin[64] = {};
    int32_t tok_m[kVerify] = {}, pos0_m = 0, pick_m = 0, tok[kVerify] = {}, pos0 = 0;
    DeferredStream st;
    StepLog log;
    if (guard && pos >= ctx) {   // the #46 repick parameter does not change this: nothing runs at or past ctx
        log.D = 0;
        log.staged = false;
        return log;
    }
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

    // The merged spec_step's #32 guard runs beside #46's repick parameter: at pos >= ctx it returns 0 before the clamps,
    // the staging and any host verification, so no MTP row or verify window is written at or past ctx.
    {
        for (int64_t pos : {256, 300}) {
            const StepLog guarded = spec_step_model(13, {11, 12}, 3, pos, 256, false, true, true);
            check(guarded.D == 0 && !guarded.staged, "merged guard: at or past ctx the step returns 0 before staging");
            check(guarded.mtp.pos0 == -1 && guarded.verify.pos0 == -1,
                  "merged guard: no MTP row and no verify window at or past ctx");
        }
        const StepLog merged = spec_step_model(13, {11, 12}, 3, 255, 256, false, true, true);
        check(merged.D == 0 && merged.staged && merged.mtp.pos0 == 253 && same(merged.mtp.toks, {11, 12, 13}),
              "merged guard: inside ctx the clamped zero-draft step still replays the fix rows");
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

    // ---- fallback flush: the MTP cells below the decode position survive a single-token fallback ----------------
    // Engine::flush_mtp replays the pending fix rows (the drafts the last window accepted) and the fallback token
    // before E.process overwrites hmain / hlast; Engine::spec_step writes the same rows and then its drafts.  A model of
    // those write ranges (not of the stream: the staging order is above) keeps the invariant a later draft reads: every
    // MTP cell below the position the decode stands at holds the token the conversation has there.  A hole does not
    // change the text (the window verifies every draft), but nothing repairs it later: the drafts after it stay worse.
    // The Serve solo loop flushes on the fallbacks of a request that drafts (mtp_fallback_flushes): the turn that waits
    // beside batch slots and the one near ctx.  A request that never drafts (sampled, no STRATA_Q36_MTP_SAMPLED) does
    // not flush, as the release did: no synchronize and no MTP forward on each of its tokens.
    struct MtpKv {
        std::vector<int32_t> want;   // the token of each cell
        std::vector<int32_t> cell;   // the token whose MTP cell was last written there (-1: never written)
        explicit MtpKv(int n) : want((size_t) n), cell((size_t) n, -1) {
            for (int i = 0; i < n; ++i) want[(size_t) i] = 1000 + i;
        }
        void write(int64_t p, int32_t t) {
            if (p >= 0 && p < (int64_t) cell.size()) cell[(size_t) p] = t;
        }
        bool holds(int64_t pos) const { return holds(0, pos); }   // every cell below pos holds its token
        bool holds(int64_t lo, int64_t hi) const {                  // every cell of [lo, hi) holds its token
            for (int64_t p = lo; p < hi && p < (int64_t) cell.size(); ++p)
                if (p >= 0 && cell[(size_t) p] != want[(size_t) p]) return false;
            return true;
        }
        bool untouched(int64_t lo, int64_t hi) const {              // no MTP cell of [lo, hi) was written
            for (int64_t p = lo; p < hi && p < (int64_t) cell.size(); ++p)
                if (p >= 0 && cell[(size_t) p] != -1) return false;
            return true;
        }
    };

    // One Engine::spec_step: the first MTP call writes the rows [pos - fix.size(), pos] (the pending fix rows, then x),
    // one chained call follows per later draft at pos + 1 .. pos + D - 1, `accept` drafts pass the window and the
    // position moves by accept + 1.  A rejected proposal is a token the conversation does not have at that cell.
    auto kv_spec = [](MtpKv& kv, int64_t pos, int D, const std::vector<int32_t>& fix, int accept,
                      const std::vector<int32_t>* proposals = nullptr) -> int64_t {
        const int64_t ctx = (int64_t) kv.want.size();
        D = strata::qwen35::clamp_mtp_drafts(D, pos, ctx, 8);
        if (pos >= ctx) return pos;
        const int64_t n = (int64_t) fix.size();
        for (int64_t i = 0; i < n; ++i) kv.write(pos - n + i, fix[(size_t) i]);
        kv.write(pos, kv.want[(size_t) pos]);
        for (int d = 1; d < D; ++d) {
            const int32_t t = proposals != nullptr ? (*proposals)[(size_t) (d - 1)] : kv.want[(size_t) (pos + d)];
            kv.write(pos + d, t);
        }
        if (accept < 0) accept = 0;
        if (accept > D) accept = D;
        return pos + accept + 1;
    };
    // Engine::flush_mtp: nothing when the block is not loaded, drafts are off or the position is outside the cache;
    // else the pending fix rows (clamped to pos) and the fallback token x at pos, seeded by hmain rows 0 .. n - 1, hlast.
    auto kv_flush = [](MtpKv& kv, int64_t pos, int32_t x, const std::vector<int32_t>& fix, bool has_mtp = true,
                       int mtp_d = 3) {
        if (!has_mtp || mtp_d <= 0 || pos >= (int64_t) kv.want.size()) return;
        const int64_t n = strata::qwen35::mtp_flush_fix_count(fix.size(), pos);
        for (int64_t i = 0; i < n; ++i) kv.write(pos - n + i, fix[(size_t) i]);
        kv.write(pos, x);
    };
    // One single-token fallback of the Serve solo loop: the guarded flush, then E.process moves the position by one.
    auto kv_fallback = [&](MtpKv& kv, int64_t pos, const std::vector<int32_t>& fix, bool spec, bool has_mtp = true,
                           int mtp_d = 3) -> int64_t {
        if (mtp_fallback_flushes(spec, has_mtp, mtp_d)) kv_flush(kv, pos, kv.want[(size_t) pos], fix, has_mtp, mtp_d);
        return pos + 1;
    };
    // The fix of the step after kv_spec(.., accept): the accepted drafts, oldest first (positions pos - accept .. pos - 1).
    auto kv_fix = [](const MtpKv& kv, int64_t pos, int accept) {
        std::vector<int32_t> f;
        for (int i = accept; i >= 1; --i) f.push_back(kv.want[(size_t) (pos - i)]);
        return f;
    };
    // A prompt of six cells: process's MTP call writes every prompt cell before the first decode step.
    auto kv_prompt = [](MtpKv& kv, int64_t n) {
        for (int64_t p = 0; p < n; ++p) kv.write(p, kv.want[(size_t) p]);
    };

    // A speculative stretch, then a fallback: its fix replay fills the cell a full acceptance leaves pending.
    {
        MtpKv kv(24);
        kv_prompt(kv, 6);
        int64_t pos = 6;
        pos = kv_spec(kv, pos, 3, {}, 2);                       // cell 6, drafts 7 and 8; accepts 2
        check(pos == 9 && kv.holds(pos), "spec: every cell below the new position is written");
        pos = kv_spec(kv, pos, 3, kv_fix(kv, pos, 2), 3);       // redo 7, 8 and x 9; drafts 10 and 11; accepts 3
        check(pos == 13, "spec: a full acceptance moves by D + 1");
        check(!kv.holds(pos) && kv.holds(pos - 1),
              "spec: a full acceptance leaves the last accepted cell for the next replay");
        kv_flush(kv, pos, kv.want[(size_t) pos], kv_fix(kv, pos, 3));   // the fallback: redo 10 .. 12 and x 13
        ++pos;
        check(pos == 14 && kv.holds(pos), "fallback: the fix replay fills the pending cell and x");
        kv_flush(kv, pos, kv.want[(size_t) pos], {});
        ++pos;
        check(kv.holds(pos), "fallback: with no pending fix only x is written");
    }

    // Which fallbacks flush: only a request that drafts, with the block loaded and drafts on.
    check(mtp_fallback_flushes(true, true, 3), "guard: a drafting request flushes its fallbacks");
    check(!mtp_fallback_flushes(false, true, 3), "guard: a request that never drafts (sampled, default) does not flush");
    check(!mtp_fallback_flushes(true, false, 3), "guard: no MTP block, no flush");
    check(!mtp_fallback_flushes(true, true, 0), "guard: --mtp 0, no flush");
    check(!mtp_fallback_flushes(false, false, 0), "guard: nothing on, no flush");

    // A sampled turn without STRATA_Q36_MTP_SAMPLED: spec is off, every token is a fallback, and none of them flushes
    // (the default path the release took).  The prompt's MTP cells stay as process wrote them; the reply's cells stay
    // unwritten.  A later drafting turn that resumes the session writes its own cells contiguously from where it starts;
    // its drafts also read the reply's unwritten cells, which can lower its acceptance but not change its text (the main
    // model verifies every draft).
    {
        MtpKv kv(24);
        kv_prompt(kv, 6);
        int64_t pos = 6;
        for (int i = 0; i < 5; ++i) pos = kv_fallback(kv, pos, {}, false);
        check(pos == 11 && kv.holds(6), "sampled turn: the prompt's MTP cells are untouched");
        check(kv.untouched(6, 11), "sampled turn: no fallback token writes an MTP cell (no flush, no synchronize)");
        for (int64_t p = 11; p < 13; ++p) kv.write(p, kv.want[(size_t) p]);   // the next turn's prompt chunk (process)
        const int64_t start = 13;
        int64_t next = kv_spec(kv, start, 3, {}, 2);        // the greedy turn drafts
        next = kv_spec(kv, next, 3, kv_fix(kv, next, 2), 1);
        next = kv_fallback(kv, next, kv_fix(kv, next, 1), true);   // and falls back near the end of its stretch
        check(kv.holds(11, next), "later drafting turn: its own cells are contiguous from its prompt on");
        check(kv.untouched(6, 11), "later drafting turn: the sampled reply's cells are still unwritten (drafts only)");
    }

    // With STRATA_Q36_MTP_SAMPLED=1 the sampled request drafts (spec on): its fallbacks flush like a greedy one's.
    {
        MtpKv kv(24);
        kv_prompt(kv, 6);
        int64_t pos = kv_spec(kv, 6, 3, {}, 3);             // accepts 3 -> 10, the last accepted cell pending
        pos = kv_fallback(kv, pos, kv_fix(kv, pos, 3), true);
        check(pos == 11 && kv.holds(pos), "sampled with drafts: the fallback flush keeps the cache contiguous");
    }

    // Solo beside batch slots: while a slot decodes the solo turn falls back on every token (n_active > 0); when it is
    // alone again the same request takes speculative steps, so those fallback tokens must have left the cache contiguous.
    // (n_active only falls inside one request, so the fix is empty on these fallbacks and hlast is the session's own.)
    {
        MtpKv kv(24);
        kv_prompt(kv, 6);
        int64_t pos = 6;
        for (int i = 0; i < 3; ++i) pos = kv_fallback(kv, pos, {}, true);
        const int64_t next = kv_spec(kv, pos, 3, {}, 2);   // the slots finish: the solo turn drafts again
        check(kv.holds(next), "solo beside batch slots: the drafts after the slots finish read a clean cache");
    }

    // The same wait in a request that never drafts: nothing to keep contiguous, nothing written.
    {
        MtpKv kv(24);
        kv_prompt(kv, 6);
        int64_t pos = 6;
        for (int i = 0; i < 3; ++i) pos = kv_fallback(kv, pos, {}, false);
        check(pos == 9 && kv.untouched(6, 9), "non-drafting request beside batch slots: no MTP write per token");
    }

    // Near ctx: the draft count clamps to the room, the last fallback writes the last cell, and a flush at pos == ctx,
    // with no MTP block or with no drafts, writes nothing.
    {
        MtpKv kv(16);
        kv_prompt(kv, 8);
        int64_t pos = 8;
        pos = kv_spec(kv, pos, 7, {}, 6);   // room 7: D stays 7, accepts 6 -> 15
        check(pos == 15 && kv.holds(pos), "near ctx: the verified window still leaves no hole below its position");
        kv_flush(kv, pos, kv.want[(size_t) pos], {});   // the last fallback: x at 15
        ++pos;
        check(pos == 16 && kv.holds(pos), "near ctx: the last fallback writes the last cell");
        kv_flush(kv, 16, 777, {});                      // at ctx: no write
        kv_flush(kv, 3, 777, {}, false, 3);             // no MTP block: no write
        kv_flush(kv, 3, 777, {}, true, 0);              // no drafts: no write
        check(kv.holds(16), "flush: outside the cache, without the block or without drafts, nothing moves");
    }

    // The hole the flush prevents: after a full acceptance the fallback token (and the pending last accepted cell) are
    // below the new position; skipping the flush and processing the token leaves them out of the MTP cache for good.
    {
        MtpKv kv(24);
        kv_prompt(kv, 6);
        int64_t pos = kv_spec(kv, 6, 3, {}, 3);            // accepts 3 -> 10, cell 9 pending for the next replay
        const std::vector<int32_t> fix = kv_fix(kv, pos, 3);
        MtpKv skipped = kv;                                // the same cache, without the fallback flush
        int64_t skip_pos = pos;
        ++skip_pos;                                        // E.process at 10 (no flush)
        check(!skipped.holds(skip_pos), "skipping the fallback flush leaves a hole below the new position");
        kv_flush(kv, pos, kv.want[(size_t) pos], fix);     // the flush the fallback makes: redo 7 .. 9 and x 10
        ++pos;
        check(kv.holds(pos), "the fallback flush fills exactly that hole");
    }

    if (g_fails == 0) std::printf("q36_mtp_bounds_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
