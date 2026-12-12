// q36_kv_ring_test: strata-q36 --kv-resident ring bookkeeping (strata/qwen35/memory_policy.hpp), CPU only.
//
// A model of one session's KV for one attention layer: the VRAM ring (cell c in slot c % R), the host mirror, and the
// value every cell must hold.  Each pass follows q36_engine.cu's order - plan the write (kv_plan_write, twice: the
// caller's plan and forward()'s own), copy the planned flush out of the ring, write the cells, mirror them when the pass
// streams (or is a prompt chunk), then every row reads cells [0, its cell]: below the eviction boundary from the host
// (whole tiles in a prompt chunk, 256-cell chunks in a decode pass), above it from the ring.  Every read is checked
// against the value last written to that cell.
//
// The cases are the review findings on PR #30: a chunk wider than the window (1), a watermark that skipped an unmirrored
// decode cell (2), MTP rows at 255 / 256 with a window of 256 (3), and rollbacks after verify windows, a copy of the
// session, and a random mix of all of them.
#include "strata/qwen35/memory_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::qwen35::KvRingState;
using strata::qwen35::KvWritePlan;

int fails = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        if (fails < 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++fails;
    }
}

constexpr int kGemmT = 8;   // q36_engine.cu: a pass of more rows is a prompt chunk (tiled GEMM path)

struct Slot {
    int64_t cell = -1;
    uint64_t val = 0;
};

struct Layer {
    int R = 0, tile = 0;
    std::vector<Slot> ring;
    std::vector<uint64_t> host, truth;   // truth 0: never written (garbage in every mode: not checked)
    KvRingState st;
    Layer(int r, int ctx, int t) : R(r), tile(t), ring((size_t) r), host((size_t) ctx, 0), truth((size_t) ctx, 0) {}
};

struct Sim {
    int ctx;
    uint64_t next = 1;
    std::string tag;
    explicit Sim(int c, std::string t) : ctx(c), tag(std::move(t)) {}

    /// One pass writing `cells` (ascending) of layer `L`; `rows` the cells of the rows that read (each reads [0, q]).
    /// prompt: a non-rows pass of more than kGemmT rows (mirrored always, tiled reads); rows_mode: per-row cells.
    /// Returns the pass's stream decision.
    bool pass(Layer& L, const std::vector<int64_t>& cells, const std::vector<int64_t>& rows, bool rows_mode) {
        const int64_t lo = cells.front(), hi = cells.back();
        const int T = (int) cells.size();
        const bool prompt = !rows_mode && T > kGemmT;
        // the caller's plan, then forward()'s own (must be a no-op)
        KvWritePlan w = strata::qwen35::kv_plan_write(L.st, lo, hi, L.R);
        const KvRingState after_first = L.st;
        const KvWritePlan w2 = strata::qwen35::kv_plan_write(L.st, lo, hi, L.R);
        check(L.st.synced == after_first.synced && L.st.hw == after_first.hw && w2.flush_hi <= w2.flush_lo &&
                  w2.stream == w.stream,
              tag + ": a second plan of the same pass changes nothing");
        check(!w.collide, tag + ": pass wider than the window");
        check(!w.lost, tag + ": live cell lost before it reached the host");
        for (int64_t c = w.flush_lo; c < w.flush_hi; ++c) {
            const Slot& s = L.ring[(size_t) (c % L.R)];
            if (L.truth[(size_t) c] != 0)
                check(s.cell == c && s.val == L.truth[(size_t) c],
                      tag + ": flush copies cell " + std::to_string(c) + " but its slot holds cell " + std::to_string(s.cell));
            L.host[(size_t) c] = s.val;
        }
        for (int64_t c : cells) {
            const uint64_t v = next++;
            L.ring[(size_t) (c % L.R)] = {c, v};
            L.truth[(size_t) c] = v;
        }
        const bool streams = L.st.hw + 1 > L.R;   // kv_layer_streams
        check(streams == w.stream, tag + ": plan and layer agree on streaming");
        if (!rows_mode) {
            if (streams || prompt) {
                for (int64_t c : cells) L.host[(size_t) c] = L.ring[(size_t) (c % L.R)].val;
                strata::qwen35::kv_note_mirrored(L.st, lo, hi);
            }
        } else if (streams) {
            for (int64_t c : cells) {
                L.host[(size_t) c] = L.ring[(size_t) (c % L.R)].val;
                strata::qwen35::kv_note_mirrored(L.st, c, c);
            }
        }
        const int64_t cold_end = streams ? strata::qwen35::kv_ring_cold_end(L.st, L.R) : 0;
        for (int64_t q : rows) {
            for (int64_t j = 0; j <= q; ++j) {
                const uint64_t want = L.truth[(size_t) j];
                if (want == 0) continue;
                bool from_host;
                if (!streams) from_host = false;
                else if (prompt) from_host = (j / L.tile) * L.tile < cold_end;   // whole tiles from the host
                else from_host = j < cold_end;                                     // 256-cell chunks (cold_end aligned)
                uint64_t got;
                if (from_host) {
                    got = L.host[(size_t) j];
                } else {
                    const Slot& s = L.ring[(size_t) (j % L.R)];
                    got = s.cell == j ? s.val : 0;
                }
                if (got != want) {
                    check(false, tag + ": row " + std::to_string(q) + " reads cell " + std::to_string(j) + " from the " +
                                     (from_host ? "host" : "ring") + " stale (cold_end " + std::to_string(cold_end) + ")");
                    return w.stream;
                }
            }
        }
        return w.stream;
    }
    /// A rollback to p (a verify window's rejected cells, a checkpoint resume, a diverged prompt): cells >= p are dropped
    /// in every layer.  Their slots and host copies keep what they had; a read of a dropped cell that was not written
    /// again is garbage in every mode, so it is not checked.
    static void rollback(std::vector<Layer*> layers, int64_t p) {
        for (Layer* L : layers)
            for (size_t c = (size_t) std::max<int64_t>(0, p); c < L->truth.size(); ++c) L->truth[c] = 0;
    }
    static std::vector<int64_t> span(int64_t lo, int64_t n) {
        std::vector<int64_t> v((size_t) n);
        for (int64_t i = 0; i < n; ++i) v[(size_t) i] = lo + i;
        return v;
    }
    /// Engine::process over n tokens at *pos: one eager decode step, or prompt chunks capped at kv_forward_cap.
    void process(Layer& L, int64_t& pos, int64_t n, int tmax) {
        if (n == 1) {
            pass(L, {pos}, {pos}, false);
            pos += 1;
            return;
        }
        const int step = strata::qwen35::kv_forward_cap(tmax, true, L.R);
        for (int64_t i = 0; i < n; i += step) {
            const int64_t T = std::min<int64_t>(step, n - i);
            const auto c = span(pos, T);
            pass(L, c, c, false);
            pos += T;
        }
    }
};

void test_forward_cap_window_256_chunk_512() {
    using namespace strata::qwen35;
    check(kv_forward_cap(512, true, 256) == 256, "--kv-resident 256 --chunk 512: a pass writes at most 256 cells");
    check(kv_forward_cap(512, false, 256) == 512, "streaming off: the chunk is not capped");
    check(kv_forward_cap(128, true, 4096) == 128, "a chunk below the window is unchanged");
    // the window is aligned down to 256 (plan_kv_resident): --kv-resident 300 caps at 256
    const KvResidentPlan p = plan_kv_resident(4096, 300, 2, 256, 10, KV_INT8);
    check(p.stream_on && p.vram_cells == 256 && kv_forward_cap(512, p.stream_on, p.vram_cells) == 256,
          "--kv-resident 300 is a 256-cell window and caps a 512 chunk at 256");
    // uncapped, the plan reports the collision: cells c and c + 256 of one pass share a slot
    KvRingState s;
    check(kv_plan_write(s, 0, 511, 256).collide, "a 512-cell pass over a 256-cell window is flagged");
    Sim sim(4096, "window 256, chunk 512");
    Layer L(256, 4096, 256);
    int64_t pos = 0;
    sim.process(L, pos, 512, 512);
    for (int i = 0; i < 300; ++i) sim.process(L, pos, 1, 512);
    sim.process(L, pos, 700, 512);
    check(pos == 1512, "window 256: 512 + 300 + 700 cells processed");
}

void test_watermark_skips_no_unmirrored_cell() {
    // --kv-resident 4096: prompt 64, decode 1 (a graph step: not mirrored), prompt 16, prompt 4015, decode 1.  The old
    // watermark jumped to 4096 after the 4015-cell chunk although cell 64 was never copied; the first cold tile of the
    // last step then read cell 64 from a host mirror that never had it.
    Sim sim(8192, "window 4096, chunks 64,1,16,4015,1");
    Layer L(4096, 8192, 4096);
    int64_t pos = 0;
    for (int64_t n : {64, 1, 16, 4015, 1}) sim.process(L, pos, n, 4096);
    check(pos == 4097, "4097 cells processed");
    check(L.st.synced == 4097, "the mirror holds every cell after the first streamed step");
    check(L.host[64] == L.truth[64] && L.truth[64] != 0, "cell 64 (the decode step) reached the host mirror");
    // the old rule, for the record: watermark = pos after any chunk of more than 8 rows, cells copied only by such
    // chunks and by a flush from the watermark; cell 64 is missing from its host copy when the first cold tile is read
    std::vector<bool> copied(4097, false);
    int64_t wm = 0, p = 0;
    for (int64_t n : {64, 1, 16, 4015}) {
        if (n > kGemmT)
            for (int64_t c = p; c < p + n; ++c) copied[(size_t) c] = true;
        p += n;
        if (n > kGemmT) wm = std::max(wm, p);
    }
    for (int64_t c = wm; c < p; ++c) copied[(size_t) c] = true;   // the old flush at the step crossing the window
    check(!copied[64], "the old watermark rule leaves cell 64 out of the host mirror (the reported bug)");
}

void test_mtp_rows_255_256_window_256() {
    // The MTP block's rows at cells 255 and 256 in one pass, window 256: the row at 256 writes slot 0 before the row at
    // 255 reads it.  The eviction boundary comes from the highest cell written (257 -> 256), so the row at 255 reads
    // cells 0 .. 255 from the host; each row still stops at its own cell.
    Sim sim(4096, "MTP rows 255 / 256, window 256");
    Layer L(256, 4096, 256);
    int64_t pos = 0;
    sim.process(L, pos, 255, 512);   // cells 0 .. 254 (a prompt chunk: the MTP block's K / V for each)
    sim.pass(L, {255, 256}, {255, 256}, true);
    check(L.ring[0].cell == 256, "slot 0 holds cell 256 after the pass");
    check(strata::qwen35::kv_cold_end_cells(256, 256) == 0,
          "a boundary from the row at 255 alone (npos 256) would read slot 0 as cell 0: the reported bug");
    check(strata::qwen35::kv_ring_cold_end(L.st, 256) == 256, "the boundary from the highest written cell is 256");
    // and the same in a verify window of the main model (non-rows, T = 2)
    Sim sim2(4096, "verify window 255 / 256, window 256");
    Layer L2(256, 4096, 256);
    int64_t pos2 = 0;
    sim2.process(L2, pos2, 255, 512);
    sim2.pass(L2, {255, 256}, {255, 256}, false);
}

void test_rollback_after_verify_windows() {
    // verify windows write cells past the accepted ones; the session then continues from the accepted position, and
    // later a request rolls back further (a checkpoint resume, a diverged prompt).  The ring's slots past the position
    // keep the dropped cells, so every read must come from the boundary of the highest cell ever written.
    Sim sim(8192, "rollback, window 256");
    Layer L(256, 8192, 256);
    int64_t pos = 0;
    sim.process(L, pos, 300, 512);
    std::mt19937 rng(7);
    for (int i = 0; i < 80; ++i) {   // verify windows of 8, accepting 0 .. 7
        const auto c = Sim::span(pos, 8);
        sim.pass(L, c, c, false);
        pos += 1 + (int64_t) (rng() % 8);
        Sim::rollback({&L}, pos);   // the window's rejected cells
    }
    const int64_t hw = L.st.hw;
    pos = 400;   // rollback below the ring's highest cell, into the cells the window evicted
    Sim::rollback({&L}, pos);
    for (int i = 0; i < 300; ++i) sim.process(L, pos, 1, 512);
    check(L.st.hw >= hw, "the highest written cell never moves down on a rollback");
    pos = 100;   // a rollback far below the window
    Sim::rollback({&L}, pos);
    for (int i = 0; i < 50; ++i) sim.process(L, pos, 1, 512);
    sim.process(L, pos, 600, 512);   // and a prompt after it
    pos = 260;
    Sim::rollback({&L}, pos);
    {
        const auto c = Sim::span(pos, 8);
        sim.pass(L, c, c, true);   // batch rows of one session after the rollback
    }
}

void test_copy_session_after_rollback() {
    Sim sim(8192, "copy after rollback, window 256");
    Layer A(256, 8192, 256);
    int64_t pos = 0;
    sim.process(A, pos, 900, 512);
    pos = 500;
    Sim::rollback({&A}, pos);
    // copy_session: flush [0, a.pos) (kv_plan_flush), copy the ring whole and the host's first a.pos cells
    int64_t lo = 0, hi = 0;
    check(strata::qwen35::kv_plan_flush(A.st, pos, 256, lo, hi), "the flush of a live prefix is possible");
    for (int64_t c = lo; c < hi; ++c) A.host[(size_t) c] = A.ring[(size_t) (c % 256)].val;
    Layer B(256, 8192, 256);
    B.ring = A.ring;
    B.truth = A.truth;
    for (int64_t c = 0; c < pos; ++c) B.host[(size_t) c] = A.host[(size_t) c];
    B.st = A.st;
    B.st.synced = std::min<int64_t>(B.st.synced, pos);
    for (int i = 0; i < 400; ++i) sim.process(B, pos, 1, 512);
}

void test_random_mix() {
    // the main model's layer and the MTP block's layer of one session: prompt chunks (both layers), decode steps (the
    // main layer only), verify windows with random acceptance, MTP fix rows rewriting cells below the position, drafts
    // ahead of it, batch rows, rollbacks.
    for (int R : {256, 512}) {
        for (uint32_t seed = 1; seed <= 6; ++seed) {
            const int ctx = 6144;
            Sim sim(ctx, "random mix R " + std::to_string(R) + " seed " + std::to_string(seed));
            Layer M(R, ctx, R), P(R, ctx, R);
            std::mt19937 rng(seed);
            int64_t pos = 0;
            for (int it = 0; it < 900 && fails == 0; ++it) {
                const int op = (int) (rng() % 100);
                const int64_t room = ctx - 16 - pos;
                if (room <= 8) {
                    pos = (int64_t) (rng() % (uint32_t) (ctx / 2));
                    Sim::rollback({&M, &P}, pos);
                    continue;
                }
                if (op < 10) {   // a prompt: both layers, chunked
                    const int64_t n = std::min<int64_t>(room - 8, 2 + (int64_t) (rng() % (uint32_t) (2 * R)));
                    int64_t pm = pos, pp = pos;
                    sim.process(M, pm, n, 2 * R);
                    sim.process(P, pp, n, 2 * R);
                    pos = pm;
                } else if (op < 45) {   // a decode step (main layer)
                    sim.process(M, pos, 1, 2 * R);
                } else if (op < 75) {   // a speculative step: fix rows + drafts (MTP), verify window (main)
                    const int64_t fix = std::min<int64_t>(pos, (int64_t) (rng() % 4));
                    const int D = 1 + (int) (rng() % 7);
                    // the MTP cells past x's are an earlier step's drafts (its last draft's cell is never written in
                    // the step that drafted it): garbage until this step writes them
                    Sim::rollback({&P}, pos + 1);
                    const auto fc = Sim::span(pos - fix, fix + 1);
                    sim.pass(P, fc, fc, false);
                    for (int d = 1; d < D; ++d) sim.pass(P, {pos + d}, {pos + d}, false);
                    const auto vc = Sim::span(pos, D + 1);
                    sim.pass(M, vc, vc, false);
                    pos += 1 + (int64_t) (rng() % (uint32_t) (D + 1));
                    Sim::rollback({&M, &P}, pos);   // the rejected verify cells and their drafts' MTP cells
                } else if (op < 85) {   // batch rows: main window of 1 .. 2 cells, MTP rows at the same cells
                    const int n = 1 + (int) (rng() % 2);
                    const auto c = Sim::span(pos, n);
                    sim.pass(M, c, c, true);
                    sim.pass(P, c, c, true);
                    pos += n;
                } else {   // a rollback (a diverged prompt, a checkpoint resume, a stopped request)
                    pos = pos > 0 ? (int64_t) (rng() % (uint32_t) pos) : 0;
                    Sim::rollback({&M, &P}, pos);
                }
            }
        }
    }
}

}  // namespace

int main() {
    test_forward_cap_window_256_chunk_512();
    test_watermark_skips_no_unmirrored_cell();
    test_mtp_rows_255_256_window_256();
    test_rollback_after_verify_windows();
    test_copy_session_after_rollback();
    test_random_mix();
    if (fails) {
        std::fprintf(stderr, "q36_kv_ring_test: %d failed\n", fails);
        return 1;
    }
    std::printf("q36_kv_ring_test: ok\n");
    return 0;
}
