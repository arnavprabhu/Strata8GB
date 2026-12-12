// Host-only unit tests for Qwen3.6 MTP draft-count clamping near ctx and kVerify,
// warmup/CLI/Serve context-room guards, and flush_mtp fix-row clamping (no GPU).
#include "strata/qwen35/mtp_bounds.hpp"

#include <cstdio>
#include <cstdlib>

using strata::qwen35::clamp_mtp_drafts;
using strata::qwen35::mtp_flush_fix_count;
using strata::qwen35::mtp_has_room;

namespace {
int g_fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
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

    if (g_fails == 0) std::printf("q36_mtp_bounds_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
