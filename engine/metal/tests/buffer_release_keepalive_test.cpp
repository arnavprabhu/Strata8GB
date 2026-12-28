// metal/tests/buffer_release_keepalive_test.cpp - Context::free() synchronizes with the background keep-alive thread
// and commits pending MTLResidencySet removals before callers munmap() no-copy backing pages, and ~Context() wakes the
// keep-alive thread promptly instead of waiting for a full sleep interval.  Exit 0 = every check passed.
#include "mtl_rt.h"

#include <sys/mman.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

static void run_stress_phase(bool use_residency_set, int iters) {
    const std::string tag = use_residency_set ? "residency=on" : "residency=off";
    setenv("STRATA_METAL_KEEPALIVE_MS", "1", 1);

    mtl::Context cx;
    if (use_residency_set) cx.enable_residency_set();

    // Let last_commit age past the 1 ms keep-alive interval so thread `ka` actively submits command buffers during
    // the wrap/free/munmap loop below.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    const size_t pg = 16384;
    const size_t bytes = 64 * pg;   // 1 MiB page-aligned anonymous mapping
    int mmap_errs = 0;
    int munmap_errs = 0;

    for (int i = 0; i < iters; ++i) {
        void* map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (map == MAP_FAILED) {
            ++mmap_errs;
            continue;
        }
        std::memset(map, (i & 0xff) ^ 0x5a, bytes);

        mtl::Buffer b = (i % 3 == 0)
            ? cx.wrap_ranges(map, {{0, bytes / 2}, {bytes / 2, bytes}})
            : cx.wrap(map, bytes);

        // Vary the hold time across 0..3 ms so Context::free() collides with both sleeping and in-flight keep-alive
        // command buffers.
        const int wait_ms = i % 4;
        if (wait_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));

        cx.free(b);
        if (munmap(map, bytes) != 0) ++munmap_errs;
    }

    check(mmap_errs == 0, tag + ": all mmap() calls succeeded");
    check(munmap_errs == 0, tag + ": all munmap() calls after free() succeeded");

    // Verify the Metal device and command queue remain completely healthy after the stress loop.
    const int lib = cx.compile({"wrap_probe.metal"});
    const mtl::Pipeline pipe = cx.pipeline(lib, "probe_copy");
    void* map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(map != MAP_FAILED, tag + ": post-stress mmap() succeeded");
    if (map != MAP_FAILED) {
        const uint32_t n = 1024;
        const uint32_t far = (uint32_t)(bytes / sizeof(float)) - n;
        auto* f = static_cast<float*>(map);
        for (uint32_t i = 0; i < n; ++i) {
            f[i] = 10.0f + (float)i;
            f[far + i] = -20.0f - (float)i;
        }
        mtl::Buffer W = cx.wrap(map, bytes);
        mtl::Buffer dst = cx.alloc(2 * n * sizeof(float));
        mtl::Buffer par = cx.alloc(8);
        auto* P = par.as<uint32_t>();
        P[0] = n;
        P[1] = far;

        mtl::Dispatch d;
        d.p = &pipe;
        d.args = {mtl::Arg::B(W), mtl::Arg::B(dst), mtl::Arg::B(par)};
        d.grid[0] = n / 64;
        d.tg[0] = 64;
        cx.run({d});

        const float* o = dst.as<float>();
        int bad = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (o[i] != 10.0f + (float)i || o[n + i] != -20.0f - (float)i) ++bad;
        }
        check(bad == 0, tag + ": post-stress GPU dispatch read expected values");

        cx.free(W);
        cx.free(dst);
        cx.free(par);
        check(munmap(map, bytes) == 0, tag + ": post-stress munmap() succeeded");
    }
}

int main(int argc, char** argv) {
    int iters = 160;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0) iters = std::atoi(argv[i + 1]);
    }

    // 1. Prompt ~Context() wakeup: with a 5000 ms keep-alive period, destruction must wake via condvar instead of
    //    sleeping for the full interval.
    {
        setenv("STRATA_METAL_KEEPALIVE_MS", "5000", 1);
        auto cx = std::make_unique<mtl::Context>();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto t0 = std::chrono::steady_clock::now();
        cx.reset();
        const double teardown_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("keep-alive=5000ms ~Context() teardown took %.2f ms\n", teardown_ms);
        check(teardown_ms < 1000.0, "~Context() wakes keep-alive thread promptly (< 1000 ms with 5000 ms interval)");
    }

    // 2. Rapid wrap/wrap_ranges + free + munmap stress test with 1 ms keep-alive, without and with residency set.
    run_stress_phase(false, iters);
    run_stress_phase(true, iters);

    std::printf(failures ? "FAILED\n" : "PASS\n");
    return failures ? 1 : 0;
}
