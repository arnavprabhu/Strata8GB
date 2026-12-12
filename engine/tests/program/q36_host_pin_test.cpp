// q36_host_pin_test: strata-q36's optional pinned buffers (strata/qwen35/host_pin.hpp) against the pinned-memory headroom
// of strata/core/pin_budget.hpp, on the CPU: tests/program/cuda_stub stands in for cuda_runtime.h and the test ceiling
// STRATA_TEST_PIN_BUDGET_MIB plays the driver's (what WDDM does on Windows).
//
// The case from the review of PR #30: a 257 MiB ceiling, four optional 64 MiB host KV buffers, then a required 32 MiB
// staging buffer.  The required buffer must get its pages: the headroom is taken before the optional buffers, and an
// optional buffer never spends it.  Both old orders are kept as controls that starve it.  Also: a tracked free gives its
// bytes back to the budget, and the RDNA HIP shim maps every cudaHostRegister / cudaHostAlloc flag q36 uses.
#include "strata/core/pin_budget.hpp"
#include "strata/qwen35/host_pin.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define SETENV(k, v) _putenv_s(k, v)
#else
#define SETENV(k, v) setenv(k, v, 1)
#endif

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

constexpr size_t MiB = (size_t) 1 << 20;
using strata::core::pin_detail::st;

/// Back to a fresh process: no reserve held, nothing charged (the state is a process-wide singleton).
void reset_pins() {
    auto& s = st();
    if (s.soft) strata::core::pin_detail::free_locked(s, s.soft);
    if (s.hard) strata::core::pin_detail::free_locked(s, s.hard);
    s.soft = s.hard = nullptr;
    s.soft_bytes = s.hard_bytes = 0;
    s.taken = false;
    s.hard_retries = 0;
    s.arena_pinned = 0;
    s.sim_used = s.sim_peak = 0;
    s.sim_ptrs.clear();
}

struct Buf {
    void* p = nullptr;
    bool pinned = false;
};

/// Engine::init's host KV, then place_experts' reserve take, the arena, the soft release, the required staging.
void test_reserve_before_optional_kv() {
    reset_pins();
    // E.init: the reserve first (q36_engine.cu, kv_stream_on), then the optional host KV
    strata::core::pin_reserve_take();
    check(st().hard_bytes == 64 * MiB && st().soft_bytes == 128 * MiB, "headroom held: 64 MiB hard + 128 MiB soft");
    std::vector<Buf> kv(4);
    int pinned = 0;
    for (Buf& b : kv) {
        b.p = strata::qwen35::host_alloc_optional_or_pageable(64 * MiB, b.pinned);
        check(b.p != nullptr, "an optional host KV buffer is always placed (pinned or pageable)");
        pinned += b.pinned ? 1 : 0;
    }
    check(pinned == 1, "one 64 MiB host KV buffer fits beside the headroom; the other three are pageable");
    check(st().hard != nullptr && st().soft != nullptr, "the optional buffers left the headroom alone");
    check(st().hard_retries == 0, "no optional buffer handed the headroom back");
    // place_experts: the take is a no-op, the arena places, the soft reserve is released, the required buffers come
    strata::core::pin_reserve_take();
    strata::core::pin_reserve_release_soft();
    void* req = nullptr;
    check(strata::core::host_alloc_guarded(&req, 32 * MiB, cudaHostAllocDefault) == cudaSuccess,
          "the required 32 MiB staging buffer is pinned");
    // and with the soft reserve still held (a refusal hands the headroom back and retries)
    void* req2 = nullptr;
    check(strata::core::host_alloc_guarded(&req2, 32 * MiB, cudaHostAllocDefault) == cudaSuccess,
          "a second required 32 MiB buffer gets the hard reserve's pages");
    strata::qwen35::pin_free_tracked(req);
    strata::qwen35::pin_free_tracked(req2);
    for (Buf& b : kv) strata::qwen35::host_free_optional(b.p, b.pinned);
    strata::core::pin_reserve_release_hard();
    check(st().sim_used == 0, "every tracked buffer gave its bytes back");
}

/// Control 1: the optional buffers through host_alloc_guarded (PR #30 as reviewed) spend the headroom.
void test_guarded_optional_starves_required() {
    reset_pins();
    strata::core::pin_reserve_take();
    std::vector<void*> kv(4, nullptr);
    for (void*& p : kv) check(strata::core::host_alloc_guarded(&p, 64 * MiB, cudaHostAllocDefault) == cudaSuccess,
                              "control: a guarded optional buffer takes the headroom's pages");
    check(st().hard == nullptr && st().soft == nullptr, "control: the headroom was handed to the optional buffers");
    void* req = nullptr;
    check(strata::core::host_alloc_guarded(&req, 32 * MiB, cudaHostAllocDefault) != cudaSuccess,
          "control: the required 32 MiB buffer is then refused (the reported starvation)");
    for (void* p : kv) strata::qwen35::pin_free_tracked(p);
}

/// Control 2: optional buffers before the reserve is taken (PR #30's order) leave no headroom to take.
void test_optional_before_reserve_starves_required() {
    reset_pins();
    std::vector<Buf> kv(4);
    for (Buf& b : kv) b.p = strata::qwen35::host_alloc_optional_or_pageable(64 * MiB, b.pinned);
    strata::core::pin_reserve_take();
    check(st().hard == nullptr && st().soft == nullptr, "control: no headroom is left to hold");
    void* req = nullptr;
    check(strata::core::host_alloc_guarded(&req, 32 * MiB, cudaHostAllocDefault) != cudaSuccess,
          "control: the required 32 MiB buffer is refused");
    for (Buf& b : kv) strata::qwen35::host_free_optional(b.p, b.pinned);
}

/// The GDN checkpoints' Pin::drop: a tracked free uncharges the budget; a bare cudaFreeHost leaves it charged.
void test_tracked_free() {
    reset_pins();
    void* p = nullptr;
    check(strata::qwen35::pin_alloc_optional(&p, 16 * MiB, cudaHostAllocDefault) == cudaSuccess, "a 16 MiB checkpoint pins");
    check(st().sim_used == 16 * MiB, "it is charged");
    strata::qwen35::pin_free_tracked(p);
    check(st().sim_used == 0, "a tracked free gives the 16 MiB back");
    void* q = nullptr;
    check(strata::qwen35::pin_alloc_optional(&q, 16 * MiB, cudaHostAllocDefault) == cudaSuccess, "pins again");
    (void) cudaFreeHost(q);
    check(st().sim_used == 16 * MiB, "control: a bare cudaFreeHost leaves the bytes charged (the leak Pin::drop had)");
    reset_pins();
    // pageable fallback frees through the aligned allocator
    bool pinned = true;
    SETENV("STRATA_TEST_PIN_BUDGET_MIB", "257");
    void* big = strata::qwen35::host_alloc_optional_or_pageable(300 * MiB, pinned);
    check(big != nullptr && !pinned, "a buffer over the ceiling falls back to pageable memory");
    check(((uintptr_t) big & 4095u) == 0, "the pageable fallback is page aligned");
    strata::qwen35::host_free_optional(big, pinned);
}

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// The RDNA HIP build maps cuda* names through include/strata/hip_compat/cuda_runtime.h: every host-register / host-alloc
/// flag q36 and its headers use must have a #define there (cudaHostRegisterDefault did not).
void test_hip_shim_flags() {
    const std::string root = STRATA_SOURCE_DIR;
    const std::string shim = slurp(root + "/include/strata/hip_compat/cuda_runtime.h");
    check(!shim.empty(), "read the HIP shim");
    std::set<std::string> used;
    const std::regex flag("cudaHost(Register|Alloc)(Default|Portable|Mapped|ReadOnly|WriteCombined|IoMemory)");
    for (const char* f : {"/src/qwen35/q36_engine.cu", "/include/strata/core/pin_budget.hpp", "/include/strata/qwen35/host_pin.hpp"}) {
        const std::string src = slurp(root + f);
        check(!src.empty(), "read a q36 source");
        for (std::sregex_iterator it(src.begin(), src.end(), flag), end; it != end; ++it) used.insert(it->str());
    }
    check(used.count("cudaHostRegisterDefault") == 1, "q36 uses cudaHostRegisterDefault (the arena's per-layer pins)");
    for (const std::string& u : used) {
        const bool mapped = shim.find("#define " + u + " ") != std::string::npos;
        if (!mapped) std::fprintf(stderr, "FAIL: the HIP shim has no #define for %s\n", u.c_str());
        check(mapped, "every flag q36 uses is mapped by the HIP shim");
    }
}

}  // namespace

int main() {
    // the budget singleton reads its ceiling on first use, the reserve size at each take: set both first
    SETENV("STRATA_TEST_PIN_BUDGET_MIB", "257");
    SETENV("STRATA_PIN_RESERVE_MIB", "128");   // soft 128 MiB, hard 64 MiB (a quarter of 128 is below the 64 MiB floor)
    check(st().sim_budget == 257 * MiB, "the test ceiling is 257 MiB");
    test_reserve_before_optional_kv();
    test_guarded_optional_starves_required();
    test_optional_before_reserve_starves_required();
    test_tracked_free();
    test_hip_shim_flags();
    if (fails) {
        std::fprintf(stderr, "q36_host_pin_test: %d failed\n", fails);
        return 1;
    }
    std::printf("q36_host_pin_test: ok\n");
    return 0;
}
