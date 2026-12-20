// The production session code (src/core/session.cpp, src/core/layer.cpp) against a pinned-memory ceiling, with the
// CUDA runtime mocked (tests/core/mock_cuda): no GPU, "device" memory is host memory.
//
//   staging   STRATA_TEST_PIN_BUDGET_MIB=96 with the 32 MiB soft + 64 MiB hard headroom held (the whole ceiling).  A
//             --batch slot's session (PinPolicy::Optional) is refused and both reserves stay held; the engine's own
//             session (PinPolicy::Mandatory) still takes the headroom back and starts, as before.
//   kv        the same ceiling plus 1 MiB, KV streaming on: the slot's staging fits, its pinned K/V copy does not.  The
//             slot is refused without touching either reserve, and its staging is given back.
//   copy      a by-value copy of a session shares its layer states: releasing the copy (or the original first)
//             leaves the other's pinned K/V, staging and registered RoPE table intact; the last release frees all.
//
// One scenario per process (the pinned budget reads its environment once): pinned_session_policy_test <scenario>.
#include "strata/core/layer.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>

// ---- the kernel entry points session_init reaches, which live in CUDA objects this test does not build
namespace {
std::set<const float*> g_rope_registered;
}
namespace strata::kernels {
void rope_table_set(const float* cos_tab, const float*, int, const RopeScaling&) { g_rope_registered.insert(cos_tab); }
void rope_table_release(const float* cos_tab) { g_rope_registered.erase(cos_tab); }
void build_rope_table(int, const RopeScaling&, int, float*, float*) {}
const RopeScaling& rope_scaling() {
    static const RopeScaling none{};
    return none;
}
void kv_stream_reset(const KvStreamMap&, void*) {}
uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 0; }
uint64_t shared_expert_scratch_bytes(int64_t) { return 0; }
void kv_ring_table(int32_t*, int64_t, int64_t, void*) {}
bool native_rope_enabled() { return false; }          // (qsa_rope_table_needed: the native kernels are off here)
bool native_qsa_indexer_enabled() { return false; }
bool rope_table_opted_in() { return false; }
size_t gr_workspace_init(const GrShapes&, void*, GrWorkspace&) { return 0; }   // (sizes nothing: the mock arena is host memory)
uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {   // as kv_stream.cu sizes one block of the host copy
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                          : rows * (uint64_t) s.head_dim * 2 * 2;
}
}  // namespace strata::kernels

using namespace strata::core;

namespace {

int g_checks = 0;
void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
    std::fprintf(stderr, "  ok: %s\n", label);
}

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr int64_t kCells = 4096;   // the context the sessions are carved for
constexpr int64_t kTopK = 8;

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

struct Arena {
    void* p = nullptr;
    explicit Arena(const ModelGeometry& g) {
        check(cudaMalloc(&p, (size_t) session_bytes(g, kCells, kTopK)) == cudaSuccess, "the session's device arena");
    }
    ~Arena() { cudaFree(p); }
};

size_t live_pinned() { return strata_mock_cuda::counters().live_host_allocs.size(); }

// the whole ceiling held as headroom: nothing a slot asks for fits beside it
void scenario_staging() {
    set_env("STRATA_TEST_PIN_BUDGET_MIB", "96");
    set_env("STRATA_PIN_RESERVE_MIB", "32");   // soft 32 MiB, hard max(32/4, 64) = 64 MiB
    qsa_set_kv_resident(0);                     // no KV streaming: the staging is the only pinned buffer a layer takes
    const ModelGeometry g;
    auto& s = pin_detail::st();
    pin_reserve_take();
    check(s.soft_bytes == 32 * MiB && s.hard_bytes == 64 * MiB && s.sim_used == 96 * MiB, "32 + 64 MiB headroom held, ceiling full");

    {
        Arena a(g);
        SessionState slot;
        check(session_init(g, kCells, kTopK, a.p, slot, 0, -1, PinPolicy::Optional) == 0,
              "a --batch slot (Optional) is refused when its staging does not fit beside the headroom");
        check(s.soft != nullptr && s.hard != nullptr && s.hard_retries == 0, "the refused slot left both reserves held");
        check(s.sim_used == 96 * MiB && live_pinned() == 2, "the refused slot holds no pinned memory");
        check(slot.qsa_states == nullptr && !slot.qsa_states_owner && slot.qsa_alloc == 0, "the refused slot is rolled back");
        session_release(slot);   // the caller's cleanup on a refused slot (generate.cpp): harmless
    }
    {
        Arena a(g);
        SessionState ss;
        check(session_init(g, kCells, kTopK, a.p, ss) != 0,
              "the engine's own session (Mandatory) still starts: the headroom is handed back and the staging retried");
        check(s.soft == nullptr && s.hard == nullptr && s.hard_retries == 1, "the mandatory session took the headroom (guarded)");
        check(ss.qsa_states != nullptr && ss.qsa_states[ss.qsa_ord0].host_step != nullptr, "the mandatory session's staging is pinned");
        session_release(ss);
        check(s.sim_used == 0 && live_pinned() == 0, "releasing the session freed every pinned staging buffer");
    }
}

// the staging fits beside the headroom, the slot's K/V copy does not
void scenario_kv() {
    set_env("STRATA_TEST_PIN_BUDGET_MIB", "97");
    set_env("STRATA_PIN_RESERVE_MIB", "32");
    set_env("STRATA_KV_HOST_REGISTER", "0");   // cudaHostAlloc first, cudaHostRegister the fallback (both are refused)
    set_env("STRATA_KV_RESIDENT_MIN", "1024");   // (the least window it takes)
    qsa_set_kv_resident(1024);                  // KV streaming: 1024 cells per layer in VRAM, the rest pinned in RAM
    const ModelGeometry g;
    auto& s = pin_detail::st();
    pin_reserve_take();
    check(s.sim_used == 96 * MiB, "96 MiB of the 97 MiB ceiling held as headroom");
    Arena a(g);
    SessionState slot;
    check(session_init(g, kCells, kTopK, a.p, slot, 0, -1, PinPolicy::Optional) == 0,
          "a --batch slot (Optional) is refused when its pinned K/V copy does not fit");
    check(s.soft != nullptr && s.hard != nullptr && s.hard_retries == 0, "the refused K/V copy left both reserves held");
    check(s.sim_used == 96 * MiB && live_pinned() == 2, "the slot's staging was given back with it");
    check(strata_mock_cuda::counters().live_registered.empty(), "no registered host memory left behind");
    check(qsa_kv_host_bytes() == 0, "qsa_kv_host_bytes() counts no K/V for the refused slot");
    session_release(slot);
}

// a copy of a session shares its layer states; neither release pulls them from under the other
void scenario_copy() {
    set_env("STRATA_KV_RESIDENT_MIN", "1024");   // (the least window it takes)
    qsa_set_kv_resident(1024);
    const ModelGeometry g;
    Arena a(g);
    SessionState ss;
    check(session_init(g, kCells, kTopK, a.p, ss) != 0, "a streamed session starts (no ceiling)");
    const QsaState& l0 = ss.qsa_states[ss.qsa_ord0];
    const uint64_t kv = qsa_kv_host_bytes();
    const size_t pinned = live_pinned();
    const float* rope = l0.cos_tab;
    check(kv > 0 && l0.host_cpu_base != nullptr && l0.host_step != nullptr && l0.host_pos != nullptr, "its layers hold pinned K/V and staging");
    check(g_rope_registered.count(rope) == 1, "its RoPE table is registered");

    {
        SessionState copy = ss;
        session_release(copy);
        check(copy.qsa_states == nullptr && copy.qsa_alloc == 0, "the released copy lets go of the layer states");
        check(ss.qsa_states != nullptr && ss.qsa_states_owner != nullptr, "the original still holds them");
        check(l0.host_cpu_base != nullptr && l0.host_step != nullptr && l0.host_pos != nullptr && l0.owns_rope,
              "releasing a copy left the original's layer state intact");
        check(qsa_kv_host_bytes() == kv && live_pinned() == pinned, "releasing a copy freed none of the original's pinned memory");
        check(g_rope_registered.count(rope) == 1, "releasing a copy left the original's RoPE table registered");
    }
    {
        SessionState copy = ss;   // destroyed without session_release: only drops its hold
    }
    check(qsa_kv_host_bytes() == kv && live_pinned() == pinned, "destroying a copy freed none of the original's pinned memory");

    SessionState late = ss;   // the original is released first while a copy is still alive
    session_release(ss);
    check(late.qsa_states != nullptr && late.qsa_states[late.qsa_ord0].host_cpu_base != nullptr,
          "the copy still alive keeps the layer state after the original's release");
    check(qsa_kv_host_bytes() == kv && live_pinned() == pinned, "the copy still alive keeps the pinned memory");
    session_release(late);   // the last holder
    check(qsa_kv_host_bytes() == 0, "the last release brings qsa_kv_host_bytes() back to 0");
    check(live_pinned() == 0 && strata_mock_cuda::counters().live_registered.empty(), "the last release freed every pinned buffer");
    check(g_rope_registered.empty(), "the last release unregistered the RoPE table");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string which = argc > 1 ? argv[1] : "";
    if (which == "staging") scenario_staging();
    else if (which == "kv") scenario_kv();
    else if (which == "copy") scenario_copy();
    else {
        std::fprintf(stderr, "usage: pinned_session_policy_test staging|kv|copy\n");
        return 2;
    }
    std::printf("pinned_session_policy_test %s: %d checks passed\n", which.c_str(), g_checks);
    return 0;
}
