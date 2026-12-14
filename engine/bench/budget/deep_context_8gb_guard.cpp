// engine/bench/budget/deep_context_8gb_guard.cpp
//
// Strata8GB CPU-only CTest regression harness guarding:
//   1. Combined 8 GB VRAM (7,807 MiB allocatable, 7,743 MiB peak ceiling, >= 2,000 resident expert slots)
//      and 30.5 GiB host RAM / 24.0 GiB RSS budgets across Qwen4 iq4-256k (262,144 int8 KV, 16,384 resident)
//      and Qwen3.6 262K k8v4 profiles.
//   2. Real ExpertPool P/E-core scheduling (PoolAffinity::All, Auto, PCores) with decoupled L3 prefetch
//      (set_static_slices(false) + prefetch_next / drain_prefetch) vs static slices (set_static_slices(true)),
//      verifying bit-exact FNV-1a parity and bounded drain completion without deadlocks.
//   3. Synthetic heterogeneous Intel topologies (i9-13900H 6P+8E and Meteor/Arrow Lake-H 6P+8E+2LP-E) via
//      order_hybrid_cores, pool_dynamic_dep_opt_in, and plan_pool_workers.
//   4. NVMe/PLE temporary-file row paging latency, row-cache hit reuse, and host memory limit enforcement
//      (set_memory_limit_bytes / sample_host_memory), plus bounded process RSS (< 512 MiB in release CI).
//   5. Optional machine-readable JSON telemetry (--json <path>).

#include "q4_mtp_reserve.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/kv_budget.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/pool_plan.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/qwen35/memory_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#include <process.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace cpu = strata::kernels::cpu;
namespace core = strata::core;
namespace q35 = strata::qwen35;
namespace q4 = strata::q4lite;
namespace ng = strata::ngram;

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// Documented 8 GB laptop hardware envelope (docs/QWEN4_8GB.md).
constexpr double kHostRamTotalGib = 30.5;
constexpr double kHostRssCeilingGib = 24.0;
constexpr int64_t kQwen4Iq4ResidentSlots = 2028;

int g_failures = 0;

void check_cond(bool ok, const char* expr, int line, const std::string& detail = "") {
    if (!ok) {
        if (detail.empty()) {
            std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        } else {
            std::fprintf(stderr, "FAIL line %d: %s (%s)\n", line, expr, detail.c_str());
        }
        ++g_failures;
    }
}

#define CHECK(c) check_cond((c), #c, __LINE__)
#define CHECK_MSG(c, msg) check_cond((c), #c, __LINE__, (msg))

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t fnv1a_update(const void* data, size_t n, uint64_t h) {
    const auto* b = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 12345ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uni() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }
};

struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;

    AlignedBuffer() = default;
    ~AlignedBuffer() { reset(); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    bool alloc(size_t alignment, size_t size) {
        reset();
        const size_t rounded = (size + alignment - 1) & ~(alignment - 1);
#if defined(_WIN32)
        ptr = static_cast<uint8_t*>(_aligned_malloc(rounded, alignment));
#else
        ptr = static_cast<uint8_t*>(std::aligned_alloc(alignment, rounded));
#endif
        if (ptr != nullptr) bytes = rounded;
        return ptr != nullptr;
    }

    void reset() {
        if (ptr != nullptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            bytes = 0;
        }
    }
};

struct ScopedTempFile {
    std::filesystem::path path;
    ~ScopedTempFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

double peak_rss_mib() {
#if defined(__linux__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
#elif defined(__APPLE__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

bool is_sanitizer_build() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

size_t quant_block_bytes(int type) {
    switch (type) {
        case 12: return 144;  // Q4_K
        case 13: return 176;  // Q5_K
        case 14: return 210;  // Q6_K
        case 7: return 24;    // Q5_1
        case 8: return 34;    // Q8_0
        case 6: return 22;    // Q5_0
        default: return 0;
    }
}

int quant_block_values(int type) {
    return (type == 12 || type == 13 || type == 14) ? 256 : 32;
}

// Write small finite f16 scales/mins into each block so synthetic dot products stay finite and deterministic.
void fix_quant_scales(uint8_t* base, size_t rows, size_t row_bytes, int type, int n) {
    const size_t bb = quant_block_bytes(type);
    const size_t nb = static_cast<size_t>(n) / static_cast<size_t>(quant_block_values(type));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t k = 0; k < nb; ++k) {
            uint8_t* d = base + r * row_bytes + k * bb;
            d[0] = 0x8e;
            d[1] = 0x06;
            if (type == 12 || type == 13 || type == 7) {
                d[2] = 0x8e;
                d[3] = 0x06;
            }
        }
    }
}

void expected_ple_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) {
        out[b] = static_cast<uint8_t>((row * 2654435761u + b * 97u) >> 7);
    }
    std::memcpy(out, &row, 4);
}

struct BudgetTelemetry {
    // Qwen4 iq4-256k
    double q4_vram_kv_pools_mib = 0.0;
    double q4_qsa_state_vram_mib = 0.0;
    uint64_t q4_dflash2_reserve_mib = 0;
    uint64_t q4_resident_experts_mib = 0;
    uint64_t q4_total_peak_vram_mib = 0;
    int64_t q4_resident_slots = 0;
    double q4_host_kv_gib = 0.0;
    double q4_host_total_rss_gib = 0.0;

    // Qwen3.6 262K k8v4
    double q36_vram_kv_mib = 0.0;
    double q36_vram_stage_mib = 0.0;
    double q36_vram_scratch16_mib = 0.0;
    double q36_vram_splitk_mib = 0.0;
    double q36_vram_kv_total_mib = 0.0;
    double q36_host_kv_gib = 0.0;
    double q36_host_total_rss_gib = 0.0;
};

struct PoolAffinityTelemetry {
    std::string name;
    int workers = 0;
    uint64_t static_hash = 0;
    uint64_t decoupled_hash = 0;
    bool parity_ok = false;
    double static_wait_park_ms = 0.0;
    double static_drain_ms = 0.0;
    double static_repark_ms = 0.0;
    double decoupled_wait_park_ms = 0.0;
    double decoupled_drain_ms = 0.0;
    double decoupled_repark_ms = 0.0;
    double drain_prefetch_ms = 0.0;
};

struct TopologyTelemetry {
    int i9_default_workers = 0;
    int i9_dynamic_dep_workers = 0;
    int i9_pcores_workers = 0;
    int mtl_dynamic_dep_workers = 0;
    bool ordering_ok = false;
};

struct PlePagingTelemetry {
    bool memory_limit_ok = false;
    double cold_ms = 0.0;
    double warm_ms = 0.0;
    double partial_ms = 0.0;
    uint64_t cold_reads = 0;
    uint64_t warm_reads = 0;
    uint64_t warm_cache_hits = 0;
    uint64_t partial_cache_hits = 0;
};

// ------------------------------------------------------------------------------------------------
// 1. Combined 8 GB VRAM & 30.5 GiB Host RAM Budget Ledger
// ------------------------------------------------------------------------------------------------
BudgetTelemetry run_budget_ledger() {
    BudgetTelemetry t;

    // ---- Qwen4 iq4-256k (262,144 int8 KV, 16,384 resident, 2,028 slots) ----
    const core::ModelGeometry g = core::q4_lite_geometry();
    const strata::kernels::QsaShapes s = core::qsa_shapes(g);
    CHECK(g.n_layers == 40);
    CHECK(g.n_qsa_layers() == 10);
    CHECK(core::k8GbAllocatableVramMib == 7807);
    CHECK(core::k8GbMaxPeakVramMib == 7743);
    CHECK(core::k8GbMinExpertSlots == 2000);

    const core::KvBudgetPlan q4_plan = core::compute_kv_plan(s, core::k256kMaxCells, core::k256kDefaultKvResident);
    CHECK(q4_plan.mode == 1);
    CHECK(q4_plan.pages == 65536);
    CHECK(q4_plan.slots == 4096);

    const uint64_t vram_kv_layer = core::compute_kv_pool_bytes(s, q4_plan.slots, /*hybrid=*/false, /*int8=*/true);
    const uint64_t vram_kv_total = vram_kv_layer * static_cast<uint64_t>(g.n_qsa_layers());
    t.q4_vram_kv_pools_mib = static_cast<double>(vram_kv_total) / static_cast<double>(kMiB);
    CHECK(t.q4_vram_kv_pools_mib >= 164.0 && t.q4_vram_kv_pools_mib <= 166.0);

    const uint64_t first_qsa = core::compute_qsa_state_vram_bytes(
        g, core::k256kMaxCells, core::k256kDefaultKvResident, /*with_rope=*/true, /*hybrid=*/false, /*int8=*/true);
    const uint64_t rest_qsa = core::compute_qsa_state_vram_bytes(
        g, core::k256kMaxCells, core::k256kDefaultKvResident, /*with_rope=*/false, /*hybrid=*/false, /*int8=*/true);
    const uint64_t session_qsa_bytes = first_qsa + 9ULL * rest_qsa;
    t.q4_qsa_state_vram_mib = static_cast<double>(session_qsa_bytes) / static_cast<double>(kMiB);
    CHECK(session_qsa_bytes == 579146144ULL);

    const uint64_t host_kv_bytes = core::compute_session_kv_host_bytes(
        g, core::k256kMaxCells, core::k256kDefaultKvResident, /*hybrid=*/false, /*int8=*/true);
    t.q4_host_kv_gib = static_cast<double>(host_kv_bytes) / static_cast<double>(kGiB);
    CHECK(host_kv_bytes == 2768250880ULL);
    CHECK(t.q4_host_kv_gib >= 2.55 && t.q4_host_kv_gib <= 2.60);

    // DFlash2 + MTP reserve coherence under 7,807 MiB allocatable / 7,743 MiB ceiling.
    t.q4_dflash2_reserve_mib = q4::q4_dflash2_reserve_mib(/*chunk=*/256, /*slots=*/1);
    CHECK(t.q4_dflash2_reserve_mib >= 720 && t.q4_dflash2_reserve_mib < 1000);
    const q4::Q4MtpPlan mtp8 = q4::q4_mtp_plan(
        core::k8GbAllocatableVramMib, /*model_mib=*/10958, /*chunk=*/1024, /*chunk_explicit=*/false,
        core::k256kMaxCells, /*slots=*/1, core::k8GbDefaultReserveMib);
    CHECK(!mtp8.drop_mtp && mtp8.chunk == 256 && mtp8.slots == 1);
    CHECK(q4::q4_mtp_resident_mib(mtp8.chunk, core::k256kMaxCells, mtp8.slots) <= core::k8GbAllocatableVramMib);

    // Combined Qwen4 iq4-256k VRAM ledger (docs/QWEN4_8GB.md):
    // Dense trunk + engine runtime (~3,050 MiB) + QSA state (~552 MiB) + DFlash2 reserve (723 MiB)
    // + 2,028 resident IQ4_XS expert slots (3.22 GiB = 3,297 MiB) = 7,622 MiB <= 7,743 MiB ceiling.
    constexpr uint64_t kQwen4DenseTrunkAndRuntimeMib = 3050;
    t.q4_resident_slots = kQwen4Iq4ResidentSlots;
    t.q4_resident_experts_mib = 3297;  // 3.22 GiB for 2,028 IQ4_XS slots
    t.q4_total_peak_vram_mib = kQwen4DenseTrunkAndRuntimeMib +
                               static_cast<uint64_t>(std::ceil(t.q4_qsa_state_vram_mib)) +
                               t.q4_dflash2_reserve_mib +
                               t.q4_resident_experts_mib;
    CHECK(t.q4_resident_slots >= core::k8GbMinExpertSlots);
    CHECK(t.q4_total_peak_vram_mib <= core::k8GbMaxPeakVramMib);
    CHECK(t.q4_total_peak_vram_mib < core::k8GbAllocatableVramMib);

    // Combined Qwen4 iq4-256k Host RAM ledger (docs/QWEN4_8GB.md: 16.25 GiB experts + 2.58 GiB KV + 3.5 GiB runtime).
    constexpr double kQwen4PinnedExpertsGib = 16.25;
    constexpr double kQwen4RuntimeOverheadGib = 3.50;
    t.q4_host_total_rss_gib = kQwen4PinnedExpertsGib + t.q4_host_kv_gib + kQwen4RuntimeOverheadGib;
    CHECK(t.q4_host_total_rss_gib <= kHostRssCeilingGib);
    CHECK(t.q4_host_total_rss_gib <= kHostRamTotalGib);

    // PLE residency policy on 30.5 GiB host: 26.8 GiB PLE table + 16.25 GiB experts must NOT be admitted to RAM.
    const uint64_t ple_table_bytes = 26ULL * kGiB + 870ULL * kMiB;
    const uint64_t q4_experts_bytes = static_cast<uint64_t>(kQwen4PinnedExpertsGib * static_cast<double>(kGiB));
    const uint64_t host_30_5_gib = static_cast<uint64_t>(kHostRamTotalGib * static_cast<double>(kGiB));
    CHECK(!core::ple_resident_admit(host_30_5_gib, ple_table_bytes, q4_experts_bytes, 4ULL * kGiB));
    CHECK(core::arena_ram_verdict(q4_experts_bytes, 24ULL * kGiB, host_30_5_gib, /*fallback_allowed=*/true) ==
          core::ArenaRamVerdict::Load);
    CHECK(core::arena_ram_verdict(q4_experts_bytes, 24ULL * kGiB, 16ULL * kGiB, /*fallback_allowed=*/true) ==
          core::ArenaRamVerdict::FallBack);

    // ---- Qwen3.6 262K k8v4 profile ----
    constexpr size_t kQ36Hkv = 2;
    constexpr size_t kQ36Hd = 256;
    constexpr size_t kQ36Attn = 11;
    constexpr size_t kQ36Heads = 16;
    const q35::KvResidentPlan q36_kv = q35::plan_kv_resident(
        static_cast<int>(core::k256kMaxCells), static_cast<int>(core::k256kDefaultKvResident),
        kQ36Hkv, kQ36Hd, kQ36Attn, q35::KV_K8V4, kQ36Heads);
    CHECK(q36_kv.stream_on);
    CHECK(q36_kv.vram_cells == core::k256kDefaultKvResident);
    CHECK(q36_kv.vram_kv_bytes < 160ULL * kMiB);
    CHECK(q36_kv.stage_bytes < 16ULL * kMiB);
    CHECK(q36_kv.scratch16_bytes == 8ULL * kMiB);
    CHECK(q36_kv.splitk_partial_bytes == 129ULL * kMiB);
    CHECK(q36_kv.host_kv_bytes < 2500ULL * kMiB);

    t.q36_vram_kv_mib = static_cast<double>(q36_kv.vram_kv_bytes) / static_cast<double>(kMiB);
    t.q36_vram_stage_mib = static_cast<double>(q36_kv.stage_bytes) / static_cast<double>(kMiB);
    t.q36_vram_scratch16_mib = static_cast<double>(q36_kv.scratch16_bytes) / static_cast<double>(kMiB);
    t.q36_vram_splitk_mib = static_cast<double>(q36_kv.splitk_partial_bytes) / static_cast<double>(kMiB);
    t.q36_vram_kv_total_mib =
        t.q36_vram_kv_mib + t.q36_vram_stage_mib + t.q36_vram_scratch16_mib + t.q36_vram_splitk_mib;
    CHECK(t.q36_vram_kv_total_mib < 320.0);

    t.q36_host_kv_gib = static_cast<double>(q36_kv.host_kv_bytes) / static_cast<double>(kGiB);

    // Arena pin budget & multi-slot GDN checkpoint admission under 30.5 GiB host envelope.
    const q35::ArenaPinPlan pin_plan = q35::plan_arena_pin_budget(
        20ULL * kGiB, /*host_avail=*/24ULL * kGiB, /*headroom_bytes=*/4ULL * kGiB, /*env_gib=*/-2);
    CHECK(!pin_plan.explicit_none && pin_plan.cap_bytes <= 20ULL * kGiB);
    const q35::ArenaPinPlan tight_pin = q35::plan_arena_pin_budget(
        20ULL * kGiB, /*host_avail=*/12ULL * kGiB, /*headroom_bytes=*/4ULL * kGiB, /*env_gib=*/-2);
    CHECK(tight_pin.host_capped && tight_pin.cap_bytes == 8ULL * kGiB);

    const q35::GdnCkptPlan ckpt_plan = q35::plan_gdn_checkpoints(
        /*requested_n=*/16, /*ckpt_bytes=*/60ULL * kMiB, /*n_sess=*/1,
        /*host_avail=*/24ULL * kGiB, /*reserved_host_bytes=*/20ULL * kGiB);
    CHECK(!ckpt_plan.shrunk && ckpt_plan.admitted_n == 16);
    const q35::GdnCkptPlan tight_ckpt = q35::plan_gdn_checkpoints(
        /*requested_n=*/32, /*ckpt_bytes=*/60ULL * kMiB, /*n_sess=*/4,
        /*host_avail=*/3ULL * kGiB, /*reserved_host_bytes=*/2ULL * kGiB);
    CHECK(tight_ckpt.shrunk && tight_ckpt.admitted_n == 4);

    // Combined Qwen3.6 host RSS: ~17.5 GiB experts + ~2.17 GiB host k8v4 KV + ~0.94 GiB GDN ckpts + 2.5 GiB runtime.
    t.q36_host_total_rss_gib = 17.5 + t.q36_host_kv_gib +
                               (static_cast<double>(ckpt_plan.total_bytes) / static_cast<double>(kGiB)) + 2.5;
    CHECK(t.q36_host_total_rss_gib <= kHostRssCeilingGib);
    CHECK(t.q36_host_total_rss_gib <= kHostRamTotalGib);

    return t;
}

// ------------------------------------------------------------------------------------------------
// 2. Real ExpertPool P/E-Core Scheduling & Decoupled L3 Prefetch
// ------------------------------------------------------------------------------------------------
std::vector<PoolAffinityTelemetry> run_expert_pool_checks(double arena_mb, int calls, int requested_workers) {
    std::vector<PoolAffinityTelemetry> results;

    cpu::NativeFmt fmt;
    std::string err;
    constexpr int kGuType = 12;   // Q4_K
    constexpr int kDownType = 7;  // Q5_1
    if (!cpu::native_fmt(kGuType, kDownType, cpu::H, cpu::FF, fmt, err)) {
        CHECK_MSG(false, "native_fmt(12, 7) failed: " + err);
        return results;
    }

    const size_t ebytes = (fmt.bytes + 4095u) & ~size_t{4095};
    size_t n_experts = static_cast<size_t>((arena_mb * 1024.0 * 1024.0) / static_cast<double>(ebytes));
    if (n_experts < 16) n_experts = 16;

    AlignedBuffer arena;
    if (!arena.alloc(2u * 1024u * 1024u, n_experts * ebytes)) {
        CHECK_MSG(false, "failed to allocate synthetic expert arena");
        return results;
    }

    {
        Rng r(42);
        auto* words = reinterpret_cast<uint64_t*>(arena.ptr);
        const size_t n_words = (n_experts * ebytes) / sizeof(uint64_t);
        for (size_t i = 0; i < n_words; ++i) words[i] = r.next();
        for (size_t e = 0; e < n_experts; ++e) {
            uint8_t* b = arena.ptr + e * ebytes;
            fix_quant_scales(b, static_cast<size_t>(cpu::FF), fmt.gu_row, kGuType, static_cast<int>(fmt.n_embd));
            fix_quant_scales(b + fmt.up_off, static_cast<size_t>(cpu::FF), fmt.gu_row, kGuType, static_cast<int>(fmt.n_embd));
            fix_quant_scales(b + fmt.down_off, static_cast<size_t>(cpu::H), fmt.d_row, kDownType, static_cast<int>(fmt.n_ff));
        }
    }

    std::vector<std::vector<uint8_t>> nact(static_cast<size_t>(cpu::MAXT), std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(static_cast<size_t>(cpu::MAXT));
    std::vector<float> x(static_cast<size_t>(cpu::H));
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < cpu::H; ++i) x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i + 17 * t) * 0.029f);
        cpu::native_quant_act(fmt, x.data(), nact[static_cast<size_t>(t)].data());
        cpu::act_quant_any(x.data(), cpu::H, qact[static_cast<size_t>(t)]);
    }

    // Synthetic router + residency mask for L3 prefetch_next()
    const int n_router_experts = static_cast<int>(std::min<size_t>(n_experts, 64));
    std::vector<uint16_t> router(static_cast<size_t>(n_router_experts) * static_cast<size_t>(cpu::H));
    for (size_t i = 0; i < router.size(); ++i) {
        router[i] = static_cast<uint16_t>(0x3c00u + static_cast<uint16_t>((i * 2654435761u) >> 24));
    }
    std::vector<int32_t> res_row(static_cast<size_t>(n_router_experts), -1);
    for (int e = 0; e < n_router_experts; e += 4) res_row[static_cast<size_t>(e)] = 0;
    std::vector<float> pf_x(2u * static_cast<size_t>(cpu::H));
    for (size_t i = 0; i < pf_x.size(); ++i) pf_x[i] = std::cos(static_cast<float>(i) * 0.019f);

    // Pre-generate deterministic batch schedule so static vs decoupled and all affinities run identical work.
    struct BatchSpec {
        int n = 0;
        std::vector<size_t> expert_idx;
        std::vector<int> nt;
    };
    std::vector<BatchSpec> schedule(static_cast<size_t>(calls));
    {
        Rng r(1337);
        for (int c = 0; c < calls; ++c) {
            BatchSpec& bs = schedule[static_cast<size_t>(c)];
            bs.n = 4 + static_cast<int>(r.next() % 5);  // 4..8 experts per call
            bs.expert_idx.resize(static_cast<size_t>(bs.n));
            bs.nt.resize(static_cast<size_t>(bs.n));
            for (int e = 0; e < bs.n; ++e) {
                bs.expert_idx[static_cast<size_t>(e)] = static_cast<size_t>(r.next() % n_experts);
                const double u = r.uni();
                bs.nt[static_cast<size_t>(e)] = u < 0.70 ? 1 : (u < 0.90 ? 2 : 3);
            }
        }
    }

    int workers = requested_workers;
    if (workers <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        const unsigned avail = hw > 1u ? hw - 1u : 2u;
        workers = static_cast<int>(std::min<unsigned>(4u, std::max<unsigned>(2u, avail)));
    }
    if (workers < 2) workers = 2;

    const struct {
        cpu::PoolAffinity affinity;
        const char* name;
    } affinities[] = {
        {cpu::PoolAffinity::All, "All"},
        {cpu::PoolAffinity::Auto, "Auto"},
        {cpu::PoolAffinity::PCores, "PCores"},
    };

    const bool avx2_ok = cpu::cpu_avx2_ok();
    uint64_t reference_hash = 0;
    bool have_reference = false;

    for (const auto& af : affinities) {
        PoolAffinityTelemetry pt;
        pt.name = af.name;
        pt.workers = workers;

        auto run_arm = [&](bool static_slices, bool use_prefetch, double& wp, double& dr, double& rp,
                           double& drain_pf_ms) -> uint64_t {
            cpu::ExpertPool pool(workers, /*pin=*/false, /*host_works=*/true, af.affinity, /*tasks=*/0);
            CHECK(pool.affinity() == af.affinity);
            CHECK(pool.l3_prefetch_ready());
            pool.set_static_slices(static_slices);
            CHECK(pool.static_slices() == static_slices);

            std::vector<cpu::ExpertJobMulti> jobs(16);
            std::vector<float> out(16u * static_cast<size_t>(cpu::MAXT) * static_cast<size_t>(cpu::H), 0.0f);
            uint64_t h = 1469598103934665603ULL;

            cpu::ExpertPool::L3Prefetch q;
            q.router = router.data();
            q.n_embd = cpu::H;
            q.n_expert = n_router_experts;
            q.nt = 2;
            q.k = 8;
            q.top = 4;
            q.fmt = fmt;
            q.blob = [&](int e) -> const uint8_t* {
                if (e < 0 || static_cast<size_t>(e) >= n_experts) return nullptr;
                return arena.ptr + static_cast<size_t>(e) * ebytes;
            };

            for (int c = 0; c < calls; ++c) {
                const BatchSpec& bs = schedule[static_cast<size_t>(c)];
                for (int e = 0; e < bs.n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[static_cast<size_t>(e)];
                    j = cpu::ExpertJobMulti();
                    j.blob = arena.ptr + bs.expert_idx[static_cast<size_t>(e)] * ebytes;
                    j.nt = bs.nt[static_cast<size_t>(e)];
                    for (int tok = 0; tok < j.nt; ++tok) {
                        j.nact[tok] = nact[static_cast<size_t>(tok)].data();
                        j.act[tok] = &qact[static_cast<size_t>(tok)];
                        j.out[tok] = out.data() + (static_cast<size_t>(e) * static_cast<size_t>(cpu::MAXT) +
                                                   static_cast<size_t>(tok)) * static_cast<size_t>(cpu::H);
                        std::fill(j.out[tok], j.out[tok] + cpu::H, 0.0f);
                    }
                }
                if (use_prefetch && avx2_ok) {
                    pool.prefetch_next(q, pf_x.data(), res_row.data());
                }
                pool.run_split_multi_native(fmt, jobs.data(), bs.n);
                for (int e = 0; e < bs.n; ++e) {
                    for (int tok = 0; tok < jobs[static_cast<size_t>(e)].nt; ++tok) {
                        const float* ptr = jobs[static_cast<size_t>(e)].out[tok];
                        for (int i = 0; i < cpu::H; ++i) {
                            if (!std::isfinite(ptr[i])) {
                                CHECK_MSG(false, std::string("non-finite ExpertPool output in ") + af.name);
                                return 0;
                            }
                        }
                        h = fnv1a_update(ptr, sizeof(float) * static_cast<size_t>(cpu::H), h);
                    }
                }
            }

            if (use_prefetch && avx2_ok) {
                // Explicitly exercise prefetch_next -> drain_prefetch abort/park handshake.
                pool.prefetch_next(q, pf_x.data(), res_row.data());
                const double t0 = now_ms();
                pool.drain_prefetch();
                drain_pf_ms = now_ms() - t0;
                CHECK(drain_pf_ms < 5000.0);
                // Second drain_prefetch on idle pool must be a fast no-op.
                pool.drain_prefetch();
            }

            pool.phase_ms(wp, dr, rp);
            return h;
        };

        double unused_drain = 0.0;
        pt.static_hash = run_arm(/*static_slices=*/true, /*use_prefetch=*/false,
                                 pt.static_wait_park_ms, pt.static_drain_ms, pt.static_repark_ms, unused_drain);
        pt.decoupled_hash = run_arm(/*static_slices=*/false, /*use_prefetch=*/true,
                                    pt.decoupled_wait_park_ms, pt.decoupled_drain_ms, pt.decoupled_repark_ms,
                                    pt.drain_prefetch_ms);

        pt.parity_ok = (pt.static_hash != 0) && (pt.static_hash == pt.decoupled_hash);
        CHECK_MSG(pt.parity_ok, "FNV-1a parity mismatch between static_slices=true and decoupled L3 prefetch on " + pt.name);

        if (!have_reference) {
            reference_hash = pt.static_hash;
            have_reference = true;
        } else {
            CHECK_MSG(pt.static_hash == reference_hash, "FNV-1a parity mismatch across PoolAffinity: " + pt.name);
        }

        results.push_back(pt);
    }

    return results;
}

// ------------------------------------------------------------------------------------------------
// 3. Mock Heterogeneous Intel Topology & Worker Planning
// ------------------------------------------------------------------------------------------------
TopologyTelemetry run_hybrid_topology_checks() {
    TopologyTelemetry t;
    bool ok = true;

    // A. Synthetic Intel Core i9-13900H: 6P (2-way SMT: CPUs 0..11) + 8E (CPUs 12..19) = 14 physical / 20 logical.
    std::vector<cpu::HybridCoreDesc> i9_cores;
    for (int p = 0; p < 6; ++p) {
        i9_cores.push_back({{2 * p, 2 * p + 1}, /*perf=*/1024, /*is_efficiency=*/false, /*is_lowpower=*/false});
    }
    for (int e = 0; e < 8; ++e) {
        i9_cores.push_back({{12 + e}, /*perf=*/600, /*is_efficiency=*/true, /*is_lowpower=*/false});
    }

    const cpu::HybridOrderResult i9_all = cpu::order_hybrid_cores(i9_cores, /*skip_first=*/true, cpu::PoolAffinity::All);
    const cpu::HybridOrderResult i9_auto = cpu::order_hybrid_cores(i9_cores, /*skip_first=*/true, cpu::PoolAffinity::Auto);
    const cpu::HybridOrderResult i9_p = cpu::order_hybrid_cores(i9_cores, /*skip_first=*/true, cpu::PoolAffinity::PCores);

    ok = ok && (i9_all.host_core == 0 && i9_all.host_sibling == 1);
    ok = ok && (i9_all.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19}));
    ok = ok && (i9_auto.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 3, 5, 7, 9, 11}));
    ok = ok && (i9_p.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 3, 5, 7, 9, 11}));
    CHECK(ok);

    // pool_dynamic_dep_opt_in truth table
    CHECK(cpu::pool_dynamic_dep_opt_in(nullptr, "0", "1"));
    CHECK(cpu::pool_dynamic_dep_opt_in("1", "0", "1"));
    CHECK(!cpu::pool_dynamic_dep_opt_in("0", "0", "1"));
    CHECK(!cpu::pool_dynamic_dep_opt_in("1", "1", "1"));
    CHECK(!cpu::pool_dynamic_dep_opt_in("1", "0", nullptr));
    CHECK(!cpu::pool_dynamic_dep_opt_in("1", "0", "0"));

    cpu::PoolPlanInput i9_in;
    i9_in.logical = 20;
    i9_in.cores_per_package = {14};
    i9_in.p_cores = 6;
    i9_in.e_cores = 8;
    i9_in.lp_e_cores = 0;

    i9_in.affinity = cpu::PoolAffinity::All;
    i9_in.dynamic_dep = false;
    t.i9_default_workers = cpu::plan_pool_workers(i9_in).workers;
    CHECK(t.i9_default_workers == 9);  // 5 non-host P + 4 (half of 8 E)

    i9_in.dynamic_dep = cpu::pool_dynamic_dep_opt_in("1", "0", "1");
    t.i9_dynamic_dep_workers = cpu::plan_pool_workers(i9_in).workers;
    CHECK(t.i9_dynamic_dep_workers == 13);  // 5 non-host P + 8 non-LP E

    i9_in.affinity = cpu::PoolAffinity::PCores;
    i9_in.dynamic_dep = false;
    t.i9_pcores_workers = cpu::plan_pool_workers(i9_in).workers;
    CHECK(t.i9_pcores_workers == 5);  // 5 non-host P

    // B. Synthetic Meteor/Arrow Lake-H: 6P + 8E + 2LP-E (6 P SMT + 8 std E + 2 LP-E = 16 physical / 22 logical).
    std::vector<cpu::HybridCoreDesc> mtl_cores;
    for (int p = 0; p < 6; ++p) {
        mtl_cores.push_back({{2 * p, 2 * p + 1}, /*perf=*/1024, /*is_efficiency=*/false, /*is_lowpower=*/false});
    }
    // Intentionally insert LP-E cores before standard E-cores to verify sorting puts LP-E strictly last.
    mtl_cores.push_back({{20}, /*perf=*/300, /*is_efficiency=*/true, /*is_lowpower=*/true});
    mtl_cores.push_back({{21}, /*perf=*/300, /*is_efficiency=*/true, /*is_lowpower=*/true});
    for (int e = 0; e < 8; ++e) {
        mtl_cores.push_back({{12 + e}, /*perf=*/600, /*is_efficiency=*/true, /*is_lowpower=*/false});
    }

    const cpu::HybridOrderResult mtl_all = cpu::order_hybrid_cores(mtl_cores, /*skip_first=*/true, cpu::PoolAffinity::All);
    const bool mtl_order_ok =
        (mtl_all.host_core == 0 && mtl_all.host_sibling == 1) &&
        (mtl_all.worker_cores == std::vector<int>({2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}));
    CHECK(mtl_order_ok);
    ok = ok && mtl_order_ok;

    cpu::PoolPlanInput mtl_in;
    mtl_in.logical = 22;
    mtl_in.cores_per_package = {16};
    mtl_in.p_cores = 6;
    mtl_in.e_cores = 10;    // 8 standard E + 2 LP-E (lp_e_cores is a subset of e_cores)
    mtl_in.lp_e_cores = 2;
    mtl_in.affinity = cpu::PoolAffinity::All;
    mtl_in.dynamic_dep = cpu::pool_dynamic_dep_opt_in("1", "0", "1");
    t.mtl_dynamic_dep_workers = cpu::plan_pool_workers(mtl_in).workers;
    CHECK(t.mtl_dynamic_dep_workers == 13);  // 5 non-host P + 8 standard E (2 LP-E excluded)

    t.ordering_ok = ok;
    return t;
}

// ------------------------------------------------------------------------------------------------
// 4. NVMe/PLE Paging Overhead & Host Memory Limits
// ------------------------------------------------------------------------------------------------
PlePagingTelemetry run_ple_paging_and_memory_limit_checks() {
    PlePagingTelemetry t;

    // A. Host memory limit integration (set_memory_limit_bytes + sample_host_memory)
    core::set_memory_limit_bytes(0);
    const auto base_mem = core::sample_host_memory();
    if (base_mem) {
        const uint64_t tight_limit = 512ULL * kMiB;
        core::set_memory_limit_bytes(tight_limit);
        const auto capped = core::sample_host_memory();
        t.memory_limit_ok = capped.has_value() && capped->limit <= tight_limit;
        CHECK(t.memory_limit_ok);
        core::set_memory_limit_bytes(0);
    } else {
        t.memory_limit_ok = true;  // platform without /proc/meminfo
    }

    // B. Temporary-file PLE row paging & row-cache hit reuse
    constexpr uint64_t kHeader = 192;
    constexpr uint32_t kRows = 4096;
    constexpr uint32_t kRowBytes = ng::ROW_BYTES;  // 90 B IQ4_NL row

    ScopedTempFile tmp;
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    tmp.path = std::filesystem::temp_directory_path() /
               ("strata_deep_context_8gb_ple_" + std::to_string(pid) + ".bin");

    {
        std::ofstream f(tmp.path, std::ios::binary);
        CHECK_MSG(static_cast<bool>(f), "failed to create temp PLE file");
        std::vector<uint8_t> head(kHeader, 0xAB);
        f.write(reinterpret_cast<const char*>(head.data()), static_cast<std::streamsize>(head.size()));
        std::vector<uint8_t> row(kRowBytes);
        for (uint32_t r = 0; r < kRows; ++r) {
            expected_ple_row(r, kRowBytes, row.data());
            f.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(kRowBytes));
        }
        CHECK(static_cast<bool>(f));
    }

    ng::PleReader rd;
    std::string err;
    const bool opened = rd.open(tmp.path.string(), kHeader, kRows, /*max_inflight=*/16,
                                /*cache_rows=*/2048, err, /*io_thread=*/true, kRowBytes);
    CHECK_MSG(opened, "PleReader::open failed: " + err);
    if (!opened) return t;

    auto verify_batch = [&](const std::vector<uint32_t>& rows, double& elapsed_ms) -> bool {
        std::vector<uint8_t> out(rows.size() * kRowBytes, 0xCC);
        std::string cerr;
        const double t0 = now_ms();
        const auto ticket = rd.issue(rows.data(), rows.size(), out.data());
        const bool ok = rd.collect(ticket, cerr);
        elapsed_ms = now_ms() - t0;
        CHECK_MSG(ok, "PleReader::collect failed: " + cerr);
        if (!ok) return false;
        std::vector<uint8_t> want(kRowBytes);
        for (size_t i = 0; i < rows.size(); ++i) {
            expected_ple_row(rows[i], kRowBytes, want.data());
            if (std::memcmp(want.data(), &out[i * kRowBytes], kRowBytes) != 0) {
                CHECK_MSG(false, "PLE row data mismatch at row " + std::to_string(rows[i]));
                return false;
            }
        }
        return true;
    };

    // Cold batch: 64 distinct rows spread across different 4 KiB pages (4 tokens x 16 heads).
    std::vector<uint32_t> batch_a(64);
    for (uint32_t i = 0; i < 64; ++i) batch_a[i] = (i * 59u) % kRows;

    const ng::ReaderStats s0 = rd.snapshot();
    verify_batch(batch_a, t.cold_ms);
    const ng::ReaderStats s1 = rd.snapshot();
    t.cold_reads = s1.reads - s0.reads;
    CHECK(t.cold_reads > 0);
    CHECK(s1.cache_hits == s0.cache_hits);

    // Warm batch: exact same 64 rows -> 100% row-cache hit reuse, 0 additional disk reads.
    verify_batch(batch_a, t.warm_ms);
    const ng::ReaderStats s2 = rd.snapshot();
    t.warm_reads = s2.reads - s1.reads;
    t.warm_cache_hits = s2.cache_hits - s1.cache_hits;
    CHECK(t.warm_reads == 0);
    CHECK(t.warm_cache_hits == batch_a.size());

    // Partial-hit batch: 32 cached rows from batch_a + 32 new cold rows.
    std::vector<uint32_t> batch_partial(64);
    for (uint32_t i = 0; i < 32; ++i) batch_partial[i] = batch_a[i];
    for (uint32_t i = 0; i < 32; ++i) batch_partial[32 + i] = (1000u + i * 61u) % kRows;
    verify_batch(batch_partial, t.partial_ms);
    const ng::ReaderStats s3 = rd.snapshot();
    t.partial_cache_hits = s3.cache_hits - s2.cache_hits;
    CHECK(t.partial_cache_hits >= 32);

    rd.close();
    return t;
}

std::string hex64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

bool write_json(const std::string& path,
                bool passed,
                double arena_mb,
                int calls,
                const BudgetTelemetry& b,
                const std::vector<PoolAffinityTelemetry>& pool,
                const TopologyTelemetry& topo,
                const PlePagingTelemetry& ple,
                double rss_mib,
                double elapsed_ms) {
    std::ofstream out(path);
    if (!out) return false;
    out << std::fixed << std::setprecision(3);
    out << "{\n";
    out << "  \"passed\": " << (passed ? "true" : "false") << ",\n";
    out << "  \"config\": {\n";
    out << "    \"arena_mb\": " << arena_mb << ",\n";
    out << "    \"calls\": " << calls << "\n";
    out << "  },\n";
    out << "  \"budget_ledger\": {\n";
    out << "    \"allocatable_vram_mib\": " << core::k8GbAllocatableVramMib << ",\n";
    out << "    \"max_peak_vram_mib\": " << core::k8GbMaxPeakVramMib << ",\n";
    out << "    \"min_expert_slots\": " << core::k8GbMinExpertSlots << ",\n";
    out << "    \"host_ram_total_gib\": " << kHostRamTotalGib << ",\n";
    out << "    \"host_rss_ceiling_gib\": " << kHostRssCeilingGib << ",\n";
    out << "    \"qwen4_iq4_256k\": {\n";
    out << "      \"vram_kv_pools_mib\": " << b.q4_vram_kv_pools_mib << ",\n";
    out << "      \"qsa_state_vram_mib\": " << b.q4_qsa_state_vram_mib << ",\n";
    out << "      \"dflash2_reserve_mib\": " << b.q4_dflash2_reserve_mib << ",\n";
    out << "      \"resident_experts_mib\": " << b.q4_resident_experts_mib << ",\n";
    out << "      \"resident_slots\": " << b.q4_resident_slots << ",\n";
    out << "      \"total_peak_vram_mib\": " << b.q4_total_peak_vram_mib << ",\n";
    out << "      \"host_kv_gib\": " << b.q4_host_kv_gib << ",\n";
    out << "      \"host_total_rss_gib\": " << b.q4_host_total_rss_gib << "\n";
    out << "    },\n";
    out << "    \"qwen36_262k_k8v4\": {\n";
    out << "      \"vram_kv_mib\": " << b.q36_vram_kv_mib << ",\n";
    out << "      \"vram_stage_mib\": " << b.q36_vram_stage_mib << ",\n";
    out << "      \"vram_scratch16_mib\": " << b.q36_vram_scratch16_mib << ",\n";
    out << "      \"vram_splitk_mib\": " << b.q36_vram_splitk_mib << ",\n";
    out << "      \"vram_kv_total_mib\": " << b.q36_vram_kv_total_mib << ",\n";
    out << "      \"host_kv_gib\": " << b.q36_host_kv_gib << ",\n";
    out << "      \"host_total_rss_gib\": " << b.q36_host_total_rss_gib << "\n";
    out << "    }\n";
    out << "  },\n";
    out << "  \"expert_pool\": [\n";
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& p = pool[i];
        out << "    {\n";
        out << "      \"affinity\": \"" << p.name << "\",\n";
        out << "      \"workers\": " << p.workers << ",\n";
        out << "      \"static_hash\": \"" << hex64(p.static_hash) << "\",\n";
        out << "      \"decoupled_hash\": \"" << hex64(p.decoupled_hash) << "\",\n";
        out << "      \"parity_ok\": " << (p.parity_ok ? "true" : "false") << ",\n";
        out << "      \"static_phase_ms\": {\"wait_park\": " << p.static_wait_park_ms
            << ", \"drain\": " << p.static_drain_ms << ", \"repark\": " << p.static_repark_ms << "},\n";
        out << "      \"decoupled_phase_ms\": {\"wait_park\": " << p.decoupled_wait_park_ms
            << ", \"drain\": " << p.decoupled_drain_ms << ", \"repark\": " << p.decoupled_repark_ms << "},\n";
        out << "      \"drain_prefetch_ms\": " << p.drain_prefetch_ms << "\n";
        out << "    }" << (i + 1 < pool.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"hybrid_topology\": {\n";
    out << "    \"i9_13900h_default_workers\": " << topo.i9_default_workers << ",\n";
    out << "    \"i9_13900h_dynamic_dep_workers\": " << topo.i9_dynamic_dep_workers << ",\n";
    out << "    \"i9_13900h_pcores_workers\": " << topo.i9_pcores_workers << ",\n";
    out << "    \"mtl_6p8e2lpe_dynamic_dep_workers\": " << topo.mtl_dynamic_dep_workers << ",\n";
    out << "    \"ordering_ok\": " << (topo.ordering_ok ? "true" : "false") << "\n";
    out << "  },\n";
    out << "  \"ple_paging\": {\n";
    out << "    \"memory_limit_ok\": " << (ple.memory_limit_ok ? "true" : "false") << ",\n";
    out << "    \"cold_ms\": " << ple.cold_ms << ",\n";
    out << "    \"warm_ms\": " << ple.warm_ms << ",\n";
    out << "    \"partial_ms\": " << ple.partial_ms << ",\n";
    out << "    \"cold_reads\": " << ple.cold_reads << ",\n";
    out << "    \"warm_reads\": " << ple.warm_reads << ",\n";
    out << "    \"warm_cache_hits\": " << ple.warm_cache_hits << ",\n";
    out << "    \"partial_cache_hits\": " << ple.partial_cache_hits << "\n";
    out << "  },\n";
    out << "  \"process\": {\n";
    out << "    \"peak_rss_mib\": " << rss_mib << ",\n";
    out << "    \"elapsed_ms\": " << elapsed_ms << "\n";
    out << "  }\n";
    out << "}\n";
    return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
    double arena_mb = 64.0;
    int calls = 12;
    int workers = 0;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (a == "--arena-mb") {
            const char* v = next_val();
            if (!v) { std::fprintf(stderr, "missing value for --arena-mb\n"); return 2; }
            arena_mb = std::max(8.0, std::atof(v));
        } else if (a == "--calls") {
            const char* v = next_val();
            if (!v) { std::fprintf(stderr, "missing value for --calls\n"); return 2; }
            calls = std::max(1, std::atoi(v));
        } else if (a == "--workers") {
            const char* v = next_val();
            if (!v) { std::fprintf(stderr, "missing value for --workers\n"); return 2; }
            workers = std::atoi(v);
        } else if (a == "--json") {
            const char* v = next_val();
            if (!v) { std::fprintf(stderr, "missing value for --json\n"); return 2; }
            json_path = v;
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: deep_context_8gb_guard [--arena-mb N] [--calls N] [--workers N] [--json PATH]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    const double t_start = now_ms();

    const BudgetTelemetry budget = run_budget_ledger();
    const std::vector<PoolAffinityTelemetry> pool = run_expert_pool_checks(arena_mb, calls, workers);
    const TopologyTelemetry topo = run_hybrid_topology_checks();
    const PlePagingTelemetry ple = run_ple_paging_and_memory_limit_checks();

    const double rss_mib = peak_rss_mib();
    const double rss_ceiling_mib = is_sanitizer_build() ? 2048.0 : 512.0;
    if (rss_mib > 0.0) {
        CHECK_MSG(rss_mib < rss_ceiling_mib,
                  "peak RSS " + std::to_string(rss_mib) + " MiB exceeded " + std::to_string(rss_ceiling_mib) + " MiB");
    }

    const double elapsed_ms = now_ms() - t_start;
    const bool passed = (g_failures == 0);

    if (!json_path.empty()) {
        if (!write_json(json_path, passed, arena_mb, calls, budget, pool, topo, ple, rss_mib, elapsed_ms)) {
            std::fprintf(stderr, "FAIL: unable to write JSON telemetry to %s\n", json_path.c_str());
            return 1;
        }
    }

    if (passed) {
        std::printf(
            "deep_context_8gb_guard: PASS (q4 peak=%llu/%llu MiB slots=%lld rss=%.2f GiB | "
            "q36 kv_vram=%.1f MiB rss=%.2f GiB | pool=%zu affinities hash=%s | "
            "ple cold=%.2fms warm=%.2fms hits=%llu | proc_rss=%.1f MiB elapsed=%.0f ms)\n",
            static_cast<unsigned long long>(budget.q4_total_peak_vram_mib),
            static_cast<unsigned long long>(core::k8GbMaxPeakVramMib),
            static_cast<long long>(budget.q4_resident_slots),
            budget.q4_host_total_rss_gib,
            budget.q36_vram_kv_total_mib,
            budget.q36_host_total_rss_gib,
            pool.size(),
            pool.empty() ? "none" : hex64(pool[0].decoupled_hash).c_str(),
            ple.cold_ms,
            ple.warm_ms,
            static_cast<unsigned long long>(ple.warm_cache_hits),
            rss_mib,
            elapsed_ms);
        return 0;
    }

    std::fprintf(stderr, "deep_context_8gb_guard: FAIL (%d failed checks, elapsed=%.0f ms)\n", g_failures, elapsed_ms);
    return 1;
}
