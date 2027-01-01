// kv_budget_8gb_test: CPU-only regression gate for 256K int8 KV sizing (kv_plan / kv_pool_bytes)
// and 8 GB sm_89 VRAM envelope bounds using include/strata/core/kv_budget.hpp.
// Requires no GPU, no model weights, and no network.
#include "strata/core/kv_budget.hpp"

#include <cstdint>
#include <cstdio>

using namespace strata::core;
using namespace strata::kernels;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main() {
    const ModelGeometry g = q4_lite_geometry();
    const QsaShapes s = qsa_shapes(g);

    // 1. Qwen4-35B-A3B (q4_lite) geometry invariants
    CHECK(g.n_layers == 40);
    CHECK(g.n_qsa_layers() == 10);
    CHECK(g.n_gdn_layers() == 30);
    CHECK(s.n_head == 16);
    CHECK(s.n_head_kv == 2);
    CHECK(s.head_dim == 256);
    CHECK(s.page_size == 4);
    CHECK(kv_q8_bytes_per_cell(s) == 1056);  // 2*256*2 codes + 2*(256/64)*2*2 scales
    CHECK(kv_q4_bytes_per_cell(s) == 576);   // 2*144*2

    // 2. 256K int8 KV with --kv-resident 16384 (iq4-256k production profile)
    const KvBudgetPlan plan = compute_kv_plan(s, k256kMaxCells, k256kDefaultKvResident);
    CHECK(plan.mode == 1);
    CHECK(plan.pages == 65536);
    CHECK(plan.slots == 4096);
    CHECK(plan.pooled_rows == 65538);

    const uint64_t vram_pool_layer = compute_kv_pool_bytes(s, plan.slots, /*hybrid=*/false, /*int8=*/true);
    CHECK(vram_pool_layer == 4096ULL * 4ULL * 1056ULL + 64ULL);   // 17,301,568 B (~16.50 MiB/layer)

    CHECK(compute_kv_block_bytes(s, kKvInt8) == 4224);
    const uint64_t host_layer = compute_layer_kv_host_bytes(s, plan, kKvInt8);
    CHECK(host_layer == 65536ULL * 4224ULL + 1024ULL);   // 276,825,088 B (~264.00 MiB/layer)
    CHECK(host_layer - compute_kv_pool_bytes(s, plan.pages, false, true) == 960);
    CHECK(compute_layer_kv_host_bytes(s, compute_kv_plan(s, k256kMaxCells, 0), kKvInt8) == 0);

    const uint64_t total_vram_kv_pools = vram_pool_layer * static_cast<uint64_t>(g.n_qsa_layers());
    const uint64_t total_host_kv_bytes = compute_session_kv_host_bytes(
        g, k256kMaxCells, k256kDefaultKvResident, /*hybrid=*/false, /*int8=*/true);
    CHECK(total_host_kv_bytes == host_layer * 10ULL);
    CHECK(total_host_kv_bytes == 2768250880ULL);
    const double total_host_kv_gib = static_cast<double>(total_host_kv_bytes) / (1024.0 * 1024.0 * 1024.0);
    CHECK(total_host_kv_gib >= 2.55 && total_host_kv_gib <= 2.60);
    const double total_vram_kv_mib = static_cast<double>(total_vram_kv_pools) / (1024.0 * 1024.0);
    CHECK(total_vram_kv_mib >= 164.0 && total_vram_kv_mib <= 166.0);

    // Full 10-layer QSA VRAM state
    CHECK(qsa_step_bytes() == 16);
    const uint64_t first_state = compute_qsa_state_vram_bytes(
        g, k256kMaxCells, k256kDefaultKvResident, /*with_rope=*/true, /*hybrid=*/false, /*int8=*/true);
    const uint64_t rest_state = compute_qsa_state_vram_bytes(
        g, k256kMaxCells, k256kDefaultKvResident, /*with_rope=*/false, /*hybrid=*/false, /*int8=*/true);
    CHECK(rest_state == 51203728ULL);
    CHECK(first_state == rest_state + 262144ULL * 32ULL * 4ULL * 2ULL);
    const uint64_t session_qsa_vram_bytes = first_state + 9ULL * rest_state;
    CHECK(session_qsa_vram_bytes == 579146144ULL);
    const double session_qsa_vram_mib = static_cast<double>(session_qsa_vram_bytes) / (1024.0 * 1024.0);
    CHECK(session_qsa_vram_mib > 500.0 && session_qsa_vram_mib < 600.0);
    CHECK(compute_qsa_state_vram_bytes(g, k256kMaxCells, k256kDefaultKvResident, false, false, true, false, 0, /*elastic=*/true) == rest_state);
    CHECK(compute_qsa_state_vram_bytes(g, k256kMaxCells, 0, false, false, true, false, 0, /*elastic=*/true) <
          compute_qsa_state_vram_bytes(g, k256kMaxCells, 0, false, false, true, false, 0, /*elastic=*/false));

    // 3. KV mode transitions: unstreamed (mode 0), streamed floor clamp (mode 1), and ring (mode 2)
    const KvBudgetPlan full = compute_kv_plan(s, k256kMaxCells, /*kv_resident=*/0);
    CHECK(full.mode == 0 && full.slots == full.pages);
    const KvBudgetPlan forced_full = compute_kv_plan(s, k256kMaxCells, k256kDefaultKvResident, /*ring_cells=*/-1);
    CHECK(forced_full.mode == 0 && forced_full.slots == forced_full.pages);
    const KvBudgetPlan clamped = compute_kv_plan(s, k256kMaxCells, /*kv_resident=*/1024);
    CHECK(clamped.mode == 1 && clamped.slots == kDefaultKvResidentMin / s.page_size);
    const KvBudgetPlan ring = compute_kv_plan(s, k256kMaxCells, k256kDefaultKvResident, /*ring_cells=*/2048);
    CHECK(ring.mode == 2 && ring.slots == 512 && ring.pooled_rows == 2);

    // Format size ordering at 256K: Q4_0 < K8V4 hybrid < INT8 < FP16
    CHECK(compute_kv_format(true, true, true) == kKvHybrid && compute_kv_format(false, true, true) == kKvQ4);
    CHECK(compute_kv_block_bytes(s, kKvHybrid) == 4ULL * 816ULL && compute_kv_block_bytes(s, kKvQ4) == 4ULL * 576ULL);
    const uint64_t b_q4 = compute_kv_pool_bytes(s, plan.pages, false, false, true);
    const uint64_t b_hyb = compute_kv_pool_bytes(s, plan.pages, true, false, false);
    const uint64_t b_i8 = compute_kv_pool_bytes(s, plan.pages, false, true, false);
    const uint64_t b_f16 = compute_kv_pool_bytes(s, plan.pages, false, false, false);
    CHECK(b_q4 < b_hyb && b_hyb < b_i8 && b_i8 < b_f16);
    CHECK(b_hyb == 65536ULL * 4ULL * 816ULL + 64ULL);

    // 4. 8 GB sm_89 VRAM reserve bounds (7,807 MiB allocatable, 64 MiB reserve -> 7,743 MiB ceiling)
    CHECK(k8GbAllocatableVramMib == 7807);
    CHECK(k8GbMaxPeakVramMib == 7743);
    CHECK(k8GbBaselinePeakVramMib <= k8GbMaxPeakVramMib);
    CHECK(k8GbAllocatableVramMib - k8GbBaselinePeakVramMib == 165);
    CHECK(static_cast<uint64_t>(session_qsa_vram_mib) + k8GbDefaultReserveMib < k8GbAllocatableVramMib);

    if (g_bad == 0) {
        std::printf("kv_budget_8gb_test: ok (256K int8 KV: %.2f MiB VRAM pools / %.2f GiB host, QSA state %.1f MiB, 8 GB ceiling %llu/%llu MiB)\n",
                    total_vram_kv_mib, total_host_kv_gib, session_qsa_vram_mib,
                    static_cast<unsigned long long>(k8GbMaxPeakVramMib),
                    static_cast<unsigned long long>(k8GbAllocatableVramMib));
    }
    return g_bad == 0 ? 0 : 1;
}
