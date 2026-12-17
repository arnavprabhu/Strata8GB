// The indexer's score buffer of a Hy4-Flash prefill chunk (#6744). The runner's work arena holds, besides its other scratch, `chunk x (max_ctx / 4 + 8)` floats
// (the IndexPool scores of every chunk row against every pooled key). It grows with the context: 8.59 GB at a 1M context and a chunk of 8192 (the reporter's
// "HIP error 2 (out of memory)" at the first dalloc after the experts), 4.29 GB at 512K, 1.07 GB at 128K. plan_memory did not count it, so the reserve for the
// buffers was too small at 256K and above and the experts took the memory this buffer needed. Plain arithmetic: no GPU, no HIP header.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hy4 {

inline uint64_t score_buffer_bytes(uint64_t chunk, uint64_t max_ctx) { return chunk * (max_ctx / 4 + 8) * 4ull; }

// The work arena's size in bytes, as Runner::init allocates it: the largest of the activation scratch, the score buffer and the MoE workspace.
inline uint64_t work_arena_bytes(uint64_t activation_bytes, uint64_t chunk, uint64_t max_ctx, uint64_t moe_ws_bytes) {
    return std::max({activation_bytes, score_buffer_bytes(chunk, max_ctx), moe_ws_bytes});
}

// Hard free-VRAM floor kept clear of experts (decimal GB) so compositor, cuBLAS, CUDA Graph, DFly2, and KV growth never page or OOM (#6528, #6693).
inline double wddm_vram_floor_gb(size_t total_bytes, bool is_windows) {
    const double tot_gib = (double)total_bytes / 1073741824.0;
    if (is_windows) {
        if (tot_gib >= 30.0) return 2.15;   // 2.00 GiB
        if (tot_gib >= 20.0) return 1.61;   // 1.50 GiB
        if (tot_gib >= 11.0) return 1.074;  // 1.00 GiB
        if (tot_gib >= 5.5)  return 0.644;  // 600 MiB
        return 0.483;                       // 450 MiB
    }
    if (tot_gib >= 30.0) return 2.15;   // 2.00 GiB
    if (tot_gib >= 20.0) return 1.074;  // 1.00 GiB
    if (tot_gib >= 11.0) return 0.65;
    if (tot_gib >= 5.5)  return 0.35;
    return 0.25;
}

inline double wddm_vram_floor_gb(size_t total_bytes) {
#ifdef _WIN32
    return wddm_vram_floor_gb(total_bytes, true);
#else
    return wddm_vram_floor_gb(total_bytes, false);
#endif
}

struct PlanInput {
    int max_ctx = 131072;
    int chunk = 0;                // <= 0: auto-select
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;      // 0: use total_bytes
    double trunk_gb = 5.92;       // Section 1 byte_length / 1e9
    double sec4_gb = 0.0;         // Section 4 byte_length / 1e9
    bool is_windows = false;
    bool is_cuda = true;          // HY4_CUDA: 0.12 GB cublas_gb vs 0.0 on HIP
    bool multi_gpu = false;
    bool has_vision = false;
    int n_peers = 0;
    uint64_t min_peer_total = 0;
    bool has_draft = true;
    bool embed_vram = false;      // HY4_EMBED_VRAM
    bool kv_q8 = false;           // HY4_KV_Q8
    bool kv_no_grow = false;      // HY4_KV_NO_GROW
    int kv_init_override = 0;     // HY4_KV_INIT_SLOTS (> 0 when set)
    bool kv_host_set = false;     // HY4_KV_HOST set in env
    int kv_host_override = 0;     // atoi(HY4_KV_HOST)
};

struct PlanResult {
    int chunk = 0;
    int init_slots = 0;
    int kv_step = 16384;
    bool elastic_kv = false;
    bool elastic_init_capped = false;
    bool host_embed = false;
    bool kv_q8 = false;
    int mask = 0;
    long dev_pos = 0;
    double tot_gb = 0.0;
    double free_gb = 0.0;
    double trunk_gb = 0.0;
    double work_gb = 0.0;
    double kv_init_gb = 0.0;
    double full_kv_gb = 0.0;
    double dfly_gb = 0.0;
    double wddm_floor_gb = 0.0;
    double host_kv_gb = 0.0;
    double host_need_gb = 0.0;
    double reserve_gb = 0.0;      // decimal GB
    double reserve_gib = 0.0;     // binary GiB (written to HY4_RESERVE_GB)
};

// Pure GPU-free Hy4-Flash memory planning arithmetic shared by plan_memory() (hy4_gpu_model.hip.h) and CPU-only parity tests.
inline PlanResult compute_plan_memory(const PlanInput& in) {
    PlanResult r;
    const double GB = 1e9;
    const double tot = (double)in.total_bytes / GB;
    const double free_gb = (in.free_bytes > 0 && in.free_bytes <= in.total_bytes) ? ((double)in.free_bytes / GB) : tot;
    const double eff_tot = std::min(tot, free_gb + 0.35);
    const double min_card_gb = (in.multi_gpu && in.min_peer_total > 0) ? std::min(tot, (double)in.min_peer_total / GB) : tot;
    const double wddm_floor = wddm_vram_floor_gb((size_t)in.total_bytes, in.is_windows);

    double trunk = in.trunk_gb;
    const bool host_embed = !in.embed_vram && (in.total_bytes < (48ull << 30));
    if (host_embed && trunk > 0.5) trunk -= 0.38;

    const bool kv_q8 = in.kv_q8;
    const double kv_row_b = kv_q8 ? 656.0 : 1152.0;
    const double per_pos = 12.0 * kv_row_b + 12.0 * 512.0 + 12.0 * 64.0;

    int init_slots = in.max_ctx;
    int kv_step = 16384;
    bool elastic_kv = false;
    bool elastic_init_capped = false;
    if (!in.multi_gpu && !in.kv_no_grow && in.total_bytes < (44ull << 30)) {
        elastic_kv = true;
        const int target_init = (tot <= 9.0) ? 4096 : (tot <= 13.5 ? 8192 : 16384);
        kv_step = target_init;
        if (in.max_ctx > target_init) {
            elastic_init_capped = true;
            init_slots = target_init;
            if (in.kv_init_override > 0) init_slots = std::max(2048, std::min(in.max_ctx, in.kv_init_override));
        }
    }

    const double kv_init_gb = (double)((init_slots + 8 + 15) / 16 * 16) * per_pos / GB;
    const double wkv = 0.03;
    const double cublas_gb = in.is_cuda ? 0.12 : 0.0;
    const double dfly_gb = in.has_draft ? 0.28 : 0.0;

    auto est_work_gb = [&](int c) {
        const double arena = (double)work_arena_bytes((uint64_t)(2.0 * c * 16384.0 * 4.0), (uint64_t)c, (uint64_t)in.max_ctx, (uint64_t)((double)c * 16.0 * 1536.0 * 6.0)) / GB;
        return arena + c * 0.195e6 / GB + 0.22 + 30.0 * (512.0 + c) * kv_row_b / GB;
    };

    int chunk = in.chunk;
    if (chunk <= 0) {
        int c = (in.multi_gpu && in.max_ctx >= 98304 && tot < 40.0) ? 2048
              : (tot >= 44.0 ? ((in.max_ctx >= 8192) ? 8192 : 4096)
              : (tot >= 20.0 ? 4096 : (tot >= 11.5 ? 2048 : (tot >= 7.0 ? 1024 : 512))));
        if (in.multi_gpu && min_card_gb < 14.0 && c > 4096) c = 4096;
        if (in.multi_gpu && min_card_gb < 10.0 && c > 2048) c = 2048;
        const double work_cap = (tot >= 15.0) ? 0.22 : (tot >= 7.0 ? 0.16 : 0.14);
        while (c > 256 && est_work_gb(c) > work_cap * eff_tot) c >>= 1;
        while (c > 256 && trunk + est_work_gb(c) + kv_init_gb + wkv + cublas_gb + dfly_gb + wddm_floor > eff_tot) c >>= 1;
        if (in.sec4_gb > 0.0 && c > 4096) {
            const double kv_full = (double)((in.max_ctx + 8 + 15) / 16 * 16) * per_pos / GB;
            if (trunk + in.sec4_gb + est_work_gb(c) + kv_full + wkv + cublas_gb + dfly_gb + wddm_floor > eff_tot &&
                trunk + in.sec4_gb + est_work_gb(c >> 1) + kv_full + wkv + cublas_gb + dfly_gb + wddm_floor <= eff_tot)
                c >>= 1;
        }
        chunk = c;
    }

    const double slots = (double)((in.max_ctx + 8 + 15) / 16 * 16);
    const double rows = 12.0 * slots * kv_row_b / GB;
    const double pivg = 12.0 * (double)in.max_ctx * 512.0 / GB + 12.0 * (double)(in.max_ctx / 4 + 8) * 256.0 / GB;
    const double work_gb = est_work_gb(chunk);

    const double trunk_in_vram = (eff_tot < trunk + wddm_floor + 0.50) ? 0.0 : trunk;
    int mask = 0;
    if (trunk_in_vram + work_gb + pivg + rows + wkv + cublas_gb + dfly_gb + wddm_floor > eff_tot) mask |= 1;
    long dev_pos = 0;
    if ((mask & 1) && !in.kv_host_set) {
        const double avail = eff_tot - trunk_in_vram - work_gb - wkv - cublas_gb - dfly_gb - wddm_floor;
        dev_pos = avail > 0 ? (long)(avail * GB / per_pos) / 1024 * 1024 : 0;
        if (dev_pos >= 4096 && dev_pos < in.max_ctx && trunk_in_vram > 0.0) {
            mask &= ~1;
        } else {
            dev_pos = 0;
        }
    }
    if (in.kv_host_set) mask = in.kv_host_override;

    const double host_kv = ((mask & 1) || dev_pos) ? (rows + (dev_pos ? pivg : 0.0)) : 0.0;
    const double host_emb = host_embed ? 0.40 : 0.0;
    const double host_trunk = (trunk_in_vram == 0.0) ? trunk : 0.0;
    const double host_bounce = (tot < 48.0) ? ((tot >= 20.0) ? 0.82 : ((tot >= 10.0) ? 0.28 : 0.22)) : 0.0;
    const double host_need = host_kv + host_emb + host_trunk + host_bounce + 0.35;

    const double full_kv_gb = rows + pivg;
    const double kv_res = (mask & 1) ? 0.0
                        : (dev_pos ? (dev_pos * per_pos / GB)
                        : ((init_slots < in.max_ctx && tot < 30.0) ? kv_init_gb : full_kv_gb));
    const double pf_res = (mask != 0 || tot >= 64.0) ? 0.0
                        : (tot >= 21.5 ? 0.82 : (tot >= 14.5 ? 0.56 : (tot >= 10.0 ? 0.34 : 0.22)));
    const double vis_res = (in.multi_gpu && in.has_vision) ? 1.15 : 0.0;
    const int eff_peers = std::max(in.n_peers, in.multi_gpu ? 1 : 0);
    const double peer_graph_res = in.multi_gpu ? ((double)eff_peers * ((double)chunk * 1536.0 * 4.0 / GB + 0.05) + 0.30) : 0.0;
    const double reserve_gb = work_gb + kv_res + wkv + cublas_gb + dfly_gb + pf_res + vis_res + peer_graph_res + wddm_floor;
    const double reserve_gib = reserve_gb / 1.073741824;

    r.chunk = chunk;
    r.init_slots = init_slots;
    r.kv_step = kv_step;
    r.elastic_kv = elastic_kv;
    r.elastic_init_capped = elastic_init_capped;
    r.host_embed = host_embed;
    r.kv_q8 = kv_q8;
    r.mask = mask;
    r.dev_pos = dev_pos;
    r.tot_gb = tot;
    r.free_gb = free_gb;
    r.trunk_gb = trunk;
    r.work_gb = work_gb;
    r.kv_init_gb = kv_init_gb;
    r.full_kv_gb = full_kv_gb;
    r.dfly_gb = dfly_gb;
    r.wddm_floor_gb = wddm_floor;
    r.host_kv_gb = host_kv;
    r.host_need_gb = host_need;
    r.reserve_gb = reserve_gb;
    r.reserve_gib = reserve_gib;
    return r;
}

}  // namespace hy4
