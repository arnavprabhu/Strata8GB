// Unit tests for strata-q36 memory policy, KV_K8V4 layout & reference math, online tiled softmax,
// STRATA_ARENA_PIN_GIB + sample_host_memory pin budgeting, multi-slot GDN checkpoint admission,
// and --kv-resident streaming geometry. CPU only (no GPU required).
#include "strata/core/conversation_memory.hpp"
#include "strata/qwen35/memory_policy.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;

// In-place 256-point normalized Walsh-Hadamard transform (matching fwht256_row in q36_engine.cu).
void fwht256(float x[256]) {
    for (int step = 1; step < 256; step <<= 1) {
        for (int i = 0; i < 256; i += step * 2) {
            for (int j = 0; j < step; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    const float inv = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) x[i] *= inv;
}

// Simple deterministic pseudo-random generator in [-1, 1].
float det_val(uint32_t seed) {
    uint32_t x = seed * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return ((float) (x & 0xFFFFu) / 32767.5f) - 1.0f;
}

// IEEE-754 half round-trip approximation (sufficient for Q4_0 per-block scale parity on CPU).
float round_fp16(float f) {
    // Quantize mantissa to 10 bits (FP16 precision) while keeping exponent range.
    if (f == 0.0f) return 0.0f;
    int exp = 0;
    float m = std::frexp(f, &exp);
    m = std::round(m * 1024.0f) / 1024.0f;
    return std::ldexp(m, exp);
}

void test_kv_mode_layout() {
    using namespace strata::qwen35;
    // Qwen 3.5/3.6 shape: 11 attention layers, 2 KV heads, head_dim = 256.
    constexpr size_t HKV = 2, HD = 256, N_ATTN = 11;

    // Existing modes remain bit-compatible.
    check(kv_k_row_bytes(HD, KV_FP32) == 1024 && kv_v_row_bytes(HD, KV_FP32) == 1024, "fp32 row bytes");
    check(kv_k_scale_bytes(HD, KV_FP32) == 0 && kv_v_scale_bytes(HD, KV_FP32) == 0, "fp32 scale bytes");
    check(kv_k_row_bytes(HD, KV_FP16) == 512 && kv_v_row_bytes(HD, KV_FP16) == 512, "fp16 row bytes");
    check(kv_k_row_bytes(HD, KV_INT8) == 256 && kv_v_row_bytes(HD, KV_INT8) == 256, "int8 row bytes");
    check(kv_k_scale_bytes(HD, KV_INT8) == 4 && kv_v_scale_bytes(HD, KV_INT8) == 4, "int8 scale bytes");
    check(kv_layer_tok_bytes(HKV, HD, KV_INT8) == 1040, "int8 layer tok bytes == 1040");
    check(kv_k_row_bytes(HD, KV_Q4) == 128 && kv_v_row_bytes(HD, KV_Q4) == 128, "q4 row bytes");
    check(kv_k_scale_bytes(HD, KV_Q4) == 16 && kv_v_scale_bytes(HD, KV_Q4) == 16, "q4 scale bytes");
    check(kv_layer_tok_bytes(HKV, HD, KV_Q4) == 576, "q4 layer tok bytes == 576");

    // New k8v4 hybrid mode: K int8 (256 + 4 = 260 B/head), V rotated q4_0 (128 + 16 = 144 B/head) => 404 B/head => 808 B/tok/layer.
    check(kv_k_row_bytes(HD, KV_K8V4) == 256, "k8v4 K row bytes == 256");
    check(kv_k_scale_bytes(HD, KV_K8V4) == 4, "k8v4 K scale bytes == 4");
    check(kv_v_row_bytes(HD, KV_K8V4) == 128, "k8v4 V row bytes == 128");
    check(kv_v_scale_bytes(HD, KV_K8V4) == 16, "k8v4 V scale bytes == 16");
    check(kv_layer_tok_bytes(HKV, HD, KV_K8V4) == 808, "k8v4 layer tok bytes == 808");
    check(kv_layer_tok_bytes(HKV, HD, KV_K8V4) < kv_layer_tok_bytes(HKV, HD, KV_INT8), "k8v4 smaller than int8");
    check(kv_tok_bytes(HKV, HD, N_ATTN, KV_K8V4) == 808 * N_ATTN, "k8v4 total tok bytes");

    check(!kv_requires_hd256(KV_FP32) && !kv_requires_hd256(KV_FP16) && !kv_requires_hd256(KV_INT8),
          "fp32/fp16/int8 do not require hd==256");
    check(kv_requires_hd256(KV_Q4) && kv_requires_hd256(KV_K8V4), "q4 and k8v4 require hd==256");
}

void test_k8v4_reference_parity() {
    // Verify K in INT8 (per-cell FP32 scale) + V in 256-pt FWHT Q4_0 (per-32 FP16 scale)
    // reproduces FP32 attention output accurately, and preserves K scores far better than Q4 K.
    constexpr int HD = 256;
    constexpr int N = 32;
    const float inv_sqrt_hd = 1.0f / std::sqrt((float) HD);

    std::vector<float> q(HD);
    for (int d = 0; d < HD; ++d) q[d] = det_val((uint32_t) (1000 + d));

    std::vector<std::vector<float>> K(N, std::vector<float>(HD));
    std::vector<std::vector<float>> V(N, std::vector<float>(HD));
    for (int t = 0; t < N; ++t) {
        for (int d = 0; d < HD; ++d) {
            K[t][d] = det_val((uint32_t) (2000 + t * HD + d));
            V[t][d] = det_val((uint32_t) (90000 + t * HD + d));
        }
    }

    // Encode K as INT8 + FP32 scale, and V as FWHT256 + Q4_0 + per-32 FP16 scale.
    std::vector<std::vector<int8_t>> kc(N, std::vector<int8_t>(HD));
    std::vector<float> ksc(N);
    std::vector<std::vector<uint8_t>> vc(N, std::vector<uint8_t>(HD / 2));
    std::vector<std::vector<float>> vsc(N, std::vector<float>(HD / 32));

    for (int t = 0; t < N; ++t) {
        float amk = 0.0f;
        for (int d = 0; d < HD; ++d) amk = std::max(amk, std::fabs(K[t][d]));
        const float sk = amk > 0.0f ? amk / 127.0f : 1.0f;
        ksc[t] = sk;
        for (int d = 0; d < HD; ++d) {
            kc[t][d] = (int8_t) std::clamp((int) std::lrintf(K[t][d] / sk), -127, 127);
        }

        float vb[HD];
        for (int d = 0; d < HD; ++d) vb[d] = V[t][d];
        fwht256(vb);
        for (int blk = 0; blk < HD / 32; ++blk) {
            float amv = 0.0f;
            for (int j = 0; j < 32; ++j) amv = std::max(amv, std::fabs(vb[blk * 32 + j]));
            const float sv = round_fp16(amv > 0.0f ? amv / 7.0f : 1.0f);
            vsc[t][blk] = sv;
            for (int j = 0; j < 32; j += 2) {
                const int q0 = std::clamp((int) std::lrintf(vb[blk * 32 + j] / sv), -8, 7);
                const int q1 = std::clamp((int) std::lrintf(vb[blk * 32 + j + 1] / sv), -8, 7);
                vc[t][(blk * 32 + j) >> 1] = (uint8_t) ((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }

    // Reference FP32 attention vs k8v4 split-K attention (linear accumulation in Hadamard basis + inverse FWHT).
    std::vector<float> s_ref(N), s_k8(N);
    float m_ref = -INFINITY, m_k8 = -INFINITY;
    float max_score_err = 0.0f;
    for (int t = 0; t < N; ++t) {
        float a_ref = 0.0f, a_k8 = 0.0f;
        for (int d = 0; d < HD; ++d) {
            a_ref += q[d] * K[t][d];
            a_k8 += q[d] * (float) kc[t][d];
        }
        s_ref[t] = a_ref * inv_sqrt_hd;
        s_k8[t] = a_k8 * ksc[t] * inv_sqrt_hd;
        max_score_err = std::max(max_score_err, std::fabs(s_ref[t] - s_k8[t]));
        m_ref = std::max(m_ref, s_ref[t]);
        m_k8 = std::max(m_k8, s_k8[t]);
    }
    check(max_score_err < 0.01f, "k8v4 INT8 K attention score error < 0.01");

    float l_ref = 0.0f, l_k8 = 0.0f;
    std::vector<float> w_ref(N), w_k8(N);
    for (int t = 0; t < N; ++t) {
        w_ref[t] = std::exp(s_ref[t] - m_ref);
        w_k8[t] = std::exp(s_k8[t] - m_k8);
        l_ref += w_ref[t];
        l_k8 += w_k8[t];
    }

    std::vector<float> o_ref(HD, 0.0f);
    float o_k8[HD] = {};
    for (int t = 0; t < N; ++t) {
        const float pr = w_ref[t] / l_ref;
        const float pk = w_k8[t] / l_k8;
        for (int d = 0; d < HD; ++d) {
            o_ref[d] += pr * V[t][d];
            const int by = vc[t][d >> 1];
            int nib = (by >> ((d & 1) * 4)) & 0xF;
            if (nib > 7) nib -= 16;
            o_k8[d] += pk * vsc[t][d >> 5] * (float) nib;
        }
    }
    fwht256(o_k8);

    double dot = 0.0, nr = 0.0, nk = 0.0;
    for (int d = 0; d < HD; ++d) {
        dot += (double) o_ref[d] * (double) o_k8[d];
        nr += (double) o_ref[d] * (double) o_ref[d];
        nk += (double) o_k8[d] * (double) o_k8[d];
    }
    const double cos_sim = dot / (std::sqrt(nr) * std::sqrt(nk));
    check(cos_sim > 0.995, "k8v4 attention output cosine similarity > 0.995 vs fp32");
}

void test_online_tiled_softmax_parity() {
    // Verify the tiled online log-sum-exp algorithm used by k_attn_tile_softmax16 + k_attn_tile_norm_gate
    // matches full-context causal softmax across multiple tiles, including tiles beyond qpos (n_valid == 0).
    constexpr int HD = 16;
    constexpr int P = 100;
    constexpr int T = 12;
    constexpr int p0 = 88; // queries at positions 88..99
    constexpr int tile_cells = 32;
    const float scale = 1.0f / std::sqrt((float) HD);

    std::vector<float> Q(T * HD), K(P * HD), V(P * HD), G(T * HD);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = det_val((uint32_t) (500 + i));
    for (size_t i = 0; i < K.size(); ++i) K[i] = det_val((uint32_t) (5000 + i));
    for (size_t i = 0; i < V.size(); ++i) V[i] = det_val((uint32_t) (15000 + i));
    for (size_t i = 0; i < G.size(); ++i) G[i] = det_val((uint32_t) (25000 + i));

    auto sigm = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };

    // Reference full-context causal attention + gate
    std::vector<float> ref(T * HD, 0.0f);
    for (int t = 0; t < T; ++t) {
        const int qpos = p0 + t;
        std::vector<float> sc(qpos + 1);
        float mx = -INFINITY;
        for (int p = 0; p <= qpos; ++p) {
            float a = 0.0f;
            for (int d = 0; d < HD; ++d) a += Q[t * HD + d] * K[p * HD + d];
            sc[p] = a * scale;
            mx = std::max(mx, sc[p]);
        }
        float sum = 0.0f;
        for (int p = 0; p <= qpos; ++p) {
            sc[p] = std::exp(sc[p] - mx);
            sum += sc[p];
        }
        for (int d = 0; d < HD; ++d) {
            float acc = 0.0f;
            for (int p = 0; p <= qpos; ++p) acc += (sc[p] / sum) * V[p * HD + d];
            ref[t * HD + d] = acc * sigm(G[t * HD + d]);
        }
    }

    // Tiled online softmax (exact algorithm of k_attn_tile_softmax16 + k_attn_tile_norm_gate)
    std::vector<float> out(T * HD, 0.0f);
    std::vector<float> tile_m(T, -INFINITY), tile_l(T, 0.0f);
    for (int tile_start = 0; tile_start < P; tile_start += tile_cells) {
        const int tile_len = std::min(tile_cells, P - tile_start);
        for (int t = 0; t < T; ++t) {
            const int qpos = p0 + t;
            const int n_valid = std::min(tile_len, std::max(0, qpos - tile_start + 1));
            if (n_valid <= 0) continue;
            std::vector<float> sc(tile_len, 0.0f);
            float mx = -INFINITY;
            for (int p = 0; p < n_valid; ++p) {
                float a = 0.0f;
                for (int d = 0; d < HD; ++d) a += Q[t * HD + d] * K[(tile_start + p) * HD + d];
                sc[p] = a * scale;
                mx = std::max(mx, sc[p]);
            }
            float m_new = mx;
            float alpha_prev = 0.0f;
            if (tile_start > 0) {
                const float m_old = tile_m[t];
                m_new = std::max(m_old, mx);
                alpha_prev = std::exp(m_old - m_new);
                for (int d = 0; d < HD; ++d) out[t * HD + d] *= alpha_prev;
            }
            float sum = 0.0f;
            for (int p = 0; p < n_valid; ++p) {
                const float e = std::exp(sc[p] - m_new);
                sum += e;
                for (int d = 0; d < HD; ++d) out[t * HD + d] += e * V[(tile_start + p) * HD + d];
            }
            tile_m[t] = m_new;
            tile_l[t] = (tile_start > 0 ? tile_l[t] * alpha_prev : 0.0f) + sum;
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < HD; ++d) out[t * HD + d] = (out[t * HD + d] / tile_l[t]) * sigm(G[t * HD + d]);
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - out[i]));
    check(max_err < 1e-5f, "online tiled softmax matches full-context softmax within 1e-5");
}

void test_arena_pin_budget_and_memory_limit() {
    using namespace strata::qwen35;
    check(parse_arena_pin_gib(nullptr) == -1, "parse unset == -1");
    check(parse_arena_pin_gib("") == -1, "parse empty == -1");
    check(parse_arena_pin_gib("none") == -3, "parse none == -3");
    check(parse_arena_pin_gib("auto") == -2, "parse auto == -2");
    check(parse_arena_pin_gib("0") == 0, "parse 0 == 0");
    check(parse_arena_pin_gib("12") == 12, "parse 12 == 12");
    // the host-RAM cap is opt-in when non-streaming: unset and no memory limit pins what the driver takes
    check(!arena_pin_host_cap_applies(-1, false), "unset STRATA_ARENA_PIN_GIB, no memory limit: no host-RAM cap");
    check(!arena_pin_host_cap_applies(-1, false, false),
          "unset STRATA_ARENA_PIN_GIB, no memory limit, non-streaming: no host-RAM cap");
    check(arena_pin_host_cap_applies(-1, false, true),
          "--kv-resident streaming automatically enables host-RAM cap even when STRATA_ARENA_PIN_GIB is unset");
    check(arena_pin_host_cap_applies(-1, true), "--memory-limit-mib turns the host-RAM cap on");
    check(arena_pin_host_cap_applies(-1, true, false), "--memory-limit-mib turns the host-RAM cap on (non-streaming)");
    check(arena_pin_host_cap_applies(-2, false) && arena_pin_host_cap_applies(0, false) &&
              arena_pin_host_cap_applies(12, false) && arena_pin_host_cap_applies(-3, false),
          "STRATA_ARENA_PIN_GIB=auto / 0 / N / none is an explicit choice");
    {
        const auto p = plan_arena_pin_budget(20 * GiB, std::nullopt, 4 * GiB, -1);
        check(!p.host_capped && p.cap_bytes == 20 * GiB, "default: the whole arena may be pinned");
    }

    // 20 GiB expert arena on a 30 GiB host with 12 GiB available and 4 GiB headroom -> capped at 8 GiB.
    {
        const auto p = plan_arena_pin_budget(20 * GiB, 12 * GiB, 4 * GiB, -1);
        check(!p.explicit_none && p.host_capped && p.cap_bytes == 8 * GiB,
              "arena pin budget capped by host_avail - headroom");
    }
    // Streaming --kv-resident reserves host_kv_total in pin_headroom so pinned experts leave room for host KV.
    {
        const uint64_t host_kv_total = 3 * GiB;
        const uint64_t pin_headroom = 2 * GiB + host_kv_total;
        const auto p = plan_arena_pin_budget(20 * GiB, 12 * GiB, pin_headroom, -1);
        check(!p.explicit_none && p.host_capped && p.cap_bytes == 7 * GiB,
              "streaming pin_headroom reserves host_kv_total alongside OS/checkpoint headroom");
    }
    // STRATA_ARENA_PIN_GIB=none -> 0 bytes pinned.
    {
        const auto p = plan_arena_pin_budget(20 * GiB, 28 * GiB, 4 * GiB, -3);
        check(p.explicit_none && p.cap_bytes == 0, "STRATA_ARENA_PIN_GIB=none pins 0 bytes");
    }
    // Explicit GiB cap lower than host available.
    {
        const auto p = plan_arena_pin_budget(20 * GiB, 28 * GiB, 4 * GiB, 6);
        check(!p.explicit_none && !p.host_capped && p.cap_bytes == 6 * GiB,
              "explicit STRATA_ARENA_PIN_GIB=6 caps arena pinning at 6 GiB");
    }
    // Verify set_memory_limit_bytes + sample_host_memory integration.
    strata::core::set_memory_limit_bytes(0);
    const auto base = strata::core::sample_host_memory();
    if (base) {
        const uint64_t tiny_limit = 512 * MiB;
        strata::core::set_memory_limit_bytes(tiny_limit);
        const auto capped = strata::core::sample_host_memory();
        check(capped.has_value() && capped->limit <= tiny_limit,
              "set_memory_limit_bytes caps sample_host_memory().limit");
        strata::core::set_memory_limit_bytes(0);
    }
}

void test_gdn_checkpoint_admission() {
    using namespace strata::qwen35;
    // 60 MiB per checkpoint, 32 ring entries, 4 sessions => 7680 MiB requested (~7.5 GiB).
    constexpr uint64_t ckpt_bytes = 60 * MiB;
    {
        const auto p = plan_gdn_checkpoints(32, ckpt_bytes, 4, 24 * GiB, 4 * GiB);
        check(!p.shrunk && p.admitted_n == 32 && p.total_bytes == ckpt_bytes * 32 * 4,
              "multi-slot GDN checkpoints account for ckpt_bytes * ckpt_n * n_sess when room is ample");
    }
    // Tight host RAM: only 3 GiB available after 2 GiB reserved => 1 GiB room => 1024 / (60 * 4) = 4 entries.
    {
        const auto p = plan_gdn_checkpoints(32, ckpt_bytes, 4, 3 * GiB, 2 * GiB);
        check(p.shrunk && p.admitted_n == 4 && p.total_bytes == ckpt_bytes * 4 * 4,
              "multi-slot GDN checkpoints shrink ckpt_n when host RAM is tight");
    }
    // Zero room => 0 checkpoints admitted rather than OOM.
    {
        const auto p = plan_gdn_checkpoints(16, ckpt_bytes, 4, 1 * GiB, 2 * GiB);
        check(p.shrunk && p.admitted_n == 0 && p.total_bytes == 0,
              "multi-slot GDN checkpoints shrink to 0 when host RAM is exhausted");
    }
}

void test_kv_resident_streaming_plan() {
    using namespace strata::qwen35;
    constexpr size_t HKV = 2, HD = 256, N_ATTN = 11;
    constexpr int CTX_262K = 262144;

    // Default (--kv-resident unset): stream_on == false, vram_cells == ctx.
    {
        const auto p = plan_kv_resident(65536, 0, HKV, HD, N_ATTN, KV_K8V4);
        check(!p.stream_on && p.vram_cells == 65536 && p.host_kv_bytes == 0 && p.stage_bytes == 0,
              "default --kv-resident=0 disables streaming");
    }
    // The default path (fp32 --kv, no --kv-resident) per token: 11 x fp32 K and V + one fp16 K/V copy = 47,104 B, the figure
    // terminal/strata_control/own_path_fit.py (BYTES_PER_TOKEN) gives setup, the start and the app.
    {
        const auto p = plan_kv_resident(65536, 0, HKV, HD, N_ATTN, KV_FP32);
        check(!p.stream_on && p.vram_cells == 65536 && p.tile_cells == 65536, "fp32 default keeps every cell on the card");
        check(p.vram_kv_bytes == 45056ull * 65536 && p.scratch16_bytes == 2048ull * 65536,
              "fp32 default: 45,056 B K/V + 2,048 B fp16 copy per token (own_path_fit BYTES_PER_TOKEN 47,104)");
    }
    // 262K context with --kv k8v4 --kv-resident 16384:
    // VRAM KV = 11 * 808 * 16384 = ~139 MiB, staging = 2 * 808 * 4096 = ~6.3 MiB, k16/v16 = 2*256*4*4096 = 8 MiB.
    // Host KV = 11 * 808 * 262144 = ~2.17 GiB.
    {
        const auto p = plan_kv_resident(CTX_262K, 16384, HKV, HD, N_ATTN, KV_K8V4);
        check(p.stream_on, "262K with --kv-resident 16384 enables streaming");
        check(p.vram_cells == 16384, "resident window == 16384");
        check(p.tile_cells == kKvDefaultTileCells, "tile_cells bounded to 4096");
        check(p.vram_kv_bytes < 160 * MiB, "16K resident k8v4 VRAM KV < 160 MiB");
        check(p.stage_bytes < 16 * MiB, "double-buffered VRAM staging < 16 MiB");
        check(p.scratch16_bytes == 8 * MiB, "k16/v16 scratch bounded to 8 MiB (4096 cells)");
        check(p.host_kv_bytes < 2500 * MiB, "262K k8v4 host KV < 2.5 GiB (fits easily in 30 GB host RAM)");
    }
    // Unaligned resident window aligns down to 256-cell chunks.
    {
        const auto p = plan_kv_resident(65536, 1000, HKV, HD, N_ATTN, KV_K8V4);
        check(p.stream_on && p.vram_cells == 768 && p.tile_cells == 768,
              "unaligned --kv-resident aligns down to kKvChunkCells");
    }
    // kv_cold_end_cells invariants.
    check(kv_cold_end_cells(16384, 16384) == 0, "npos <= vram_cells has 0 cold cells");
    check(kv_cold_end_cells(16385, 16384) == 256, "npos == vram_cells + 1 rounds cold_end up to 256");
    check(kv_cold_end_cells(16640, 16384) == 256, "npos == vram_cells + 256 has cold_end == 256");
    check(kv_cold_end_cells(16641, 16384) == 512, "npos == vram_cells + 257 rounds cold_end up to 512");
    check(kv_cold_end_cells(262144, 16384) == 262144 - 16384, "exact multiple cold_end");
}

void test_splitk_partial_sizing() {
    using namespace strata::qwen35;
    constexpr size_t HKV = 2, HD = 256, N_ATTN = 11;
    constexpr int CTX_262K = 262144;

    check(kSplitKMaxTokens == 8, "kSplitKMaxTokens == 8");
    // 256K context => 1024 chunks; per (head, token, chunk) = (256 + 2) * 4 = 1032 B.
    // n_head = 16: 16 * 8 * 1024 * 1032 = 129 MiB (vs 1032 MiB at 64 tokens -> 903 MiB saved).
    const uint64_t h16_8 = splitk_attn_partial_bytes(CTX_262K, 16, HD);
    const uint64_t h16_64 = splitk_attn_partial_bytes(CTX_262K, 16, HD, 64);
    check(h16_8 == 129 * MiB, "split-K partials at 256K, n_head=16, 8 tokens == 129 MiB");
    check(h16_64 - h16_8 == 903 * MiB, "8-token cap reclaims 903 MiB at 256K for n_head=16");

    // n_head = 32: 32 * 8 * 1024 * 1032 = 258 MiB (vs 2064 MiB at 64 tokens -> 1806 MiB ~= 1.76 GiB saved).
    const uint64_t h32_8 = splitk_attn_partial_bytes(CTX_262K, 32, HD);
    const uint64_t h32_64 = splitk_attn_partial_bytes(CTX_262K, 32, HD, 64);
    check(h32_8 == 258 * MiB, "split-K partials at 256K, n_head=32, 8 tokens == 258 MiB");
    check(h32_64 - h32_8 == 1806 * MiB, "8-token cap reclaims 1806 MiB (~1.76 GiB) at 256K for n_head=32");

    // Edge cases: zero/negative inputs, partial chunks, and large ctx overflow guard.
    check(splitk_attn_partial_bytes(0, 16, HD) == 0, "ctx == 0 => 0 bytes");
    check(splitk_attn_partial_bytes(-1, 16, HD) == 0, "ctx < 0 => 0 bytes");
    check(splitk_attn_partial_bytes(CTX_262K, 0, HD) == 0, "n_head == 0 => 0 bytes");
    check(splitk_attn_partial_bytes(CTX_262K, 16, 0) == 0, "head_dim == 0 => 0 bytes");
    check(splitk_attn_partial_bytes(CTX_262K, 16, HD, 0) == 0, "max_tokens == 0 => 0 bytes");
    const uint64_t one_chunk = 16ull * 8ull * (HD + 2ull) * sizeof(float);
    check(splitk_attn_partial_bytes(1, 16, HD) == one_chunk, "ctx == 1 rounds up to 1 chunk");
    check(splitk_attn_partial_bytes(257, 16, HD) == 2 * one_chunk, "ctx == 257 rounds up to 2 chunks");
    const uint64_t large_ctx_chunks = ((uint64_t) INT_MAX + (uint64_t) kKvChunkCells - 1u) / (uint64_t) kKvChunkCells;
    check(splitk_attn_partial_bytes(INT_MAX, 16, HD) == large_ctx_chunks * one_chunk,
          "INT_MAX ctx does not overflow chunk calculation");

    // plan_kv_resident() default n_head=0 keeps splitk_partial_bytes == 0; explicit n_head populates it in both modes.
    {
        const auto p_default = plan_kv_resident(CTX_262K, 0, HKV, HD, N_ATTN, KV_K8V4);
        check(p_default.splitk_partial_bytes == 0, "plan_kv_resident default n_head=0 leaves splitk_partial_bytes == 0");

        const auto p_res16 = plan_kv_resident(CTX_262K, 0, HKV, HD, N_ATTN, KV_K8V4, 16);
        check(!p_res16.stream_on && p_res16.splitk_partial_bytes == 129 * MiB,
              "plan_kv_resident resident 256K n_head=16 reports 129 MiB split-K partials");

        const auto p_res32 = plan_kv_resident(CTX_262K, 0, HKV, HD, N_ATTN, KV_K8V4, 32);
        check(!p_res32.stream_on && p_res32.splitk_partial_bytes == 258 * MiB,
              "plan_kv_resident resident 256K n_head=32 reports 258 MiB split-K partials");

        const auto p_str16 = plan_kv_resident(CTX_262K, 16384, HKV, HD, N_ATTN, KV_K8V4, 16);
        check(p_str16.stream_on && p_str16.splitk_partial_bytes == 129 * MiB,
              "plan_kv_resident streamed 256K n_head=16 reports full-ctx 129 MiB split-K partials");

        const auto p_str32 = plan_kv_resident(CTX_262K, 16384, HKV, HD, N_ATTN, KV_K8V4, 32);
        check(p_str32.stream_on && p_str32.splitk_partial_bytes == 258 * MiB,
              "plan_kv_resident streamed 256K n_head=32 reports full-ctx 258 MiB split-K partials");

        // Auto-chunk VRAM accounting adds splitk_partial_bytes to kv_vram_now in both resident and streamed modes.
        const uint64_t res32_without_sk = p_res32.vram_kv_bytes + p_res32.scratch16_bytes + p_res32.stage_bytes;
        const uint64_t res32_with_sk = res32_without_sk + p_res32.splitk_partial_bytes;
        check(res32_with_sk - res32_without_sk == 258 * MiB,
              "auto-chunk resident kv_vram_now includes 258 MiB split-K partials at 256K n_head=32");

        const uint64_t str16_without_sk = p_str16.vram_kv_bytes + p_str16.scratch16_bytes + p_str16.stage_bytes;
        const uint64_t str16_with_sk = str16_without_sk + p_str16.splitk_partial_bytes;
        check(str16_with_sk - str16_without_sk == 129 * MiB,
              "auto-chunk streamed kv_vram_now includes 129 MiB split-K partials at 256K n_head=16");
    }
}

void test_host_kv_admission() {
    using namespace strata::qwen35;
    constexpr size_t HKV = 2, HD = 256, N_ATTN = 11;
    constexpr int CTX_262K = 262144;
    const uint64_t k8v4_tok = kv_tok_bytes(HKV, HD, N_ATTN, KV_K8V4);  // 11 * 808 = 8888 B/tok (~2.17 GiB @ 262K)

    // Env parser: only explicit "1" enables overcommit bypass.
    check(!parse_host_overcommit_env(nullptr), "null STRATA_Q36_ALLOW_HOST_OVERCOMMIT == false");
    check(!parse_host_overcommit_env(""), "empty STRATA_Q36_ALLOW_HOST_OVERCOMMIT == false");
    check(!parse_host_overcommit_env("0"), "0 STRATA_Q36_ALLOW_HOST_OVERCOMMIT == false");
    check(!parse_host_overcommit_env("true"), "non-1 STRATA_Q36_ALLOW_HOST_OVERCOMMIT == false");
    check(parse_host_overcommit_env("1"), "1 STRATA_Q36_ALLOW_HOST_OVERCOMMIT == true");

    // 30 GB host with 24 GiB available, 19.5 GiB hybrid arena + 1 GiB OS floor = 20.5 GiB headroom -> 3.5 GiB room.
    // Single-session 262K k8v4 needs ~2.17 GiB -> fits cleanly.
    const uint64_t headroom_30g = (uint64_t) (19.5 * (double) GiB) + 1 * GiB;
    {
        const auto p = plan_host_kv_admission(CTX_262K, k8v4_tok, 1, 24 * GiB, headroom_30g, false);
        check(!p.over_budget && !p.refuse, "262K k8v4 fits with 3.5 GiB available for KV");
        check(p.host_kv_bytes == k8v4_tok * (uint64_t) CTX_262K, "host_kv_bytes exact");
        check(p.available_for_kv == 24 * GiB - headroom_30g, "available_for_kv exact");
        check(p.fit_ctx >= CTX_262K && p.fit_ctx % 1024 == 0, "fit_ctx is a 1024-token multiple >= requested ctx");
    }

    // Tight host RAM: 22 GiB available - 20.5 GiB headroom = 1.5 GiB room -> 262K (~2.17 GiB) refused with fitting ctx.
    {
        const auto p = plan_host_kv_admission(CTX_262K, k8v4_tok, 1, 22 * GiB, headroom_30g, false);
        check(p.over_budget && p.refuse, "262K k8v4 refused when only 1.5 GiB is available for KV");
        check(p.fit_ctx >= 1024 && p.fit_ctx < CTX_262K && p.fit_ctx % 1024 == 0,
              "refusal reports largest fitting context in 1024-token steps");
        // Re-running with the suggested fit_ctx must be admitted.
        const auto p_fit = plan_host_kv_admission(p.fit_ctx, k8v4_tok, 1, 22 * GiB, headroom_30g, false);
        check(!p_fit.over_budget && !p_fit.refuse, "suggested fit_ctx is admitted without refusal");
        const std::string line = host_kv_admission_line(CTX_262K, 1, p, 22 * GiB, "MemAvailable");
        check(line.find("tokens fit in host RAM") != std::string::npos &&
                  line.find("STRATA_Q36_ALLOW_HOST_OVERCOMMIT=1") != std::string::npos,
              "host KV refusal message names fitting context and overcommit override");
    }

    // Same tight host RAM with STRATA_Q36_ALLOW_HOST_OVERCOMMIT=1 -> over_budget true, refuse false.
    {
        const auto p = plan_host_kv_admission(CTX_262K, k8v4_tok, 1, 22 * GiB, headroom_30g, true);
        check(p.over_budget && !p.refuse, "allow_overcommit bypasses host KV refusal while flagging over_budget");
        check(p.fit_ctx >= 1024 && p.fit_ctx < CTX_262K, "fit_ctx still computed under overcommit");
    }

    // Multi-session scaling: 2 sessions at 262K (~4.34 GiB) exceeds 3.5 GiB room and refuses.
    {
        const auto p = plan_host_kv_admission(CTX_262K, k8v4_tok, 2, 24 * GiB, headroom_30g, false);
        check(p.over_budget && p.refuse, "2 sessions at 262K exceed 3.5 GiB room and refuse");
        check(p.host_kv_bytes == k8v4_tok * (uint64_t) CTX_262K * 2, "multi-session host_kv_bytes scales by n_sess");
        check(p.fit_ctx >= 1024 && p.fit_ctx < CTX_262K && p.fit_ctx % 1024 == 0,
              "multi-session fit_ctx accounts for all sessions");
        const auto p_fit = plan_host_kv_admission(p.fit_ctx, k8v4_tok, 2, 24 * GiB, headroom_30g, false);
        check(!p_fit.refuse, "multi-session suggested fit_ctx is admitted");
    }

    // Host RAM completely below headroom (e.g. 16 GB laptop with 12 GiB available < 20.5 GiB headroom):
    // available_for_kv == 0, fit_ctx == 0, still refuses unless overcommit is enabled.
    {
        const auto p = plan_host_kv_admission(65536, k8v4_tok, 1, 12 * GiB, headroom_30g, false);
        check(p.over_budget && p.refuse && p.available_for_kv == 0 && p.fit_ctx == 0,
              "host RAM below headroom refuses with available_for_kv == 0 and fit_ctx == 0");
        const std::string line = host_kv_admission_line(65536, 1, p, 12 * GiB, "MemAvailable");
        check(line.find("Free host RAM") != std::string::npos &&
                  line.find("STRATA_Q36_ALLOW_HOST_OVERCOMMIT=1") != std::string::npos,
              "zero-room refusal message gives actionable guidance without bogus 0-token fit");
    }

    // Unknown host memory (nullopt) never refuses.
    {
        const auto p = plan_host_kv_admission(CTX_262K, k8v4_tok, 4, std::nullopt, headroom_30g, false);
        check(!p.over_budget && !p.refuse && p.host_kv_bytes == k8v4_tok * (uint64_t) CTX_262K * 4,
              "unknown host memory never refuses");
    }

    // Zero / negative ctx or zero kv_tok_bytes are safe no-ops.
    {
        const auto p0 = plan_host_kv_admission(0, k8v4_tok, 1, 1 * GiB, 2 * GiB, false);
        const auto pn = plan_host_kv_admission(-1, k8v4_tok, 1, 1 * GiB, 2 * GiB, false);
        const auto pz = plan_host_kv_admission(CTX_262K, 0, 1, 1 * GiB, 2 * GiB, false);
        check(!p0.refuse && !pn.refuse && !pz.refuse, "non-positive ctx or zero kv_tok_bytes never refuse");
    }
}

}  // namespace

int main() {
    test_kv_mode_layout();
    test_k8v4_reference_parity();
    test_online_tiled_softmax_parity();
    test_arena_pin_budget_and_memory_limit();
    test_gdn_checkpoint_admission();
    test_kv_resident_streaming_plan();
    test_splitk_partial_sizing();
    test_host_kv_admission();
    if (fails) {
        std::fprintf(stderr, "q36_memory_policy_test: %d failed\n", fails);
        return 1;
    }
    std::printf("q36_memory_policy_test: ok\n");
    return 0;
}
