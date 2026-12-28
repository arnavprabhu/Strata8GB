// src/q4lite/q4_sealkv_bw.hpp - Blackwell SealKV (Seal4 ~4.41-bit / Seal2 ~2.41-bit) Block-16 KV Cache Codec & Attention.
//
// Compresses Qwen4-35B-A3B's 10 QSA KV layers (2 KV heads x 256 dims = 1,024 vals/tok/layer = 10,240 vals/tok):
//   - fp16:  20,480 B/tok (5.00 GiB @ 256K)
//   - fp8:   10,560 B/tok (2.58 GiB @ 256K)
//   - seal4: ~5,680 B/tok (1.39 GiB @ 256K — 100% Top-1 match, 4-bit block mean + FWHT-128 + 4-bit Lloyd-Max)
//   - seal2: ~3,120 B/tok (0.76 GiB @ 256K — 4-bit block mean + FWHT-128 + 2-bit Lloyd-Max, fits 16 GB 5080/5070 Ti)
//
// Invariant for rollback-safe speculative decoding & CUDA-Graph capture:
//   - Positions [0, 128) live in exact FP16 in `k_sink` / `v_sink` (128-token unsealed attention sink).
//   - Recent positions [sealed_until, end) live in exact FP16 in the 256-token ring `k_ring` / `v_ring` (indexed by pos & 255).
//   - Committed blocks [128, sealed_until) (multiples of 16, always lagging end by >= 32 tokens so <= 16-token speculative
//     rollbacks NEVER touch sealed blocks) live in `k_seal` / `v_seal` (compatible with KvElastic 2 MiB VMM pools).
//   - Because D * H (Rademacher + FWHT-128) is orthogonal, attention computes <q_rot, k_seal> and accumulates v_seal in the
//     rotated domain with ZERO per-token inverse FWHT — only 1 FWHT on q and 1 inverse FWHT on the final sealed value sum!
#pragma once

#include "q4_sealkv_math.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::q4lite {

struct SealKvState {
    uint8_t*  k_seal = nullptr;        // [max_ctx/16][nkv][hd/128] SealBlock4 or SealBlock2 (may live in KvElastic)
    uint8_t*  v_seal = nullptr;
    uint16_t* k_sink = nullptr;        // [128][nkv][hd] fp16
    uint16_t* v_sink = nullptr;
    uint16_t* k_ring = nullptr;        // [256][nkv][hd] fp16
    uint16_t* v_ring = nullptr;
    int32_t*  sealed_until = nullptr;  // [1] device scalar: committed sealed boundary (multiple of 16, >= 128)
    int bits = 4;                      // 4 (Seal4) or 2 (Seal2)
};

// Carve the fixed aux buffers (sink + ring + sealed_until) from `aux_base` (`sealkv_aux_bytes(nkv, hd)` bytes) and bind pools.
void sealkv_assign_aux(SealKvState& out, uint8_t* k_pool, uint8_t* v_pool, void* aux_base, int nkv, int hd, int bits);

// Reset sealed_until = 128 (async on stream).
void sealkv_reset(const SealKvState& st, cudaStream_t stream);

// Append N tokens at known host pos0..pos0+N-1 (prefill / attn_run). Seals all blocks up to (pos0 + N - 32) & ~15.
void sealkv_append_host(const SealKvState& st, const float* k, const float* v, int N, int pos0, int nkv, int hd, cudaStream_t stream);

// Graph-capturable append of n (1..16) tokens at device positions in `steps` (stride `step_stride`, position at offset 0).
void sealkv_append_dev(const SealKvState& st, const float* k, const float* v, int n, const int32_t* steps, int step_stride,
                       int nkv, int hd, cudaStream_t stream);

// Fused QSA attention over SealKV (works for N=1 decode with split-K, N=1..16 verify windows, and N<=max_n prefill).
// `sel_ids` is [N][cap], `steps` is [N][step_stride] (kStepPos=0, kStepNKv=1, kStepNBid=2, kStepWidth=3).
// `attn_scratch` is AttnScratch::attn_scratch (at least 32 * nh * 16 * (hd + 2) floats, already allocated by AttnScratch).
void sealkv_attention(const SealKvState& st, const float* q, const int32_t* sel_ids, const int32_t* steps, int step_stride,
                      int cap, int N, int nh, int nkv, int hd, float* attn_scratch, float* out, cudaStream_t stream);

}  // namespace strata::q4lite
