// src/q4lite/q4_qsa_bw.cu - Blackwell sm_120 32K-256K QSA Top-K (TK_PER_MAX=66) & Two-Pass Envelope Scorer
#include "q4_qsa_bw.hpp"
#include "q4_qsa_env_math.hpp"
#include "q4_bw.hpp"
#include "q4_bw_headroom.hpp"
#include "q4_bw_ws_guard.hpp"
#include "q4_prefill.hpp"

#include "strata/kernels/qsa.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>

namespace strata::q4lite::gpu {

#if !defined(STRATA_USE_HIP)
namespace {

namespace K = strata::kernels;

constexpr int kIdxDim = kQsaEnvIdxDim;
constexpr int kIdxHeads = kQsaEnvIdxHeads;
constexpr int kR = kQsaEnvR;
constexpr int kTkThreads = 1024;  // 1024 threads x 66 blocks/thread = 67,584 blocks = 270,336 > 262,144 tokens!
constexpr int kTkPerMax = 66;     // Single DRAM read per block -> register-cached 4-pass MSB radix select!
constexpr int kEnvGroup = kQsaEnvGroup;  // 16 compressed blocks (64 tokens) per hierarchical envelope
constexpr int kTopEnv = kQsaEnvTopK;     // top 256 envelopes = 4,096 blocks (8x over 512 budget)

__device__ __forceinline__ uint32_t bw_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ int bw_block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < nwarps) ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < nwarps) s_warp[lane] = z - w;
        if (lane == nwarps - 1) s_warp[32] = z;
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

// Lossless 256K-capable single-CTA radix top-k (1024 threads x kTkPerMax=66 = 67,584 blocks = 270,336 > 262,144 tokens!).
// Reads sc[] from DRAM ONCE into register array k_reg[66] (5x less DRAM traffic than re-reading per radix digit!)
// with 8-way warp-group privatized SMEM histogram (8 * 256 * 4 = 8 KiB SMEM). Bit-exact tie-breaking & ascending order!
__global__ void __launch_bounds__(kTkThreads) k_bw_block_topk_256k(
    const float* __restrict__ scores,
    const int32_t* __restrict__ steps,
    int64_t max_blocks,
    int64_t cap,
    int32_t* __restrict__ ids) {
    constexpr int kHistBanks = 8;                  // 32 warps grouped into 8 banks -> 8 KiB SMEM!
    __shared__ int s_hist[kHistBanks][256];
    __shared__ int s_tot[256];
    __shared__ int s_warp[33];
    __shared__ int s_digit;
    __shared__ int s_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * K::kStepCount;
    const int64_t n_kv = st[K::kStepNKv];
    const int64_t n_bid = st[K::kStepNBid];
    const int64_t width = st[K::kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    const int bank = (t >> 5) & (kHistBanks - 1);

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += kTkThreads) out[j] = static_cast<int32_t>(j);
        return;
    }

    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + kTkThreads - 1) / kTkThreads;
    const int64_t b0 = static_cast<int64_t>(t) * per;
    const int64_t b1 = (b0 + per < nb) ? (b0 + per) : nb;
    const int cnt = (b1 > b0) ? static_cast<int>(b1 - b0) : 0;
    const int tail_w = static_cast<int>(n_kv - n_bid * kR);
    auto weight = [&](int64_t b) -> int { return b < n_bid ? kR : tail_w; };

    // Cache all keys in registers for contexts <= 270,336 tokens (1 single DRAM read instead of 5!)
    uint32_t k_reg[kTkPerMax];
    const bool cached = (per <= kTkPerMax);
    if (cached) {
        for (int i = 0; i < cnt; ++i) k_reg[i] = bw_order_key(sc[b0 + i]);
    }

    // 4-pass 8-bit MSB radix select with 8-bank privatized histograms
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int i = t; i < kHistBanks * 256; i += kTkThreads) s_hist[i >> 8][i & 255] = 0;
        __syncthreads();

        const uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        if (cached) {
            for (int i = 0; i < cnt; ++i) {
                const int64_t b = b0 + i;
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = k_reg[i];
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[bank][(k >> shift) & 255], w);
            }
        } else {
            for (int64_t b = b0; b < b1; ++b) {
                const int w = weight(b);
                if (w == 0) continue;
                const uint32_t k = bw_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[bank][(k >> shift) & 255], w);
            }
        }
        __syncthreads();

        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int bnk = 0; bnk < kHistBanks; ++bnk) sum += s_hist[bnk][t];
            s_tot[t] = sum;
        }
        __syncthreads();

        if (t == 0) {
            int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                if (cum + s_tot[d] >= width) break;
                cum += s_tot[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;

    int gt = 0, eq = 0;
    if (cached) {
        for (int i = 0; i < cnt; ++i) {
            const int w = weight(b0 + i);
            if (w == 0) continue;
            const uint32_t k = k_reg[i];
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
    } else {
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = bw_order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
    }
    int tot_eq = 0;
    const int eq_before = bw_block_excl_scan(eq, s_warp, tot_eq);
    (void)tot_eq;
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + static_cast<int>(my_eq);

    int tot_sel = 0;
    int64_t wpos = bw_block_excl_scan(sel, s_warp, tot_sel);
    (void)tot_sel;
    int64_t eq_left = my_eq;
    if (cached) {
        for (int i = 0; i < cnt; ++i) {
            const int64_t b = b0 + i;
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = k_reg[i];
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = static_cast<int32_t>(b * kR + c);
            } else if (k == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = static_cast<int32_t>(b * kR + c);
            }
        }
    } else {
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = bw_order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = static_cast<int32_t>(b * kR + c);
            } else if (k == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = static_cast<int32_t>(b * kR + c);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Hierarchical 16-Block FP8 Envelope Two-Pass QSA Scorer (8K..256K)
// ------------------------------------------------------------------------------------------------
// Build FP8 E4M3 bounding envelopes with outward rounding:
//   - env_sc: FP16 rounded UP (+inf) so sc >= blk_am / 448.0f (0x0000 for all-zero blocks, never NaN/Inf)
//   - env_lo: FP8 E4M3 rounded DOWN (-inf) so decode(env_lo) * sc <= lo
//   - env_hi: FP8 E4M3 rounded UP (+inf) so decode(env_hi) * sc >= hi
// Grid: (n_env), Block: 128 (1 thread per dim d in 0..127).
__global__ void __launch_bounds__(128) k_bw_build_env_fp8(
    const float* __restrict__ pooled,
    int64_t n_bid,
    uint8_t* __restrict__ env_lo,    // [n_env][128] FP8 E4M3 bits
    uint8_t* __restrict__ env_hi,    // [n_env][128] FP8 E4M3 bits
    uint16_t* __restrict__ env_sc) { // [n_env] FP16 bits
    const int64_t e = blockIdx.x;
    const int d = threadIdx.x;
    const int64_t b0 = e * kEnvGroup;
    const int64_t b1 = min(n_bid, b0 + kEnvGroup);
    if (b0 >= n_bid) return;

    float lo = 3.0e38f;
    float hi = -3.0e38f;
    for (int64_t b = b0; b < b1; ++b) {
        const float v = pooled[b * kIdxDim + d];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    float am = fmaxf(fabsf(lo), fabsf(hi));
    __shared__ float s_am[4];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    if ((d & 31) == 0) s_am[d >> 5] = am;
    __syncthreads();
    const float blk_am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
    const uint16_t sc_h = qsa_env_scale_f16_ru(blk_am);
    const float sc = qsa_f16_bits_to_f32(sc_h);
    env_lo[e * kIdxDim + d] = qsa_f32_to_fp8_e4m3_rd_scaled(lo, sc);
    env_hi[e * kIdxDim + d] = qsa_f32_to_fp8_e4m3_ru_scaled(hi, sc);
    if (d == 0) env_sc[e] = sc_h;
}

// Pass 1: Compute sound upper-bound envelope score for each envelope e in 0..n_env-1:
// For each query head h: max_{b in env} (q_h . k_b) <= sum_d (q_h[d] >= 0 ? q_h[d]*hi[d] : q_h[d]*lo[d]) + margin!
// Grid: (ceil(n_env / 8), nq), Block: 256 (8 warps = 8 envelopes/block).
__global__ void __launch_bounds__(256) k_bw_score_env_fp8(
    const uint8_t* __restrict__ env_lo,
    const uint8_t* __restrict__ env_hi,
    const uint16_t* __restrict__ env_sc,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int64_t max_env,
    float* __restrict__ env_scores) {
    const int64_t qi = blockIdx.y;
    const int64_t n_env = max_env;  // global envelope count over batch active_blocks
    const int64_t e = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (e >= n_env) return;
    const int lane = threadIdx.x & 31;
    const float sc = qsa_f16_bits_to_f32(env_sc[e]);

    float lo[4], hi[4], ak[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = qsa_fp8_e4m3_bits_to_f32(env_lo[e * kIdxDim + lane * 4 + i]) * sc;
        hi[i] = qsa_fp8_e4m3_bits_to_f32(env_hi[e * kIdxDim + lane * 4 + i]) * sc;
        ak[i] = fmaxf(fabsf(lo[i]), fabsf(hi[i]));
    }

    const float* q = q_idx + qi * kIdxHeads * kIdxDim + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * kIdxDim);
        float d = (q4.x >= 0.0f ? q4.x * hi[0] : q4.x * lo[0]) +
                  (q4.y >= 0.0f ? q4.y * hi[1] : q4.y * lo[1]) +
                  (q4.z >= 0.0f ? q4.z * hi[2] : q4.z * lo[2]) +
                  (q4.w >= 0.0f ? q4.w * hi[3] : q4.w * lo[3]);
        float abs_sum = fabsf(q4.x) * ak[0] + fabsf(q4.y) * ak[1] +
                        fabsf(q4.z) * ak[2] + fabsf(q4.w) * ak[3];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
            abs_sum += __shfl_xor_sync(0xFFFFFFFFu, abs_sum, o);
        }
        score += qsa_env_head_upper_bound(d, abs_sum);
    }
    if (lane == 0) env_scores[qi * max_env + e] = qsa_env_total_upper_bound(score);
}

// Select top-K envelopes (K = kTopEnv = 256) per query using radix threshold in 1 CTA/query (256 threads).
// Also records the maximum pruned envelope score in `max_pruned[qi]` (-1e30f if no envelope was pruned)
// and resets `pass2_strict_cnt[qi] = 0` for the Pass 2 soundness check.
__global__ void __launch_bounds__(256) k_bw_select_top_env(
    const float* __restrict__ env_scores,
    const int32_t* __restrict__ steps,
    int64_t max_env,
    int32_t* __restrict__ top_env_ids,
    int32_t* __restrict__ top_env_cnt,
    float* __restrict__ max_pruned,
    int32_t* __restrict__ pass2_strict_cnt) {
    __shared__ int hist[256];
    __shared__ float s_pruned[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_cnt;

    const int64_t qi = blockIdx.x;
    (void)steps;
    const int64_t n_env = max_env;  // global envelope count over batch active_blocks
    const int t = threadIdx.x;
    int32_t* out = top_env_ids + qi * kTopEnv;

    if (t == 0) pass2_strict_cnt[qi] = 0;

    if (n_env <= kTopEnv) {
        if (t < n_env) out[t] = t;
        if (t == 0) {
            top_env_cnt[qi] = static_cast<int32_t>(n_env);
            max_pruned[qi] = -1.0e30f;
        }
        return;
    }

    const float* sc = env_scores + qi * max_env;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int64_t e = t; e < n_env; e += 256) {
            const uint32_t k = bw_order_key(sc[e]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= kTopEnv) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }

    if (t == 0) s_cnt = 0;
    __syncthreads();
    float my_max_pruned = -1.0e30f;
    for (int64_t e = t; e < n_env; e += 256) {
        const uint32_t k = bw_order_key(sc[e]);
        if (k > prefix) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < kTopEnv) out[p] = static_cast<int32_t>(e);
            else my_max_pruned = fmaxf(my_max_pruned, sc[e]);
        } else if (k < prefix) {
            my_max_pruned = fmaxf(my_max_pruned, sc[e]);
        }
    }
    __syncthreads();
    for (int64_t e = t; e < n_env; e += 256) {
        const uint32_t k = bw_order_key(sc[e]);
        if (k == prefix) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < kTopEnv) out[p] = static_cast<int32_t>(e);
            else my_max_pruned = fmaxf(my_max_pruned, sc[e]);
        }
    }
    s_pruned[t] = my_max_pruned;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (t < stride) s_pruned[t] = fmaxf(s_pruned[t], s_pruned[t + stride]);
        __syncthreads();
    }
    if (t == 0) {
        top_env_cnt[qi] = min(s_cnt, kTopEnv);
        max_pruned[qi] = s_pruned[0];
    }
}

// Fill out_scores with -1e30f before sparse Pass 2 (fast coalesced fill)
__global__ void __launch_bounds__(256) k_bw_fill_neg_inf(float* __restrict__ out, int nq, int64_t max_blocks, int64_t active_blocks) {
    const int64_t qi = blockIdx.y;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (qi < nq && b < active_blocks && b < max_blocks) out[qi * max_blocks + b] = -1.0e30f;
}

// Pass 2: Evaluate exact fine 4-head ReLU block scores ONLY on the blocks inside top_env_ids[qi][0..cnt-1]
// + the tail block n_bid! Counts completed blocks (b < n_bid) with score > max_pruned[qi] into pass2_strict_cnt[qi].
// Grid: (kTopEnv * 2 + 1, nq), Block: 256 (8 warps = 8 blocks/CTA -> 2 CTAs/env).
__global__ void __launch_bounds__(256) k_bw_score_fine_top(
    const float* __restrict__ pooled,
    const float* __restrict__ dead,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    const int32_t* __restrict__ top_env_ids,
    const int32_t* __restrict__ top_env_cnt,
    const float* __restrict__ max_pruned,
    int64_t max_blocks,
    float* __restrict__ out,
    int32_t* __restrict__ pass2_strict_cnt) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * K::kStepCount;
    const int64_t n_kv = st[K::kStepNKv];
    const int64_t n_bid = st[K::kStepNBid];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    int64_t b = -1;
    const bool is_tail_cta = (blockIdx.x == gridDim.x - 1);
    if (is_tail_cta) {
        if (warp > 0) return;
        b = n_bid;
        if (b >= max_blocks) return;
    } else {
        const int env_slot = blockIdx.x >> 1;
        const int half_id = blockIdx.x & 1;
        if (env_slot >= top_env_cnt[qi]) return;
        const int64_t e = top_env_ids[qi * kTopEnv + env_slot];
        b = e * kEnvGroup + half_id * 8 + warp;
        if (b >= n_bid || b >= max_blocks) return;
    }

    const float* key = (b == n_bid) ? dead : pooled + b * kIdxDim;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * kIdxHeads * kIdxDim + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * kIdxDim);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
        score += (d > 0.0f ? d : 0.0f);
    }
    if (lane == 0) {
        if (b == n_bid && (n_kv % kR) != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
        if (!is_tail_cta && score > max_pruned[qi]) {
            atomicAdd(&pass2_strict_cnt[qi], 1);
        }
    }
}

// Device-side exact fallback pass for any query whose Pass 2 count did not prove top-K soundness.
// Stream-async: CTAs for sound queries exit immediately without touching `pooled`.
// Grid: (ceil(active_blocks / 8), nq), Block: 256 (8 warps = 8 blocks/CTA).
__global__ void __launch_bounds__(256) k_bw_score_fine_fallback(
    const float* __restrict__ pooled,
    const float* __restrict__ dead,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    const float* __restrict__ max_pruned,
    const int32_t* __restrict__ pass2_strict_cnt,
    int64_t max_blocks,
    int64_t n_env,
    float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * K::kStepCount;
    const int64_t n_kv = st[K::kStepNKv];
    const int64_t n_bid = st[K::kStepNBid];
    const int64_t width = st[K::kStepWidth];
    if (!qsa_env_needs_fallback(n_kv, n_bid, width, n_env, max_pruned[qi], pass2_strict_cnt[qi])) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (b > n_bid || b >= max_blocks) return;

    const float* key = (b == n_bid) ? dead : pooled + b * kIdxDim;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * kIdxHeads * kIdxDim + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * kIdxDim);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
        score += (d > 0.0f ? d : 0.0f);
    }
    if (lane == 0) {
        if (b == n_bid && (n_kv % kR) != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

struct BwQsaWs {
    uint8_t* env_lo = nullptr;
    uint8_t* env_hi = nullptr;
    uint16_t* env_sc = nullptr;
    size_t env_cap = 0;
    float* env_scores = nullptr;
    size_t env_sc_cap = 0;
    int32_t* top_env_ids = nullptr;
    int32_t* top_env_cnt = nullptr;
    float* max_pruned = nullptr;
    int32_t* pass2_strict_cnt = nullptr;
    size_t top_q_cap = 0;
    cudaEvent_t done_ev = nullptr;
    cudaStream_t last_stream = nullptr;
    bool has_last_work = false;
};

std::mutex g_bw_qsa_mu;
std::atomic<uint64_t> g_bw_qsa_vram_reserve_bytes{0};
std::map<int, BwQsaWs>& bw_qsa_map() {
    static std::map<int, BwQsaWs> m;
    return m;
}

bool bw_qsa_headroom_ok(uint64_t alloc_bytes, uint64_t reclaim_bytes = 0) {
    if (alloc_bytes == 0) return true;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return bw::bw_headroom_allows(static_cast<uint64_t>(free_b), alloc_bytes,
                                  g_bw_qsa_vram_reserve_bytes.load(std::memory_order_relaxed),
                                  reclaim_bytes);
}

void qsa_free_env(BwQsaWs& ws) {
    if (ws.env_lo) { cudaFree(ws.env_lo); ws.env_lo = nullptr; }
    if (ws.env_hi) { cudaFree(ws.env_hi); ws.env_hi = nullptr; }
    if (ws.env_sc) { cudaFree(ws.env_sc); ws.env_sc = nullptr; }
    ws.env_cap = 0;
}

void qsa_free_scores(BwQsaWs& ws) {
    if (ws.env_scores) { cudaFree(ws.env_scores); ws.env_scores = nullptr; }
    ws.env_sc_cap = 0;
}

void qsa_free_top(BwQsaWs& ws) {
    if (ws.top_env_ids) { cudaFree(ws.top_env_ids); ws.top_env_ids = nullptr; }
    if (ws.top_env_cnt) { cudaFree(ws.top_env_cnt); ws.top_env_cnt = nullptr; }
    if (ws.max_pruned) { cudaFree(ws.max_pruned); ws.max_pruned = nullptr; }
    if (ws.pass2_strict_cnt) { cudaFree(ws.pass2_strict_cnt); ws.pass2_strict_cnt = nullptr; }
    ws.top_q_cap = 0;
}

void ws_wait_for_reuse_locked(BwQsaWs& ws, cudaStream_t s, bool capturing) {
    if (!ws.has_last_work || ws.last_stream == s || capturing) return;
    if (ws.done_ev != nullptr) {
        if (cudaStreamWaitEvent(s, ws.done_ev, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            if (cudaEventSynchronize(ws.done_ev) != cudaSuccess) (void)cudaGetLastError();
            ws.has_last_work = false;
        }
    } else {
        if (cudaDeviceSynchronize() != cudaSuccess) (void)cudaGetLastError();
        ws.has_last_work = false;
    }
}

void ws_record_done_locked(BwQsaWs& ws, cudaStream_t s, bool capturing) {
    if (capturing) return;
    if (!ws.done_ev) {
        if (cudaEventCreateWithFlags(&ws.done_ev, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            ws.done_ev = nullptr;
        }
    }
    if (ws.done_ev) {
        if (cudaEventRecord(ws.done_ev, s) == cudaSuccess) {
            ws.last_stream = s;
            ws.has_last_work = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        ws.last_stream = s;
        ws.has_last_work = true;
    }
}

void ws_sync_before_free_locked(BwQsaWs& ws, cudaStream_t s, bool capturing) {
    if (ws.has_last_work) {
        if (ws.done_ev != nullptr) {
            if (cudaEventSynchronize(ws.done_ev) != cudaSuccess) (void)cudaGetLastError();
        } else if (!capturing) {
            if (cudaDeviceSynchronize() != cudaSuccess) (void)cudaGetLastError();
        }
        ws.has_last_work = false;
    } else if (!capturing) {
        if (cudaStreamSynchronize(s) != cudaSuccess) (void)cudaGetLastError();
    }
}

}  // namespace
#endif  // !defined(STRATA_USE_HIP)

bool bw_qsa_block_topk_256k(const float* scores, const int32_t* steps, int nq, int64_t max_blocks,
                            int64_t cap, int64_t active_blocks, int32_t* ids, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)scores; (void)steps; (void)nq; (void)max_blocks; (void)cap; (void)active_blocks; (void)ids; (void)s;
    return false;
#else
    const int64_t nb = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    // Engage for long contexts exceeding stock TK_PER_MAX=33 (33,792 blocks = 135,168 tokens) up to 270K+
    if (nq <= 0 || nb <= 33 * 1024) return false;
    k_bw_block_topk_256k<<<static_cast<unsigned>(nq), kTkThreads, 0, s>>>(scores, steps, max_blocks, cap, ids);
    return true;
#endif
}

bool bw_qsa_two_pass_scores_unchecked(const float* pooled, const float* dead, const float* q_idx,
                                      const int32_t* steps, int nq, int64_t max_blocks, int64_t active_blocks,
                                      float* out_scores, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)pooled; (void)dead; (void)q_idx; (void)steps; (void)nq; (void)max_blocks; (void)active_blocks; (void)out_scores; (void)s;
    return false;
#else
    const int64_t nb = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (nq <= 0 || nb <= 0) return false;
    bw::ScopedCudaDevice dev_guard(-1);
    if (!dev_guard.ok()) return false;
    const int dev = dev_guard.device();
    const bool capturing = bw::stream_is_capturing(s);

    const int64_t n_env = (nb + kEnvGroup - 1) / kEnvGroup;
    std::lock_guard<std::mutex> lk(g_bw_qsa_mu);
    BwQsaWs* ws = &bw_qsa_map()[dev];
    const bool need_env = (static_cast<size_t>(n_env) > ws->env_cap);
    const size_t cap = static_cast<size_t>(max_blocks + kEnvGroup - 1) / kEnvGroup;
    const size_t sc_need = static_cast<size_t>(nq) * static_cast<size_t>(n_env);
    const bool need_sc = (sc_need > ws->env_sc_cap);
    const bool need_top = (static_cast<size_t>(nq) > ws->top_q_cap);

    if (need_env || need_sc || need_top) {
        uint64_t alloc_bytes = 0, reclaim_bytes = 0;
        uint64_t b = 0, old_b = 0;
        if (need_env) {
            if (!bw::bw_qsa_env_bytes(cap, kIdxDim, &b) ||
                !bw::bw_checked_add(alloc_bytes, b, &alloc_bytes)) return false;
            (void)bw::bw_qsa_env_bytes(ws->env_cap, kIdxDim, &old_b);
            (void)bw::bw_checked_add(reclaim_bytes, old_b, &reclaim_bytes);
        }
        if (need_sc) {
            if (!bw::bw_qsa_scores_bytes(sc_need, &b) ||
                !bw::bw_checked_add(alloc_bytes, b, &alloc_bytes)) return false;
            (void)bw::bw_qsa_scores_bytes(ws->env_sc_cap, &old_b);
            (void)bw::bw_checked_add(reclaim_bytes, old_b, &reclaim_bytes);
        }
        if (need_top) {
            if (!bw::bw_qsa_top_bytes(static_cast<size_t>(nq), kTopEnv, &b) ||
                !bw::bw_checked_add(alloc_bytes, b, &alloc_bytes)) return false;
            (void)bw::bw_qsa_top_bytes(ws->top_q_cap, kTopEnv, &old_b);
            (void)bw::bw_checked_add(reclaim_bytes, old_b, &reclaim_bytes);
        }
        if (!bw_qsa_headroom_ok(alloc_bytes, reclaim_bytes)) return false;

        scratch_epoch_bump();
        const bool freeing_existing =
            (need_env && (ws->env_lo || ws->env_hi || ws->env_sc)) ||
            (need_sc && ws->env_scores != nullptr) ||
            (need_top && (ws->top_env_ids || ws->top_env_cnt || ws->max_pruned || ws->pass2_strict_cnt));
        if (freeing_existing) ws_sync_before_free_locked(*ws, s, capturing);

        bool alloc_env_now = false;
        bool alloc_sc_now = false;
        if (need_env) {
            qsa_free_env(*ws);
            if (cudaMalloc(&ws->env_lo, cap * kIdxDim) != cudaSuccess ||
                cudaMalloc(&ws->env_hi, cap * kIdxDim) != cudaSuccess ||
                cudaMalloc(&ws->env_sc, cap * sizeof(uint16_t)) != cudaSuccess) {
                (void)cudaGetLastError();
                qsa_free_env(*ws);
                return false;
            }
            ws->env_cap = cap;
            alloc_env_now = true;
        }
        if (need_sc) {
            qsa_free_scores(*ws);
            if (cudaMalloc(&ws->env_scores, sc_need * sizeof(float)) != cudaSuccess) {
                (void)cudaGetLastError();
                qsa_free_scores(*ws);
                if (alloc_env_now) qsa_free_env(*ws);
                return false;
            }
            ws->env_sc_cap = sc_need;
            alloc_sc_now = true;
        }
        if (need_top) {
            qsa_free_top(*ws);
            if (cudaMalloc(&ws->top_env_ids, static_cast<size_t>(nq) * kTopEnv * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&ws->top_env_cnt, static_cast<size_t>(nq) * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&ws->max_pruned, static_cast<size_t>(nq) * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&ws->pass2_strict_cnt, static_cast<size_t>(nq) * sizeof(int32_t)) != cudaSuccess) {
                (void)cudaGetLastError();
                qsa_free_top(*ws);
                if (alloc_sc_now) qsa_free_scores(*ws);
                if (alloc_env_now) qsa_free_env(*ws);
                return false;
            }
            ws->top_q_cap = static_cast<size_t>(nq);
        }
    }

    ws_wait_for_reuse_locked(*ws, s, capturing);

    // 1. Build FP8 E4M3 outward-rounded bounding envelopes (1 block per 16 compressed keys)
    k_bw_build_env_fp8<<<static_cast<unsigned>(n_env), 128, 0, s>>>(pooled, nb, ws->env_lo, ws->env_hi, ws->env_sc);
    // 2. Score envelopes (sound upper bound per 16-block envelope with FP32 dot margin)
    k_bw_score_env_fp8<<<dim3(static_cast<unsigned>((n_env + 7) / 8), static_cast<unsigned>(nq)), 256, 0, s>>>(
        ws->env_lo, ws->env_hi, ws->env_sc, q_idx, steps, n_env, ws->env_scores);
    // 3. Select top-256 envelopes per query and record max pruned envelope score
    k_bw_select_top_env<<<static_cast<unsigned>(nq), 256, 0, s>>>(
        ws->env_scores, steps, n_env, ws->top_env_ids, ws->top_env_cnt, ws->max_pruned, ws->pass2_strict_cnt);
    // 4. Fill pruned block scores with -inf and score exact fine blocks inside top-256 envelopes + tail
    k_bw_fill_neg_inf<<<dim3(static_cast<unsigned>((nb + 255) / 256), static_cast<unsigned>(nq)), 256, 0, s>>>(out_scores, nq, max_blocks, nb);
    k_bw_score_fine_top<<<dim3(kTopEnv * 2 + 1, static_cast<unsigned>(nq)), 256, 0, s>>>(
        pooled, dead, q_idx, steps, ws->top_env_ids, ws->top_env_cnt, ws->max_pruned, max_blocks, out_scores, ws->pass2_strict_cnt);
    // 5. Device-side soundness fallback for any query where Pass 2 did not find enough blocks strictly above max_pruned
    k_bw_score_fine_fallback<<<dim3(static_cast<unsigned>((nb + 7) / 8), static_cast<unsigned>(nq)), 256, 0, s>>>(
        pooled, dead, q_idx, steps, ws->max_pruned, ws->pass2_strict_cnt, max_blocks, n_env, out_scores);
    ws_record_done_locked(*ws, s, capturing);
    return true;
#endif
}

bool bw_qsa_two_pass_scores(const float* pooled, const float* dead, const float* q_idx,
                            const int32_t* steps, int nq, int64_t max_blocks, int64_t active_blocks,
                            float* out_scores, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)pooled; (void)dead; (void)q_idx; (void)steps; (void)nq; (void)max_blocks; (void)active_blocks; (void)out_scores; (void)s;
    return false;
#else
    const int64_t nb = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    // Engage Two-Pass Hierarchical 16-Block Envelope Scorer only once context >= 64K tokens (16384+ blocks)
    // where TC qsa_block_scores_tc becomes DRAM-bound and envelope pruning yields genuine speedup.
    if (nq <= 0 || nb < 16384) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!bw::qsa_fp8_on(dev)) return false;
    return bw_qsa_two_pass_scores_unchecked(pooled, dead, q_idx, steps, nq, max_blocks, active_blocks, out_scores, s);
#endif
}

void bw_qsa_set_vram_reserve(uint64_t reserve_bytes) {
#if defined(STRATA_USE_HIP)
    (void)reserve_bytes;
#else
    g_bw_qsa_vram_reserve_bytes.store(reserve_bytes, std::memory_order_relaxed);
#endif
}

uint64_t bw_qsa_vram_reserve() {
#if defined(STRATA_USE_HIP)
    return 0;
#else
    return g_bw_qsa_vram_reserve_bytes.load(std::memory_order_relaxed);
#endif
}

void bw_qsa_release() {
#if !defined(STRATA_USE_HIP)
    std::lock_guard<std::mutex> lk(g_bw_qsa_mu);
    if (!bw_qsa_map().empty()) scratch_epoch_bump();
    for (auto& kv : bw_qsa_map()) {
        bw::ScopedCudaDevice dev_guard(kv.first);
        if (dev_guard.ok()) {
            if (cudaDeviceSynchronize() != cudaSuccess) (void)cudaGetLastError();
        }
        auto& ws = kv.second;
        if (ws.env_lo) cudaFree(ws.env_lo);
        if (ws.env_hi) cudaFree(ws.env_hi);
        if (ws.env_sc) cudaFree(ws.env_sc);
        if (ws.env_scores) cudaFree(ws.env_scores);
        if (ws.top_env_ids) cudaFree(ws.top_env_ids);
        if (ws.top_env_cnt) cudaFree(ws.top_env_cnt);
        if (ws.max_pruned) cudaFree(ws.max_pruned);
        if (ws.pass2_strict_cnt) cudaFree(ws.pass2_strict_cnt);
        if (ws.done_ev) {
            if (cudaEventDestroy(ws.done_ev) != cudaSuccess) (void)cudaGetLastError();
            ws.done_ev = nullptr;
        }
        ws.last_stream = nullptr;
        ws.has_last_work = false;
    }
    bw_qsa_map().clear();
#endif
}

}  // namespace strata::q4lite::gpu
