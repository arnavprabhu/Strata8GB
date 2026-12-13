#pragma once
/// @file strata/fork/q36_k8v4_kernels.cuh
/// Fork-owned Qwen3.6 K8V4 & KV-resident CUDA kernels and ring-buffer indexing helpers.
///
/// NOTE: Included INSIDE the anonymous namespace of `engine/src/qwen35/q36_engine.cu` right after
/// `struct RowSel` so that `{anonymous}::k_attn_prep_k8v4` and companion kernels keep their exact
/// linkage, symbol names, and object file (`q36_engine.cu.o`) for `tools/cuda_spill_baseline.json`
/// with zero call/dispatch overhead.

__device__ __forceinline__ int q36_ring_wrap_pos(int pos, int ctx) {
    return pos >= ctx ? pos % ctx : pos;
}

__device__ __forceinline__ int q36_ring_base_pos(int p0, int cell_base, int ring_mod) {
    return ring_mod > 0 ? (p0 % ring_mod) : (p0 - cell_base);
}

__device__ __forceinline__ int q36_ring_src_cell(int cell0, int cell, int ring_mod) {
    return ring_mod > 0 ? ((cell0 + cell) % ring_mod) : (cell0 + cell);
}

/// k_attn_prep with hybrid K8V4 (--kv k8v4): K stored in INT8 with one FP32 scale per (KV head, cell),
/// V stored in 256-point Hadamard-rotated Q4_0 with one FP16 scale per 32 values.  grid (H + HKV, T), block 256.
__global__ void k_attn_prep_k8v4(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                                 float* q, float* gate, int8_t* kc, int8_t* vc, float* ksc, __half* vsc, int H, int HKV,
                                 int HD, int n_rot, const int32_t* pos0, int ctx, float base, float eps,
                                 const int32_t* rdelta, const int32_t* mtab, RowSel rs) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256], vb[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = (int8_t*) rs.kc[rs.slot[t]];
        vc = (int8_t*) rs.vc[rs.slot[t]];
        ksc = rs.ksc[rs.slot[t]];
        vsc = (__half*) rs.vsc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H, lane = i & 31;
        const int wpos = q36_ring_wrap_pos(pos, ctx);
        const size_t cell_idx = (size_t) kh * ctx + wpos;
        // K: unrotated INT8 with per-cell FP32 scale
        float sk = block_max(fabsf(v), sh);
        sk = sk > 0.f ? sk / 127.f : 1.f;
        kc[cell_idx * (size_t) HD + i] = (int8_t) __float2int_rn(v / sk);
        if (i == 0) ksc[cell_idx] = sk;
        // V: 256-point Hadamard-rotated Q4_0 with per-32-value FP16 scale
        vb[i] = vx[((size_t) t * HKV + kh) * HD + i];
        fwht256_row(vb);
        const float vv = vb[i];
        float amv = fabsf(vv);
        for (int off = 16; off > 0; off >>= 1) amv = fmaxf(amv, __shfl_xor_sync(0xffffffffu, amv, off));
        const float sv = amv > 0.f ? amv / 7.f : 1.f;
        const int qv = max(-8, min(7, __float2int_rn(vv / sv)));
        const int qvp = __shfl_down_sync(0xffffffffu, qv, 1);
        if ((lane & 1) == 0) vc[cell_idx * (size_t) (HD / 2) + (size_t) (i >> 1)] = (int8_t) ((qv & 0xF) | ((qvp & 0xF) << 4));
        if (lane == 0) vsc[cell_idx * (size_t) (HD / 32) + (size_t) (i >> 5)] = __float2half(sv);
    }
}

/// k_attn_part with hybrid K8V4 (--kv k8v4): K in unrotated INT8 (FP32 per-cell scale),
/// V in Hadamard-rotated Q4_0 (FP16 per-32 scale); output rotated back with fwht256_row.
__global__ void k_attn_part_k8v4(const float* q, const int8_t* kc, const int8_t* vc, const float* ksc, const __half* vsc,
                                 const int32_t* pos0, int t0, int H, int HKV, int ctx, float scale, int n_chunk,
                                 float* pacc, float* pm, float* pl, RowSel rs,
                                 int c_base = 0, int cell_base = 0, int ring_mod = 0) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads], ob[HD];
    const int c = c_base + (int) blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kc) {
        kc = (const int8_t*) rs.kc[rs.slot[t]];
        vc = (const int8_t*) rs.vc[rs.slot[t]];
        ksc = rs.ksc[rs.slot[t]];
        vsc = (const __half*) rs.vsc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int bp0 = q36_ring_base_pos(p0, cell_base, ring_mod);
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    __syncthreads();
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos) {
        const int8_t* kp = kc + ((size_t) kvh * ctx + bp0 + j) * HD;
        float a = 0.f;
        for (int i = 0; i < HD; ++i) a += qs[i] * (float) kp[i];
        s = a * ksc[(size_t) kvh * ctx + bp0 + j] * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const int8_t* vp = vc + ((size_t) kvh * ctx + bp0) * (HD / 2);
    const __half* vs = vsc + ((size_t) kvh * ctx + bp0) * (HD / 32);
    for (int k = 0; k < n; ++k) {
        const int by = (int) (unsigned char) vp[(size_t) k * (HD / 2) + (j >> 1)];
        int nib = (by >> ((j & 1) * 4)) & 0xF;
        if (nib > 7) nib -= 16;
        acc += sc[k] * __half2float(vs[(size_t) k * (HD / 32) + (j >> 5)]) * (float) nib;
    }
    ob[j] = acc;
    fwht256_row(ob);   // back out of the Hadamard basis for V
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = ob[j];
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}

/// FP16 cache copy into compact [kvh][P][HD] halves with optional ring wrap (for tiled --kv-resident prefill).
__global__ void k_kv_h_f16(const __half* kc, const __half* vc, __half* k16, __half* v16, int ctx, int P, int HD, int HKV,
                           int cell0 = 0, int ring_mod = 0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) HKV * P * HD) return;
    const int64_t per = (int64_t) P * HD;
    const int64_t kvh = i / per, rest = i % per;
    const int cell = (int) (rest / HD), d = (int) (rest % HD);
    const int sc = q36_ring_src_cell(cell0, cell, ring_mod);
    const size_t src = ((size_t) kvh * ctx + (size_t) sc) * (size_t) HD + (size_t) d;
    k16[i] = kc[src];
    v16[i] = vc[src];
}

/// k_kv_f16's source with hybrid K8V4 (--kv k8v4): K dequantised from INT8 (unrotated), V dequantised from rotated Q4_0
/// and inverse-Hadamard-rotated back into [kvh][P][HD] halves.  grid (HKV * P), block 256.
__global__ void k_kv_k8v4_f16(const int8_t* kc, const int8_t* vc, const float* ksc, const __half* vsc, __half* k16,
                              __half* v16, int ctx, int P, int HD, int HKV, int cell0 = 0, int ring_mod = 0) {
    __shared__ float vb[256];
    if (HD != 256) return;
    const int cell = (int) (blockIdx.x % P), kvh = (int) (blockIdx.x / P);
    const int d = (int) threadIdx.x;
    const int sc = q36_ring_src_cell(cell0, cell, ring_mod);
    const size_t cell_idx = (size_t) kvh * ctx + (size_t) sc;
    const float kv = (float) kc[cell_idx * (size_t) HD + (size_t) d] * ksc[cell_idx];
    const int vby = (int) (unsigned char) vc[cell_idx * (size_t) (HD / 2) + (size_t) (d >> 1)];
    int vn = (vby >> ((d & 1) * 4)) & 0xF;
    if (vn > 7) vn -= 16;
    const size_t vsl = cell_idx * (size_t) (HD / 32) + (size_t) (d >> 5);
    vb[d] = (float) vn * __half2float(vsc[vsl]);
    fwht256_row(vb);
    const int64_t o = ((int64_t) kvh * P + cell) * HD + d;
    k16[o] = __float2half(kv);
    v16[o] = __float2half(vb[d]);
}

/// Tiled prompt causal softmax with online log-sum-exp update (--kv-resident):
/// processes key tile [tile_start, tile_start + tile_len), updates running tile_m / tile_l for each query row
/// (t0 + t, h), rescales prior unnormalized accumulator `att` by exp(m_old - m_new) when tile_start > 0, and writes
/// unnormalized FP16 weights exp(s * scale - m_new) into S16 so the following V GEMM accumulates with beta = 1.
/// grid (nt, H), block 256 (HD == 256).
__global__ void k_attn_tile_softmax16(const float* S, __half* S16, float* att, float* tile_m, float* tile_l,
                                      int ld, int nt, int t0, int H, int HD, int tile_start, int tile_len,
                                      int pos0_t0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const float* row = S + ((size_t) h * nt + t) * ld;
    __half* out = S16 + ((size_t) h * nt + t) * ld;
    const int qpos = pos0_t0 + t;
    const int n_valid = min(tile_len, max(0, qpos - tile_start + 1));
    const size_t ml_idx = (size_t) (t0 + t) * H + h;
    if (n_valid <= 0) {
        for (int p = tid; p < tile_len; p += blockDim.x) out[p] = __float2half(0.f);
        return;
    }
    float mx = -INFINITY;
    for (int p = tid; p < n_valid; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float m_new = mx;
    float alpha_prev = 0.f;
    if (tile_start > 0) {
        const float m_old = tile_m[ml_idx];
        m_new = fmaxf(m_old, mx);
        alpha_prev = expf(m_old - m_new);
        for (int d = tid; d < HD; d += blockDim.x) att[ml_idx * (size_t) HD + d] *= alpha_prev;
    }
    float sum = 0.f;
    for (int p = tid; p < tile_len; p += blockDim.x) {
        const float e = p < n_valid ? expf(row[p] * scale - m_new) : 0.f;
        out[p] = __float2half(e);
        sum += e;
    }
    sum = block_sum(sum, sh);
    if (tid == 0) {
        tile_m[ml_idx] = m_new;
        tile_l[ml_idx] = (tile_start > 0 ? tile_l[ml_idx] * alpha_prev : 0.f) + sum;
    }
}

/// Final normalization + output gate after tiled prompt attention: att[row][d] = (att[row][d] / tile_l[row]) * sigm(gate[row][d]).
__global__ void k_attn_tile_norm_gate(float* att, const float* tile_l, const float* gate, int n_rows, int HD) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n_rows * HD) return;
    const int row = (int) (i / HD);
    att[i] = (att[i] / tile_l[row]) * sigm(gate[i]);
}
