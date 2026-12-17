// q4_sealkv_math_test: host-runnable unit tests for SealKV FWHT-128, Lloyd-Max quantizers,
// Seal4/Seal2 block round-trips, cell routing across sink/sealed/ring boundaries, and remapped
// speculative tree verification slots (c = pos0 + anc[d] >= logical n_kv). No GPU required.
#include "q4_sealkv_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

namespace {

struct HostSealBlock {
    uint16_t mean_scale_f16 = 0;
    uint8_t  mean_q4[64] = {};
    uint16_t tok_std_f16[16] = {};
    uint8_t  codes[16 * 64] = {};  // 64B/tok for Seal4, 32B/tok for Seal2
};

template <int BITS>
HostSealBlock encode_host_block(const float tokens[16][128]) {
    HostSealBlock blk{};
    float rot[16][128];
    for (int t = 0; t < 16; ++t) seal_rotate128(tokens[t], rot[t]);

    float mu[128];
    float max_abs = 0.0f;
    for (int d = 0; d < 128; ++d) {
        float s = 0.0f;
        for (int t = 0; t < 16; ++t) s += rot[t][d];
        mu[d] = s * (1.0f / 16.0f);
        max_abs = std::max(max_abs, std::fabs(mu[d]));
    }

    const float ms = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
    blk.mean_scale_f16 = sealkv_f32_to_f16_rn_bits(ms);
    const float ms_q = sealkv_f16_bits_to_f32(blk.mean_scale_f16);
    const float inv_ms = (ms_q > 0.0f) ? (1.0f / ms_q) : 0.0f;

    float mu_hat[128];
    for (int i = 0; i < 64; ++i) {
        const int q0 = std::max(0, std::min(15, static_cast<int>(std::rintf(mu[i * 2 + 0] * inv_ms + 7.5f))));
        const int q1 = std::max(0, std::min(15, static_cast<int>(std::rintf(mu[i * 2 + 1] * inv_ms + 7.5f))));
        blk.mean_q4[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        mu_hat[i * 2 + 0] = (static_cast<float>(q0) - 7.5f) * ms_q;
        mu_hat[i * 2 + 1] = (static_cast<float>(q1) - 7.5f) * ms_q;
    }

    for (int t = 0; t < 16; ++t) {
        float res[128];
        float var = 0.0f;
        for (int d = 0; d < 128; ++d) {
            res[d] = rot[t][d] - mu_hat[d];
            var += res[d] * res[d];
        }
        const float std_v = std::sqrt(var * (1.0f / 128.0f));
        blk.tok_std_f16[t] = sealkv_f32_to_f16_rn_bits(std_v);
        const float std_q = sealkv_f16_bits_to_f32(blk.tok_std_f16[t]);
        const float inv_std = (std_q > 1e-12f) ? (1.0f / std_q) : 0.0f;

        if constexpr (BITS == 4) {
            for (int i = 0; i < 64; ++i) {
                const uint32_t q0 = seal_quant_lloyd4(res[i * 2 + 0] * inv_std);
                const uint32_t q1 = seal_quant_lloyd4(res[i * 2 + 1] * inv_std);
                blk.codes[t * 64 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        } else {
            for (int i = 0; i < 32; ++i) {
                const uint32_t q0 = seal_quant_lloyd2(res[i * 4 + 0] * inv_std);
                const uint32_t q1 = seal_quant_lloyd2(res[i * 4 + 1] * inv_std);
                const uint32_t q2 = seal_quant_lloyd2(res[i * 4 + 2] * inv_std);
                const uint32_t q3 = seal_quant_lloyd2(res[i * 4 + 3] * inv_std);
                blk.codes[t * 32 + i] = static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
            }
        }
    }
    return blk;
}

template <int BITS>
void decode_host_rot(const HostSealBlock& blk, int sub, float out_rot[128]) {
    const float ms = sealkv_f16_bits_to_f32(blk.mean_scale_f16);
    const float st = sealkv_f16_bits_to_f32(blk.tok_std_f16[sub]);
    for (int i = 0; i < 64; ++i) {
        const uint8_t m = blk.mean_q4[i];
        const float mu0 = (static_cast<float>(m & 0x0Fu) - 7.5f) * ms;
        const float mu1 = (static_cast<float>(m >> 4) - 7.5f) * ms;
        if constexpr (BITS == 4) {
            const uint8_t c = blk.codes[sub * 64 + i];
            out_rot[i * 2 + 0] = std::fma(st, seal_dequant_lloyd4(c & 0x0Fu), mu0);
            out_rot[i * 2 + 1] = std::fma(st, seal_dequant_lloyd4(c >> 4), mu1);
        } else {
            const uint8_t c = blk.codes[sub * 32 + (i >> 1)];
            const int shift = (i & 1) * 4;
            out_rot[i * 2 + 0] = std::fma(st, seal_dequant_lloyd2((c >> shift) & 3u), mu0);
            out_rot[i * 2 + 1] = std::fma(st, seal_dequant_lloyd2((c >> (shift + 2)) & 3u), mu1);
        }
    }
}

void test_fwht_and_rotation(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int trial = 0; trial < 200; ++trial) {
        float x[128], y[128], rx[128], ry[128], ux[128];
        for (int d = 0; d < 128; ++d) {
            x[d] = nd(rng);
            y[d] = nd(rng);
        }
        seal_rotate128(x, rx);
        seal_rotate128(y, ry);
        seal_unrotate128(rx, ux);

        double dot_orig = 0.0, dot_rot = 0.0;
        double max_inv_err = 0.0;
        for (int d = 0; d < 128; ++d) {
            dot_orig += static_cast<double>(x[d]) * y[d];
            dot_rot  += static_cast<double>(rx[d]) * ry[d];
            max_inv_err = std::max(max_inv_err, std::fabs(static_cast<double>(ux[d]) - x[d]));
        }
        CHECK(max_inv_err < 1e-4);
        CHECK(std::fabs(dot_orig - dot_rot) < 1e-3 * (std::fabs(dot_orig) + 1.0));
    }
}

void test_lloyd_quantizers() {
    // Check exact nearest-centroid property on dense sweep and extreme values
    for (int i = -4000; i <= 4000; ++i) {
        const float z = static_cast<float>(i) * 0.001f;
        const uint32_t q2 = seal_quant_lloyd2(z);
        CHECK(q2 < 4u);
        const float d2 = std::fabs(z - seal_dequant_lloyd2(q2));
        for (uint32_t c = 0; c < 4u; ++c) {
            CHECK(d2 <= std::fabs(z - seal_dequant_lloyd2(c)) + 1e-5f);
        }
        const uint32_t q4 = seal_quant_lloyd4(z);
        CHECK(q4 < 16u);
        const float d4 = std::fabs(z - seal_dequant_lloyd4(q4));
        for (uint32_t c = 0; c < 16u; ++c) {
            CHECK(d4 <= std::fabs(z - seal_dequant_lloyd4(c)) + 1e-5f);
        }
    }
    CHECK(seal_quant_lloyd2(-1e6f) == 0u);
    CHECK(seal_quant_lloyd2( 1e6f) == 3u);
    CHECK(seal_quant_lloyd4(-1e6f) == 0u);
    CHECK(seal_quant_lloyd4( 1e6f) == 15u);
}

void test_seal_roundtrip(std::mt19937& rng) {
    // 1. All-zero block: must decode to exact zeros with no NaN/Inf
    {
        float zeros[16][128] = {};
        const auto b4 = encode_host_block<4>(zeros);
        const auto b2 = encode_host_block<2>(zeros);
        for (int t = 0; t < 16; ++t) {
            float r4[128], r2[128], u4[128], u2[128];
            decode_host_rot<4>(b4, t, r4);
            decode_host_rot<2>(b2, t, r2);
            seal_unrotate128(r4, u4);
            seal_unrotate128(r2, u2);
            for (int d = 0; d < 128; ++d) {
                CHECK(std::isfinite(u4[d]) && std::fabs(u4[d]) == 0.0f);
                CHECK(std::isfinite(u2[d]) && std::fabs(u2[d]) == 0.0f);
            }
        }
    }

    // 2. Random Gaussian blocks: verify Seal4 and Seal2 cosine similarity and rotated-domain equivalence
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float tokens[16][128];
    float shared_bias[128];
    for (int d = 0; d < 128; ++d) shared_bias[d] = nd(rng) * 0.5f;
    for (int t = 0; t < 16; ++t) {
        for (int d = 0; d < 128; ++d) tokens[t][d] = shared_bias[d] + nd(rng) * 0.7f;
    }

    const auto b4 = encode_host_block<4>(tokens);
    const auto b2 = encode_host_block<2>(tokens);

    double dot4 = 0.0, norm_x = 0.0, norm_4 = 0.0;
    double dot2 = 0.0, norm_2 = 0.0;
    for (int t = 0; t < 16; ++t) {
        float r4[128], u4[128], r2[128], u2[128];
        decode_host_rot<4>(b4, t, r4);
        decode_host_rot<2>(b2, t, r2);
        seal_unrotate128(r4, u4);
        seal_unrotate128(r2, u2);
        for (int d = 0; d < 128; ++d) {
            dot4   += static_cast<double>(tokens[t][d]) * u4[d];
            dot2   += static_cast<double>(tokens[t][d]) * u2[d];
            norm_x += static_cast<double>(tokens[t][d]) * tokens[t][d];
            norm_4 += static_cast<double>(u4[d]) * u4[d];
            norm_2 += static_cast<double>(u2[d]) * u2[d];
        }
    }
    const double cos4 = dot4 / std::sqrt(norm_x * norm_4);
    const double cos2 = dot2 / std::sqrt(norm_x * norm_2);
    CHECK(cos4 > 0.99);
    CHECK(cos2 > 0.90);
    CHECK(cos4 > cos2);

    // 3. Rotated-domain attention equivalence: <q_rot, k_rot> == <q, k_hat> and unrot(sum p*v_rot) == sum p*v_hat
    float q[128], qr[128];
    for (int d = 0; d < 128; ++d) q[d] = nd(rng);
    seal_rotate128(q, qr);
    float acc_rot[128] = {};
    float acc_unrot[128] = {};
    for (int t = 0; t < 16; ++t) {
        float kr[128], kh[128];
        decode_host_rot<4>(b4, t, kr);
        seal_unrotate128(kr, kh);
        double d_rot = 0.0, d_unrot = 0.0;
        for (int d = 0; d < 128; ++d) {
            d_rot   += static_cast<double>(qr[d]) * kr[d];
            d_unrot += static_cast<double>(q[d]) * kh[d];
        }
        CHECK(std::fabs(d_rot - d_unrot) < 1e-3 * (std::fabs(d_unrot) + 1.0));
        const float w = 1.0f / 16.0f;
        for (int d = 0; d < 128; ++d) {
            acc_rot[d]   += w * kr[d];
            acc_unrot[d] += w * kh[d];
        }
    }
    float acc_from_rot[128];
    seal_unrotate128(acc_rot, acc_from_rot);
    for (int d = 0; d < 128; ++d) {
        CHECK(std::fabs(acc_from_rot[d] - acc_unrot[d]) < 1e-4f);
    }
}

void test_cell_routing_and_tree_remap() {
    // Invalid negative cell
    {
        const SealCellRoute r = sealkv_route_cell(-1, 128);
        CHECK(r.source == SealCellSource::Invalid);
    }

    // Edge case 1: pos0 < kSealSinkToks (128), tree spans across 128 boundary.
    // Suppose pos0 = 120, n = 16, sealed_until = 128.
    // Tree node t = 12 has depth = 1 -> logical n_kv = 122, anc = {0, 12}.
    // Remapped physical slots are 120 (< 128 -> Sink) and 132 (>= 128, >= sealed_until -> Ring[132]).
    // Notice 132 >= logical n_kv (122) MUST NOT be rejected!
    {
        const int pos0 = 120;
        const int su = sealkv_target_sealed_until(pos0);
        CHECK(su == kSealSinkToks);
        const int logical_n_kv = pos0 + 1 + 1;  // depth = 1 -> n_kv = 122
        const int c_root = pos0 + 0;            // 120
        const int c_node = pos0 + 12;           // 132 >= logical_n_kv!
        CHECK(c_node >= logical_n_kv);

        const SealCellRoute r_root = sealkv_route_cell(c_root, su);
        CHECK(r_root.source == SealCellSource::Sink);
        CHECK(r_root.index == 120);

        const SealCellRoute r_node = sealkv_route_cell(c_node, su);
        CHECK(r_node.source == SealCellSource::Ring);
        CHECK(r_node.index == (132 & (kSealRingToks - 1)));
    }

    // Edge case 2: pos0 crosses kSealRingToks (256), e.g., pos0 = 250, n = 16.
    // sealed_until = (250 - 32) & ~15 = 208.
    // Committed cells: [0..127] -> Sink, [128..207] -> Sealed, [208..249] -> Ring.
    // Remapped provisional tree cells: [250..265] -> Ring with wraparound (256..265 -> ring slots 0..9).
    {
        const int pos0 = 250;
        const int su = sealkv_target_sealed_until(pos0);
        CHECK(su == 208);

        const SealCellRoute r_sink = sealkv_route_cell(127, su);
        CHECK(r_sink.source == SealCellSource::Sink && r_sink.index == 127);

        const SealCellRoute r_seal0 = sealkv_route_cell(128, su);
        CHECK(r_seal0.source == SealCellSource::Sealed && r_seal0.index == 8 && r_seal0.sub == 0);

        const SealCellRoute r_seal_last = sealkv_route_cell(207, su);
        CHECK(r_seal_last.source == SealCellSource::Sealed && r_seal_last.index == 12 && r_seal_last.sub == 15);

        const SealCellRoute r_ring_pre = sealkv_route_cell(208, su);
        CHECK(r_ring_pre.source == SealCellSource::Ring && r_ring_pre.index == 208);

        // Provisional tree node 10 at depth 1: logical n_kv = 252, remapped physical slot = 260 (wraps to ring[4])
        const int c_wrap = pos0 + 10;  // 260 >= 252
        const SealCellRoute r_wrap = sealkv_route_cell(c_wrap, su);
        CHECK(r_wrap.source == SealCellSource::Ring);
        CHECK(r_wrap.index == 4);
    }
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    test_fwht_and_rotation(rng);
    test_lloyd_quantizers();
    test_seal_roundtrip(rng);
    test_cell_routing_and_tree_remap();
    if (g_bad == 0) std::printf("q4_sealkv_math_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
