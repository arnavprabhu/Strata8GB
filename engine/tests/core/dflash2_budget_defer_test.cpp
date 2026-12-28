// CPU-runnable mock-CUDA unit test for Dflash2Drafter ring log budget enforcement,
// stash eviction ordering, copy-on-write branching, defer_rows() pinned-memory failure fallback,
// and host RAM footprint / PLE residency admission accounting.
#include "strata/core/dflash2.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

// ---- Deterministic CPU stubs for the CUDA kernels exercised by load(), context(), and rebuild() ----
namespace strata::kernels {

bool df2_bf16_ring_supported() { return false; }
int df2_attn_part_chunks(int) { return kDf2MaxChunks; }   // (no STRATA_DF2_ATTN_SPLIT here)
bool df2_kv_fuse_supported() { return false; }

size_t native_q8_1_bytes(int cols, int nrows) { return (size_t) nrows * (size_t) (cols / 32) * 36u; }
size_t native_q8_1_il_bytes(int cols, int nrows) { return native_q8_1_bytes(cols, nrows); }

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void*) {
    if (dst && src && n > 0) std::memcpy(dst, src, (size_t) n * sizeof(int32_t));
}

void df2_q4_tile(const void*, void* qs, void* dpl, int, int64_t, void*) {
    (void) qs; (void) dpl;
}

void df2_q8_tile(const void*, void* qs, void* dpl, int, int64_t, void*) {
    (void) qs; (void) dpl;
}

void df2_rope_inv(float theta, double* inv, void*) {
    for (int i = 0; i < 64; ++i)
        inv[i] = std::pow((double) theta, -2.0 * (double) i / 128.0);
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void*) {
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < 64; ++i) {
            const double ang = (double) pos[r] * inv[i];
            table[(size_t) r * 128 + (size_t) i] = (float) std::cos(ang);
            table[(size_t) r * 128 + 64 + (size_t) i] = (float) std::sin(ang);
        }
    }
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void*) {
    for (int r = 0; r < rows; ++r) pos[r] = pos0 + r;
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq_v, float* xd, void*) {
    auto* xq = static_cast<int8_t*>(xq_v);
    const int nb = K / 32;
    for (int r = 0; r < ncols; ++r) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j)
                amax = std::max(amax, std::fabs(x[(size_t) r * (size_t) K + (size_t) b * 32 + (size_t) j]));
            const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
            xd[(size_t) r * (size_t) nb + (size_t) b] = d;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = x[(size_t) r * (size_t) K + (size_t) b * 32 + (size_t) j] * inv;
                int q = (int) std::lround(v);
                q = std::max(-127, std::min(127, q));
                xq[(size_t) r * (size_t) K + (size_t) b * 32 + (size_t) j] = (int8_t) q;
            }
        }
    }
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq_v, float* xd, void*) {
    std::vector<float> tmp((size_t) rows * (size_t) N);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < N; ++c) {
            const float v = h[(size_t) r * (size_t) N + (size_t) c];
            ss += (double) v * (double) v;
        }
        const float inv = 1.0f / std::sqrt((float) (ss / (double) N) + eps);
        for (int c = 0; c < N; ++c) {
            const float v = h[(size_t) r * (size_t) N + (size_t) c] * inv * (gamma ? gamma[c] : 1.0f);
            tmp[(size_t) r * (size_t) N + (size_t) c] = v;
            if (xn) xn[(size_t) r * (size_t) N + (size_t) c] = v;
        }
    }
    df2_quant_rows(tmp.data(), N, rows, xq_v, xd, nullptr);
}

void df2_gemm(const Df2Mat* mats, int n, const void* xq_v, const float* xd, int n_in, int ncols, void*, bool) {
    const auto* xq = static_cast<const int8_t*>(xq_v);
    const int nb = n_in / 32;
    for (int m = 0; m < n; ++m) {
        float* y = mats[m].y;
        const int n_out = mats[m].n_out;
        const uint32_t salt = (uint32_t) (m + 1) * 2654435761u ^ (uint32_t) n_out;
        for (int r = 0; r < ncols; ++r) {
            for (int o = 0; o < n_out; ++o) {
                const int idx = o % n_in;
                const float xval = (float) xq[(size_t) r * (size_t) n_in + (size_t) idx] *
                                   xd[(size_t) r * (size_t) nb + (size_t) (idx / 32)];
                const float w = 0.5f + 0.125f * (float) (((uint32_t) o ^ salt) & 7u);
                y[(size_t) r * (size_t) n_out + (size_t) o] = xval * w;
            }
        }
    }
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                 float* kring, float* vring, int slots, int rows, int heads, float eps, void*,
                 int64_t* tag, const int32_t* epoch) {
    constexpr int HD = 128;
    const int32_t ep = epoch ? *epoch : 0;
    for (int r = 0; r < rows; ++r) {
        const int64_t p = pos[r];
        const int slot = (int) (p % slots);
        for (int h = 0; h < heads; ++h) {
            const float* kr = kin + ((size_t) r * (size_t) heads + (size_t) h) * HD;
            const float* vr = vin + ((size_t) r * (size_t) heads + (size_t) h) * HD;
            double ss = 0.0;
            for (int d = 0; d < HD; ++d) ss += (double) kr[d] * (double) kr[d];
            const float inv = 1.0f / std::sqrt((float) (ss / (double) HD) + eps);
            float* kd = kring + ((size_t) h * (size_t) slots + (size_t) slot) * HD;
            float* vd = vring + ((size_t) h * (size_t) slots + (size_t) slot) * HD;
            const float* cos_t = table + (size_t) r * 128;
            const float* sin_t = cos_t + 64;
            for (int i = 0; i < 64; ++i) {
                const float x0 = kr[i] * inv * (gk ? gk[i] : 1.0f);
                const float x1 = kr[i + 64] * inv * (gk ? gk[i + 64] : 1.0f);
                kd[i] = x0 * cos_t[i] - x1 * sin_t[i];
                kd[i + 64] = x0 * sin_t[i] + x1 * cos_t[i];
            }
            std::memcpy(vd, vr, HD * sizeof(float));
        }
        if (tag) tag[slot] = ((int64_t) ep << 32) | (p & 0xFFFFFFFFll);
    }
}

void df2_kv_ring_bf16(const float*, const float*, const float*, const int32_t*, const float*,
                      uint16_t*, uint16_t*, int, int, int, float, void*, int64_t*, const int32_t*) {}

}  // namespace strata::kernels

using strata::core::Dflash2Drafter;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-92s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

uint32_t hash32(uint32_t x) {
    x ^= x >> 15; x *= 2246822519u;
    x ^= x >> 13; x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

float tap_value(uint32_t lineage, int64_t pos, int i) {
    const uint32_t h = hash32((uint32_t) pos * 2654435761u ^ (uint32_t) i * 40503u ^ lineage * 97531u);
    return ((float) (h & 0xFFFFu) / 32768.0f - 1.0f) * (1.0f + 0.25f * (float) (i % 7));
}

int32_t token_of(uint32_t lineage, int64_t pos) {
    return (int32_t) (1000 + ((uint32_t) pos * 7919u + lineage * 104729u) % 50000u);
}

std::vector<int32_t> ids_of(uint32_t lineage, int64_t n) {
    std::vector<int32_t> v((size_t) n);
    for (int64_t p = 0; p < n; ++p) v[(size_t) p] = token_of(lineage, p);
    return v;
}

bool write_synthetic_df2p(const std::string& path) {
    constexpr int N = 512, L = 1, NH = 4, NKV = 1, HD = 128, I = 512, GROUP = 16, RANK = 256, VOCAB = 1;
    constexpr int CONV_STRIDE = 4 * (N / GROUP);
    std::string index =
        "cfg hidden 512\n"
        "cfg layers 1\n"
        "cfg heads 4\n"
        "cfg kv_heads 1\n"
        "cfg head_dim 128\n"
        "cfg inter 512\n"
        "cfg window 2048\n"
        "cfg rope_theta 10000\n"
        "cfg eps 1e-6\n"
        "cfg conv_group 16\n"
        "cfg rank 256\n"
        "cfg mask_token 0\n"
        "cfg vocab 1\n"
        "cfg taps 0,1\n";
    uint64_t off = 0;
    auto add_tensor = [&](const std::string& name, const char* dtype, int rows, int cols) {
        const uint64_t ne = (uint64_t) rows * (uint64_t) cols;
        uint64_t bytes = 0;
        if (std::strcmp(dtype, "q4_0") == 0) bytes = (ne / 32u) * 18u;
        else if (std::strcmp(dtype, "bf16") == 0) bytes = ne * 2u;
        else bytes = ne * 4u;
        index += "t " + name + " " + dtype + " " + std::to_string(rows) + " " + std::to_string(cols) + " " +
                 std::to_string(off) + " " + std::to_string(bytes) + "\n";
        off = (off + bytes + 15u) & ~uint64_t{15u};
    };
    add_tensor("fc.weight", "q4_0", N, 2 * N);
    add_tensor("hidden_norm.weight", "f32", 1, N);
    add_tensor("norm.weight", "f32", 1, N);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_tensor(p + "attention_conv.kernel_projection.weight", "q4_0", CONV_STRIDE, N);
        add_tensor(p + "attention_conv.base_kernel", "f32", 1, 4 * N);
        add_tensor(p + "mlp_conv.kernel_projection.weight", "q4_0", CONV_STRIDE, N);
        add_tensor(p + "mlp_conv.base_kernel", "f32", 1, 4 * N);
        add_tensor(p + "input_layernorm.weight", "f32", 1, N);
        add_tensor(p + "post_attention_layernorm.weight", "f32", 1, N);
        add_tensor(p + "self_attn.q_norm.weight", "f32", 1, HD);
        add_tensor(p + "self_attn.k_norm.weight", "f32", 1, HD);
        add_tensor(p + "self_attn.q_proj.weight", "q4_0", NH * HD, N);
        add_tensor(p + "self_attn.k_proj.weight", "q4_0", NKV * HD, N);
        add_tensor(p + "self_attn.v_proj.weight", "q4_0", NKV * HD, N);
        add_tensor(p + "self_attn.o_proj.weight", "q4_0", N, NH * HD);
        add_tensor(p + "mlp.gate_proj.weight", "q4_0", I, N);
        add_tensor(p + "mlp.up_proj.weight", "q4_0", I, N);
        add_tensor(p + "mlp.down_proj.weight", "q4_0", N, I);
    }
    add_tensor("candidate_selector.hidden_projection.weight", "q4_0", RANK, N);
    add_tensor("candidate_selector.predecessor_codebook", "bf16", VOCAB, RANK);
    add_tensor("candidate_selector.successor_codebook", "bf16", VOCAB, RANK);

    std::vector<uint8_t> data((size_t) off, 0u);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {0x50324644u, 1u, (uint32_t) index.size()};
    const bool ok = std::fwrite(hdr, 4, 3, f) == 3 &&
                    std::fwrite(index.data(), 1, index.size(), f) == index.size() &&
                    std::fwrite(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    return ok;
}

bool feed(Dflash2Drafter& d, uint32_t lineage, int64_t from, int64_t to, std::string& err, bool check_budget = false) {
    const int tap_w = d.n_taps() * d.n_embd();
    std::vector<float> h((size_t) 256 * (size_t) tap_w);
    for (int64_t p0 = from; p0 < to; p0 += 256) {
        const int64_t n = std::min<int64_t>(256, to - p0);
        for (int64_t r = 0; r < n; ++r)
            for (int i = 0; i < tap_w; ++i)
                h[(size_t) r * (size_t) tap_w + (size_t) i] = tap_value(lineage, p0 + r, i);
        if (!d.context(h.data(), n, p0, err)) return false;
        std::vector<int32_t> tk((size_t) n);
        for (int64_t r = 0; r < n; ++r) tk[(size_t) r] = token_of(lineage, p0 + r);
        d.note_rows(tk.data(), n, p0);
        if (check_budget && d.ring_log_bytes() + d.ring_stash_bytes() > d.stash_budget_bytes()) return false;
    }
    return true;
}

int count_bad(Dflash2Drafter& d, const std::vector<float>& ref, int64_t lo, int64_t hi, int* wrong_tag) {
    std::vector<float> now;
    std::vector<int64_t> tags;
    std::string err;
    if (!d.debug_ring(now, tags, err)) return 1 << 20;
    const int nkv = d.n_kv_heads(), nl = d.n_layers();
    const size_t per = (size_t) Dflash2Drafter::kRing * (size_t) nkv * 128;
    int bad = 0;
    *wrong_tag = 0;
    for (int64_t p = lo; p < hi; ++p) {
        const int slot = (int) (p % Dflash2Drafter::kRing);
        if ((tags[(size_t) slot] & 0xFFFFFFFFll) != p || tags[(size_t) slot] < 0) { ++*wrong_tag; ++bad; continue; }
        bool eq = true;
        for (int l = 0; l < nl && eq; ++l)
            for (int kv = 0; kv < 2 && eq; ++kv)
                for (int h = 0; h < nkv && eq; ++h) {
                    const size_t off = ((size_t) l * 2 + (size_t) kv) * per + ((size_t) h * Dflash2Drafter::kRing + (size_t) slot) * 128;
                    if (std::memcmp(&now[off], &ref[off], 128 * 4) != 0) eq = false;
                }
        if (!eq) ++bad;
    }
    return bad;
}

}  // namespace

int main() {
    long pid = 0;
#ifndef _WIN32
    pid = (long) ::getpid();
#endif
    const auto pack_path = std::filesystem::temp_directory_path() / ("strata_df2_budget_test_" + std::to_string(pid) + ".pack");
    struct Guard {
        std::filesystem::path p;
        ~Guard() { std::error_code ec; std::filesystem::remove(p, ec); }
    } guard{pack_path};
    if (!write_synthetic_df2p(pack_path.string())) {
        std::fprintf(stderr, "failed to write synthetic pack\n");
        return 1;
    }

    std::string err;

    // ---- 1. Deep-context budget enforcement & bit-exact tail rebuild vs trimmed prefix ----
    std::printf("1 deep-context budget enforcement (STRATA_DF2_LOG_MIB=2)\n");
    {
        setenv("STRATA_DF2_LOG_MIB", "2", 1);
        Dflash2Drafter d;
        check(d.load(pack_path.string(), 0, err), "load synthetic pack with 2 MiB budget");
        unsetenv("STRATA_DF2_LOG_MIB");

        const int64_t total_pos = 8192;
        const int64_t tail_P = 7500, tail_N = 7505;
        std::vector<float> ref_tail;
        std::vector<int64_t> ref_tags;
        check(feed(d, 1, 0, tail_P, err, true), "feeding to tail_P stays <= stash_budget_ at every chunk");
        check(d.debug_ring(ref_tail, ref_tags, err), "capture reference ring at tail_P");
        check(feed(d, 1, tail_P, total_pos, err, true), "feeding to 8192 stays <= stash_budget_ at every chunk");
        check(d.ring_log_bytes() + d.ring_stash_bytes() <= d.stash_budget_bytes(),
              "combined ring_log_bytes + ring_stash_bytes <= stash_budget_");

        // Rewind within retained tail -> bit-exact rebuild
        const auto ids_tail = ids_of(1, tail_N);
        bool cold = true;
        d.begin_request(ids_tail.data(), tail_N, tail_P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref_tail, tail_N - 2047, tail_P, &wt);
        check(bad == 0 && wt == 0 && d.last_missing == 0 && !cold,
              "retained tail rewind rebuilds every slot bit-for-bit identically");

        // Rewind into trimmed older prefix -> cleanly reports missing rows and cold
        const int64_t old_P = 2500, old_N = 2505;
        const auto ids_old = ids_of(1, old_N);
        cold = false;
        d.begin_request(ids_old.data(), old_N, old_P, &cold);
        check(cold && d.last_missing > 0, "trimmed older positions cleanly report missing rows and cold");
    }

    // ---- 2. Stash eviction before cur trim & stash_push non-self-eviction ----
    std::printf("2 stash eviction priority & non-self-eviction\n");
    {
        setenv("STRATA_DF2_LOG_MIB", "2", 1);
        Dflash2Drafter d;
        check(d.load(pack_path.string(), 0, err), "load synthetic pack");
        unsetenv("STRATA_DF2_LOG_MIB");

        check(feed(d, 10, 0, 2304, err, true), "feed lineage A (2304 rows ~1.3 MiB <= 2 MiB)");
        // Switch to lineage B -> A is parked in stash_ and NOT self-evicted
        const auto idsB = ids_of(20, 2304);
        bool cold = false;
        d.begin_request(idsB.data(), 2304, 0, &cold);
        check(d.ring_stash_bytes() > 0 && d.ring_stats.stash_stores == 1 && d.ring_stats.stash_evictions == 0,
              "stash_push keeps bounded lineage A without self-eviction");

        // Feed lineage B to 2304 rows: A + B > 2 MiB -> A is evicted from stash_ first, B stays intact
        check(feed(d, 20, 0, 2304, err, true), "feeding B evicts stash_ first and keeps total <= stash_budget_");
        check(d.ring_stats.stash_evictions >= 1 && d.ring_stash_bytes() == 0,
              "older parked lineage A was evicted from stash_");
        check(d.ring_log_bytes() <= d.stash_budget_bytes(), "live lineage B stays within budget");

        // Switch to lineage C -> bounded B is parked and NOT self-evicted
        const auto idsC = ids_of(30, 512);
        d.begin_request(idsC.data(), 512, 0, &cold);
        check(d.ring_stash_bytes() > 0 && d.ring_stats.stash_stores == 2,
              "stash_push parks bounded lineage B without dropping it");
    }

    // ---- 3. Copy-on-write branching preserved under budget ----
    std::printf("3 copy-on-write branch preservation\n");
    {
        setenv("STRATA_DF2_LOG_MIB", "4", 1);
        Dflash2Drafter d;
        check(d.load(pack_path.string(), 0, err), "load synthetic pack with 4 MiB budget");
        unsetenv("STRATA_DF2_LOG_MIB");

        const int64_t P = 2800, N = 2805;
        std::vector<float> refP;
        std::vector<int64_t> refTags;
        check(feed(d, 1, 0, P, err, true), "feed A to P");
        check(d.debug_ring(refP, refTags, err), "capture A reference at P");
        check(feed(d, 1, P, P + 600, err, true), "continue A past P");

        // Branch at P - 300 with lineage 3 tokens
        auto ids_br = ids_of(1, P - 300);
        for (int64_t p = P - 300; p < P + 100; ++p) ids_br.push_back(token_of(3, p));
        bool cold = false;
        d.begin_request(ids_br.data(), (int64_t) ids_br.size(), P - 300, &cold);
        check(d.ring_stash_bytes() > 0, "branch CoW copy kept in stash_");
        check(feed(d, 3, P - 300, P + 100, err, true), "feed new branch");

        // Resume old branch A at P -> swaps from stash and rebuilds bit-exact
        const auto idsA = ids_of(1, N);
        cold = true;
        d.begin_request(idsA.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, refP, N - 2047, P, &wt);
        check(d.ring_stats.stash_hits >= 1 && bad == 0 && wt == 0 && !cold,
              "old CoW branch restored from stash and rebuilt bit-exact");
    }

    // ---- 4. defer_rows() cudaHostAlloc failure fallback (batch & solo patterns) ----
    std::printf("4 defer_rows() pinned allocation failure fallback\n");
    {
        Dflash2Drafter d, dref;
        check(d.load(pack_path.string(), 0, err) && dref.load(pack_path.string(), 0, err), "load dut and ref");
        const int tap_w = d.n_taps() * d.n_embd();

        // Seed [0, 32)
        check(feed(d, 7, 0, 32, err) && feed(dref, 7, 0, 32, err), "seed [0, 32)");

        // Force cudaHostAlloc failure on the very next call (inside defer_rows)
        auto& mc = strata_mock_cuda::counters();
        mc.fail_host_alloc_on = mc.host_alloc_calls + 1;
        std::string derr;
        float* dst = d.defer_rows(32, 8, derr);
        mc.fail_host_alloc_on = -1;
        check(dst == nullptr && !derr.empty() && !d.has_deferred(),
              "defer_rows() returns nullptr cleanly when cudaHostAlloc fails");

        // Solo/batch fallback path: flush (no-op) + immediate context() for [32, 40)
        bool ok = d.catch_up(32, err);
        d.clear_deferred();
        if (ok) ok = feed(d, 7, 32, 40, err);
        check(ok, "immediate context() fallback succeeds after cudaHostAlloc failure");

        // Now test wrap-crossing failure when some rows are already deferred:
        // defer [2040, 2048) (succeeds), then fail on [2048, 2054) -> flush [2040, 2048) + context([2048, 2054))
        check(feed(d, 7, 40, 2040, err) && feed(dref, 7, 32, 2040, err), "advance both to 2040");
        float* dst1 = d.defer_rows(2040, 8, err);
        check(dst1 != nullptr, "first half [2040, 2048) deferred before wrap");
        if (dst1 != nullptr) {
            for (int r = 0; r < 8; ++r)
                for (int i = 0; i < tap_w; ++i)
                    dst1[(size_t) r * (size_t) tap_w + (size_t) i] = tap_value(7, 2040 + r, i);
        }
        d.debug_fail_defer(true);
        float* dst2 = d.defer_rows(2048, 6, derr);
        check(dst2 == nullptr, "second half [2048, 2054) fails defer_rows()");
        ok = d.catch_up(2048, err);
        d.clear_deferred();
        if (ok) ok = feed(d, 7, 2048, 2054, err);
        check(ok && !d.has_deferred(), "wrap fallback flushes held rows and replays remainder via context()");

        check(feed(dref, 7, 2040, 2054, err), "advance ref through [2040, 2054)");
        std::vector<float> ref_kv;
        std::vector<int64_t> ref_tags;
        check(dref.debug_ring(ref_kv, ref_tags, err), "capture ref ring");
        int wt = 0;
        const int bad = count_bad(d, ref_kv, 0, 2054, &wt);
        check(bad == 0 && wt == 0, "fallback K/V ring and tags match uninterrupted reference bit-for-bit");
    }

    // ---- 5. Host RAM footprint helpers & PLE residency admission ----
    std::printf("5 host RAM footprint helpers & PLE residency admission\n");
    {
        setenv("STRATA_DF2_LOG_MIB", "256", 1);
        Dflash2Drafter d;
        check(d.load(pack_path.string(), 0, err), "load pack with 256 MiB log budget");
        const uint64_t expected_defer = (uint64_t) Dflash2Drafter::kRing2048 * (uint64_t) d.n_taps() * (uint64_t) d.n_embd() * 4ull;
        const uint64_t expected_log = 256ull << 20;
        check(d.max_host_ram_bytes(false) == expected_log, "max_host_ram_bytes(false) == stash_budget_");
        check(d.max_host_ram_bytes(true) == expected_log + expected_defer,
              "max_host_ram_bytes(true) == stash_budget_ + kRing2048 * taps * N * 4");
        check(Dflash2Drafter::estimate_host_ram_bytes(pack_path.string(), 512, false) == d.max_host_ram_bytes(false),
              "estimate_host_ram_bytes(defer=false) matches loaded drafter");
        check(Dflash2Drafter::estimate_host_ram_bytes(pack_path.string(), 512, true) == d.max_host_ram_bytes(true),
              "estimate_host_ram_bytes(defer=true) matches loaded drafter");
        unsetenv("STRATA_DF2_LOG_MIB");

        constexpr uint64_t GiB = 1ull << 30;
        const uint64_t table = 20ull * GiB, experts = 30ull * GiB, headroom = 8ull * GiB;
        const uint64_t df2_total = 5ull * d.max_host_ram_bytes(true);   // batch=4 -> 5 drafters
        check(strata::core::ple_resident_admit(table + experts + df2_total + headroom, table, experts, headroom, df2_total),
              "ple_resident_admit accepts exact table + experts + df2_total + headroom");
        check(!strata::core::ple_resident_admit(table + experts + df2_total + headroom - 1, table, experts, headroom, df2_total),
              "ple_resident_admit rejects 1 byte below table + experts + df2_total + headroom");
    }

    // ---- 6. bind_raw() logit VRAM accounting (single-row-set, double-row-set, and rebind) ----
    std::printf("6 bind_raw() logit VRAM accounting\n");
    {
        std::vector<int32_t> vocab(1024);
        for (size_t i = 0; i < vocab.size(); ++i) vocab[i] = static_cast<int32_t>(i);
        uint32_t dummy_head = 0;
        Dflash2Drafter::EmbedFn noop_embed = [](const int32_t*, int, float*, cudaStream_t) {};

        // Single-row-set (kDrafts = 7 rows)
        Dflash2Drafter d1;
        check(d1.load(pack_path.string(), 0, err), "load drafter for single-row-set bind_raw()");
        d1.debug_set_double_logits(0);
        const uint64_t vram1_before = d1.vram_bytes();
        check(d1.bind_raw(noop_embed, &dummy_head, 0, 2048, vocab, err), "bind_raw() succeeds on single-row-set path");
        const uint64_t expect1 = (uint64_t) vocab.size() * 4ull +
                                 (uint64_t) Dflash2Drafter::kDrafts * (uint64_t) vocab.size() * 4ull;
        check(d1.n_draft_vocab() == (int64_t) vocab.size() && d1.vram_bytes() - vram1_before == expect1,
              "single-row-set bind_raw() accounts for dvocab + kDrafts * n_dvocab * 4");
        const uint64_t vram1_after = d1.vram_bytes();
        check(d1.bind_raw(noop_embed, &dummy_head, 0, (int64_t) vocab.size(), {}, err) && d1.vram_bytes() == vram1_after,
              "single-row-set rebind does not double-count logits_ VRAM");

        // Double-row-set (2 * kDrafts = 14 rows, active under r9700_q4_draft_active())
        Dflash2Drafter d2;
        check(d2.load(pack_path.string(), 0, err), "load drafter for double-row-set bind_raw()");
        d2.debug_set_double_logits(1);
        const uint64_t vram2_before = d2.vram_bytes();
        check(d2.bind_raw(noop_embed, &dummy_head, 0, 2048, vocab, err), "bind_raw() succeeds on double-row-set path");
        const uint64_t expect2 = (uint64_t) vocab.size() * 4ull +
                                 (uint64_t) (2 * Dflash2Drafter::kDrafts) * (uint64_t) vocab.size() * 4ull;
        check(d2.n_draft_vocab() == (int64_t) vocab.size() && d2.vram_bytes() - vram2_before == expect2,
              "double-row-set bind_raw() accounts for dvocab + 2 * kDrafts * n_dvocab * 4");
        const uint64_t vram2_after = d2.vram_bytes();
        check(d2.bind_raw(noop_embed, &dummy_head, 0, (int64_t) vocab.size(), {}, err) && d2.vram_bytes() == vram2_after,
              "double-row-set rebind does not double-count logits_ VRAM");
    }

    std::printf(g_fail == 0 ? "dflash2_budget_defer_test: ok\n" : "dflash2_budget_defer_test: FAILED (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
