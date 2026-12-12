// Regression test for Dflash2Drafter::catch_up() replay of the deferred-rows ring (non-wrapping, wrap-around, and partial).
// Default (STRATA_DF2_MAPPED_RING unset): the ring is plain pinned memory and is replayed 8 rows at a time through landing_.
// STRATA_DF2_MAPPED_RING=1: the ring is mapped and replayed in place in contiguous batched runs; case 4 drops the mapping and
// checks the fallback to the default replay. Every case must give the same K/V ring as an 8-row reference replay.
// Uses a minimal synthetic DF2P v1 pack with deterministic non-zero weights; skips with exit code 77 when no CUDA/HIP device is present.
#include "strata/core/dflash2.hpp"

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

static int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)

namespace {

uint16_t f2h(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t r = (static_cast<uint32_t>(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return static_cast<uint16_t>(sign | r);
}

uint32_t hash32(uint32_t x) {
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

float tap_value(int64_t pos, int i) {
    const uint32_t h = hash32(static_cast<uint32_t>(pos) * 2654435761u ^ static_cast<uint32_t>(i) * 40503u ^ 0x9e3779b9u);
    return (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * (1.0f + 0.25f * static_cast<float>(i % 7));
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
        "cfg taps 0\n";
    struct Entry {
        std::string name;
        std::string dtype;
        int rows = 0;
        int cols = 0;
        uint64_t off = 0;
        uint64_t bytes = 0;
    };
    std::vector<Entry> entries;
    uint64_t off = 0;
    auto add_tensor = [&](const std::string& name, const char* dtype, int rows, int cols) {
        const uint64_t ne = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
        uint64_t bytes = 0;
        if (std::strcmp(dtype, "q4_0") == 0) bytes = (ne / 32u) * 18u;
        else if (std::strcmp(dtype, "bf16") == 0) bytes = ne * 2u;
        else bytes = ne * 4u;
        index += "t " + name + " " + dtype + " " + std::to_string(rows) + " " + std::to_string(cols) + " " +
                 std::to_string(off) + " " + std::to_string(bytes) + "\n";
        entries.push_back({name, dtype, rows, cols, off, bytes});
        off = (off + bytes + 15u) & ~uint64_t{15u};
    };
    add_tensor("fc.weight", "q4_0", N, N);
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

    // Populate deterministic non-zero weights so distinct positions produce distinct K/V ring rows.
    std::vector<uint8_t> data(static_cast<size_t>(off), 0u);
    for (size_t idx = 0; idx < entries.size(); ++idx) {
        const Entry& e = entries[idx];
        uint8_t* dst = data.data() + e.off;
        if (e.dtype == "f32") {
            const size_t ne = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
            for (size_t i = 0; i < ne; ++i) {
                const uint32_t h = hash32(static_cast<uint32_t>(idx * 100003u + i));
                const float v = 0.5f + static_cast<float>(h & 0x3FFu) / 1024.0f;
                std::memcpy(dst + i * 4u, &v, 4u);
            }
        } else if (e.dtype == "q4_0") {
            const size_t nb = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols) / 32u;
            const uint16_t dh = f2h(0.05f);
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* blk = dst + b * 18u;
                blk[0] = static_cast<uint8_t>(dh & 0xffu);
                blk[1] = static_cast<uint8_t>(dh >> 8);
                for (size_t i = 0; i < 16u; ++i) {
                    const uint32_t h = hash32(static_cast<uint32_t>(idx * 1000003u + b * 31u + i));
                    blk[2u + i] = static_cast<uint8_t>(h & 0xffu);
                }
            }
        }
    }

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t hdr[3] = {0x50324644u, 1u, static_cast<uint32_t>(index.size())};  // "DF2P" LE
    const bool ok = std::fwrite(hdr, 4, 3, f) == 3 &&
                    std::fwrite(index.data(), 1, index.size(), f) == index.size() &&
                    std::fwrite(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    return ok;
}

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

// Defer [pos0, pos0 + count) into `d` using the same wrap-safe split as generate.cpp.
bool defer_range(strata::core::Dflash2Drafter& d, int64_t pos0, int64_t count, std::string& err) {
    const int tap_w = d.n_taps() * d.n_embd();
    int64_t done = 0;
    while (done < count) {
        const int64_t p = pos0 + done;
        const int off = static_cast<int>(p % strata::core::Dflash2Drafter::kRing2048);
        const int n = static_cast<int>(std::min<int64_t>(count - done, strata::core::Dflash2Drafter::kRing2048 - off));
        float* dst = d.defer_rows(p, n, err);
        if (dst == nullptr) return false;
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < tap_w; ++i)
                dst[static_cast<size_t>(r) * static_cast<size_t>(tap_w) + static_cast<size_t>(i)] = tap_value(p + r, i);
        done += n;
    }
    return true;
}

// Reference replay using <= kRows (8-row) chunks through context(), matching the pre-change unbatched path.
bool replay_reference_8row(strata::core::Dflash2Drafter& ref, float* dev_buf, int64_t pos0, int64_t count, std::string& err) {
    const int tap_w = ref.n_taps() * ref.n_embd();
    std::vector<float> h(static_cast<size_t>(strata::core::Dflash2Drafter::kRows) * static_cast<size_t>(tap_w));
    for (int64_t off = 0; off < count; off += strata::core::Dflash2Drafter::kRows) {
        const int m = static_cast<int>(std::min<int64_t>(strata::core::Dflash2Drafter::kRows, count - off));
        for (int r = 0; r < m; ++r)
            for (int i = 0; i < tap_w; ++i)
                h[static_cast<size_t>(r) * static_cast<size_t>(tap_w) + static_cast<size_t>(i)] = tap_value(pos0 + off + r, i);
        if (cudaMemcpy(dev_buf, h.data(), static_cast<size_t>(m) * static_cast<size_t>(tap_w) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cudaMemcpy reference upload failed";
            return false;
        }
        if (!ref.context(dev_buf, m, pos0 + off, err)) return false;
    }
    return true;
}

bool verify_ring_parity(strata::core::Dflash2Drafter& dut, strata::core::Dflash2Drafter& ref,
                        int64_t lo, int64_t hi, std::string& err) {
    std::vector<float> dut_kv, ref_kv;
    std::vector<int64_t> dut_tags, ref_tags;
    if (!dut.debug_ring(dut_kv, dut_tags, err) || !ref.debug_ring(ref_kv, ref_tags, err)) return false;
    CHECK(dut_tags == ref_tags);
    CHECK(dut_kv.size() == ref_kv.size());
    if (dut_tags != ref_tags || dut_kv.size() != ref_kv.size()) return false;

    const int nkv = dut.n_kv_heads(), nl = dut.n_layers();
    const size_t per = static_cast<size_t>(strata::core::Dflash2Drafter::kRing) * static_cast<size_t>(nkv) * 128u;
    int bad_slots = 0;
    bool any_nonzero = false;
    for (int64_t p = lo; p < hi; ++p) {
        const int slot = static_cast<int>(p % strata::core::Dflash2Drafter::kRing);
        if ((dut_tags[static_cast<size_t>(slot)] & 0xFFFFFFFFll) != p || dut_tags[static_cast<size_t>(slot)] < 0) {
            ++bad_slots;
            continue;
        }
        bool slot_ok = true;
        for (int l = 0; l < nl && slot_ok; ++l) {
            for (int kv = 0; kv < 2 && slot_ok; ++kv) {
                for (int h = 0; h < nkv && slot_ok; ++h) {
                    const size_t off = (static_cast<size_t>(l) * 2u + static_cast<size_t>(kv)) * per +
                                       (static_cast<size_t>(h) * static_cast<size_t>(strata::core::Dflash2Drafter::kRing) + static_cast<size_t>(slot)) * 128u;
                    if (std::memcmp(&dut_kv[off], &ref_kv[off], 128u * sizeof(float)) != 0) slot_ok = false;
                    for (int d = 0; d < 128; ++d)
                        if (dut_kv[off + static_cast<size_t>(d)] != 0.0f) any_nonzero = true;
                }
            }
        }
        if (!slot_ok) ++bad_slots;
    }
    CHECK(bad_slots == 0);
    CHECK(any_nonzero);
    return bad_slots == 0 && any_nonzero;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        (void) cudaGetLastError();
        std::printf("dflash2_catch_up_test: no device, skipped\n");
        return 77;
    }

    long pid = 0;
#ifndef _WIN32
    pid = static_cast<long>(::getpid());
#endif
    const auto pack_path = std::filesystem::temp_directory_path() /
                           ("strata_df2_catch_up_" + std::to_string(pid) + ".pack");
    TempFileGuard guard{pack_path};
    if (!write_synthetic_df2p(pack_path.string())) {
        std::fprintf(stderr, "failed to write synthetic pack\n");
        return 1;
    }

    const char* batch_env = std::getenv("STRATA_DF2_CTX_BATCH");
    const bool batch_expected = !(batch_env && batch_env[0] == '0');
    const char* mapped_env = std::getenv("STRATA_DF2_MAPPED_RING");
    const bool mapped_expected = mapped_env && mapped_env[0] == '1';

    std::string err;
    strata::core::Dflash2Drafter dut;
    strata::core::Dflash2Drafter ref;
    if (!dut.load(pack_path.string(), 0, err)) {
        std::fprintf(stderr, "dut.load failed: %s\n", err.c_str());
        return 1;
    }
    if (!ref.load(pack_path.string(), 0, err)) {
        std::fprintf(stderr, "ref.load failed: %s\n", err.c_str());
        return 1;
    }

    float* dev_ref = nullptr;
    const size_t ref_bytes = static_cast<size_t>(strata::core::Dflash2Drafter::kRows) *
                             static_cast<size_t>(dut.n_taps()) * static_cast<size_t>(dut.n_embd()) * sizeof(float);
    if (cudaMalloc(reinterpret_cast<void**>(&dev_ref), ref_bytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc dev_ref failed\n");
        return 1;
    }
    struct DevGuard { float* p; ~DevGuard() { if (p) cudaFree(p); } } dev_guard{dev_ref};

    // 1. Non-wrapping deferred range (64 rows: [100, 164)) -> enters CtxBatch when enabled.
    CHECK(!dut.has_ctx_batch());
    CHECK(defer_range(dut, 100, 64, err));
    CHECK(dut.has_deferred());
    CHECK(dut.deferred_count() == 64);
    CHECK(dut.deferred_hi() == 164);
    CHECK(dut.has_mapped_deferred() == mapped_expected);   // off by default: the ring is not mapped
    CHECK(dut.catch_up(164, err));
    CHECK(!dut.has_deferred());
    CHECK(dut.n_catchups == 1);
    CHECK(dut.n_catchup_rows == 64);
    CHECK(dut.ring_hi() == 164);
    if (batch_expected && mapped_expected) {
        CHECK(dut.has_ctx_batch());     // the 64-row run took the batched context path
    } else {
        CHECK(!dut.has_ctx_batch());    // default (8-row chunks) or STRATA_DF2_CTX_BATCH=0: never batched
    }
    CHECK(replay_reference_8row(ref, dev_ref, 100, 64, err));
    CHECK(verify_ring_parity(dut, ref, 100, 164, err));
    if (dut.ring_log_on()) {
        CHECK(dut.ring_log_bytes() == ref.ring_log_bytes());
    }

    // 2. Wrap-around deferred range crossing kRing2048 (96 rows: [2000, 2096) -> [2000, 2048) + [2048, 2096)).
    dut.reset();
    ref.reset();
    CHECK(defer_range(dut, 2000, 96, err));
    CHECK(dut.has_deferred());
    CHECK(dut.deferred_count() == 96);
    CHECK(dut.deferred_hi() == 2096);
    CHECK(dut.catch_up(2096, err));
    CHECK(!dut.has_deferred());
    CHECK(dut.n_catchups == 2);
    CHECK(dut.n_catchup_rows == 160);
    CHECK(dut.ring_hi() == 2096);
    CHECK(replay_reference_8row(ref, dev_ref, 2000, 96, err));
    CHECK(verify_ring_parity(dut, ref, 2000, 2096, err));
    if (dut.ring_log_on()) {
        CHECK(dut.ring_log_bytes() == ref.ring_log_bytes());
    }

    // 3. Partial catch_up(upto < deferred_hi()) crossing kRing2048 boundary, then flushing the remainder.
    dut.reset();
    ref.reset();
    CHECK(defer_range(dut, 4080, 48, err));  // [4080, 4128), wraps at 4096 = 2 * 2048
    CHECK(dut.catch_up(4110, err));          // replays [4080, 4096) + [4096, 4110) = 30 rows
    CHECK(dut.has_deferred());
    CHECK(dut.deferred_count() == 18);
    CHECK(dut.deferred_hi() == 4128);
    CHECK(dut.n_catchups == 3);
    CHECK(dut.n_catchup_rows == 190);
    CHECK(replay_reference_8row(ref, dev_ref, 4080, 30, err));
    CHECK(verify_ring_parity(dut, ref, 4080, 4110, err));

    CHECK(dut.catch_up(4128, err));          // replays remaining [4110, 4128) = 18 rows
    CHECK(!dut.has_deferred());
    CHECK(dut.n_catchups == 4);
    CHECK(dut.n_catchup_rows == 208);
    CHECK(replay_reference_8row(ref, dev_ref, 4110, 18, err));
    CHECK(verify_ring_parity(dut, ref, 4080, 4128, err));

    // 4. Fallback: the ring loses its device alias (as when cudaHostGetDevicePointer fails on the opt-in path); catch_up() must
    //    take the default 8-row replay through landing_ and still match the reference, wrap included.
    dut.reset();
    ref.reset();
    dut.debug_unmap_deferred();
    CHECK(!dut.has_mapped_deferred());
    CHECK(defer_range(dut, 6100, 40, err));  // [6100, 6140), wraps at 6144 = 3 * 2048
    CHECK(!dut.has_mapped_deferred());       // (the buffer exists already: defer_rows does not map it again)
    CHECK(dut.catch_up(6140, err));
    CHECK(!dut.has_deferred());
    CHECK(dut.n_catchups == 5);
    CHECK(dut.n_catchup_rows == 248);
    CHECK(dut.ring_hi() == 6140);
    CHECK(replay_reference_8row(ref, dev_ref, 6100, 40, err));
    CHECK(verify_ring_parity(dut, ref, 6100, 6140, err));
    if (dut.ring_log_on()) {
        CHECK(dut.ring_log_bytes() == ref.ring_log_bytes());
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "dflash2_catch_up_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("dflash2_catch_up_test: ok (mapped=%d, batch=%d, ring_log=%d)\n",
                mapped_expected ? 1 : 0, dut.has_ctx_batch() ? 1 : 0, dut.ring_log_on() ? 1 : 0);
    return 0;
}
