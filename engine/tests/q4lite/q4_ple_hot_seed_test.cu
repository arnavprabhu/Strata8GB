// tests/q4lite/q4_ple_hot_seed_test.cu - Synthetic .strata v1.1 + CUDA parity tests for
// GpuModel::load_ple_hot_seed and gpu::halo_ple_seed_dequant (k_halo_ple_seed_dequant) against
// strata::dequantize_q8_0.
// Exits with code 77 (CTest SKIP_RETURN_CODE) when no CUDA GPU is available.
#include "q4_engine.hpp"
#include "q4_model.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::q4lite;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_bad; } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace {

// Wrap a raw payload in an RFC 8878 single-segment ZSTD frame with one raw block
// (no zstd compressor required; readable by ZSTD_decompress / strata_zstd_dec).
std::vector<uint8_t> make_zstd_raw_frame(const std::string& payload) {
    const uint32_t n = static_cast<uint32_t>(payload.size());
    std::vector<uint8_t> out;
    out.reserve(12 + n);
    out.push_back(0x28); out.push_back(0xB5); out.push_back(0x2F); out.push_back(0xFD);
    // FHD: FCS_Flag=2 (4-byte FCS), Single_Segment_Flag=1 -> 0xA0
    out.push_back(0xA0);
    out.push_back(static_cast<uint8_t>(n & 0xFFu));
    out.push_back(static_cast<uint8_t>((n >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((n >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((n >> 24) & 0xFFu));
    // 3-byte Block_Header: Last_Block=1, Block_Type=0 (Raw), Block_Size=n
    const uint32_t bh = (n << 3) | 1u;
    out.push_back(static_cast<uint8_t>(bh & 0xFFu));
    out.push_back(static_cast<uint8_t>((bh >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((bh >> 16) & 0xFFu));
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

uint64_t align16k(uint64_t x) { return (x + 16383ull) & ~16383ull; }

struct FileGuard {
    std::filesystem::path p;
    ~FileGuard() {
        if (!p.empty()) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    }
};

// Write a minimal valid Qwen4 .strata v1.1 (Page16K) container on disk.
// When include_seed is true, Section 2 carries ple_hot_seed_ids_u32 and ple_hot_seed_q8_0.
bool write_synthetic_strata_v11(const std::string& path, int ple_dim,
                                const std::vector<uint32_t>& seed_ids,
                                const std::vector<uint8_t>& seed_q8,
                                bool include_seed) {
    const uint64_t ids_bytes = static_cast<uint64_t>(seed_ids.size()) * sizeof(uint32_t);
    const uint64_t q8_off = (ids_bytes + 63ull) & ~63ull;
    const uint64_t q8_bytes = static_cast<uint64_t>(seed_q8.size());
    const uint64_t sec2_raw = include_seed ? (q8_off + q8_bytes) : 0;

    std::string sec2_json = "[]";
    if (include_seed) {
        sec2_json =
            "["
            "{\"name\":\"ple_hot_seed_ids_u32\",\"offset\":0,\"bytes\":" + std::to_string(ids_bytes) + "},"
            "{\"name\":\"ple_hot_seed_q8_0\",\"offset\":" + std::to_string(q8_off) + ",\"bytes\":" + std::to_string(q8_bytes) + "}"
            "]";
    }

    const std::string manifest =
        "{"
        "\"format\":\"strata_v1_1\","
        "\"config\":{\"model_type\":\"qwen4_moe\",\"text_config\":{"
        "\"num_hidden_layers\":4,"
        "\"hidden_size\":2048,"
        "\"vocab_size\":4096,"
        "\"ngram_size\":3,"
        "\"heads_per_ngram\":8,"
        "\"ple_embed_dim\":" + std::to_string(ple_dim) +
        "}},"
        "\"trunk_tensors\":[{\"name\":\"dummy\",\"format\":\"F32\",\"shape\":[1],\"offset\":0,\"bytes\":4}],"
        "\"section2_preknowing\":" + sec2_json +
        "}";

    const std::vector<uint8_t> s0_frame = make_zstd_raw_frame(manifest);
    const uint64_t s0_off = strata::artifact::STRATA_PAGE_SIZE_16K;
    const uint64_t s0_len = align16k(s0_frame.size());
    const uint64_t s2_off = s0_off + s0_len;
    const uint64_t s2_len = include_seed ? align16k(sec2_raw) : 0;
    const uint64_t total_size = s2_off + s2_len;

    std::vector<uint8_t> file_buf(static_cast<size_t>(total_size), 0);
    // 4 KiB header frame (Page16K layout: section table at 0x20)
    static const uint8_t kMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(file_buf.data(), kMagic, 8);
    const uint32_t flags = 1u;   // format minor 1 (v1.1)
    const uint16_t profile = static_cast<uint16_t>(strata::artifact::StrataProfile::Tiered);
    const uint16_t num_sections = strata::artifact::STRATA_NUM_SECTIONS;
    std::memcpy(file_buf.data() + 8, &flags, 4);
    std::memcpy(file_buf.data() + 12, &profile, 2);
    std::memcpy(file_buf.data() + 14, &num_sections, 2);

    strata::artifact::StrataSectionEntry secs[strata::artifact::STRATA_NUM_SECTIONS]{};
    for (uint32_t i = 0; i < strata::artifact::STRATA_NUM_SECTIONS; ++i) {
        secs[i].section_id = i;
    }
    secs[0].file_offset = s0_off;
    secs[0].byte_length = s0_len;
    if (include_seed) {
        secs[2].file_offset = s2_off;
        secs[2].byte_length = s2_len;
    }
    std::memcpy(file_buf.data() + strata::artifact::STRATA_TABLE_OFFSET_16K, secs, sizeof(secs));

    // Section 0 payload
    std::memcpy(file_buf.data() + s0_off, s0_frame.data(), s0_frame.size());
    // Section 2 payload
    if (include_seed) {
        std::memcpy(file_buf.data() + s2_off, seed_ids.data(), static_cast<size_t>(ids_bytes));
        std::memcpy(file_buf.data() + s2_off + q8_off, seed_q8.data(), static_cast<size_t>(q8_bytes));
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(file_buf.data()), static_cast<std::streamsize>(file_buf.size()));
    ofs.close();
    return static_cast<bool>(ofs);
}

void write_q8_0_block(uint8_t* dst, uint16_t scale_fp16, int8_t q_base, int q_step) {
    dst[0] = static_cast<uint8_t>(scale_fp16 & 0xFFu);
    dst[1] = static_cast<uint8_t>((scale_fp16 >> 8) & 0xFFu);
    for (int l = 0; l < 32; ++l) {
        int v = static_cast<int>(q_base) + l * q_step;
        // Wrap deterministically into [-128, 127]
        v = ((v + 128) % 256 + 256) % 256 - 128;
        dst[2 + l] = static_cast<uint8_t>(static_cast<int8_t>(v));
    }
}

void dequant_q8_0_row_ref(const uint8_t* row, int head_dim, float* out) {
    const int n_blocks = head_dim / 32;
    for (int b = 0; b < n_blocks; ++b) {
        strata::dequantize_q8_0(row + static_cast<size_t>(b) * 34, out + static_cast<size_t>(b) * 32);
    }
}

int lookup_seed_idx(const GpuModel& m, uint32_t row_id) {
    const auto& sids = m.ple_seed_ids;
    const auto& sord = m.ple_seed_order;
    auto it = std::lower_bound(sord.begin(), sord.end(), row_id,
                               [&](uint32_t ord_idx, uint32_t target) { return sids[ord_idx] < target; });
    if (it != sord.end() && sids[*it] == row_id) return static_cast<int>(*it);
    return -1;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("q4_ple_hot_seed_test: no CUDA device, skipping (code 77)\n");
        return 77;
    }
    CK(cudaSetDevice(0));

#if defined(_WIN32)
    const long pid = static_cast<long>(_getpid());
#else
    const long pid = static_cast<long>(getpid());
#endif
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::filesystem::path seed_path = tmp_dir / ("q4_ple_hot_seed_" + std::to_string(pid) + ".strata");
    const std::filesystem::path empty_path = tmp_dir / ("q4_ple_hot_seed_absent_" + std::to_string(pid) + ".strata");
    FileGuard guard_seed{seed_path};
    FileGuard guard_empty{empty_path};

    // q4_lite default PLE geometry: ngram=3, ngram_heads=8 -> 16 heads, ple_dim=2048 -> head_dim=128 (4 Q8_0 blocks = 136 B/row)
    constexpr int kPleDim = 2048;
    constexpr int kHeads = 16;
    constexpr int kHeadDim = kPleDim / kHeads;            // 128
    constexpr int kBlocksPerRow = kHeadDim / 32;          // 4
    constexpr int kRowBytes = kBlocksPerRow * 34;         // 136

    // Unsorted hot-seed row IDs so load_ple_hot_seed must build a non-trivial sorted ple_seed_order.
    const std::vector<uint32_t> seed_ids = {
        9000003u, 42u, 15000001u, 0u, 777u, 320001535u, 12345u, 88u,
        5000000u, 1u, 999999u, 20000003u, 65535u, 17u, 4096u, 314159u
    };
    const size_t n_rows = seed_ids.size();

    // Cover normal fp16 scales + edge fp16 scales (+0.0, -0.0, smallest/largest subnormal, negative subnormal,
    // smallest normal, max/min finite fp16).
    const uint16_t edge_scales[] = {
        0x3C00u,  // +1.0
        0xB800u,  // -0.5
        0x3000u,  // +0.125
        0x4300u,  // +3.5
        0x0000u,  // +0.0
        0x8000u,  // -0.0
        0x0001u,  // smallest positive subnormal (2^-24)
        0x8001u,  // smallest negative subnormal (-2^-24)
        0x03FFu,  // largest positive subnormal
        0x83FFu,  // largest negative subnormal
        0x0400u,  // smallest positive normal (2^-14)
        0x8400u,  // smallest negative normal (-2^-14)
        0x7BFFu,  // max finite fp16 (+65504.0)
        0xFBFFu,  // min finite fp16 (-65504.0)
        0x1C00u,  // +2^-8
        0x9C00u,  // -2^-8
    };
    constexpr size_t n_scales = sizeof(edge_scales) / sizeof(edge_scales[0]);

    std::vector<uint8_t> seed_q8(n_rows * kRowBytes, 0);
    for (size_t r = 0; r < n_rows; ++r) {
        for (int b = 0; b < kBlocksPerRow; ++b) {
            uint8_t* blk = seed_q8.data() + r * kRowBytes + static_cast<size_t>(b) * 34;
            const uint16_t sc = edge_scales[(r * kBlocksPerRow + static_cast<size_t>(b)) % n_scales];
            // Include full int8_t extremes (-128, -1, 0, 1, 127) across blocks.
            const int8_t q_base = static_cast<int8_t>(-128 + static_cast<int>((r * 19 + static_cast<size_t>(b) * 37) % 128));
            const int q_step = (b % 2 == 0) ? 7 : -9;
            write_q8_0_block(blk, sc, q_base, q_step);
            // Force exact boundary quants at the first 5 lanes of block 0 of every row.
            if (b == 0) {
                blk[2 + 0] = static_cast<uint8_t>(static_cast<int8_t>(-128));
                blk[2 + 1] = static_cast<uint8_t>(static_cast<int8_t>(-1));
                blk[2 + 2] = static_cast<uint8_t>(static_cast<int8_t>(0));
                blk[2 + 3] = static_cast<uint8_t>(static_cast<int8_t>(1));
                blk[2 + 4] = static_cast<uint8_t>(static_cast<int8_t>(127));
            }
        }
    }

    // 1. Write synthetic .strata v1.1 file and verify GpuModel::load_ple_hot_seed
    CHECK(write_synthetic_strata_v11(seed_path.string(), kPleDim, seed_ids, seed_q8, true));
    Q4File f;
    std::string err;
    CHECK(f.open(seed_path.string(), err));
    if (!err.empty()) std::fprintf(stderr, "Q4File::open error: %s\n", err.c_str());

    GpuModel model;
    model.cfg = f.cfg();
    CHECK(model.load_ple_hot_seed(f, err));
    if (!err.empty()) std::fprintf(stderr, "load_ple_hot_seed error: %s\n", err.c_str());

    CHECK(model.ple_seed_rows == static_cast<int>(n_rows));
    CHECK(model.ple_seed_row_bytes == kRowBytes);
    CHECK(model.ple_seed_head_dim == kHeadDim);
    CHECK(model.d_ple_seed_q8 != nullptr);
    CHECK(model.ple_seed_ids == seed_ids);
    CHECK(model.ple_seed_order.size() == n_rows);

    // Verify ple_seed_order is strictly ascending in ple_seed_ids and binary search hits/misses accurately
    for (size_t i = 1; i < model.ple_seed_order.size(); ++i) {
        CHECK(model.ple_seed_ids[model.ple_seed_order[i - 1]] < model.ple_seed_ids[model.ple_seed_order[i]]);
    }
    for (size_t r = 0; r < n_rows; ++r) {
        CHECK(lookup_seed_idx(model, seed_ids[r]) == static_cast<int>(r));
    }
    for (uint32_t miss_id : {2u, 41u, 43u, 778u, 12346u, 320001534u}) {
        CHECK(lookup_seed_idx(model, miss_id) == -1);
    }

    // Verify GPU upload matches raw Q8_0 bytes bit-for-bit
    std::vector<uint8_t> gpu_q8(seed_q8.size(), 0xEE);
    CK(cudaMemcpy(gpu_q8.data(), model.d_ple_seed_q8, gpu_q8.size(), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(gpu_q8.data(), seed_q8.data(), seed_q8.size()) == 0);

    // Precompute CPU reference rows via strata::dequantize_q8_0
    std::vector<std::vector<float>> ref_rows(n_rows, std::vector<float>(kHeadDim, 0.0f));
    for (size_t r = 0; r < n_rows; ++r) {
        dequant_q8_0_row_ref(seed_q8.data() + r * kRowBytes, kHeadDim, ref_rows[r].data());
    }

    // Device buffers for launcher parity tests
    constexpr int kBatchHeads = 2 * kHeads;  // 2 tokens x 16 heads = 32 head slots
    int* d_seed_idx = nullptr;
    float* d_ple_emb = nullptr;
    CK(cudaMalloc(&d_seed_idx, static_cast<size_t>(kBatchHeads) * sizeof(int)));
    CK(cudaMalloc(&d_ple_emb, static_cast<size_t>(kBatchHeads) * kHeadDim * sizeof(float)));

    // 2. All-hit batch: every slot maps to a valid hot-seed row (including duplicates and all edge-scale rows)
    {
        std::vector<int> h_idx(kBatchHeads);
        for (int h = 0; h < kBatchHeads; ++h) {
            const uint32_t row_id = seed_ids[static_cast<size_t>(h) % n_rows];
            h_idx[h] = lookup_seed_idx(model, row_id);
            CHECK(h_idx[h] >= 0);
        }
        std::vector<float> h_init(static_cast<size_t>(kBatchHeads) * kHeadDim, 12345.25f);
        CK(cudaMemcpy(d_ple_emb, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_seed_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice));

        gpu::halo_ple_seed_dequant(model.d_ple_seed_q8, model.ple_seed_row_bytes, model.ple_seed_head_dim,
                                   d_seed_idx, kBatchHeads, d_ple_emb, nullptr);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());

        std::vector<float> h_got(static_cast<size_t>(kBatchHeads) * kHeadDim, 0.0f);
        CK(cudaMemcpy(h_got.data(), d_ple_emb, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double max_abs = 0.0;
        for (int h = 0; h < kBatchHeads; ++h) {
            const auto& want = ref_rows[static_cast<size_t>(h_idx[h])];
            for (int d = 0; d < kHeadDim; ++d) {
                const float g = h_got[static_cast<size_t>(h) * kHeadDim + d];
                const float w = want[static_cast<size_t>(d)];
                CHECK(std::isfinite(g) && std::isfinite(w));
                const double diff = std::fabs(static_cast<double>(g) - static_cast<double>(w));
                if (diff > max_abs) max_abs = diff;
            }
        }
        CHECK(max_abs <= 1e-6);
        std::printf("q4_ple_hot_seed_test all-hit (%d heads): max_abs=%.3e\n", kBatchHeads, max_abs);
    }

    // 3. Partial-hit batch: mix hits (seed_idx >= 0) and misses (seed_idx == -1); miss slots must preserve host floats
    {
        std::vector<int> h_idx(kBatchHeads, -1);
        for (int h = 0; h < kBatchHeads; ++h) {
            if (h % 3 != 1) {
                const uint32_t row_id = seed_ids[(static_cast<size_t>(h) * 5 + 3) % n_rows];
                h_idx[h] = lookup_seed_idx(model, row_id);
            } else {
                h_idx[h] = lookup_seed_idx(model, 778u + static_cast<uint32_t>(h));  // guaranteed miss -> -1
                CHECK(h_idx[h] == -1);
            }
        }
        // Distinct host-gathered sentinel values per (head, dim)
        std::vector<float> h_host_fill(static_cast<size_t>(kBatchHeads) * kHeadDim);
        for (int h = 0; h < kBatchHeads; ++h) {
            for (int d = 0; d < kHeadDim; ++d) {
                h_host_fill[static_cast<size_t>(h) * kHeadDim + d] =
                    static_cast<float>((h + 1) * 1000 + d) * 0.125f - 7.5f;
            }
        }
        CK(cudaMemcpy(d_ple_emb, h_host_fill.data(), h_host_fill.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_seed_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice));

        gpu::halo_ple_seed_dequant(model.d_ple_seed_q8, model.ple_seed_row_bytes, model.ple_seed_head_dim,
                                   d_seed_idx, kBatchHeads, d_ple_emb, nullptr);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());

        std::vector<float> h_got(static_cast<size_t>(kBatchHeads) * kHeadDim, 0.0f);
        CK(cudaMemcpy(h_got.data(), d_ple_emb, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double max_abs_hit = 0.0;
        size_t miss_slots_checked = 0;
        for (int h = 0; h < kBatchHeads; ++h) {
            if (h_idx[h] < 0) {
                ++miss_slots_checked;
                const float* got_row = h_got.data() + static_cast<size_t>(h) * kHeadDim;
                const float* host_row = h_host_fill.data() + static_cast<size_t>(h) * kHeadDim;
                CHECK(std::memcmp(got_row, host_row, static_cast<size_t>(kHeadDim) * sizeof(float)) == 0);
            } else {
                const auto& want = ref_rows[static_cast<size_t>(h_idx[h])];
                for (int d = 0; d < kHeadDim; ++d) {
                    const float g = h_got[static_cast<size_t>(h) * kHeadDim + d];
                    const float w = want[static_cast<size_t>(d)];
                    CHECK(std::isfinite(g) && std::isfinite(w));
                    const double diff = std::fabs(static_cast<double>(g) - static_cast<double>(w));
                    if (diff > max_abs_hit) max_abs_hit = diff;
                }
            }
        }
        CHECK(miss_slots_checked > 0);
        CHECK(max_abs_hit <= 1e-6);
        std::printf("q4_ple_hot_seed_test partial-hit (%zu miss slots preserved): max_abs_hit=%.3e\n",
                    miss_slots_checked, max_abs_hit);
    }

    // 4. Absent hot-seed tensors in Section 2 must succeed cleanly with ple_seed_rows == 0
    {
        CHECK(write_synthetic_strata_v11(empty_path.string(), kPleDim, {}, {}, false));
        Q4File f_empty;
        std::string err_empty;
        CHECK(f_empty.open(empty_path.string(), err_empty));
        CHECK(model.load_ple_hot_seed(f_empty, err_empty));
        CHECK(model.ple_seed_rows == 0);
        CHECK(model.d_ple_seed_q8 == nullptr);
        CHECK(model.ple_seed_ids.empty());
        CHECK(model.ple_seed_order.empty());
        f_empty.close();
    }

    CK(cudaFree(d_seed_idx));
    CK(cudaFree(d_ple_emb));
    model.release();
    f.close();

    if (g_bad == 0) std::printf("q4_ple_hot_seed_test: ok\n");
    return g_bad == 0 ? 0 : 1;
}
