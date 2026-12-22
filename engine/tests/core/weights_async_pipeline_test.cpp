// CPU-verifiable unit & regression tests for WeightTable::load and WeightTable::load_hc_q8
// double-buffered async H2D pipeline, persistent file handles, 1-slot synchronous fallback,
// bit-exact conversions, and zero-leak error paths against tests/core/mock_cuda/cuda_runtime.h.
#include "strata/core/weights.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

namespace {

int g_checks = 0;
void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
    std::fprintf(stderr, "  ok: %s\n", label);
}

void reset_mock() {
    strata_mock_cuda::counters() = strata_mock_cuda::Counters{};
}

int count_open_fds() {
#if defined(__linux__)
    DIR* d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (readdir(d) != nullptr) ++n;
    closedir(d);
    return n;
#else
    return -1;
#endif
}

void check_zero_leaks(const char* prefix, int fds_before, size_t expected_live_dev = 0) {
    const auto& c = strata_mock_cuda::counters();
    const std::string p(prefix);
    check(c.live_host_allocs.empty(), (p + ": zero leaked pinned host allocs").c_str());
    check(c.live_device_allocs.size() == expected_live_dev, (p + ": expected live device allocs").c_str());
    check(c.live_streams.empty(), (p + ": zero leaked streams").c_str());
    check(c.live_events.empty(), (p + ": zero leaked events").c_str());
    check(c.null_stream_destroy_calls == 0, (p + ": zero null stream destroys").c_str());
    check(c.invalid_stream_destroy_calls == 0, (p + ": zero invalid stream destroys").c_str());
    check(c.invalid_event_destroy_calls == 0, (p + ": zero invalid event destroys").c_str());
    const int fds_after = count_open_fds();
    if (fds_before >= 0 && fds_after >= 0) {
        check(fds_after == fds_before, (p + ": zero leaked file descriptors").c_str());
    }
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char* tag) {
        static int seq = 0;
        const auto base = std::filesystem::temp_directory_path();
        path = base / ("strata_weights_async_test_" + std::string(tag) + "_" + std::to_string(++seq)
#if defined(__linux__)
                       + "_" + std::to_string((long long) getpid())
#endif
        );
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

uint64_t align256(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

void write_bytes(const std::filesystem::path& p, const std::vector<uint8_t>& data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    check(out.good(), "open binary fixture for writing");
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
    out.flush();
    check(out.good(), "write binary fixture");
}

struct PackFixture {
    TempDir dir;
    std::vector<uint8_t> exp_copy_big;
    std::vector<uint16_t> exp_bf16_big;
    std::vector<uint16_t> exp_f16;
    std::vector<uint8_t> exp_q_codes;
    std::vector<float> exp_q_scales;
    std::vector<uint8_t> exp_q_offset;
    std::vector<uint16_t> exp_raw16;

    explicit PackFixture(const char* tag) : dir(tag) {
        std::vector<uint8_t> dense;
        std::vector<uint8_t> embd;

        auto append_vec = [](std::vector<uint8_t>& dst, const void* src, size_t n) -> uint64_t {
            const uint64_t off = dst.size();
            const auto* b = reinterpret_cast<const uint8_t*>(src);
            dst.insert(dst.end(), b, b + n);
            return off;
        };

        // 1) Conv::Copy multi-chunk tensor (18 MiB -> 3 chunks of 8/8/2 MiB, exercises 2-slot ping-pong)
        const size_t copy_bytes = 18u * 1024u * 1024u;
        exp_copy_big.resize(copy_bytes);
        for (size_t i = 0; i < copy_bytes; ++i) {
            exp_copy_big[i] = (uint8_t) ((i * 131u + 17u) & 0xFFu);
        }
        const uint64_t copy_src_off = append_vec(dense, exp_copy_big.data(), exp_copy_big.size());

        // 2) Conv::Bf16High multi-chunk tensor (2.5M f32 = 10 MiB src -> 5 MiB dst, 2 chunks)
        const size_t bf16_elems = 2500000u;
        std::vector<uint32_t> bf16_src(bf16_elems);
        exp_bf16_big.resize(bf16_elems);
        for (size_t i = 0; i < bf16_elems; ++i) {
            const uint16_t hi = (uint16_t) ((i * 257u + 0x3F80u) & 0xFFFFu);
            const uint16_t lo = (uint16_t) ((i * 73u + 0x1234u) & 0xFFFFu);
            bf16_src[i] = ((uint32_t) hi << 16) | lo;
            exp_bf16_big[i] = hi;
        }
        const uint64_t bf16_src_off = append_vec(dense, bf16_src.data(), bf16_src.size() * 4);

        // 3) Conv::ToF16 with edge cases (normals, subnormals, overflow, NaN, signed zero, ties)
        std::vector<float> f16_src = {
            0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -2.25f, 65504.0f, 65536.0f, -1e30f,
            1e-8f, 6.097555e-5f, 5.9604645e-8f, -5.9604645e-8f,
            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN()
        };
        while (f16_src.size() < 4096) {
            const float v = (float) ((int) f16_src.size() - 2048) * 0.03125f;
            f16_src.push_back(v);
        }
        exp_f16.resize(f16_src.size());
        for (size_t i = 0; i < f16_src.size(); ++i) {
            exp_f16[i] = strata::kernels::f16_from_f32(f16_src[i]);
        }
        const uint64_t f16_src_off = append_vec(dense, f16_src.data(), f16_src.size() * 4);

        // 4) Skipped tensor (in dense.bin)
        std::vector<uint32_t> skip_src(1024, 0x3F800000u);
        const uint64_t skip_src_off = append_vec(dense, skip_src.data(), skip_src.size() * 4);

        // 5) Quantized tensor with Conv::WidenF16 scale plane + offset plane (in embd.bin, file_id=1)
        exp_q_codes.resize(2048);
        for (size_t i = 0; i < exp_q_codes.size(); ++i) exp_q_codes[i] = (uint8_t) (i ^ 0x5Au);
        // Include all interesting fp16 bit patterns: zero, -zero, subnormals, normals, max normal
        std::vector<uint16_t> q_scales_fp16 = {
            0x0000, 0x8000, 0x0001, 0x0002, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF
        };
        while (q_scales_fp16.size() < 256) {
            q_scales_fp16.push_back((uint16_t) (0x2000u + q_scales_fp16.size() * 17u));
        }
        exp_q_scales.resize(q_scales_fp16.size());
        for (size_t i = 0; i < q_scales_fp16.size(); ++i) {
            exp_q_scales[i] = strata::kernels::f32_from_f16(q_scales_fp16[i]);
        }
        exp_q_offset.resize(512);
        for (size_t i = 0; i < exp_q_offset.size(); ++i) exp_q_offset[i] = (uint8_t) (255u - (i & 0xFFu));

        const uint64_t q_src_off = embd.size();
        append_vec(embd, exp_q_codes.data(), exp_q_codes.size());
        append_vec(embd, q_scales_fp16.data(), q_scales_fp16.size() * 2);
        append_vec(embd, exp_q_offset.data(), exp_q_offset.size());
        const uint64_t q_src_bytes = exp_q_codes.size() + q_scales_fp16.size() * 2 + exp_q_offset.size();
        const uint64_t q_dst_bytes = exp_q_codes.size() + exp_q_scales.size() * 4 + exp_q_offset.size();

        // 6) Raw16 BF16 tensor (kind 4 in index.txt, in embd.bin)
        exp_raw16.resize(512);
        for (size_t i = 0; i < exp_raw16.size(); ++i) exp_raw16[i] = (uint16_t) (0x4000u + i * 3u);
        const uint64_t raw16_src_off = append_vec(embd, exp_raw16.data(), exp_raw16.size() * 2);

        write_bytes(dir.path / "dense.bin", dense);
        write_bytes(dir.path / "embd.bin", embd);

        uint64_t dst = 0;
        const uint64_t d_copy = dst; dst += align256(exp_copy_big.size());
        const uint64_t d_bf16 = dst; dst += align256(exp_bf16_big.size() * 2);
        const uint64_t d_f16 = dst; dst += align256(exp_f16.size() * 2);
        const uint64_t d_skip = dst; dst += align256(skip_src.size() * 2);
        const uint64_t d_q = dst; dst += align256(q_dst_bytes);
        const uint64_t d_raw16 = dst; dst += align256(exp_raw16.size() * 2);

        std::ofstream idx(dir.path / "index.txt", std::ios::trunc);
        check(idx.good(), "open index.txt");
        idx << "# strata pack index v4\n";
        idx << "# align 256 pool " << dst << " tensors 6\n";
        // name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 ne2 code_bits code_bias group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind
        idx << "t_copy_big 0 0 " << copy_src_off << " " << exp_copy_big.size() << " " << d_copy << " " << exp_copy_big.size()
            << " " << exp_copy_big.size() << " 0 0 0 0 0 0 0 0 0 0 0 0\n";
        idx << "t_bf16_big 0 1 " << bf16_src_off << " " << (bf16_src.size() * 4) << " " << d_bf16 << " " << (exp_bf16_big.size() * 2)
            << " " << bf16_elems << " 0 0 0 0 0 0 0 0 0 0 0 0\n";
        idx << "t_f16 0 3 " << f16_src_off << " " << (f16_src.size() * 4) << " " << d_f16 << " " << (exp_f16.size() * 2)
            << " " << f16_src.size() << " 0 0 0 0 0 0 0 0 0 0 0 0\n";
        idx << "t_skip_me 0 1 " << skip_src_off << " " << (skip_src.size() * 4) << " " << d_skip << " " << (skip_src.size() * 2)
            << " " << skip_src.size() << " 0 0 0 0 0 0 0 0 0 0 0 0\n";
        idx << "t_quant_widen 1 0 " << q_src_off << " " << q_src_bytes << " " << d_q << " " << q_dst_bytes
            << " 64 32 0 4 -8 32 0 1 " << exp_q_codes.size() << " " << (exp_q_scales.size() * 4) << " " << exp_q_offset.size()
            << " 1 0\n";
        idx << "t_raw16 1 4 " << raw16_src_off << " " << (exp_raw16.size() * 2) << " " << d_raw16 << " " << (exp_raw16.size() * 2)
            << " " << exp_raw16.size() << " 0 0 0 0 0 0 0 0 0 0 0 0\n";
        idx.flush();
        check(idx.good(), "write index.txt");
    }

    void verify_loaded(const strata::core::WeightTable& wt, const char* prefix) const {
        const std::string p(prefix);
        const auto* r_copy = wt.find("t_copy_big");
        check(r_copy && r_copy->resident && r_copy->bytes == exp_copy_big.size(), (p + ": t_copy_big present").c_str());
        check(std::memcmp(r_copy->data, exp_copy_big.data(), exp_copy_big.size()) == 0,
              (p + ": t_copy_big bit-exact across 3 chunks").c_str());

        const auto* r_bf16 = wt.find("t_bf16_big");
        check(r_bf16 && r_bf16->resident && r_bf16->bytes == exp_bf16_big.size() * 2, (p + ": t_bf16_big present").c_str());
        check(std::memcmp(r_bf16->data, exp_bf16_big.data(), exp_bf16_big.size() * 2) == 0,
              (p + ": t_bf16_big bit-exact across 2 chunks").c_str());

        const auto* r_f16 = wt.find("t_f16");
        check(r_f16 && r_f16->resident && r_f16->bytes == exp_f16.size() * 2, (p + ": t_f16 present").c_str());
        check(std::memcmp(r_f16->data, exp_f16.data(), exp_f16.size() * 2) == 0,
              (p + ": t_f16 bit-exact").c_str());

        const auto* r_skip = wt.find("t_skip_me");
        check(r_skip && !r_skip->resident && r_skip->data == nullptr && r_skip->elements == 1024,
              (p + ": t_skip_me skipped with metadata intact").c_str());

        const auto* r_q = wt.find("t_quant_widen");
        check(r_q && r_q->resident && r_q->scales_fp16, (p + ": t_quant_widen present").c_str());
        const auto* q_base = reinterpret_cast<const uint8_t*>(r_q->data);
        check(std::memcmp(q_base, exp_q_codes.data(), exp_q_codes.size()) == 0,
              (p + ": t_quant_widen codes bit-exact").c_str());
        check(std::memcmp(q_base + exp_q_codes.size(), exp_q_scales.data(), exp_q_scales.size() * 4) == 0,
              (p + ": t_quant_widen widened fp16->f32 scales bit-exact").c_str());
        check(std::memcmp(q_base + exp_q_codes.size() + exp_q_scales.size() * 4, exp_q_offset.data(), exp_q_offset.size()) == 0,
              (p + ": t_quant_widen offset plane bit-exact").c_str());

        const auto* r_raw16 = wt.find("t_raw16");
        check(r_raw16 && r_raw16->resident && r_raw16->bytes == exp_raw16.size() * 2, (p + ": t_raw16 present").c_str());
        check(std::memcmp(r_raw16->data, exp_raw16.data(), exp_raw16.size() * 2) == 0,
              (p + ": t_raw16 bit-exact").c_str());
    }
};

void test_load_async_and_parity() {
    std::fprintf(stderr, "[test_load_async_and_parity]\n");
    PackFixture fx("load_async");
    const std::set<std::string> skip = {"t_skip_me"};
    uint64_t pool = 0;
    std::string err;
    check(strata::core::WeightTable::pool_bytes(fx.dir.path.string(), pool, err, &skip), "pool_bytes with skip");
    std::vector<uint8_t> arena((size_t) pool, 0xCCu);

    reset_mock();
    const int fds_before = count_open_fds();
    strata::core::WeightTable wt;
    check(wt.load(fx.dir.path.string(), arena.data(), arena.size(), err, &skip), "WeightTable::load async succeeds");
    fx.verify_loaded(wt, "async");

    const auto& c = strata_mock_cuda::counters();
    check(c.memcpy_async_calls >= 9, "WeightTable::load issues cudaMemcpyAsync for every chunk");
    check(c.memcpy_async_nonnull_stream_calls == c.memcpy_async_calls, "all cudaMemcpyAsync calls use non-null copy stream");
    check(c.memcpy_sync_calls == 0, "regression: WeightTable::load uses zero synchronous cudaMemcpy calls");
    check(c.event_record_calls == c.memcpy_async_calls, "records completion event per async chunk");
    check(c.event_sync_calls >= 1, "synchronizes slot event before reusing pinned slot");
    check(c.stream_sync_calls == 1, "synchronizes copy stream once after final chunk");
    check(c.host_alloc_calls == 4, "allocates exactly 2-slot pinned staging ring (4 buffers)");
    check(wt.report().tensors == 6 && wt.report().re_rounded == 2 && wt.report().arena_bytes == pool,
          "LoadReport summary fields match");
    check_zero_leaks("load_async", fds_before);
}

void test_load_1slot_fallback() {
    std::fprintf(stderr, "[test_load_1slot_fallback]\n");
    PackFixture fx("load_fallback");
    const std::set<std::string> skip = {"t_skip_me"};
    uint64_t pool = 0;
    std::string err;
    check(strata::core::WeightTable::pool_bytes(fx.dir.path.string(), pool, err, &skip), "pool_bytes for fallback");

    struct Case {
        const char* name;
        int fail_host;
        int fail_stream;
        int fail_event;
    };
    const Case cases[] = {
        {"fail stage_in[1]", 3, -1, -1},
        {"fail stage_out[1]", 4, -1, -1},
        {"fail stream create", -1, 1, -1},
        {"fail event[1] create", -1, -1, 2},
    };
    for (const Case& tc : cases) {
        std::vector<uint8_t> arena((size_t) pool, 0xAAu);
        reset_mock();
        auto& c = strata_mock_cuda::counters();
        c.fail_host_alloc_on = tc.fail_host;
        c.fail_stream_create_on = tc.fail_stream;
        c.fail_event_create_on = tc.fail_event;
        const int fds_before = count_open_fds();

        strata::core::WeightTable wt;
        check(wt.load(fx.dir.path.string(), arena.data(), arena.size(), err, &skip), tc.name);
        fx.verify_loaded(wt, tc.name);
        check(c.memcpy_async_calls == 0, "1-slot fallback uses zero async copies");
        check(c.memcpy_sync_calls >= 9, "1-slot fallback uses synchronous cudaMemcpy");
        check_zero_leaks(tc.name, fds_before);
    }
}

void quantize_q8_ref(const std::vector<float>& src, std::vector<int8_t>& q, std::vector<float>& sc) {
    const size_t nb = src.size() / 32;
    q.resize(src.size());
    sc.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
        sc[b] = d;
        for (int j = 0; j < 32; ++j) q[b * 32 + j] = (int8_t) std::nearbyint(src[b * 32 + j] * id);
    }
}

struct HcFixture {
    TempDir dir;
    struct TensorSpec {
        std::string name;
        int file_id;
        bool raw16;
        size_t ne0;
        size_t ne1;
        std::vector<float> ref_f32;
        std::vector<int8_t> exp_q;
        std::vector<float> exp_sc;
    };
    std::vector<TensorSpec> specs;

    explicit HcFixture(const char* tag) : dir(tag) {
        // 6 HC tensors across 2 files (dense.bin=0, extra.bin=3), intentionally interleaved in map order
        // and non-monotonic offsets to test grouping by (file_id, src_off).
        specs = {
            {"blk.0.hc_attn_down.weight", 0, false, 64, 4, {}, {}, {}},
            {"blk.0.hc_attn_up.weight",   3, true,  96, 3, {}, {}, {}},
            {"blk.1.hc_ffn_down.weight",  0, true,  128, 2, {}, {}, {}},
            {"blk.1.hc_ffn_up.weight",    0, false, 64, 5, {}, {}, {}},
            {"blk.2.hc_attn_down.weight", 3, false, 64, 4, {}, {}, {}},
            {"blk.2.hc_ffn_up.weight",    0, true,  32, 7, {}, {}, {}},
        };

        std::vector<uint8_t> dense;
        std::vector<uint8_t> extra;
        auto append_bytes = [](std::vector<uint8_t>& dst, const void* src, size_t n) -> uint64_t {
            const uint64_t off = dst.size();
            const auto* b = reinterpret_cast<const uint8_t*>(src);
            dst.insert(dst.end(), b, b + n);
            return off;
        };

        std::ofstream idx(dir.path / "index.txt", std::ios::trunc);
        check(idx.good(), "open hc index.txt");

        // Write in reverse order into the binary files so src_off differs from alphabetical name order
        std::vector<uint64_t> src_offs(specs.size(), 0);
        std::vector<uint64_t> src_bytes(specs.size(), 0);
        for (int idx_i = (int) specs.size() - 1; idx_i >= 0; --idx_i) {
            auto& sp = specs[(size_t) idx_i];
            const size_t elems = sp.ne0 * sp.ne1;
            sp.ref_f32.resize(elems);
            std::vector<uint16_t> bf16(elems);
            for (size_t i = 0; i < elems; ++i) {
                const float raw = std::sin((float) (i + 1) * 0.13f + (float) idx_i * 1.7f) * 3.5f;
                uint32_t bits = 0;
                std::memcpy(&bits, &raw, 4);
                const uint16_t b16 = (uint16_t) (bits >> 16);
                bf16[i] = b16;
                const uint32_t exact = (uint32_t) b16 << 16;
                std::memcpy(&sp.ref_f32[i], &exact, 4);
            }
            quantize_q8_ref(sp.ref_f32, sp.exp_q, sp.exp_sc);
            std::vector<uint8_t>& bin = (sp.file_id == 0) ? dense : extra;
            if (sp.raw16) {
                src_offs[(size_t) idx_i] = append_bytes(bin, bf16.data(), bf16.size() * 2);
                src_bytes[(size_t) idx_i] = bf16.size() * 2;
            } else {
                src_offs[(size_t) idx_i] = append_bytes(bin, sp.ref_f32.data(), sp.ref_f32.size() * 4);
                src_bytes[(size_t) idx_i] = sp.ref_f32.size() * 4;
            }
        }
        write_bytes(dir.path / "dense.bin", dense);
        write_bytes(dir.path / "extra.bin", extra);

        uint64_t dst = 0;
        std::vector<uint64_t> dst_offs(specs.size(), 0);
        for (size_t i = 0; i < specs.size(); ++i) {
            dst_offs[i] = dst;
            dst += align256(specs[i].ne0 * specs[i].ne1 * 2);
        }
        idx << "# strata pack index v4\n";
        idx << "# align 256 pool " << dst << " tensors " << specs.size() << "\n";
        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& sp = specs[i];
            const int kind = sp.raw16 ? 4 : 1;
            const uint64_t dst_b = sp.ne0 * sp.ne1 * 2;
            idx << sp.name << " " << sp.file_id << " " << kind << " " << src_offs[i] << " " << src_bytes[i]
                << " " << dst_offs[i] << " " << dst_b << " " << sp.ne0 << " " << sp.ne1
                << " 0 0 0 0 0 0 0 0 0 0 0\n";
        }
        idx.flush();
        check(idx.good(), "write hc index.txt");
    }

    void verify_hc(const strata::core::WeightTable& wt, const void* dev_base, const char* prefix) const {
        const std::string p(prefix);
        const auto base = reinterpret_cast<uintptr_t>(dev_base);
        for (const auto& sp : specs) {
            const auto* w = wt.find(sp.name);
            check(w != nullptr && w->resident && w->data != nullptr && w->q8_scale != nullptr,
                  (p + ": " + sp.name + " resident with codes and scales").c_str());
            check(((reinterpret_cast<uintptr_t>(w->data) - base) & 255u) == 0,
                  (p + ": " + sp.name + " codes 256-byte aligned").c_str());
            check(((reinterpret_cast<uintptr_t>(w->q8_scale) - base) & 255u) == 0,
                  (p + ": " + sp.name + " scales 256-byte aligned").c_str());
            check(w->bytes == sp.exp_q.size() + sp.exp_sc.size() * 4, (p + ": " + sp.name + " byte size").c_str());
            check(std::memcmp(w->data, sp.exp_q.data(), sp.exp_q.size()) == 0,
                  (p + ": " + sp.name + " Q8 codes bit-exact").c_str());
            check(std::memcmp(w->q8_scale, sp.exp_sc.data(), sp.exp_sc.size() * 4) == 0,
                  (p + ": " + sp.name + " Q8 scales bit-exact").c_str());
        }
    }
};

void test_load_hc_q8_single_open_and_parity() {
    std::fprintf(stderr, "[test_load_hc_q8_single_open_and_parity]\n");
    HcFixture fx("hc_single_open");
    std::set<std::string> skip;
    strata::core::WeightTable::hc_q8_names(3, skip);

    uint64_t pool = 0;
    std::string err;
    check(strata::core::WeightTable::pool_bytes(fx.dir.path.string(), pool, err, &skip), "hc pool_bytes");
    std::vector<uint8_t> arena((size_t) std::max<uint64_t>(pool, 256), 0);

    reset_mock();
    strata::core::WeightTable wt;
    check(wt.load(fx.dir.path.string(), arena.data(), arena.size(), err, &skip), "load pack skipping HC tensors");

    reset_mock();
    const int fds_before = count_open_fds();
    auto& c = strata_mock_cuda::counters();
    // Unlink dense.bin on copy #1 (while tensor 0 of dense.bin is being uploaded) and unlink extra.bin
    // on copy #9 (first copy of extra.bin's first tensor). If load_hc_q8 reopened either file for
    // subsequent tensors, fopen would fail with ENOENT.
    int async_seen = 0;
    c.on_memcpy_async = [&](void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) {
        ++async_seen;
        if (async_seen == 1) {
            std::error_code ec;
            std::filesystem::remove(fx.dir.path / "dense.bin", ec);
        } else if (async_seen == 9) {
            std::error_code ec;
            std::filesystem::remove(fx.dir.path / "extra.bin", ec);
        }
    };

    uint64_t uploaded = 0;
    check(wt.load_hc_q8(fx.dir.path.string(), uploaded, err), "load_hc_q8 succeeds with single open per pack file");
    check(uploaded > 0, "load_hc_q8 reports uploaded bytes");
    check(c.live_device_allocs.size() == 1, "single device allocation for all HC tensors");
    void* dev_buf = *c.live_device_allocs.begin();
    fx.verify_hc(wt, dev_buf, "hc_async");
    check(c.memcpy_async_calls == 12, "load_hc_q8 issues 2 async copies per HC tensor");
    check(c.memcpy_async_nonnull_stream_calls == 12, "load_hc_q8 uses non-null copy stream");
    check(c.memcpy_sync_calls == 0, "load_hc_q8 issues zero synchronous cudaMemcpy calls");
    check(c.stream_sync_calls == 1, "load_hc_q8 synchronizes copy stream once");
    check_zero_leaks("hc_async", fds_before, /*expected_live_dev=*/1);

    cudaFree(dev_buf);
    check(c.live_device_allocs.empty(), "HC device allocation freed cleanly");
}

void test_load_hc_q8_1slot_fallback() {
    std::fprintf(stderr, "[test_load_hc_q8_1slot_fallback]\n");
    HcFixture fx("hc_fallback");
    std::set<std::string> skip;
    strata::core::WeightTable::hc_q8_names(3, skip);
    std::string err;
    std::vector<uint8_t> arena(256, 0);

    for (int fail_at : {3, 4}) {
        reset_mock();
        strata::core::WeightTable wt;
        check(wt.load(fx.dir.path.string(), arena.data(), arena.size(), err, &skip), "load pack for hc fallback");

        reset_mock();
        const int fds_before = count_open_fds();
        auto& c = strata_mock_cuda::counters();
        c.fail_host_alloc_on = fail_at;

        uint64_t uploaded = 0;
        check(wt.load_hc_q8(fx.dir.path.string(), uploaded, err), "load_hc_q8 succeeds on 1-slot fallback");
        check(c.live_device_allocs.size() == 1, "single device allocation for hc fallback");
        void* dev_buf = *c.live_device_allocs.begin();
        fx.verify_hc(wt, dev_buf, "hc_fallback");
        check(c.memcpy_async_calls == 0, "hc fallback uses zero async copies");
        check(c.memcpy_sync_calls == 12, "hc fallback uses synchronous cudaMemcpy");
        check_zero_leaks("hc_fallback", fds_before, /*expected_live_dev=*/1);
        cudaFree(dev_buf);
    }
}

void test_error_paths_zero_leaks() {
    std::fprintf(stderr, "[test_error_paths_zero_leaks]\n");
    PackFixture fx("load_errors");
    const std::set<std::string> skip = {"t_skip_me"};
    uint64_t pool = 0;
    std::string err;
    check(strata::core::WeightTable::pool_bytes(fx.dir.path.string(), pool, err, &skip), "pool_bytes for error tests");
    std::vector<uint8_t> arena((size_t) pool, 0);

    auto run_load_err = [&](const char* label, auto configure) {
        reset_mock();
        const int fds_before = count_open_fds();
        configure(strata_mock_cuda::counters());
        strata::core::WeightTable wt;
        err.clear();
        const bool ok = wt.load(fx.dir.path.string(), arena.data(), arena.size(), err, &skip);
        check(!ok && !err.empty(), label);
        check_zero_leaks(label, fds_before);
    };

    run_load_err("load fail stage_in[0]", [](auto& c) { c.fail_host_alloc_on = 1; });
    run_load_err("load fail stage_out[0]", [](auto& c) { c.fail_host_alloc_on = 2; });
    run_load_err("load fail cudaMemcpyAsync #2", [](auto& c) { c.fail_memcpy_async_on = 2; });
    run_load_err("load fail cudaEventRecord #1", [](auto& c) { c.fail_event_record_on = 1; });
    run_load_err("load fail cudaEventSynchronize #1", [](auto& c) { c.fail_event_sync_on = 1; });
    run_load_err("load fail cudaStreamSynchronize #1", [](auto& c) { c.fail_stream_sync_on = 1; });

    // Truncated pack file mid-load (after chunk 0 is in flight!)
    {
        std::filesystem::resize_file(fx.dir.path / "dense.bin", 9u * 1024u * 1024u);
        run_load_err("load short read mid-pipeline", [](auto&) {});
    }

    // Error paths for load_hc_q8
    HcFixture hfx("hc_errors");
    std::set<std::string> hc_skip;
    strata::core::WeightTable::hc_q8_names(3, hc_skip);
    std::vector<uint8_t> small_arena(256, 0);

    auto run_hc_err = [&](const char* label, auto configure) {
        reset_mock();
        strata::core::WeightTable wt;
        check(wt.load(hfx.dir.path.string(), small_arena.data(), small_arena.size(), err, &hc_skip), "setup wt for hc err");
        reset_mock();
        const int fds_before = count_open_fds();
        configure(strata_mock_cuda::counters());
        uint64_t uploaded = 12345;
        err.clear();
        const bool ok = wt.load_hc_q8(hfx.dir.path.string(), uploaded, err);
        check(!ok && !err.empty(), label);
        check(uploaded == 0, "load_hc_q8 keeps bytes=0 on error");
        check_zero_leaks(label, fds_before, /*expected_live_dev=*/0);
    };

    run_hc_err("hc fail cudaMalloc", [](auto& c) { c.fail_device_alloc_on = 1; });
    run_hc_err("hc fail stage_codes[0]", [](auto& c) { c.fail_host_alloc_on = 1; });
    run_hc_err("hc fail stage_scales[0]", [](auto& c) { c.fail_host_alloc_on = 2; });
    run_hc_err("hc fail cudaMemcpyAsync #1", [](auto& c) { c.fail_memcpy_async_on = 1; });
    run_hc_err("hc fail cudaMemcpyAsync #2", [](auto& c) { c.fail_memcpy_async_on = 2; });
    run_hc_err("hc fail cudaEventRecord #1", [](auto& c) { c.fail_event_record_on = 1; });
    run_hc_err("hc fail cudaStreamSynchronize #1", [](auto& c) { c.fail_stream_sync_on = 1; });

    // Truncated extra.bin mid-hc-load
    {
        std::filesystem::resize_file(hfx.dir.path / "extra.bin", 16);
        run_hc_err("hc short read mid-pipeline", [](auto&) {});
    }
    // Missing extra.bin
    {
        std::filesystem::remove(hfx.dir.path / "extra.bin");
        run_hc_err("hc missing pack file", [](auto&) {});
    }
}

}  // namespace

int main() {
    // Default (unset) must use the 1-slot synchronous path.
#if defined(_WIN32)
    _putenv_s("STRATA_ASYNC_WEIGHT_LOAD", "");
#else
    unsetenv("STRATA_ASYNC_WEIGHT_LOAD");
#endif
    test_load_1slot_fallback();
    test_load_hc_q8_1slot_fallback();

    // Opt-in enables the 2-slot async H2D pipeline and its fallback/error paths.
#if defined(_WIN32)
    _putenv_s("STRATA_ASYNC_WEIGHT_LOAD", "1");
#else
    setenv("STRATA_ASYNC_WEIGHT_LOAD", "1", 1);
#endif
    test_load_async_and_parity();
    test_load_1slot_fallback();
    test_load_hc_q8_single_open_and_parity();
    test_load_hc_q8_1slot_fallback();
    test_error_paths_zero_leaks();
    std::fprintf(stderr, "weights_async_pipeline_test: all %d checks passed\n", g_checks);
    return 0;
}
