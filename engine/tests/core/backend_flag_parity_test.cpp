// Host unit tests for shared backend flag parity across Metal and SYCL:
//   1. STRATA_DF2_MAX_DRAFTS via strata::core::dflash2_effective_drafts / dflash2_mask_outputs
//   2. STRATA_PLE_TOKEN_MADVISE via SYCL PleReader (engine/sycl/src/ngram/ple_reader.cpp)
//   3. STRATA_MEMORY_LIMIT_MIB via strata::core::set_memory_limit_bytes / sample_host_memory
//   4. Explicit unsupported-backend startup warnings for STRATA_DF2_MAPPED_RING & STRATA_Q36_MTP_SAMPLED
#include "strata/core/backend_flag_warnings.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/dflash2_draft_limit.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_dflash2_draft_limit() {
    using strata::core::dflash2_effective_drafts;
    using strata::core::dflash2_mask_outputs;

    // Non-tree mode (Metal & SYCL): env cap in [1, ndraft) clamps draft rows.
    expect(dflash2_effective_drafts(7, false, 0) == 7, "env_cap=0 keeps ndraft");
    expect(dflash2_effective_drafts(7, false, -3) == 7, "negative env_cap keeps ndraft");
    expect(dflash2_effective_drafts(7, false, 3) == 3, "env_cap=3 clamps ndraft=7 to 3");
    expect(dflash2_effective_drafts(7, false, 1) == 1, "env_cap=1 clamps ndraft=7 to 1");
    expect(dflash2_effective_drafts(7, false, 7) == 7, "env_cap==ndraft keeps ndraft");
    expect(dflash2_effective_drafts(7, false, 12) == 7, "env_cap>ndraft keeps ndraft");
    // Tree mode ignores env cap.
    expect(dflash2_effective_drafts(7, true, 3) == 7, "tree_mode ignores env_cap");

    // Output masking zeroes trimmed slots beyond eff_draft.
    const int32_t raw_tok[7] = {10, 20, 30, 40, 50, 60, 70};
    const float raw_prob[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
    int32_t out_tok[7] = {-1, -1, -1, -1, -1, -1, -1};
    float out_prob[7] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
    dflash2_mask_outputs(7, 3, raw_tok, raw_prob, out_tok, out_prob);
    for (int i = 0; i < 7; ++i) {
        expect(out_tok[i] == (i < 3 ? raw_tok[i] : 0), "dflash2_mask_outputs token");
        expect(out_prob[i] == (i < 3 ? raw_prob[i] : 0.0f), "dflash2_mask_outputs prob");
    }
}

void test_sycl_ple_reader_token_madvise() {
    // Enable STRATA_PLE_TOKEN_MADVISE before first call so SYCL PleReader exercises its POSIX_FADV_WILLNEED path.
#if !defined(_WIN32)
    setenv("STRATA_PLE_TOKEN_MADVISE", "1", 1);
#endif
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() /
                         ("strata_sycl_ple_madvise_test_" +
#if !defined(_WIN32)
                          std::to_string((long long) ::getpid())
#else
                          std::string("win")
#endif
                          + ".bin");
    constexpr uint32_t kRowBytes = 90;
    constexpr uint64_t kRows = 256;
    const size_t file_bytes = 65536;
    std::vector<uint8_t> table(file_bytes, 0);
    for (uint64_t r = 0; r < kRows; ++r) {
        for (uint32_t b = 0; b < kRowBytes; ++b) {
            table[(size_t) (r * kRowBytes + b)] = (uint8_t) ((r * 31 + b) & 0xFFu);
        }
    }
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(table.data()), (std::streamsize) table.size());
    }

    strata::ngram::PleReader reader;
    std::string err;
    const bool opened = reader.open(tmp.string(), 0, kRows, 16, 64, err, /*io_thread=*/false, kRowBytes);
    expect(opened, "SYCL PleReader::open with STRATA_PLE_TOKEN_MADVISE=1");
    if (opened) {
        const uint32_t rows[16] = {0, 1, 2, 5, 10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 255};
        std::vector<uint8_t> out(16 * kRowBytes, 0);
        auto ticket = reader.issue(rows, 16, out.data());
        const bool ok = reader.collect(ticket, err);
        expect(ok, "SYCL PleReader::collect with STRATA_PLE_TOKEN_MADVISE=1");
        if (ok) {
            bool match = true;
            for (size_t i = 0; i < 16; ++i) {
                if (std::memcmp(out.data() + i * kRowBytes, table.data() + (size_t) rows[i] * kRowBytes, kRowBytes) != 0) {
                    match = false;
                    break;
                }
            }
            expect(match, "SYCL PleReader returned exact bytes with STRATA_PLE_TOKEN_MADVISE=1");
        }
        reader.close();
    }
    std::error_code ec;
    fs::remove(tmp, ec);
}

void test_memory_limit_mib() {
    // Parse STRATA_MEMORY_LIMIT_MIB identically to SYCL/CUDA generate.cpp and verify set_memory_limit_bytes().
    auto parse_mib = [](const char* env, int64_t& mib) -> bool {
        if (env == nullptr || env[0] == '\0') { mib = 0; return true; }
        const size_t len = std::strlen(env);
        const auto parsed = std::from_chars(env, env + len, mib);
        return parsed.ec == std::errc{} && parsed.ptr == env + len && mib >= 0 && mib <= INT64_MAX / (1024 * 1024);
    };

    int64_t mib = -1;
    expect(parse_mib("4096", mib) && mib == 4096, "parse STRATA_MEMORY_LIMIT_MIB=4096");
    expect(!parse_mib("-10", mib), "reject negative STRATA_MEMORY_LIMIT_MIB");
    expect(!parse_mib("12abc", mib), "reject trailing junk in STRATA_MEMORY_LIMIT_MIB");

    strata::core::set_memory_limit_bytes(4096ull << 20);
    const auto sample = strata::core::sample_host_memory();
    expect(sample.has_value(), "sample_host_memory succeeds with override");
    if (sample) {
        expect(sample->limit <= (4096ull << 20), "sample_host_memory honors STRATA_MEMORY_LIMIT_MIB cap");
    }
    strata::core::set_memory_limit_bytes(0);
}

void test_unsupported_cuda_flag_warnings() {
    using strata::core::flag_env_enabled;
    using strata::core::warn_unsupported_backend_flag;

    expect(!flag_env_enabled(nullptr), "null env is not enabled");
    expect(!flag_env_enabled(""), "empty env is not enabled");
    expect(!flag_env_enabled("0"), "'0' env is not enabled");
    expect(flag_env_enabled("1"), "'1' env is enabled");

    auto capture_warning = [](const char* backend, const char* flag, const char* val, const char* reason) -> std::string {
        std::FILE* f = std::tmpfile();
        if (!f) return {};
        warn_unsupported_backend_flag(backend, flag, val, reason, f);
        std::rewind(f);
        char buf[512] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        return std::string(buf, n);
    };

    expect(capture_warning("sycl", "STRATA_DF2_MAPPED_RING", nullptr, "r").empty(), "no warning when unset");
    expect(capture_warning("sycl", "STRATA_DF2_MAPPED_RING", "0", "r").empty(), "no warning when 0");
    expect(capture_warning("metal", "STRATA_Q36_MTP_SAMPLED", "0", "r").empty(), "no warning when 0 on metal");

    const std::string sycl_ring = capture_warning("sycl", "STRATA_DF2_MAPPED_RING", "1", "not on SYCL");
    expect(sycl_ring.find("STRATA_DF2_MAPPED_RING=1") != std::string::npos &&
               sycl_ring.find("sycl") != std::string::npos &&
               sycl_ring.find("CUDA-only") != std::string::npos,
           "SYCL STRATA_DF2_MAPPED_RING warning message");

    const std::string sycl_q36 = capture_warning("sycl", "STRATA_Q36_MTP_SAMPLED", "1", "not on SYCL");
    expect(sycl_q36.find("STRATA_Q36_MTP_SAMPLED=1") != std::string::npos &&
               sycl_q36.find("sycl") != std::string::npos,
           "SYCL STRATA_Q36_MTP_SAMPLED warning message");

    const std::string metal_ring = capture_warning("metal", "STRATA_DF2_MAPPED_RING", "1", "not on Metal");
    expect(metal_ring.find("STRATA_DF2_MAPPED_RING=1") != std::string::npos &&
               metal_ring.find("metal") != std::string::npos,
           "Metal STRATA_DF2_MAPPED_RING warning message");

    const std::string metal_q36 = capture_warning("metal", "STRATA_Q36_MTP_SAMPLED", "1", "not on Metal");
    expect(metal_q36.find("STRATA_Q36_MTP_SAMPLED=1") != std::string::npos &&
               metal_q36.find("metal") != std::string::npos,
           "Metal STRATA_Q36_MTP_SAMPLED warning message");
}

}  // namespace

int main() {
    test_dflash2_draft_limit();
    test_sycl_ple_reader_token_madvise();
    test_memory_limit_mib();
    test_unsupported_cuda_flag_warnings();
    if (g_failures > 0) {
        std::fprintf(stderr, "backend_flag_parity_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("backend_flag_parity_test: OK\n");
    return 0;
}
