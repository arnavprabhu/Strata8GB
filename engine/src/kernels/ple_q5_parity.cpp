// Real-artifact or synthetic Q5_0 / Q5_1 / Q8_0 PLE rows against ggml's reference dequantizer, through both readers
// (the mapped one and the direct SSD reader).
#define NOMINMAX
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/ngram.hpp"
#include "ggml.h"

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

// Largest absolute difference between the table's rows and ggml's dequantization of the same bytes, single rows
// and one 16-row batch; -1 when the table cannot be opened or read.
double check(const char* path, strata::kernels::PleIo mode, const uint8_t* bytes, size_t row_bytes,
             const ggml_type_traits* traits, std::string& format, size_t& n_rows) {
    strata::kernels::PleIoOptions options;
    options.mode = mode;
    strata::kernels::PleTable table;
    std::string err;
    if (!table.open(path, err, options)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return -1.0;
    }
    format = table.format();
    n_rows = (size_t) table.rows();
    if (n_rows == 0) {
        std::fprintf(stderr, "empty table\n");
        return -1.0;
    }
    uint32_t probes[5];
    if (n_rows > 20000003u) {
        probes[0] = 0;
        probes[1] = 1;
        probes[2] = 12345;
        probes[3] = 20000003;
        probes[4] = (uint32_t) (n_rows - 1);
    } else {
        probes[0] = 0;
        probes[1] = n_rows > 1 ? 1u : 0u;
        probes[2] = (uint32_t) (n_rows / 3);
        probes[3] = (uint32_t) ((2 * n_rows) / 3);
        probes[4] = (uint32_t) (n_rows - 1);
    }
    double max_abs = 0.0;
    for (uint32_t row : probes) {
        float got[160], want[160];
        table.read_row(row, got);
        traits->to_float(bytes + (size_t) row * row_bytes, want, 160);
        for (int i = 0; i < 160; ++i)
            max_abs = std::max(max_abs, (double) std::fabs(got[i] - want[i]));
    }
    uint32_t rows[16];
    for (int i = 0; i < 16; ++i) rows[i] = probes[i % 5];
    float batch[16 * 160];
    if (!table.issue(rows) || !table.collect(batch, err)) {
        std::fprintf(stderr, "collect: %s\n", err.c_str());
        return -1.0;
    }
    for (int h = 0; h < 16; ++h) {
        float want[160];
        traits->to_float(bytes + (size_t) rows[h] * row_bytes, want, 160);
        for (int i = 0; i < 160; ++i)
            max_abs = std::max(max_abs, (double) std::fabs(batch[h * 160 + i] - want[i]));
    }
    return max_abs;
}

bool check_gguf_file(const char* path) {
    strata::GgufFile gguf(path);
    const auto* tensor = gguf.find("per_layer_token_embd.weight");
    // Q5_0 (#296: OrcaRouter's Q4_K_S), Q5_1 (a Q5_K_M GGUF), Q8_0 (UD-Q6_K_XL, Swift-1.5 Q4_K_L): 5 blocks of
    // 32 per row
    if (!tensor || (tensor->type != GGML_TYPE_Q5_0 && tensor->type != GGML_TYPE_Q5_1 && tensor->type != GGML_TYPE_Q8_0) ||
        tensor->shape.size() != 2 || tensor->shape[0] != 160) {
        std::fprintf(stderr, "expected a Q5_0, Q5_1 or Q8_0 PLE [160, N]\n");
        return false;
    }
    const auto type = (ggml_type) tensor->type;
    const size_t row_bytes = type == GGML_TYPE_Q5_0 ? 110 : type == GGML_TYPE_Q5_1 ? 120 : 170;
    const auto* traits = ggml_get_type_traits(type);
    const uint8_t* bytes = gguf.tensor_data(*tensor);
    bool ok = true;
    for (auto mode : {strata::kernels::PleIo::Mmap, strata::kernels::PleIo::Direct}) {
        std::string format;
        size_t n_rows = 0;
        const double max_abs = check(path, mode, bytes, row_bytes, traits, format, n_rows);
        const bool pass = std::isfinite(max_abs) && max_abs >= 0.0 && max_abs <= 1e-6;
        std::printf("%s PLE, %s reader: %zu rows, max_abs %.3e %s\n", format.c_str(),
                    mode == strata::kernels::PleIo::Mmap ? "mapped" : "direct", n_rows, max_abs, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }
    return ok;
}

// Finite fp16 scales covering normal positive/negative values, zeros, subnormals, and small/large magnitudes.
uint16_t synthetic_fp16_scale(size_t idx) {
    static const uint16_t kScales[] = {
        0x3C00u, 0xB800u, 0x3400u, 0x4200u, 0x2C00u, 0xAC00u,
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x03FFu, 0x0400u,
        0x3800u, 0xBC00u, 0x4800u, 0xC400u,
    };
    return kScales[idx % (sizeof(kScales) / sizeof(kScales[0]))];
}

void fill_synthetic_row(ggml_type type, uint32_t row, uint8_t* dst) {
    const size_t blk_bytes = type == GGML_TYPE_Q5_0 ? 22 : type == GGML_TYPE_Q5_1 ? 24 : 34;
    for (size_t b = 0; b < 5; ++b) {
        uint8_t* blk = dst + b * blk_bytes;
        const uint16_t d = synthetic_fp16_scale((size_t) row * 5 + b);
        blk[0] = (uint8_t) (d & 0xFFu);
        blk[1] = (uint8_t) ((d >> 8) & 0xFFu);
        size_t q_off = 2;
        if (type == GGML_TYPE_Q5_1) {
            const uint16_t m = synthetic_fp16_scale((size_t) row * 5 + b + 3);
            blk[2] = (uint8_t) (m & 0xFFu);
            blk[3] = (uint8_t) ((m >> 8) & 0xFFu);
            q_off = 4;
        }
        for (size_t j = q_off; j < blk_bytes; ++j) {
            blk[j] = (uint8_t) ((row * 2654435761u + (uint32_t) b * 131u + (uint32_t) j * 97u) >> 7);
        }
    }
}

bool write_synthetic_ple_gguf(const std::string& path, ggml_type type, uint32_t n_rows) {
    const size_t row_bytes = type == GGML_TYPE_Q5_0 ? 110 : type == GGML_TYPE_Q5_1 ? 120 : 170;
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(1ull, 8);
    head += str("general.architecture") + le(8u, 4) + str("strata-ple");
    head += str("per_layer_token_embd.weight") + le(2u, 4);
    head += le(160ull, 8) + le((uint64_t) n_rows, 8);
    head += le((uint32_t) type, 4) + le(0ull, 8);
    while (head.size() % 32) head += '\0';

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> row_buf(row_bytes);
    for (uint32_t r = 0; r < n_rows; ++r) {
        fill_synthetic_row(type, r, row_buf.data());
        out.write((const char*) row_buf.data(), (std::streamsize) row_bytes);
    }
    out.close();
    return (bool) out;
}

int run_synthetic() {
#if defined(_WIN32)
    const long pid = (long) _getpid();
#else
    const long pid = (long) getpid();
#endif
    const std::filesystem::path run_dir =
        std::filesystem::temp_directory_path() / ("ple_q5_parity_" + std::to_string(pid));
    std::error_code dir_ec;
    std::filesystem::create_directories(run_dir, dir_ec);
    if (dir_ec) {
        std::fprintf(stderr, "cannot create temp dir %s: %s\n", run_dir.string().c_str(), dir_ec.message().c_str());
        return 2;
    }
    struct DirGuard {
        std::filesystem::path p;
        ~DirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } guard{run_dir};

    constexpr uint32_t kRows = 256;
    struct Spec { const char* name; ggml_type type; };
    const Spec specs[] = {
        {"q5_0", GGML_TYPE_Q5_0},
        {"q5_1", GGML_TYPE_Q5_1},
        {"q8_0", GGML_TYPE_Q8_0},
    };
    bool ok = true;
    for (const Spec& s : specs) {
        const std::string path = (run_dir / (std::string("ple_") + s.name + ".gguf")).string();
        if (!write_synthetic_ple_gguf(path, s.type, kRows)) {
            std::fprintf(stderr, "failed to write synthetic %s GGUF\n", s.name);
            return 2;
        }
        const bool pass = check_gguf_file(path.c_str());
        std::error_code rm_ec;
        std::filesystem::remove(path, rm_ec);
        ok = ok && pass;
    }
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: ple_q5_parity --synthetic | <gguf-containing-ple>\n");
        return 2;
    }
    if (std::string(argv[1]) == "--synthetic") {
        return run_synthetic();
    }
    return check_gguf_file(argv[1]) ? 0 : 1;
}
