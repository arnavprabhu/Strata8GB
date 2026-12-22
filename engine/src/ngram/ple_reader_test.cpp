// src/ngram/ple_reader_test.cpp - plan v0.3 P2: the direct SSD row reader against ground truth.
//
//   ple_reader_test --selftest [--dir D]        synthetic table file; CPU and disk only, no model, no GPU
//   ple_reader_test --selftest-fast [--dir D]   bounded fast selftest for CPU presets and CI
//   ple_reader_test --gguf SHARD2 [--rows N]    the real table: Direct vs Mmap bytes for N random rows (+ the
//                                               16 rows of every token in --tokens FILE), with read latencies
//
// Every row the synthetic table holds encodes its own index, so a wrong offset, a straddle mishandled or a
// dedup slot mixed up shows as a mismatch rather than as plausible data.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/platform/direct_file.hpp"

#if defined(_WIN32)
#include <process.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <set>
#include <vector>

#if defined(__linux__) && defined(__GLIBC__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

// A MADV_WILLNEED hint cannot change a value, so on Linux with glibc the test counts the calls (#2281, #7930): this
// definition replaces libc's madvise in this binary and passes every call on to the kernel.
static std::atomic<long> g_willneed{0};
extern "C" int madvise(void* addr, size_t len, int advice) noexcept {
    if (advice == MADV_WILLNEED) g_willneed.fetch_add(1, std::memory_order_relaxed);
    return (int) syscall(SYS_madvise, addr, len, advice);
}
#define PLE_HINTS_COUNTED 1
#endif

namespace ng = strata::ngram;
namespace k = strata::kernels;
using strata::platform::now_us;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                            \
    do {                                                         \
        if (!(c)) {                                              \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                   \
            std::fprintf(stderr, "\n");                          \
            ++g_fail;                                            \
        }                                                        \
    } while (0)

constexpr uint64_t HEADER = 192;   // the real shard's data offset, so rows are misaligned the same way

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

bool make_table(const std::string& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(HEADER, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), rb);
    }
    return (bool) f;
}

bool check_rows(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb, const char* what) {
    std::vector<uint8_t> out(rows.size() * rb, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) { CHECK(false, "%s: collect failed: %s", what, err.c_str()); return false; }
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), &out[i * rb], rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

/// issue() folds the rows of one ticket that share a 4 KiB page into one read (PR #4910: a small stack buffer for up to 64
/// misses, a reusable vector above that, sorted by offset and merged in one pass).  The bytes are checked as always; here the
/// counters too: `requests` grows by the rows asked for, and `dedup_rows` by (rows read - distinct pages), worked out from the
/// row numbers alone.  Needs a reader without a row cache (a cached row is not a miss).
bool check_coalescing(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb, const char* what) {
    const ng::ReaderStats before = rd.snapshot();
    if (!check_rows(rd, rows, n_rows, rb, what)) return false;
    const ng::ReaderStats after = rd.snapshot();
    const uint64_t page = rd.page_bytes();
    CHECK(page >= ng::PAGE && (page & (page - 1)) == 0, "%s: invalid page_bytes %llu", what, (unsigned long long) page);
    std::set<uint64_t> pages;
    size_t misses = 0;
    for (uint32_t r : rows)
        if (r < n_rows) { ++misses; pages.insert((HEADER + (uint64_t) r * rb) / page * page); }
    CHECK(after.requests - before.requests == rows.size(), "%s: requests grew by %llu, not %zu", what,
          (unsigned long long) (after.requests - before.requests), rows.size());
    CHECK(after.dedup_rows - before.dedup_rows == misses - pages.size(), "%s: dedup_rows grew by %llu, not %zu", what,
          (unsigned long long) (after.dedup_rows - before.dedup_rows), misses - pages.size());
    return true;
}

/// THE BF16 TABLE, and the claim it rests on.  A bfloat16 is literally the top half of a float32, so widening
/// one is a shift: exact for every value, normal or not, with no rounding to hide behind.  These patterns are
/// the ones a lossy path would break on - the subnormals and the NaN/inf encodings a saturating cast to FP8
/// would collapse - so a table that came back through the FP8 route would not reproduce all of them.
void bf16_widening_is_exact() {
    const uint16_t bits[] = {0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f7f, 0xff7f,  // 0, -0, 1, -1, max, -max
                             0x0001, 0x8001, 0x007f, 0x7f80, 0xff80,          // smallest subnormals, +-inf
                             0x7fc0, 0x7f81, 0x4049, 0xc249, 0x3c75};        // NaN, signalling NaN, 3.14, -3.14
    for (uint16_t b : bits) {
        uint8_t row[2 * k::PLE_HEAD_DIM];
        std::memset(row, 0, sizeof row);
        row[0] = (uint8_t) b;                       // little-endian: the low byte first
        row[1] = (uint8_t) (b >> 8);
        float out[k::PLE_HEAD_DIM];
        k::bf16_dequant_row(row, out);
        uint32_t want = (uint32_t) b << 16, got;
        std::memcpy(&got, &out[0], sizeof got);
        CHECK(got == want, "bf16 0x%04x widened to 0x%08x, not 0x%08x", b, got, want);
        bool tail_zero = true;                      // one element under test must not have shifted the rest
        for (int j = 1; j < k::PLE_HEAD_DIM; ++j) tail_zero = tail_zero && out[j] == 0.0f;
        CHECK(tail_zero, "bf16 0x%04x: the rest of the row is not zero", b);
    }
}

/// EVERY FORMAT OF THE TABLE, END TO END (table-driven: one entry in `k::ple_formats()` is one run here). A minimal
/// PLE-only GGUF holds `rows` rows of that format's row size, each filled with bytes that encode the row, and both I/O
/// modes must return exactly what the format's own dequantizer makes of those bytes - so the row width, the offset
/// and the type lookup all have to be right for every format, not only for IQ4_NL.
uint32_t gguf_type_id(const char* name) {
    static const struct { const char* name; uint32_t id; } ids[] = {
        {"IQ4_NL", 20}, {"Q4_0", 2}, {"Q4_1", 3}, {"Q5_0", 6}, {"Q5_1", 7}, {"Q8_0", 8}, {"BF16", 30}, {"F8_E4M3", 24}, {"NVFP4", 24}, {"NGQ2", 24}};
    for (const auto& e : ids)
        if (std::strcmp(e.name, name) == 0) return e.id;
    return 0xFFFFFFFFu;
}

// NGQ2's codebook in the test tables and the golden check: 512 pairs, the first value of pair i is (i - 255.5) / 256
float ngq2_test_codebook(int k) {
    const int i = k / 2;
    return k % 2 == 0 ? (float) ((i - 255.5) / 256) : (float) ((((i * 37) % 512) - 255.5) / 512);
}

// `claimed_rows` is the row count the header states; `rows` rows are actually written (equal unless a test lies)
std::string write_format_table(const std::string& dir, const k::PleFormatInfo& f, uint32_t rows, uint64_t claimed_rows = 0) {
    const std::string path = dir + "/ple_format_selftest.gguf";
    std::ofstream out(path, std::ios::binary);
    if (!out) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return {}; }
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    const bool ngq2 = f.id == k::PleFormat::NGQ2;
    const uint64_t n_kv = f.needs_scale ? 3 : ngq2 ? 2 : 1;
    std::string head = "GGUF" + le(3u, 4) + le(ngq2 ? 2ull : 1ull, 8) + le(n_kv, 8);
    head += str("general.architecture") + le(8u, 4) + str("strata-ple");
    if (f.needs_scale) {
        const float scale = 0.75f;
        uint32_t sb;
        std::memcpy(&sb, &scale, 4);
        head += str("strata.ple.format") + le(8u, 4) + str(f.id == k::PleFormat::NVFP4 ? "nvfp4x16" : "f8_e4m3");
        head += str("strata.ple.scale") + le(6u, 4) + le(sb, 4);       // 6 = FLOAT32
    }
    if (ngq2) {
        head += str("strata.ple.format") + le(8u, 4) + str("ngq2");
    }
    head += str("per_layer_token_embd.weight") + le(2u, 4);
    head += le(f.id == k::PleFormat::NVFP4 || ngq2 ? (uint64_t) f.row_bytes : (uint64_t) k::PLE_HEAD_DIM, 8) + le(claimed_rows != 0 ? claimed_rows : (uint64_t) rows, 8);
    head += le(gguf_type_id(f.name), 4) + le(0ull, 8);
    const auto align32 = [](uint64_t n) { return (n + 31) / 32 * 32; };
    if (ngq2) {   // the codebook tensor, F32 [2, 512], right after the table the header claims
        head += str("strata.ple.codebook") + le(2u, 4) + le(2ull, 8) + le(512ull, 8) + le(0u, 4);   // 0 = F32
        head += le(align32((claimed_rows != 0 ? claimed_rows : (uint64_t) rows) * f.row_bytes), 8);
    }
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(f.row_bytes);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, f.row_bytes, r.data());
        out.write((const char*) r.data(), (std::streamsize) f.row_bytes);
    }
    if (ngq2) {   // after the rows actually written, so a lying header leaves a file whose sizes do not add up
        const std::string pad(align32((uint64_t) rows * f.row_bytes) - (uint64_t) rows * f.row_bytes, '\0');
        out.write(pad.data(), (std::streamsize) pad.size());
        for (int i = 0; i < 1024; ++i) {
            const float v = ngq2_test_codebook(i);
            out.write((const char*) &v, 4);
        }
    }
    out.close();
    return out ? path : std::string();
}

void format_round_trip(const std::string& dir, const k::PleFormatInfo& f, uint32_t rows, bool fast = false) {
    CHECK(gguf_type_id(f.name) != 0xFFFFFFFFu, "%s: no GGUF type id in this test", f.name);
    CHECK(f.row_bytes > 0 && f.row_bytes <= (uint32_t) k::PLE_ROW_BYTES_MAX, "%s: row_bytes %u out of range", f.name, f.row_bytes);
    const std::string path = write_format_table(dir, f, rows);
    if (path.empty()) { CHECK(false, "%s: no table was written", f.name); return; }
    std::mt19937 rng(13);
    const uint32_t n_check = fast ? std::min(rows, 64u) : rows;
    std::vector<uint32_t> want(n_check);
    for (uint32_t i = 0; i < n_check; ++i) want[i] = rng() % rows;
    want[0] = 0;
    want[1] = rows - 1;
    for (k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
        const char* name = mode == k::PleIo::Direct ? "direct" : "mmap";
        k::PleTable t;
        std::string err;
        k::PleIoOptions io;
        io.mode = mode;
        io.max_inflight = 8;
        io.cache_rows = 0;
        CHECK(t.open(path, err, io), "%s: open in %s mode: %s", f.name, name, err.c_str());
        if (g_fail) break;
        CHECK(std::strcmp(t.format(), f.name) == 0, "%s: format() says \"%s\"", f.name, t.format());
        CHECK(t.rows() == rows, "%s: rows %llu, not %u", f.name, (unsigned long long) t.rows(), rows);
        // The residency policy in generate.cpp sizes the table with table_bytes(); it must be the file's own
        // row count x row bytes in both modes, and 0 once the table is closed.
        CHECK(t.table_bytes() == (uint64_t) rows * f.row_bytes, "%s: %s: table_bytes %llu, not %u x %u", f.name, name,
              (unsigned long long) t.table_bytes(), rows, f.row_bytes);
        std::vector<uint8_t> raw(f.row_bytes);
        float got[k::PLE_HEAD_DIM], ref[k::PLE_HEAD_DIM];
        for (uint32_t r : want) {
            t.read_row(r, got);
            expected_row(r, f.row_bytes, raw.data());
            f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
            if (std::memcmp(got, ref, sizeof got) != 0) {
                CHECK(false, "%s: %s: row %u differs from the format's own dequantizer", f.name, name, r);
                break;
            }
        }
        // the 16-row path a token takes, one batch
        float tok[16 * k::PLE_HEAD_DIM];
        uint32_t rows16[16];
        for (int h = 0; h < 16; ++h) rows16[h] = want[(size_t) h + 2];
        t.gather(rows16, tok);
        for (int h = 0; h < 16; ++h) {
            expected_row(rows16[h], f.row_bytes, raw.data());
            f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
            CHECK(std::memcmp(tok + (size_t) h * k::PLE_HEAD_DIM, ref, sizeof ref) == 0, "%s: %s: gather head %d differs", f.name, name, h);
        }
        // a prompt chunk: gather_batch over more rows than one prefetch window (4096), one of them past the table's end
        {
            const size_t nt = (fast && mode == k::PleIo::Direct) ? 64u : 700u;
            const size_t nr = nt * 16;               // 11200 rows (3 windows) in mmap/full; 1024 rows in fast direct
            std::vector<uint32_t> br(nr);
            for (size_t i = 0; i < nr; ++i) br[i] = want[i % want.size()];
            if (mode == k::PleIo::Mmap) br[5000] = rows + 7;   // out of range (mapped): zeros, as read_row gives
            std::vector<float> bo(nr * k::PLE_HEAD_DIM);
            std::string e2;
            const uint64_t pb0 = strata::core::progress().beats.load();
            CHECK(t.gather_batch(br.data(), nt, bo.data(), e2), "%s: %s: gather_batch: %s", f.name, name, e2.c_str());
            // #4682 (mapped table: #3952): one beat for the serve watchdog per 4096-row window, so demand faults that are slow but moving are not "no progress"
            if (mode == k::PleIo::Mmap) CHECK(strata::core::progress().beats.load() - pb0 >= 3, "%s: %s: gather_batch beat %llu times for 3 windows", f.name, name, (unsigned long long) (strata::core::progress().beats.load() - pb0));
            size_t bad = 0;
            for (size_t i = 0; i < nr && !g_fail; ++i) {
                if (br[i] >= rows) {
                    for (int d = 0; d < k::PLE_HEAD_DIM; ++d) bad += bo[i * k::PLE_HEAD_DIM + d] != 0.0f;
                    continue;
                }
                expected_row(br[i], f.row_bytes, raw.data());
                f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
                bad += std::memcmp(bo.data() + i * k::PLE_HEAD_DIM, ref, sizeof ref) != 0;
            }
            CHECK(bad == 0, "%s: %s: gather_batch differs in %zu rows", f.name, name, bad);
        }
    }
    std::filesystem::remove(path);
}

/// A table whose header does not match the file is refused with a message, never read past its end (#865): one row
/// short, one row long (a single-tensor shard must be filled exactly), and a row count that wraps the 64-bit size.
void bad_sizes_are_refused(const std::string& dir) {
    for (int i = 0; i < k::ple_format_count(); ++i) {
        const k::PleFormatInfo& f = k::ple_formats()[i];
        struct { const char* what; uint32_t rows; uint64_t claimed; } cases[] = {
            {"claims one row more than the file holds", 500, 501},
            {"claims one row less than the file holds", 500, 499},
            {"claims a row count that wraps 2^64", 8, (uint64_t) 0x4000000000000000ull / 3 * 2},
        };
        for (const auto& c : cases) {
            const std::string path = write_format_table(dir, f, c.rows, c.claimed);
            if (path.empty()) { CHECK(false, "%s: no table was written", f.name); continue; }
            for (k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
                k::PleTable t;
                std::string err;
                k::PleIoOptions io;
                io.mode = mode;
                io.cache_rows = 0;
                CHECK(!t.open(path, err, io), "%s: a table that %s was accepted", f.name, c.what);
                CHECK(!err.empty(), "%s: refused without a message (%s)", f.name, c.what);
                CHECK(!t.is_open(), "%s: left open after refusing (%s)", f.name, c.what);
            }
            std::filesystem::remove(path);
        }
    }
}

// #2622 (reported by @hotschmoe): gather_batch matched the prefetched tokens by position, so a prefetch of A..F
// gathered as D,E,F,A,B,C (or A gathered as A,A,A) issued a second ticket for rows that were already in flight.
// Partial hits also reuse matched prefetch slots and fetch only the missed tokens.
// Every case: the bytes equal the mapped reader's, and the requested-row counter says how many rows were re-read.
void prefetched_keys_are_reused(const std::string& dir) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const std::string path = write_format_table(dir, *fmt, 4096);
    if (path.empty()) { CHECK(false, "cannot write the prefetch table"); return; }
    struct Case { const char* name; std::vector<int> pre, want; uint64_t extra_rows; };
    std::vector<int> seventeen, thirtytwo, overflow_pre;
    for (int i = 0; i < 17; ++i) seventeen.push_back(i);
    for (int i = 0; i < 32; ++i) thirtytwo.push_back(i);
    const size_t overflow_count = std::max<size_t>(16, (size_t) k::kWindowMaxT) + 1;
    overflow_pre.reserve(overflow_count);
    for (size_t i = 0; i < overflow_count; ++i) overflow_pre.push_back((int) i);
    const std::vector<Case> cases = {
        {"ordered", {0, 1}, {0, 1}, 0},
        {"permutation", {0, 1, 2, 3, 4, 5}, {3, 4, 5, 0, 1, 2}, 0},
        {"subset", {0, 1, 2, 3, 4, 5}, {4, 1}, 0},
        {"duplicates", {0}, {0, 0, 0}, 0},
        {"duplicate prefetch", {0, 0, 1}, {0, 1}, 0},
        // A partial hit reuses the prefetched tokens and reads only the missing ones (abfd74069): one token of 16 rows here.
        {"missing key", {0, 1}, {0, 2}, k::PLE_N_HEADS},
        {"all missed", {0, 1, 2}, {3, 4}, 2u * k::PLE_N_HEADS},
        {"partial hit, permuted", {0, 1, 2}, {3, 1, 4, 0}, 2u * k::PLE_N_HEADS},
        {"partial hit, repeated miss", {0}, {5, 0, 5}, 2u * k::PLE_N_HEADS},
        // No prefetched token matches: the whole batch is read again, as before the partial-hit path.
        {"all missing", {0, 1}, {2, 3}, 2u * k::PLE_N_HEADS},
        {"extra prefetch", {0, 1, 2}, {1}, 0},
        {"none", {0}, {}, 0},
        {"over the window", {0, 1}, seventeen, 15u * k::PLE_N_HEADS},
        {"wide partial 32", {0, 5, 17, 31}, thirtytwo, 28u * k::PLE_N_HEADS},
        {"window overflow", overflow_pre, {(int) (overflow_count - 1)}, 0},
    };
    const auto keys = [](const std::vector<int>& ids) {
        std::vector<uint32_t> r;
        for (int id : ids) for (int h = 0; h < k::PLE_N_HEADS; ++h) r.push_back((uint32_t) (id * 32 + h));
        return r;
    };
    const auto requests = [](const k::PleTable& t) {
        unsigned long long n = 0;
        const std::string s = t.io_report();
        return std::sscanf(s.c_str(), "ple io: %llu rows", &n) == 1 ? (uint64_t) n : ~0ull;
    };
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    std::vector<std::vector<float>> refs(cases.size());
    {
        k::PleTable mapped;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
        for (size_t c = 0; c < cases.size(); ++c) {
            const auto r = keys(cases[c].want);
            refs[c].resize(cases[c].want.size() * tok);
            CHECK(mapped.gather_batch(r.data(), cases[c].want.size(), refs[c].data(), err), "mapped gather: %s", err.c_str());
        }
    }
    for (uint64_t cache : {uint64_t(0), uint64_t(256)}) for (bool worker : {false, true}) {
        for (size_t c = 0; c < cases.size(); ++c) {
            k::PleTable t;
            k::PleIoOptions io;
            io.mode = k::PleIo::Direct;
            io.cache_rows = cache;
            io.io_thread = worker;
            io.max_inflight = 8;
            io.keepalive_ms = 0;
            std::string err;
            if (!t.open(path, err, io)) { CHECK(false, "direct open: %s", err.c_str()); return; }
            const auto pr = keys(cases[c].pre), wr = keys(cases[c].want);
            for (size_t i = 0; i < cases[c].pre.size(); ++i) t.prefetch_rows(pr.data() + i * k::PLE_N_HEADS);
            const uint64_t rq = requests(t), by = t.bytes_read();
            const float sentinel = -12345.5f;
            std::vector<float> out(refs[c].size() + 2, sentinel);
            const bool ok = t.gather_batch(wr.data(), cases[c].want.size(), out.data() + 1, err);
            CHECK(ok, "%s (cache %llu worker %d): %s", cases[c].name, (unsigned long long) cache, (int) worker, err.c_str());
            CHECK(requests(t) - rq == cases[c].extra_rows, "%s (cache %llu worker %d): %llu rows re-requested, want %llu",
                  cases[c].name, (unsigned long long) cache, (int) worker, (unsigned long long) (requests(t) - rq),
                  (unsigned long long) cases[c].extra_rows);
            CHECK(t.bytes_read() - by == cases[c].want.size() * k::PLE_N_HEADS * fmt->row_bytes, "%s: bytes_read", cases[c].name);
            CHECK(refs[c].empty() || std::memcmp(out.data() + 1, refs[c].data(), refs[c].size() * sizeof(float)) == 0,
                  "%s (cache %llu worker %d): bytes differ from the mapped reader", cases[c].name, (unsigned long long) cache, (int) worker);
            CHECK(out.front() == sentinel && out.back() == sentinel, "%s: wrote outside the output", cases[c].name);
        }
    }
    if (g_fail == 0) std::printf("ple prefetched-key reuse (reordered, duplicated, subset), Direct vs Mmap bytes: OK\n");
}

/// #3602: the table the way the engine uses it - one PleTable shared by the prompt path (big gather_batch calls on a
/// thread of their own, as prefill's std::async does), the decode window (prefetch_rows for each token, then
/// gather_batch of the window) and the single-token gather, all at once, with a row cache that evicts all the time
/// and one in-flight slot. Every float must equal what the mapped reader returns for the same rows.
void table_is_consistent_under_concurrent_use(const std::string& dir, bool fast = false) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rows = fast ? 8192u : 30000u;
    const int prompt_iters = fast ? 2 : 12;
    const int decode_iters = fast ? 20 : 300;
    const int single_iters = fast ? 20 : 300;
    const std::string path = write_format_table(dir, *fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write the concurrency table"); return; }
    k::PleTable mapped;
    {
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
    }
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    // rows that straddle a page: row r sits at (header + 90 r), the header is the GGUF's; just take every 7th and every 45th
    auto pick_rows = [&](std::mt19937& rng, size_t n) {
        std::vector<uint32_t> r(n);
        for (auto& x : r) {
            switch (rng() % 6) {
                case 0: x = rows - 1 - rng() % 8; break;
                case 1: x = rng() % 8; break;
                case 2: x = (uint32_t) (rng() % (rows / 45)) * 45u; break;
                case 3: x = 100 + rng() % 12; break;     // a hot neighbourhood
                case 4: x = rows + rng() % 3; break;     // out of range: zeros in both readers
                default: x = rng() % rows;
            }
        }
        return r;
    };
    for (uint64_t cache : {uint64_t(0), uint64_t(16), uint64_t(4096)})
    for (uint32_t inflight : {1u, 3u, 64u}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Direct;
        io.cache_rows = cache;
        io.max_inflight = inflight;
        io.io_thread = true;
        io.keepalive_ms = inflight == 3 ? 1.0 : 0;
        std::string err;
        if (!t.open(path, err, io)) { CHECK(false, "direct open: %s", err.c_str()); return; }
        std::atomic<int> bad{0};
        std::printf("  table under concurrent use: cache %llu rows, inflight %u\n", (unsigned long long) cache, inflight);
        auto same = [&](const std::vector<uint32_t>& r, size_t n_tokens, const float* got, const char* what) {
            std::vector<float> ref(n_tokens * tok);
            std::string e;
            if (!mapped.gather_batch(r.data(), n_tokens, ref.data(), e)) { ++bad; CHECK(false, "mapped reference: %s", e.c_str()); return; }
            // (equal as numbers: a row past the table's end is zero bytes in both readers, but the direct one decodes the
            // zero bytes, which can give -0.0 where the mapped one writes +0.0; the table's bytes are random, so some values are NaN:
            // those are compared by their bits)
            size_t at = 0;
            while (at < ref.size() && (ref[at] == got[at] || std::memcmp(&ref[at], &got[at], sizeof(float)) == 0)) ++at;
            if (at < ref.size()) {
                ++bad;
                CHECK(false, "%s (cache %llu, inflight %u): value %zu of %zu differs from the mapped reader (row %u of %u in range: mapped %g, direct %g)",
                      what, (unsigned long long) cache, inflight, at, ref.size(), r[at / k::PLE_HEAD_DIM], rows,
                      (double) ref[at], (double) got[at]);
            }
        };
        std::thread prompt([&] { try {   // prefill: chunks of tokens, gathered on a thread
            std::mt19937 rng(5);
            for (int i = 0; i < prompt_iters && bad == 0; ++i) {
                const size_t sizes[4] = {17, fast ? (size_t) 64 : (size_t) 300, fast ? (size_t) 140 : (size_t) 700, 64};
                const size_t nt = sizes[rng() % 4];
                const auto r = pick_rows(rng, nt * k::PLE_N_HEADS);
                std::vector<float> out(nt * tok, -7.0f);
                std::string e;
                if (!t.gather_batch(r.data(), nt, out.data(), e)) { ++bad; CHECK(false, "prompt gather_batch: %s", e.c_str()); return; }
                same(r, nt, out.data(), "prompt gather_batch");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "prompt thread: exception %s", e.what()); } });
        std::thread decode([&] { try {   // verify windows: prefetch each token's rows, then gather the window
            std::mt19937 rng(6);
            for (int i = 0; i < decode_iters && bad == 0; ++i) {
                const size_t T = 1 + rng() % 8;
                const auto r = pick_rows(rng, T * k::PLE_N_HEADS);
                for (size_t j = 0; j < T; ++j) t.prefetch_rows(r.data() + j * k::PLE_N_HEADS);
                if (rng() % 4 == 0) {   // a prefetch nobody asks for (a draft that was dropped)
                    const auto extra = pick_rows(rng, k::PLE_N_HEADS);
                    t.prefetch_rows(extra.data());
                }
                std::vector<float> out(T * tok, -7.0f);
                std::string e;
                if (!t.gather_batch(r.data(), T, out.data(), e)) { ++bad; CHECK(false, "window gather_batch: %s", e.c_str()); return; }
                same(r, T, out.data(), "window gather_batch");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "decode thread: exception %s", e.what()); } });
        std::thread single([&] { try {   // the single-token gather
            std::mt19937 rng(7);
            for (int i = 0; i < single_iters && bad == 0; ++i) {
                const auto r = pick_rows(rng, k::PLE_N_HEADS);
                std::vector<float> out(tok, -7.0f);
                t.gather(r.data(), out.data());
                same(r, 1, out.data(), "gather");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "single thread: exception %s", e.what()); } });
        prompt.join();
        decode.join();
        single.join();
        t.close();
    }
    mapped.close();   // (Windows cannot delete a file that is still mapped, and remove() throws)
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    if (g_fail == 0) std::printf("ple table shared by a prompt thread, a decode window and a single gather, 9 reader configurations, vs the mapped reader: OK\n");
}

void table_close_drains_inflight_and_syncs_reopen(const std::string& dir, bool fast = false) {
    const int fail_before = g_fail;
    const int lifecycle_iters = fast ? 10 : 30;
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rows = 4096;
    const std::string path = write_format_table(dir, *fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write the teardown test table"); return; }

    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    uint32_t sample_rows[k::PLE_N_HEADS];
    for (int h = 0; h < k::PLE_N_HEADS; ++h) sample_rows[h] = (uint32_t) (h * 197 + 13) % rows;
    std::vector<float> ref_tok(tok, 0.0f);
    {
        k::PleTable mapped;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
        mapped.gather(sample_rows, ref_tok.data());
        mapped.close();
    }

    // 1. Closing a Direct-mode table with a delayed in-flight issue() ticket must drain the ticket before closing
    //    PleReader and reset all table state cleanly.
    //
    //    The injected delay holds a completion until `kDelayUs` after the read was submitted, and the read is submitted
    //    after `t_issue` (by issue() itself, or later by the worker). So a close() that drains the ticket cannot return
    //    before t_issue + kDelayUs, whatever the scheduler does: that bound is checked on every run and cannot fail
    //    spuriously. Timing close() alone could: a pause between issue() and close() lets the delay run out first, and
    //    a draining close() then returns at once. A run proves the drain only if close() started well inside the delay:
    //    a close() that returned with the read still queued or held would then break the bound. Runs where close()
    //    started late are repeated until one is conclusive.
    for (bool worker : {false, true}) {
        constexpr double kDelayUs = 20000.0;
        constexpr int kAttempts = 5;
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Direct;
        io.cache_rows = 0;
        io.max_inflight = 8;
        io.io_thread = worker;
        io.keepalive_ms = 0;
        std::string err;
        int conclusive = 0;
        for (int attempt = 0; attempt < kAttempts && conclusive == 0; ++attempt) {
            CHECK(t.open(path, err, io), "delayed close open (worker %d): %s", (int) worker, err.c_str());
            if (!t.is_open()) break;
            t.set_injected_delay_us(kDelayUs);
            const double t_issue = now_us();
            CHECK(t.issue(sample_rows), "delayed close issue (worker %d) failed", (int) worker);
            const double t_close = now_us();
            t.close();
            const double t_done = now_us();
            CHECK(t_done - t_issue >= kDelayUs,
                  "close() returned %.0f us after issue(), before the %.0f us delayed in-flight ticket could complete "
                  "(worker %d, close() started at +%.0f us)", t_done - t_issue, kDelayUs, (int) worker, t_close - t_issue);
            if (t_close - t_issue < kDelayUs / 2) ++conclusive;
        }
        if (conclusive == 0)
            std::printf("  close drain (worker %d): close() never started within %.0f us of issue() in %d runs; the bound "
                        "held but the drain is unproven on this run\n", (int) worker, kDelayUs / 2, kAttempts);
        CHECK(!t.is_open(), "table still open after close() (worker %d)", (int) worker);
        CHECK(t.rows() == 0, "rows() not reset after close() (worker %d)", (int) worker);
        CHECK(t.table_bytes() == 0, "table_bytes() not reset after close() (worker %d)", (int) worker);
        CHECK(t.bytes_read() == 0, "bytes_read() not reset after close() (worker %d)", (int) worker);
        CHECK(t.mode() == k::PleIo::Mmap, "mode() not reset after close() (worker %d)", (int) worker);
        CHECK(t.io_report().empty(), "io_report() not empty after close() (worker %d)", (int) worker);
        std::vector<float> ignored(tok, 0.0f);
        std::string collect_err;
        CHECK(!t.collect(ignored.data(), collect_err), "collect() succeeded after close() (worker %d)", (int) worker);
        // Reopening after an uncollected close must work cleanly and return exact data.
        CHECK(t.open(path, err, io), "reopen after delayed close (worker %d): %s", (int) worker, err.c_str());
        std::vector<float> got(tok, -1.0f);
        t.gather(sample_rows, got.data());
        CHECK(std::memcmp(got.data(), ref_tok.data(), tok * sizeof(float)) == 0,
              "gather after reopen differs from reference (worker %d)", (int) worker);
        t.close();
    }

    // 2. Concurrent close()/open() against active reader threads (gather, read_row, gather_batch, prefetch_rows,
    //    issue/collect, and state accessors) must remain synchronized with no crash or inconsistent state.
    {
        k::PleTable t;
        k::PleIoOptions dio;
        dio.mode = k::PleIo::Direct;
        dio.cache_rows = 64;
        dio.max_inflight = 8;
        dio.io_thread = true;
        dio.keepalive_ms = 0;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        CHECK(t.open(path, err, dio), "concurrent lifecycle initial open: %s", err.c_str());
        if (t.is_open()) {
            std::atomic<bool> done{false};
            std::atomic<int> bad{0};

            auto check_accessors = [&] {
                (void) t.is_open();
                (void) t.locked();
                const char* fn = t.format();
                if (fn == nullptr) { ++bad; CHECK(false, "format() returned null"); return false; }
                (void) t.mode();
                const uint64_t r = t.rows();
                const uint64_t tb = t.table_bytes();
                if (r != 0 && r != rows) { ++bad; CHECK(false, "unexpected rows() %llu", (unsigned long long) r); return false; }
                if (tb != 0 && tb != (uint64_t) rows * fmt->row_bytes) {
                    ++bad;
                    CHECK(false, "unexpected table_bytes() %llu", (unsigned long long) tb);
                    return false;
                }
                (void) t.bytes_read();
                (void) t.io_report();
                return true;
            };

            // Phase A: gather + read_row + prefetch_rows + gather_batch + accessors vs close()/open().
            std::thread reader_gather([&] { try {
                std::mt19937 rng(101);
                std::vector<float> out(tok);
                while (!done.load(std::memory_order_relaxed) && bad.load(std::memory_order_relaxed) == 0) {
                    uint32_t r16[k::PLE_N_HEADS];
                    for (int h = 0; h < k::PLE_N_HEADS; ++h) r16[h] = rng() % rows;
                    t.gather(r16, out.data());
                    float row_out[k::PLE_HEAD_DIM];
                    t.read_row(r16[0], row_out);
                    if (!check_accessors()) break;
                }
            } catch (const std::exception& e) { ++bad; CHECK(false, "reader_gather exception: %s", e.what()); } });

            std::thread reader_batch([&] { try {
                std::mt19937 rng(202);
                const size_t nt = 4;
                std::vector<uint32_t> br(nt * k::PLE_N_HEADS);
                std::vector<float> out(nt * tok);
                while (!done.load(std::memory_order_relaxed) && bad.load(std::memory_order_relaxed) == 0) {
                    for (auto& x : br) x = rng() % rows;
                    t.prefetch_rows(br.data());
                    std::string e;
                    (void) t.gather_batch(br.data(), nt, out.data(), e);
                }
            } catch (const std::exception& e) { ++bad; CHECK(false, "reader_batch exception: %s", e.what()); } });

            std::thread lifecycle_a([&] { try {
                for (int iter = 0; iter < lifecycle_iters && bad.load(std::memory_order_relaxed) == 0; ++iter) {
                    t.close();
                    std::string e;
                    const k::PleIoOptions& opt = (iter % 2 == 0) ? dio : mio;
                    if (!t.open(path, e, opt)) {
                        ++bad;
                        CHECK(false, "concurrent reopen iter %d failed: %s", iter, e.c_str());
                        break;
                    }
                    if (opt.mode == k::PleIo::Direct) t.set_injected_delay_us(100.0);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } catch (const std::exception& e) { ++bad; CHECK(false, "lifecycle_a exception: %s", e.what()); }
            done.store(true, std::memory_order_relaxed); });

            lifecycle_a.join();
            reader_gather.join();
            reader_batch.join();

            // Phase B: split issue()/collect() + accessors vs close()/open() so close() races with in-flight tickets.
            done.store(false, std::memory_order_relaxed);
            std::thread reader_issue([&] { try {
                std::mt19937 rng(303);
                std::vector<float> out(tok);
                while (!done.load(std::memory_order_relaxed) && bad.load(std::memory_order_relaxed) == 0) {
                    uint32_t r16[k::PLE_N_HEADS];
                    for (int h = 0; h < k::PLE_N_HEADS; ++h) r16[h] = rng() % rows;
                    if (t.issue(r16)) {
                        std::string e;
                        (void) t.collect(out.data(), e);
                    }
                    if (!check_accessors()) break;
                }
            } catch (const std::exception& e) { ++bad; CHECK(false, "reader_issue exception: %s", e.what()); } });

            std::thread lifecycle_b([&] { try {
                for (int iter = 0; iter < lifecycle_iters && bad.load(std::memory_order_relaxed) == 0; ++iter) {
                    t.close();
                    std::string e;
                    const k::PleIoOptions& opt = (iter % 2 == 0) ? dio : mio;
                    if (!t.open(path, e, opt)) {
                        ++bad;
                        CHECK(false, "concurrent issue reopen iter %d failed: %s", iter, e.c_str());
                        break;
                    }
                    if (opt.mode == k::PleIo::Direct) t.set_injected_delay_us(200.0);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } catch (const std::exception& e) { ++bad; CHECK(false, "lifecycle_b exception: %s", e.what()); }
            done.store(true, std::memory_order_relaxed); });

            lifecycle_b.join();
            reader_issue.join();

            t.close();
            CHECK(t.open(path, err, dio), "post-concurrency reopen: %s", err.c_str());
            std::vector<float> got(tok, -1.0f);
            t.gather(sample_rows, got.data());
            CHECK(std::memcmp(got.data(), ref_tok.data(), tok * sizeof(float)) == 0,
                  "post-concurrency gather differs from reference");
            t.close();
        }
    }

    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    if (g_fail == fail_before) std::printf("ple table close drains delayed in-flight ticket and syncs concurrent close/open: OK\n");
}

/// PR #24 review: `io_report()` reads the reader's row-cache fill while the I/O worker finishes a prefetch and inserts
/// its rows into that cache. Both sides must hold the reader's lock (ThreadSanitizer flagged `cache_size()` against
/// `RowCache::insert`). Prefetches are kept in flight (an injected delay holds each completion) while one thread
/// reports in a loop and the issuing thread reports between issue and collect; every report must parse, the cache
/// must stay within its bound and never shrink while the table is open, and every gathered row must match the
/// mapped reader. Run under ThreadSanitizer to check the locking itself.
void io_report_during_active_prefetch(const std::string& dir, bool fast = false) {
    const int fail_before = g_fail;
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rows = 4096;
    const std::string path = write_format_table(dir, *fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write the io_report test table"); return; }

    constexpr size_t kTokens = 4;            // prefetched tokens per round, all reused by one gather_batch
    const int kRounds = fast ? 20 : 60;
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    std::vector<uint32_t> keys((size_t) kRounds * kTokens * k::PLE_N_HEADS);
    std::mt19937 rng(4242);
    for (auto& r : keys) r = rng() % rows;
    std::vector<float> ref(keys.size() * k::PLE_HEAD_DIM);
    {
        k::PleTable mapped;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
        CHECK(mapped.gather_batch(keys.data(), keys.size() / k::PLE_N_HEADS, ref.data(), err), "mapped gather: %s",
              err.c_str());
    }

    struct Report { bool ok; unsigned long long requests, used, cap; };
    const auto parse = [](const std::string& s) {
        Report r{false, 0, 0, 0};
        const size_t at = s.rfind("cache ");   // the last one: "row-cache hits" comes first
        r.ok = std::sscanf(s.c_str(), "ple io: %llu rows", &r.requests) == 1 && at != std::string::npos &&
               std::sscanf(s.c_str() + at, "cache %llu/%llu rows", &r.used, &r.cap) == 2;
        return r;
    };

    for (bool worker : {true, false}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Direct;
        io.cache_rows = 256;                 // small: rows are inserted (and evicted) on every round
        io.max_inflight = 8;
        io.io_thread = worker;
        io.keepalive_ms = 0;
        std::string err;
        if (!t.open(path, err, io)) { CHECK(false, "direct open (worker %d): %s", (int) worker, err.c_str()); continue; }
        t.set_injected_delay_us(300.0);

        std::atomic<bool> done{false};
        std::atomic<int> bad{0};
        std::atomic<uint64_t> reports{0};
        // Without the worker the reader is driven by the caller under the table's lock, so a second reporter would
        // add nothing; it runs only against the I/O worker.
        std::thread reporter;
        if (worker) {
            reporter = std::thread([&] {
                unsigned long long last_used = 0, last_requests = 0;
                while (!done.load(std::memory_order_acquire)) {
                    const Report r = parse(t.io_report());
                    reports.fetch_add(1, std::memory_order_relaxed);
                    if (!r.ok || r.used > r.cap || r.used < last_used || r.requests < last_requests) {
                        if (bad.fetch_add(1) == 0)
                            CHECK(false, "io_report under prefetch: ok %d, cache %llu/%llu (last %llu), rows %llu (last %llu)",
                                  (int) r.ok, r.used, r.cap, last_used, r.requests, last_requests);
                        break;
                    }
                    last_used = r.used;
                    last_requests = r.requests;
                }
            });
        }

        std::vector<float> out(kTokens * tok);
        unsigned long long last_used = 0;
        for (int round = 0; round < kRounds && bad.load() == 0; ++round) {
            const uint32_t* rk = keys.data() + (size_t) round * kTokens * k::PLE_N_HEADS;
            for (size_t i = 0; i < kTokens; ++i) t.prefetch_rows(rk + i * k::PLE_N_HEADS);
            // The prefetches are still held by the injected delay here: this is the reviewer's interleaving.
            const Report r = parse(t.io_report());
            CHECK(r.ok && r.used <= r.cap && r.used >= last_used,
                  "io_report with prefetch in flight (worker %d, round %d): ok %d, cache %llu/%llu (last %llu)", (int) worker,
                  round, (int) r.ok, r.used, r.cap, last_used);
            last_used = r.used;
            if (!t.gather_batch(rk, kTokens, out.data(), err)) {
                CHECK(false, "gather_batch after prefetch (worker %d, round %d): %s", (int) worker, round, err.c_str());
                break;
            }
            if (std::memcmp(out.data(), ref.data() + (size_t) round * kTokens * tok, out.size() * sizeof(float)) != 0) {
                CHECK(false, "prefetched rows differ from the mapped reader (worker %d, round %d)", (int) worker, round);
                break;
            }
        }
        done.store(true, std::memory_order_release);
        if (reporter.joinable()) reporter.join();
        // Every prefetched row was asked for exactly once: the gathers reused the prefetches.
        const Report end = parse(t.io_report());
        CHECK(end.ok && end.requests == (unsigned long long) keys.size(),
              "rows requested (worker %d): %llu, want %zu (every gather should reuse its prefetches)", (int) worker,
              end.requests, keys.size());
        CHECK(end.used > 0 && end.used <= end.cap, "row cache (worker %d): %llu/%llu", (int) worker, end.used, end.cap);
        if (worker) CHECK(reports.load() > 0, "the reporter thread never reported");
        t.close();
    }

    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    if (g_fail == fail_before) std::printf("ple io_report while prefetches are in flight, with and without the I/O worker: OK\n");
}

/// #6026 / #5942 / #6013: which `--ple-gguf` files are a table only (kept out of the native dense shard list) and which
/// are a model shard.  Tiny GGUF headers, no payload beyond the table's own rows.
struct FixtureTensor { const char* name; std::vector<uint64_t> shape; uint32_t type; uint64_t bytes; };
std::string write_fixture_gguf(const std::string& path, const char* arch, const std::vector<FixtureTensor>& ts,
                               bool split_keys = false) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return {};
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    const uint64_t n_kv = (arch ? 1 : 0) + (split_keys ? 3 : 0);
    std::string head = "GGUF" + le(3u, 4) + le((uint64_t) ts.size(), 8) + le(n_kv, 8);
    if (arch) head += str("general.architecture") + le(8u, 4) + str(arch);
    if (split_keys) {   // as Unsloth's engram file and a set's own shards carry them (UINT16 = 2, INT32 = 5)
        head += str("split.no") + le(2u, 4) + le(2u, 2);
        head += str("split.count") + le(2u, 4) + le(6u, 2);
        head += str("split.tensors.count") + le(5u, 4) + le(1u, 4);
    }
    uint64_t offset = 0, end = 0;   // tensors 32-byte aligned; the file ends with the last one's bytes (the reader
    for (const FixtureTensor& t : ts) {   //  refuses a table file that is longer than its table)
        head += str(t.name) + le((uint32_t) t.shape.size(), 4);
        for (uint64_t d : t.shape) head += le(d, 8);
        head += le(t.type, 4) + le(offset, 8);
        end = offset + t.bytes;
        offset += (t.bytes + 31) / 32 * 32;
    }
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    const std::string payload((size_t) end, '\0');
    out.write(payload.data(), (std::streamsize) payload.size());
    out.close();
    return out ? path : std::string();
}

void ple_files_are_told_from_model_shards(const std::string& dir) {
    const uint32_t IQ4_NL = 20, Q8_0 = 8, F32 = 0;
    const uint64_t rows = 4;
    const FixtureTensor table{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, rows}, IQ4_NL, rows * k::PLE_ROW_BYTES};
    const FixtureTensor table_q8{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, rows}, Q8_0, rows * k::PLE_ROW_BYTES_Q8_0};
    const FixtureTensor proj{"blk.0.attn_qkv.weight", {32, 32}, F32, 32 * 32 * 4};
    struct Case { const char* what; const char* arch; std::vector<FixtureTensor> ts; bool split; bool table_only; const char* open_error; };
    const std::vector<Case> cases = {
        {"a tools/ple_fp8_pack.py table (architecture strata-ple)", "strata-ple", {table}, false, true, nullptr},
        {"a published PLE GGUF: the model's architecture, the one table tensor", "qwen35moe", {table}, false, true, nullptr},
        {"an Unsloth engram table: no architecture, split keys, the one Q8_0 table tensor", nullptr, {table_q8}, true, true, nullptr},
        {"a model shard that also holds the table", "qwen35moe", {table, proj}, false, false, nullptr},
        {"a model shard without the table", "qwen35moe", {proj}, false, false, nullptr},
        {"one tensor of another name", nullptr, {proj}, false, false, nullptr},
        {"the table tensor with three dimensions (table only; refused by the reader)", nullptr,
         {{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, 2, 2}, IQ4_NL, rows * k::PLE_ROW_BYTES}}, false, true,
         "unexpected shape"},
        {"the table tensor as F32 (table only; refused by the reader)", nullptr,
         {{"per_layer_token_embd.weight", {(uint64_t) k::PLE_HEAD_DIM, rows}, F32, rows * k::PLE_HEAD_DIM * 4}}, false, true,
         "is F32, not"},
    };
    int n = 0;
    for (const Case& c : cases) {
        const std::string path = write_fixture_gguf(dir + "/ple_kind_" + std::to_string(n++) + ".gguf", c.arch, c.ts, c.split);
        CHECK(!path.empty(), "%s: not written", c.what);
        if (path.empty()) continue;
        bool table_only = false;
        try {
            strata::GgufFile g(path);
            table_only = k::ple_gguf_table_only(g);
        } catch (const std::exception& e) {
            CHECK(false, "%s: the GGUF does not parse: %s", c.what, e.what());
        }
        CHECK(table_only == c.table_only, "%s: classified as %s", c.what, table_only ? "a table only" : "a model shard");
        if (c.table_only) {   // a table-only file goes to PleTable::open: a good one opens, a bad one says why
            k::PleTable t;
            std::string err;
            k::PleIoOptions io;
            io.mode = k::PleIo::Mmap;   // (a 4-row file; the reader's checks are the same in both modes)
            const bool opened = t.open(path, err, io);
            if (c.open_error == nullptr) CHECK(opened, "%s: the table does not open: %s", c.what, err.c_str());
            else CHECK(!opened && err.find(c.open_error) != std::string::npos, "%s: open said \"%s\"", c.what, err.c_str());
        }
        std::filesystem::remove(path);
    }
    std::printf("ple_gguf_table_only: %zu files checked\n", cases.size());
}

void ram_decode_batch_matches_mmap(const std::string& dir) {
    const int fail_before = g_fail;
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rows = 1024;
    const std::string path = write_format_table(dir, *fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write ram_decode_batch table"); return; }
    k::PleTable mapped, ram;
    std::string err;
    k::PleIoOptions mio, rio;
    mio.mode = k::PleIo::Mmap;
    rio.mode = k::PleIo::Mmap;
    rio.lock = true;
    const bool ok_m = mapped.open(path, err, mio);
    CHECK(ok_m, "mapped open: %s", err.c_str());
    const bool ok_r = ram.open(path, err, rio);
    CHECK(ok_r, "ram open: %s", err.c_str());
    if (ok_m && ok_r) {
#if !defined(_WIN32)
        struct rlimit rl {};
        const uint64_t need = (uint64_t) rows * fmt->row_bytes;
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 &&
            (rl.rlim_max == RLIM_INFINITY || (uint64_t) rl.rlim_max >= need + 2ull * 65536ull)) {
            CHECK(ram.locked(), "ram table (%llu B) not locked despite RLIMIT_MEMLOCK (cur=%llu, max=%llu)",
                  (unsigned long long) need, (unsigned long long) rl.rlim_cur, (unsigned long long) rl.rlim_max);
        }
#endif
        const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
        std::mt19937 rng(42);
        for (size_t nt : {(size_t) 0, (size_t) 1, (size_t) 5, (size_t) 16, (size_t) 128, (size_t) 256}) {
            std::vector<uint32_t> req(nt * k::PLE_N_HEADS);
            for (size_t i = 0; i < req.size(); ++i)
                req[i] = (i % 11 == 0) ? (rows + (uint32_t) (i % 5)) : (uint32_t) (rng() % rows);
            std::vector<float> a(nt * tok, -1.0f), b(nt * tok, -2.0f);
            CHECK(mapped.gather_batch(req.data(), nt, a.data(), err), "mapped gather_batch(%zu): %s", nt, err.c_str());
            CHECK(ram.gather_batch(req.data(), nt, b.data(), err), "ram gather_batch(%zu): %s", nt, err.c_str());
            CHECK(a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
                  "ram gather_batch(%zu) differs from mmap", nt);
            CHECK(ram.bytes_read() == mapped.bytes_read(),
                  "ram bytes_read (%llu) != mapped (%llu) at nt=%zu",
                  (unsigned long long) ram.bytes_read(), (unsigned long long) mapped.bytes_read(), nt);
        }
        if (g_fail == fail_before)
            std::printf("ple ram decode batch vs mmap (locked=%d, up to nt=256 / 4096 rows): OK\n", (int) ram.locked());
    }
    ram.close();
    mapped.close();
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
}

void rdna23_direct_dedup_and_parallel_matches_mmap(const std::string& dir) {
    if (!strata::core::rdna23_cpu_active()) return;
    const int fail_before = g_fail;
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rows = 2048;
    const std::string path = write_format_table(dir, *fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write rdna23 dedup table"); return; }

    k::PleTable mapped;
    std::string err;
    k::PleIoOptions mio;
    mio.mode = k::PleIo::Mmap;
    if (!mapped.open(path, err, mio)) { CHECK(false, "rdna23 mapped open: %s", err.c_str()); return; }

    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    std::mt19937 rng(7331);
    for (bool worker : {false, true}) {
        k::PleTable direct;
        k::PleIoOptions dio;
        dio.mode = k::PleIo::Direct;
        dio.cache_rows = 0;
        dio.max_inflight = 16;
        dio.io_thread = worker;
        dio.keepalive_ms = 0;
        if (!direct.open(path, err, dio)) {
            CHECK(false, "rdna23 direct open (worker=%d): %s", (int) worker, err.c_str());
            continue;
        }
        // nt=40 -> n=640 (>= 512, serial dedup decode); nt=140 -> n=2240 (>= 2048, parallel dedup decode)
        for (size_t nt : {(size_t) 40, (size_t) 140}) {
            const size_t n = nt * k::PLE_N_HEADS;
            std::vector<uint32_t> req(n);
            std::set<uint32_t> uniq;
            for (size_t i = 0; i < n; ++i) {
                uint32_t r;
                if (i % 19 == 0) r = 0xFFFFFFFFu;                       // sentinel (repeated, including i == 0)
                else if (i % 23 == 0) r = rows + (uint32_t) (i % 5);    // out-of-range (repeated)
                else r = (uint32_t) (rng() % 64u) * 29u;                // heavy duplicates across valid rows
                req[i] = r;
                uniq.insert(r);
            }
            CHECK(uniq.size() < n, "rdna23 test batch should contain duplicates");
            std::vector<float> ref(nt * tok, -1.0f), got(nt * tok, -2.0f);
            CHECK(mapped.gather_batch(req.data(), nt, ref.data(), err), "rdna23 mapped gather_batch(%zu): %s", nt, err.c_str());
            const uint64_t bytes_before = direct.bytes_read();
            CHECK(direct.gather_batch(req.data(), nt, got.data(), err), "rdna23 direct gather_batch(%zu, worker=%d): %s",
                  nt, (int) worker, err.c_str());
            const uint64_t delta_bytes = direct.bytes_read() - bytes_before;
            const uint64_t want_bytes = (uint64_t) uniq.size() * fmt->row_bytes;
            CHECK(delta_bytes == want_bytes,
                  "rdna23 direct bytes_read delta (%llu) != unique_rows (%zu) * %u (%llu) at nt=%zu (worker=%d)",
                  (unsigned long long) delta_bytes, uniq.size(), fmt->row_bytes,
                  (unsigned long long) want_bytes, nt, (int) worker);
            size_t bad = 0;
            for (size_t i = 0; i < n; ++i) {
                const float* rrow = ref.data() + i * k::PLE_HEAD_DIM;
                const float* grow = got.data() + i * k::PLE_HEAD_DIM;
                if (req[i] < rows) {
                    if (std::memcmp(rrow, grow, (size_t) k::PLE_HEAD_DIM * sizeof(float)) != 0) ++bad;
                } else {
                    for (int d = 0; d < k::PLE_HEAD_DIM; ++d) {
                        if (rrow[d] != 0.0f || grow[d] != 0.0f) { ++bad; break; }
                    }
                }
            }
            CHECK(bad == 0, "rdna23 direct gather_batch(%zu, worker=%d) differs from mmap in %zu rows", nt, (int) worker, bad);
        }
        direct.close();
    }
    mapped.close();
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    if (g_fail == fail_before)
        std::printf("ple rdna23 direct dedup (n=640) and parallel decode (n=2240) vs mmap: OK\n");
}

void priority_and_cancel_tests(const std::string& dir) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rb = fmt->row_bytes;
    const uint32_t rows = 16384;
    // 1. PleReader::cancel removes queued jobs, never writes u.dst after cancel() returns, and populates RowCache.
    {
        const std::string raw_path = dir + "/ple_cancel_raw.bin";
        if (!make_table(raw_path, rows, rb)) { CHECK(false, "cannot write cancel raw table"); return; }
        for (bool thr : {false, true}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(raw_path, HEADER, rows, 1, 4096, err, thr, rb), "cancel open (thr=%d): %s", (int) thr, err.c_str());
            // Hold every completion until the test lets it go (a delay no run reaches), so t1's first page is still in
            // flight when cancel() runs whatever the scheduler does; dropped to 0 below to release it.
            rd.set_injected_delay_us(600e6);
            // 8 rows spaced 100 rows apart (~9000 B > 4096 B) -> 8 distinct pages.
            std::vector<uint32_t> p_rows;
            for (uint32_t i = 0; i < 8; ++i) p_rows.push_back(i * 100u + 1u);
            std::vector<uint8_t> p_buf(p_rows.size() * rb, 0xA5);
            const auto t1 = rd.issue(p_rows.data(), p_rows.size(), p_buf.data(), ng::PleReader::Priority::Prefetch);
            // max_inflight = 1: exactly one page of t1 goes out (caller-thread: inside issue; worker: once it wakes)
            // and it cannot complete while the delay holds it, so the other 7 are still queued when cancel() runs.
            const double wait_t0 = now_us();
            while (rd.snapshot().reads < 1 && now_us() - wait_t0 < 20e6) std::this_thread::yield();
            CHECK(rd.snapshot().reads == 1, "t1's first page was not submitted (thr=%d)", (int) thr);
            rd.cancel(t1);
            // Caller immediately reuses/overwrites buffer after cancel() returns.
            std::fill(p_buf.begin(), p_buf.end(), (uint8_t) 0x5A);
            // Second cancel is a safe no-op; collect on cancelled ticket must fail.
            rd.cancel(t1);
            std::string cerr;
            CHECK(!rd.collect(t1, cerr), "collect on cancelled ticket succeeded (thr=%d)", (int) thr);
            rd.set_injected_delay_us(0.0);         // release t1's in-flight page
            // Issue and collect an Urgent ticket on a 9th distinct page; with max_inflight=1,
            // this forces any in-flight job of t1 to complete before t2 finishes.
            const uint32_t u_row = 1200u;
            std::vector<uint8_t> u_buf(rb, 0xCC);
            const auto t2 = rd.issue(&u_row, 1, u_buf.data(), ng::PleReader::Priority::Urgent);
            CHECK(rd.collect(t2, err), "urgent collect after cancel (thr=%d): %s", (int) thr, err.c_str());
            std::vector<uint8_t> want(rb);
            expected_row(u_row, rb, want.data());
            CHECK(std::memcmp(u_buf.data(), want.data(), rb) == 0, "urgent row after cancel differs (thr=%d)", (int) thr);
            bool untouched = true;
            for (uint8_t b : p_buf) if (b != 0x5A) { untouched = false; break; }
            CHECK(untouched, "cancelled ticket wrote to caller buffer after cancel() returned (thr=%d)", (int) thr);
            const ng::ReaderStats st = rd.snapshot();
            // 1 in-flight job of t1 + 1 job of t2; the remaining 7 queued jobs of t1 were dropped.
            CHECK(st.reads == 2, "cancel did not drop queued jobs (thr=%d): reads=%llu", (int) thr, (unsigned long long) st.reads);
            // t1's first page was in flight when cancelled: its completion must have populated RowCache.
            {
                const uint64_t reads_before = st.reads;
                const uint64_t hits_before = st.cache_hits;
                std::vector<uint8_t> c_buf(rb, 0xEE);
                const auto t3 = rd.issue(&p_rows[0], 1, c_buf.data(), ng::PleReader::Priority::Urgent);
                CHECK(rd.collect(t3, err), "cache-check collect (thr=%d): %s", (int) thr, err.c_str());
                expected_row(p_rows[0], rb, want.data());
                CHECK(std::memcmp(c_buf.data(), want.data(), rb) == 0, "cached row from cancelled in-flight differs (thr=%d)", (int) thr);
                const ng::ReaderStats st2 = rd.snapshot();
                CHECK(st2.reads == reads_before && st2.cache_hits == hits_before + 1,
                      "in-flight cancelled job did not populate RowCache (thr=%d): reads %llu->%llu, hits %llu->%llu",
                      (int) thr, (unsigned long long) reads_before, (unsigned long long) st2.reads,
                      (unsigned long long) hits_before, (unsigned long long) st2.cache_hits);
            }
            rd.close();
        }
        // 2. Urgent ticket completes ahead of queued Prefetch jobs under fault-injected delay.
        {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(raw_path, HEADER, rows, 1, 0, err, true, rb), "prio open: %s", err.c_str());
            rd.set_injected_delay_us(2500.0);
            std::vector<uint32_t> p_rows;
            for (uint32_t i = 0; i < 12; ++i) p_rows.push_back(i * 100u + 10u);
            std::vector<uint8_t> p_buf(p_rows.size() * rb, 0xCC);
            const uint32_t u_row = 5000u;
            std::vector<uint8_t> u_buf(rb, 0xCC);
            const auto tp = rd.issue(p_rows.data(), p_rows.size(), p_buf.data(), ng::PleReader::Priority::Prefetch);
            const double t0 = now_us();
            const auto tu = rd.issue(&u_row, 1, u_buf.data(), ng::PleReader::Priority::Urgent);
            CHECK(rd.collect(tu, err), "prio urgent collect: %s", err.c_str());
            const double dt_urgent = now_us() - t0;
            CHECK(rd.collect(tp, err), "prio prefetch collect: %s", err.c_str());
            const double dt_total = now_us() - t0;
            CHECK(dt_urgent < dt_total * 0.5,
                  "Urgent ticket did not jump ahead of queued Prefetch jobs (urgent %.0f us vs total %.0f us)",
                  dt_urgent, dt_total);
            std::vector<uint8_t> want(rb);
            expected_row(u_row, rb, want.data());
            CHECK(std::memcmp(u_buf.data(), want.data(), rb) == 0, "prio urgent row differs");
            for (size_t i = 0; i < p_rows.size(); ++i) {
                expected_row(p_rows[i], rb, want.data());
                CHECK(std::memcmp(&p_buf[i * rb], want.data(), rb) == 0, "prio prefetch row %zu differs", i);
            }
            rd.close();
        }
        std::error_code ec;
        std::filesystem::remove(raw_path, ec);
    }
    // 3. PleTable::gather_batch cancels discarded drafts (does not block on them) and Mmap prefetch_rows/issue/gather work.
    {
        const std::string path = write_format_table(dir, *fmt, rows);
        if (path.empty()) { CHECK(false, "cannot write table for draft-cancel/mmap tests"); return; }
        const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
        auto tok_rows = [](uint32_t tok_id) {
            std::vector<uint32_t> r(k::PLE_N_HEADS);
            // Space each head across distinct pages (100 rows apart = 9000 B > 4096 B).
            for (int h = 0; h < k::PLE_N_HEADS; ++h) r[(size_t) h] = tok_id * 1600u + (uint32_t) h * 100u + 3u;
            return r;
        };
        k::PleTable mapped, direct;
        std::string err;
        k::PleIoOptions mio, dio;
        mio.mode = k::PleIo::Mmap;
        dio.mode = k::PleIo::Direct;
        dio.max_inflight = 1;
        dio.cache_rows = 0;
        dio.io_thread = true;
        CHECK(mapped.open(path, err, mio), "mapped open: %s", err.c_str());
        CHECK(direct.open(path, err, dio), "direct open: %s", err.c_str());
        if (g_fail == 0) {
            direct.set_injected_delay_us(1000.0);
            // Prefetch anchor (0) + 6 discarded drafts (1..6) = 7 * 16 = 112 distinct pages.
            for (uint32_t d = 0; d < 7; ++d) {
                const auto r = tok_rows(d);
                direct.prefetch_rows(r.data());
            }
            // Suffix override wants anchor (0) + new token (7); drafts 1..6 are discarded and must be cancelled.
            std::vector<uint32_t> want_rows;
            const auto r0 = tok_rows(0), r7 = tok_rows(7);
            want_rows.insert(want_rows.end(), r0.begin(), r0.end());
            want_rows.insert(want_rows.end(), r7.begin(), r7.end());
            std::vector<float> got(2 * tok, -1.0f), ref(2 * tok, -2.0f);
            CHECK(direct.gather_batch(want_rows.data(), 2, got.data(), err), "draft-cancel gather_batch: %s", err.c_str());
            CHECK(mapped.gather_batch(want_rows.data(), 2, ref.data(), err), "draft-cancel ref gather_batch: %s", err.c_str());
            CHECK(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0, "draft-cancel gather_batch bytes differ");
            unsigned long long ssd_reads = 0;
            const std::string rep = direct.io_report();
            const size_t pos = rep.find("hits, ");
            if (pos != std::string::npos) std::sscanf(rep.c_str() + pos, "hits, %llu SSD reads", &ssd_reads);
            // Anchor (16) + miss (16) = 32 reads; all 6 discarded drafts (96 reads) must have been cancelled before submission.
            CHECK(ssd_reads > 0 && ssd_reads <= 40,
                  "discarded drafts were not cancelled before submission: %llu SSD reads (%s)", ssd_reads, rep.c_str());
        }
        // 3b. n_tokens == 0 with pending prefetches cancels them cleanly and resets n_prefetch.
        if (g_fail == 0) {
            direct.set_injected_delay_us(0.0);
            const auto r1 = tok_rows(1), r2 = tok_rows(2);
            direct.prefetch_rows(r1.data());
            direct.prefetch_rows(r2.data());
            CHECK(direct.gather_batch(nullptr, 0, nullptr, err), "zero-token gather_batch with pending prefetches: %s", err.c_str());
            // Subsequent gather_batch must still return exact bytes.
            std::vector<float> got(tok, -1.0f), ref(tok, -2.0f);
            CHECK(direct.gather_batch(r1.data(), 1, got.data(), err), "post-zero-token gather_batch: %s", err.c_str());
            CHECK(mapped.gather_batch(r1.data(), 1, ref.data(), err), "post-zero-token ref gather_batch: %s", err.c_str());
            CHECK(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0, "post-zero-token gather_batch bytes differ");
        }
        // 3c. Duplicate hit tokens sharing one prefetch slot (both all-hit and partial-hit with a miss).
        if (g_fail == 0) {
            const auto ra = tok_rows(3), rb_tok = tok_rows(4);
            // All-hit duplicate: prefetch A once, gather [A, A].
            direct.prefetch_rows(ra.data());
            std::vector<uint32_t> dup_hit;
            dup_hit.insert(dup_hit.end(), ra.begin(), ra.end());
            dup_hit.insert(dup_hit.end(), ra.begin(), ra.end());
            std::vector<float> got2(2 * tok, -1.0f), ref2(2 * tok, -2.0f);
            CHECK(direct.gather_batch(dup_hit.data(), 2, got2.data(), err), "dup all-hit gather_batch: %s", err.c_str());
            CHECK(mapped.gather_batch(dup_hit.data(), 2, ref2.data(), err), "dup all-hit ref gather_batch: %s", err.c_str());
            CHECK(std::memcmp(got2.data(), ref2.data(), ref2.size() * sizeof(float)) == 0, "dup all-hit gather_batch bytes differ");

            // Partial-hit duplicate: prefetch A once, gather [A, A, B].
            direct.prefetch_rows(ra.data());
            std::vector<uint32_t> dup_partial = dup_hit;
            dup_partial.insert(dup_partial.end(), rb_tok.begin(), rb_tok.end());
            std::vector<float> got3(3 * tok, -1.0f), ref3(3 * tok, -2.0f);
            CHECK(direct.gather_batch(dup_partial.data(), 3, got3.data(), err), "dup partial-hit gather_batch: %s", err.c_str());
            CHECK(mapped.gather_batch(dup_partial.data(), 3, ref3.data(), err), "dup partial-hit ref gather_batch: %s", err.c_str());
            CHECK(std::memcmp(got3.data(), ref3.data(), ref3.size() * sizeof(float)) == 0, "dup partial-hit gather_batch bytes differ");
        }
        // 3d. Collect failure on a matched prefetch slot while miss_ticket is in flight must drain miss_ticket and close cleanly.
        if (g_fail == 0) {
            const std::string trunc_path = dir + "/ple_trunc_fail.gguf";
            std::error_code cp_ec;
            std::filesystem::copy_file(path, trunc_path, std::filesystem::copy_options::overwrite_existing, cp_ec);
            CHECK(!cp_ec, "cannot copy table for collect-failure test: %s", cp_ec.message().c_str());
            if (!cp_ec) {
                k::PleTable fail_tbl;
                k::PleIoOptions fio;
                fio.mode = k::PleIo::Direct;
                fio.max_inflight = 4;
                fio.cache_rows = 0;
                fio.io_thread = true;
                std::string ferr;
                CHECK(fail_tbl.open(trunc_path, ferr, fio), "collect-fail open: %s", ferr.c_str());
                if (fail_tbl.is_open()) {
                    std::error_code tr_ec;
                    std::filesystem::resize_file(trunc_path, 4096, tr_ec);
                    if (!tr_ec) {
                        const auto r_hit = tok_rows(5), r_miss = tok_rows(6);
                        fail_tbl.prefetch_rows(r_hit.data());
                        std::vector<uint32_t> batch_rows;
                        batch_rows.insert(batch_rows.end(), r_hit.begin(), r_hit.end());
                        batch_rows.insert(batch_rows.end(), r_miss.begin(), r_miss.end());
                        std::vector<float> out_fail(2 * tok, -1.0f);
                        ferr.clear();
                        CHECK(!fail_tbl.gather_batch(batch_rows.data(), 2, out_fail.data(), ferr),
                              "collect-fail gather_batch unexpectedly succeeded");
                        CHECK(!ferr.empty(), "collect-fail gather_batch returned empty error");
                    }
                    fail_tbl.close();
                }
                std::error_code rm_ec;
                std::filesystem::remove(trunc_path, rm_ec);
            }
        }
        // Mmap and Direct I/O prefetch_rows / issue / gather with g_ple_prefetch enabled and disabled, including out-of-range rows.
        if (g_fail == 0) {
            std::vector<uint32_t> r_mix = tok_rows(0);
            r_mix[3] = rows + 5;   // out of range
            std::vector<float> ref_tok(tok, 0.0f);
            mapped.gather(r_mix.data(), ref_tok.data());
            for (bool pf : {true, false}) {
                k::ple_prefetch_enable(pf);
                mapped.prefetch_rows(r_mix.data());
                std::vector<float> g1(tok, -1.0f), g2(tok, -2.0f);
                mapped.gather(r_mix.data(), g1.data());
                CHECK(mapped.issue(r_mix.data()), "mmap issue (pf=%d)", (int) pf);
                CHECK(mapped.collect(g2.data(), err), "mmap collect (pf=%d): %s", (int) pf, err.c_str());
                CHECK(std::memcmp(g1.data(), ref_tok.data(), tok * sizeof(float)) == 0, "mmap gather mismatch (pf=%d)", (int) pf);
                CHECK(std::memcmp(g2.data(), ref_tok.data(), tok * sizeof(float)) == 0, "mmap issue/collect mismatch (pf=%d)", (int) pf);
            }
            // Direct I/O mode must suppress asynchronous prefetch_rows() when ple_prefetch_enable(false) is active.
            const auto direct_rows = [](const k::PleTable& t) {
                unsigned long long n = 0;
                const std::string s = t.io_report();
                return std::sscanf(s.c_str(), "ple io: %llu rows", &n) == 1 ? (uint64_t) n : ~0ull;
            };
            const auto r_dir = tok_rows(8);
            const uint64_t rows_before = direct_rows(direct);
            CHECK(rows_before != ~0ull, "direct io_report row counter parse failed: %s", direct.io_report().c_str());
            k::ple_prefetch_enable(false);
            direct.prefetch_rows(r_dir.data());
            const uint64_t rows_after_pf = direct_rows(direct);
            CHECK(rows_after_pf == rows_before,
                  "direct prefetch_rows queued reads while disabled: before=%llu after=%llu (%s)",
                  (unsigned long long) rows_before, (unsigned long long) rows_after_pf, direct.io_report().c_str());
            std::vector<float> got_dir(tok, -1.0f), ref_dir(tok, -2.0f);
            CHECK(direct.gather_batch(r_dir.data(), 1, got_dir.data(), err), "direct gather_batch with prefetch disabled: %s", err.c_str());
            CHECK(mapped.gather_batch(r_dir.data(), 1, ref_dir.data(), err), "mapped ref gather_batch with prefetch disabled: %s", err.c_str());
            CHECK(std::memcmp(got_dir.data(), ref_dir.data(), ref_dir.size() * sizeof(float)) == 0,
                  "direct gather_batch bytes differ with prefetch disabled");
            k::ple_prefetch_enable(true);
        }
        direct.close();
        mapped.close();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    if (g_fail == 0) std::printf("ple priority queue, ticket cancellation, draft cancel, and mmap prefetch: OK\n");
}

// #29 review: a cancelled ticket whose read was already in flight, under fault injection, in caller-thread mode. Its
// completion is reaped by the next `collect` and parked in `delayed` (the delay has not run out), the collected ticket
// returns, and `close` then waited in the OS for a completion it had already taken: for ever. Reader level and the
// reviewer's PleTable sequence (8 slots, no cache, 150 ms delay, prefetch A, 50 ms, prefetch B, gather A, close), each in
// both I/O modes, under a watchdog. The 50 ms gap only decides whether B is still parked when A finishes (it is, unless the
// machine stalls longer than the delay); the check cannot fail spuriously, only miss the case.
void cancelled_inflight_then_close_does_not_hang(const std::string& dir) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rb = fmt->row_bytes;
    const uint32_t rows = 16384;
    // A token's 16 rows side by side (1,440 B: one or two pages), so A and B together fit in 8 slots and B goes out at once.
    auto tok = [](uint32_t first) {
        std::vector<uint32_t> r(k::PLE_N_HEADS);
        for (int h = 0; h < k::PLE_N_HEADS; ++h) r[(size_t) h] = first + (uint32_t) h;
        return r;
    };
    const std::vector<uint32_t> a_rows = tok(0), b_rows = tok(8000);
    auto spin_ms = [](double ms) {
        const double t0 = now_us();
        while (now_us() - t0 < ms * 1000.0) std::this_thread::yield();
    };
    auto watchdog = [](std::future<void>& f, const char* what) {
        if (f.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
            std::fprintf(stderr, "FAIL: %s did not return within 30 s (close waits for a completion it already took)\n", what);
            std::_Exit(3);   // the reader's destructor would wait for the same thing
        }
        f.get();
    };
    {
        const std::string raw_path = dir + "/ple_cancel_close_raw.bin";
        if (!make_table(raw_path, rows, rb)) { CHECK(false, "cannot write cancel-close raw table"); return; }
        for (bool thr : {false, true}) {
            auto go = std::async(std::launch::async, [&] {
                ng::PleReader rd;
                std::string err;
                CHECK(rd.open(raw_path, HEADER, rows, 8, 0, err, thr, rb), "cancel-close open (thr=%d): %s", (int) thr, err.c_str());
                if (!rd.is_open()) return;
                rd.set_injected_delay_us(150e3);
                std::vector<uint8_t> a_buf(a_rows.size() * rb, 0xCC), b_buf(b_rows.size() * rb, 0xCC);
                const auto ta = rd.issue(a_rows.data(), a_rows.size(), a_buf.data(), ng::PleReader::Priority::Prefetch);
                spin_ms(50.0);
                const auto tb = rd.issue(b_rows.data(), b_rows.size(), b_buf.data(), ng::PleReader::Priority::Prefetch);
                rd.cancel(tb);
                CHECK(rd.collect(ta, err), "cancel-close collect A (thr=%d): %s", (int) thr, err.c_str());
                std::vector<uint8_t> want(rb);
                for (size_t i = 0; i < a_rows.size(); ++i) {
                    expected_row(a_rows[i], rb, want.data());
                    CHECK(std::memcmp(&a_buf[i * rb], want.data(), rb) == 0, "cancel-close row %zu of A differs (thr=%d)", i, (int) thr);
                }
                rd.close();
            });
            watchdog(go, thr ? "PleReader::close after a cancelled in-flight ticket (I/O worker)"
                             : "PleReader::close after a cancelled in-flight ticket (caller thread)");
        }
        std::error_code ec;
        std::filesystem::remove(raw_path, ec);
    }
    {
        const std::string path = write_format_table(dir, *fmt, rows);
        if (path.empty()) { CHECK(false, "cannot write table for the cancel-close test"); return; }
        const size_t tok_floats = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
        k::PleTable mapped;
        std::string err;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        CHECK(mapped.open(path, err, mio), "cancel-close mapped open: %s", err.c_str());
        std::vector<float> ref(tok_floats, -2.0f);
        if (mapped.is_open()) CHECK(mapped.gather_batch(a_rows.data(), 1, ref.data(), err), "cancel-close ref gather: %s", err.c_str());
        for (bool thr : {false, true}) {
            auto go = std::async(std::launch::async, [&] {
                k::PleTable direct;
                std::string e;
                k::PleIoOptions dio;
                dio.mode = k::PleIo::Direct;
                dio.max_inflight = 8;
                dio.cache_rows = 0;
                dio.io_thread = thr;
                CHECK(direct.open(path, e, dio), "cancel-close direct open (thr=%d): %s", (int) thr, e.c_str());
                if (!direct.is_open()) return;
                direct.set_injected_delay_us(150e3);
                direct.prefetch_rows(a_rows.data());
                spin_ms(50.0);
                direct.prefetch_rows(b_rows.data());
                std::vector<float> got(tok_floats, -1.0f);
                CHECK(direct.gather_batch(a_rows.data(), 1, got.data(), e), "cancel-close gather A (thr=%d): %s", (int) thr, e.c_str());
                CHECK(std::memcmp(got.data(), ref.data(), tok_floats * sizeof(float)) == 0, "cancel-close gather A differs (thr=%d)", (int) thr);
                direct.close();
            });
            watchdog(go, thr ? "PleTable::close after gather_batch cancelled a prefetch (I/O worker)"
                             : "PleTable::close after gather_batch cancelled a prefetch (caller thread)");
        }
        mapped.close();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    if (g_fail == 0) std::printf("ple close after a cancelled in-flight ticket (both I/O modes, reader and table): OK\n");
}

// Regression test for batched pump() at completion boundaries and unlocked preparation of large issues (n > 64):
// 1) Queue saturation (n > max_inflight) in both threaded and caller-thread modes, with and without row cache,
//    verifying bit-identical output and ReaderStats counters.
// 2) Batched delayed-completion release under queue saturation via set_injected_delay_us.
// 3) Concurrent large/small issue(), cancel(), and set_injected_delay_us() in threaded mode.
// 4) Worker I/O error propagation during large issues without hanging.
void saturated_batch_and_unlocked_issue_tests(const std::string& dir, bool fast = false) {
    const uint32_t rb = ng::ROW_BYTES;
    const uint32_t N = fast ? 16384u : 32768u;
    const std::string path = dir + "/ple_saturated_unlocked.bin";
    if (!make_table(path, N, rb)) { CHECK(false, "cannot write saturated-batch table"); return; }

    // 1. Saturated batches (n > max_inflight and n > 64) in both threaded and caller-thread modes.
    for (bool thr : {false, true}) {
        for (uint64_t cache : {0ull, 4096ull}) {
            ng::PleReader rd;
            std::string err;
            const uint32_t max_inflight = 16;
            CHECK(rd.open(path, HEADER, N, max_inflight, cache, err, thr, rb),
                  "saturated open (thr=%d cache=%llu): %s", (int) thr, (unsigned long long) cache, err.c_str());
            if (!rd.is_open()) continue;

            const uint64_t page = rd.page_bytes();
            const size_t n_rows = fast ? 256u : 512u;
            std::vector<uint32_t> rows;
            rows.reserve(n_rows);
            // Mix distinct pages, shared-page duplicates, straddling rows, and out-of-range rows.
            for (size_t i = 0; i < n_rows; ++i) {
                if (i % 17 == 0) {
                    rows.push_back(N + (uint32_t) i);                 // out of range -> zero-filled unlocked
                } else if (i % 5 == 0) {
                    rows.push_back((uint32_t) ((i / 5) * 46u) % N);   // distinct pages
                } else if (i % 5 == 1) {
                    rows.push_back((uint32_t) ((i / 5) * 46u + 1u) % N); // same page as previous -> dedup
                } else {
                    rows.push_back((uint32_t) ((i * 53u) % N));
                }
            }

            std::set<uint64_t> distinct_pages;
            size_t in_range = 0;
            for (uint32_t r : rows) {
                if (r < N) {
                    ++in_range;
                    distinct_pages.insert((HEADER + (uint64_t) r * rb) / page * page);
                }
            }

            for (int pass = 0; pass < 2; ++pass) {
                const ng::ReaderStats before = rd.snapshot();
                CHECK(check_rows(rd, rows, N, rb, thr ? "saturated threaded" : "saturated sync"),
                      "saturated check_rows failed (thr=%d cache=%llu pass=%d)",
                      (int) thr, (unsigned long long) cache, pass);
                const ng::ReaderStats after = rd.snapshot();
                CHECK(after.requests - before.requests == rows.size(),
                      "saturated requests mismatch (thr=%d cache=%llu pass=%d): %llu vs %zu",
                      (int) thr, (unsigned long long) cache, pass,
                      (unsigned long long) (after.requests - before.requests), rows.size());
                if (cache == 0) {
                    CHECK(after.cache_hits == before.cache_hits,
                          "saturated unexpected cache hits with cache=0");
                    CHECK(after.dedup_rows - before.dedup_rows == in_range - distinct_pages.size(),
                          "saturated dedup_rows mismatch (thr=%d pass=%d): %llu vs %zu",
                          (int) thr, pass, (unsigned long long) (after.dedup_rows - before.dedup_rows),
                          in_range - distinct_pages.size());
                    CHECK(after.reads - before.reads == distinct_pages.size(),
                          "saturated reads mismatch (thr=%d pass=%d): %llu vs %zu",
                          (int) thr, pass, (unsigned long long) (after.reads - before.reads),
                          distinct_pages.size());
                } else if (pass == 1) {
                    CHECK(after.cache_hits > before.cache_hits,
                          "saturated second pass with cache>0 had no cache hits (thr=%d)", (int) thr);
                }
            }
            rd.close();
        }
    }

    // 2. Batched delayed-completion release under queue saturation.
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb),
              "saturated delay open (thr=%d): %s", (int) thr, err.c_str());
        if (!rd.is_open()) continue;
        rd.set_injected_delay_us(2000.0);
        const size_t n_rows = 128;
        std::vector<uint32_t> rows(n_rows);
        for (size_t i = 0; i < n_rows; ++i) rows[i] = (uint32_t) ((i * 46u) % N);
        const ng::ReaderStats before = rd.snapshot();
        CHECK(check_rows(rd, rows, N, rb, thr ? "saturated delay threaded" : "saturated delay sync"),
              "saturated delay check_rows failed (thr=%d)", (int) thr);
        const ng::ReaderStats after = rd.snapshot();
        CHECK(after.requests - before.requests == n_rows,
              "saturated delay requests mismatch (thr=%d)", (int) thr);
        CHECK(after.late_injected > before.late_injected,
              "saturated delay had no late_injected (thr=%d)", (int) thr);
        rd.close();
    }

    // 3. Concurrent large/small issue(), cancel(), and set_injected_delay_us() in threaded mode.
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 2048, err, true, rb), "concurrent saturated open: %s", err.c_str());
        if (rd.is_open()) {
            rd.set_injected_delay_us(1000.0);
            const int iters = fast ? 6 : 16;
            std::atomic<int> thread_failures{0};
            std::atomic<uint64_t> expected_requests{0};

            auto verify_buf = [&](const std::vector<uint32_t>& rows, const std::vector<uint8_t>& out) -> bool {
                std::vector<uint8_t> want(rb);
                for (size_t i = 0; i < rows.size(); ++i) {
                    if (rows[i] >= N) std::memset(want.data(), 0, rb);
                    else expected_row(rows[i], rb, want.data());
                    if (std::memcmp(want.data(), &out[i * rb], rb) != 0) return false;
                }
                return true;
            };

            std::vector<std::thread> threads;
            // Two threads issuing large batches (n > 64) with mixed priority, duplicates, and out-of-range rows.
            for (int tid = 0; tid < 2; ++tid) {
                threads.emplace_back([&, tid] {
                    std::mt19937 rng((uint32_t) (101 + tid));
                    const size_t batch_n = 160;
                    std::vector<uint32_t> rows(batch_n);
                    std::vector<uint8_t> out(batch_n * rb);
                    for (int it = 0; it < iters; ++it) {
                        for (size_t i = 0; i < batch_n; ++i) {
                            rows[i] = (i % 19 == 0) ? (N + (uint32_t) i) : (rng() % N);
                        }
                        const auto prio = ((it + tid) % 2 == 0) ? ng::PleReader::Priority::Urgent
                                                                : ng::PleReader::Priority::Prefetch;
                        const auto tk = rd.issue(rows.data(), rows.size(), out.data(), prio);
                        expected_requests.fetch_add(batch_n, std::memory_order_relaxed);
                        std::string e;
                        if (!rd.collect(tk, e) || !verify_buf(rows, out)) {
                            thread_failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                });
            }
            // One thread issuing large prefetch batches and cancelling half of them.
            threads.emplace_back([&] {
                std::mt19937 rng(303);
                const size_t batch_n = 128;
                std::vector<uint32_t> rows(batch_n);
                std::vector<uint8_t> out(batch_n * rb);
                for (int it = 0; it < iters; ++it) {
                    for (size_t i = 0; i < batch_n; ++i) rows[i] = rng() % N;
                    const auto tk = rd.issue(rows.data(), rows.size(), out.data(), ng::PleReader::Priority::Prefetch);
                    expected_requests.fetch_add(batch_n, std::memory_order_relaxed);
                    if (it % 2 == 0) {
                        rd.cancel(tk);
                    } else {
                        std::string e;
                        if (!rd.collect(tk, e) || !verify_buf(rows, out)) {
                            thread_failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
            // One thread toggling set_injected_delay_us while issuing small urgent batches (n <= 64).
            threads.emplace_back([&] {
                std::mt19937 rng(404);
                const size_t batch_n = 16;
                std::vector<uint32_t> rows(batch_n);
                std::vector<uint8_t> out(batch_n * rb);
                for (int it = 0; it < iters; ++it) {
                    rd.set_injected_delay_us((it % 2 == 0) ? 1500.0 : 0.0);
                    for (size_t i = 0; i < batch_n; ++i) rows[i] = rng() % N;
                    const auto tk = rd.issue(rows.data(), rows.size(), out.data(), ng::PleReader::Priority::Urgent);
                    expected_requests.fetch_add(batch_n, std::memory_order_relaxed);
                    std::string e;
                    if (!rd.collect(tk, e) || !verify_buf(rows, out)) {
                        thread_failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            });

            for (auto& th : threads) th.join();
            CHECK(thread_failures.load() == 0, "concurrent saturated issue/cancel/delay had %d failures",
                  thread_failures.load());
            const ng::ReaderStats st = rd.snapshot();
            CHECK(st.requests == expected_requests.load(),
                  "concurrent saturated requests mismatch: %llu vs %llu",
                  (unsigned long long) st.requests, (unsigned long long) expected_requests.load());
            rd.close();
        }
    }

    // 4. Worker I/O error propagation during large issues (n > 64) must not hang.
    {
        const std::string trunc_path = dir + "/ple_saturated_trunc.bin";
        std::error_code cp_ec;
        std::filesystem::copy_file(path, trunc_path, std::filesystem::copy_options::overwrite_existing, cp_ec);
        CHECK(!cp_ec, "cannot copy table for large-issue error test: %s", cp_ec.message().c_str());
        if (!cp_ec) {
            auto go = std::async(std::launch::async, [&] {
                ng::PleReader rd;
                std::string err;
                if (!rd.open(trunc_path, HEADER, N, 8, 0, err, true, rb)) return false;
                std::error_code tr_ec;
                std::filesystem::resize_file(trunc_path, 4096, tr_ec);
                if (tr_ec) { rd.close(); return false; }

                const size_t batch_n = 128;
                std::vector<uint32_t> rows(batch_n);
                for (size_t i = 0; i < batch_n; ++i) rows[i] = (uint32_t) (500u + i * 46u);
                std::vector<uint8_t> out1(batch_n * rb), out2(batch_n * rb);
                // Issue two large batches back-to-back so the second can race with the worker error between phases 1 and 2.
                const auto t1 = rd.issue(rows.data(), rows.size(), out1.data());
                const auto t2 = rd.issue(rows.data(), rows.size(), out2.data());
                std::string e1, e2, e3;
                const bool ok1 = rd.collect(t1, e1);
                const bool ok2 = rd.collect(t2, e2);
                // Third large issue after error is already set must return error immediately without hanging.
                const auto t3 = rd.issue(rows.data(), rows.size(), out1.data());
                const bool ok3 = rd.collect(t3, e3);
                rd.close();
                return !ok1 && !e1.empty() && !ok2 && !e2.empty() && !ok3 && !e3.empty();
            });
            if (go.wait_for(std::chrono::seconds(15)) != std::future_status::ready) {
                std::fprintf(stderr, "FAIL: large-issue error propagation test hung\n");
                std::_Exit(3);
            }
            CHECK(go.get(), "large-issue error propagation did not return errors cleanly");
            std::error_code rm_ec;
            std::filesystem::remove(trunc_path, rm_ec);
        }
    }

    // 5. Large issue() while the reader is stopping/closing must return a ticket whose collect() fails with an error,
    //    never a false success with unwritten row bytes. Both early-return branches of the unlocked large-issue path:
    //    phase 1 (stop already set) and phase 2 (close() starts during the unlocked preparation).
    for (int branch = 1; branch <= 2; ++branch) {
        auto go = std::async(std::launch::async, [&] {
            ng::PleReader rd;
            std::string err;
            if (!rd.open(path, HEADER, N, 16, 0, err, true, rb)) return false;
            rd.set_injected_delay_us(800e3);
            // Hold the worker in a delayed read so close() sets `stop` and then waits in join(), leaving the
            // reader observably stopped for ~800 ms without freeing its state.
            std::vector<uint32_t> probe(16);
            for (size_t i = 0; i < probe.size(); ++i) probe[i] = (uint32_t) i;
            std::vector<uint8_t> probe_out(probe.size() * rb);
            (void) rd.issue(probe.data(), probe.size(), probe_out.data(), ng::PleReader::Priority::Prefetch);
            const double t0 = now_us();
            while (rd.snapshot().reads == 0 && now_us() - t0 < 2e6) std::this_thread::yield();
            if (rd.snapshot().reads == 0) { rd.close(); return false; }

            bool ok = true;
            std::string collect_err;
            if (branch == 1) {
                auto closer = std::async(std::launch::async, [&] { rd.close(); });
                std::this_thread::sleep_for(std::chrono::milliseconds(20));   // let close() set `stop` before join()
                std::vector<uint32_t> rows(128, N);                          // out-of-range: no I/O needed
                std::vector<uint8_t> out(rows.size() * rb, 0xCC);
                const auto t = rd.issue(rows.data(), rows.size(), out.data());
                ok = rd.collect(t, collect_err);
                closer.wait();
            } else {
                // A large batch whose unlocked preparation takes long enough for close() to set `stop` before phase 2.
                const size_t batch_n = 1000000;
                std::vector<uint32_t> rows(batch_n, N);                      // out-of-range: no jobs queued, no hang
                std::vector<uint8_t> out(batch_n * rb, 0xCC);
                std::atomic<bool> started{false};
                ng::PleReader::Ticket t;
                auto issuer = std::async(std::launch::async, [&] {
                    started.store(true);
                    t = rd.issue(rows.data(), rows.size(), out.data());
                });
                while (!started.load()) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                auto closer = std::async(std::launch::async, [&] { rd.close(); });
                issuer.wait();
                ok = rd.collect(t, collect_err);
                closer.wait();
            }
            return !ok && !collect_err.empty();
        });
        if (go.wait_for(std::chrono::seconds(15)) != std::future_status::ready) {
            std::fprintf(stderr, "FAIL: large-issue closing test (branch %d) hung\n", branch);
            std::_Exit(3);
        }
        CHECK(go.get(), "large issue while closing (branch %d) returned a false success or empty error", branch);
    }

    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (g_fail == 0) std::printf("ple saturated batch pump and unlocked large issue: OK\n");
}

// #2281, #7930: gather_batch sends no row hints for a locked table, and keeps them on the threaded path (2048 rows
// or more) for a table that --ple-io ram touched but could not lock, whose pages can be reclaimed. A plain mapping
// gets them on both paths. The refused lock runs in a child with RLIMIT_MEMLOCK at 0, soft and hard, because open()
// raises the soft limit to the hard one.
void row_hints_follow_the_lock(const std::string& dir) {
#ifdef PLE_HINTS_COUNTED
    const auto vmlck_kb = [] {
        long kb = -1;
        if (std::FILE* s = std::fopen("/proc/self/status", "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, s))
                if (std::sscanf(line, "VmLck: %ld", &kb) == 1) break;
            std::fclose(s);
        }
        return kb;
    };
    {   // ASan and TSan replace mlock with a call that locks nothing and returns 0
        alignas(4096) static char page[4096];
        const long vm0 = vmlck_kb();
        if (vm0 >= 0 && mlock(page, sizeof page) == 0) {
            const bool real = vmlck_kb() > vm0;
            munlock(page, sizeof page);
            if (!real) {
                std::fprintf(stderr, "note: mlock locks nothing here (a sanitizer?), the row hints are not tested\n");
                return;
            }
        }
    }
    const k::PleFormatInfo& fmt = k::ple_format_info(k::PleFormat::IQ4_NL);
    const uint32_t rows = 512;   // 45 KiB: lockable under the 64 KiB RLIMIT_MEMLOCK of older kernels and Docker
    const std::string path = write_format_table(dir, fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write the hint table"); return; }
    const bool threaded = std::thread::hardware_concurrency() > 1;
    // the row hints of one gather_batch of `tokens` tokens, whose values are checked too; -1 when it fails
    const auto hints = [&](k::PleTable& t, size_t tokens) -> long {
        std::vector<uint32_t> br(tokens * (size_t) k::PLE_N_HEADS);
        for (size_t i = 0; i < br.size(); ++i) br[i] = (uint32_t) (i * 13 % rows);
        std::vector<float> out(br.size() * k::PLE_HEAD_DIM, -12345.5f);
        std::string err;
        const long h0 = g_willneed.load();
        if (!t.gather_batch(br.data(), tokens, out.data(), err)) return -1;
        const long n = g_willneed.load() - h0;
        std::vector<uint8_t> raw(fmt.row_bytes);
        float ref[k::PLE_HEAD_DIM];
        for (size_t i = 0; i < br.size(); ++i) {
            expected_row(br[i], fmt.row_bytes, raw.data());
            fmt.dequant(raw.data(), 1.0f, ref);
            if (std::memcmp(out.data() + i * k::PLE_HEAD_DIM, ref, sizeof ref) != 0) return -1;
        }
        return n;
    };
    const size_t small = 4, large = 2048 / k::PLE_N_HEADS;   // the small-batch path, the threaded path
    k::PleIoOptions io;
    io.mode = k::PleIo::Mmap;
    io.lock = true;
    std::string err;
    std::string done;
    // locked() must say what VmLck says: the table's pages are locked, or none are
    const long table_kb = (long) ((uint64_t) rows * fmt.row_bytes / 1024);
    const auto lock_is_true = [&](const k::PleTable& t, long vm0) {
        const long vm = vmlck_kb();
        return vm0 < 0 || (t.locked() ? vm >= vm0 + table_kb : vm == vm0);
    };
    k::PleTable t;   // one table, opened with the lock and then again without it (close() must drop the lock)
    const long vm_before = vmlck_kb();
    {
        const long vm0 = vm_before;
        CHECK(t.open(path, err, io), "open with the lock: %s", err.c_str());
        CHECK(lock_is_true(t, vm0), "locked() %d, but VmLck went from %ld to %ld kB", (int) t.locked(), vm0, vmlck_kb());
        if (!t.locked()) {
            std::fprintf(stderr, "note: mlock refused (raise `ulimit -l`), a locked table is not tested\n");
        } else {
            const long a = hints(t, small), b = hints(t, large);
            CHECK(a == 0 && b == 0, "a locked table: gather_batch made %ld and %ld row hints, not 0", a, b);
            done = "none on a locked table";
        }
    }
    {
        t.close();
        CHECK(!t.locked() && (vm_before < 0 || vmlck_kb() == vm_before), "closed: locked() %d, VmLck %ld kB, was %ld",
              (int) t.locked(), vmlck_kb(), vm_before);
        io.lock = false;
        CHECK(t.open(path, err, io), "open without the lock: %s", err.c_str());
        CHECK(!t.locked() && lock_is_true(t, vm_before), "opened without the lock: locked() %d, VmLck %ld kB, was %ld",
              (int) t.locked(), vmlck_kb(), vm_before);
        const long a = hints(t, small), b = hints(t, large);
        CHECK(a > 0 && b > 0, "a mapped table: gather_batch made %ld and %ld row hints", a, b);
        done += std::string(done.empty() ? "" : ", ") + "some on a mapped one";
    }
    t.close();
    if (!threaded) {
        std::fprintf(stderr, "note: one hardware thread, a refused lock on the threaded path is not tested\n");
    } else {
        std::fflush(nullptr);
        const pid_t pid = ::fork();
        if (pid == 0) {
            struct rlimit zero {};
            if (::setrlimit(RLIMIT_MEMLOCK, &zero) != 0) ::_exit(10);
            k::PleTable c;
            k::PleIoOptions rio;
            rio.mode = k::PleIo::Mmap;
            rio.lock = true;
            std::string e;
            const long vm0 = vmlck_kb();
            if (!c.open(path, e, rio)) ::_exit(11);
            if (!lock_is_true(c, vm0)) ::_exit(14);
            if (c.locked()) ::_exit(3);   // CAP_IPC_LOCK locks past the limit: nothing to test
            const long b = hints(c, large);
            ::_exit(b < 0 ? 12 : b == 0 ? 13 : 0);
        }
        int status = 0;
        CHECK(pid > 0 && ::waitpid(pid, &status, 0) == pid && WIFEXITED(status), "the refused-lock child did not run");
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        if (code == 3) {
            std::fprintf(stderr, "note: locked with RLIMIT_MEMLOCK at 0 (CAP_IPC_LOCK), a refused lock is not tested\n");
        } else {
            CHECK(code == 0, "a refused lock: %s", code == 13 ? "gather_batch made no row hints on the threaded path"
                                                  : code == 12 ? "gather_batch failed or gave other values"
                                                  : code == 14 ? "locked() does not say what VmLck says"
                                                               : "the child could not set the limit or open the table");
            if (code == 0) done += ", some on a table whose lock was refused (threaded path)";
        }
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (g_fail == 0) std::printf("ple row hints (Linux): %s: OK\n", done.c_str());
#else
    (void) dir;
#endif
}

/// NGQ2 against an independent decoder (numpy, the checkpoint's reference decoder) on one fixed row with the test
/// codebook, which the round trip above has installed: 8 values (the wrap of the state window included) and an
/// FNV-1a hash of all 160 bit patterns.
void ngq2_golden() {
    uint8_t row[k::PLE_ROW_BYTES_NGQ2];
    constexpr int sb = k::PLE_ROW_BYTES_NGQ2 - 2;   // symbol bytes: 40 (Flash-Next), 32 (q4_lite)
    for (int i = 0; i < sb; ++i) row[i] = (uint8_t) ((i * 29 + 7) & 255);
    row[sb] = 0x9A;   // gain bf16 0x3E9A = 0.30078125
    row[sb + 1] = 0x3E;
    float out[k::PLE_HEAD_DIM];
    k::ple_format_info(k::PleFormat::NGQ2).dequant(row, 1.0f, out);
    uint32_t bits[k::PLE_HEAD_DIM];
    std::memcpy(bits, out, sizeof bits);
    // the values for both row widths the geometries have (the same row bytes and codebook, numpy's decoder)
    struct At { int j; uint32_t want; };
    constexpr bool flash = k::PLE_HEAD_DIM == 160;
    static_assert(k::PLE_HEAD_DIM == 160 || k::PLE_HEAD_DIM == 128, "NGQ2 golden: no golden row for this PLE_HEAD_DIM");
    const At at160[] = {{0, 0xbe310000u}, {1, 0x3dbc0000u}, {2, 0x3dac0000u}, {3, 0xbd790000u},
                        {78, 0xbd4d0000u}, {79, 0xbd030000u}, {158, 0xbc950000u}, {159, 0xbd3f0000u}};
    const At at128[] = {{0, 0xbc820000u}, {1, 0xbb540000u}, {2, 0xbe4a0000u}, {3, 0xbd2c0000u},
                        {62, 0x3d2b0000u}, {63, 0xbe110000u}, {126, 0xbc9f0000u}, {127, 0xbd8c0000u}};
    for (int i = 0; i < 8; ++i) {
        const At& e = flash ? at160[i] : at128[i];
        CHECK(bits[e.j] == e.want, "NGQ2 golden: value %d is %08x, not %08x", e.j, bits[e.j], e.want);
    }
    uint32_t h = 2166136261u;
    for (uint32_t w : bits) h = (h ^ w) * 16777619u;
    const uint32_t want_h = flash ? 0x21b17e45u : 0x307837c5u;
    CHECK(h == want_h, "NGQ2 golden: hash %08x, not %08x", h, want_h);
    if (g_fail == 0) std::printf("ngq2 golden row vs the numpy decoder: OK\n");
}

void all_formats_round_trip(const std::string& dir, bool fast = false) {
    ram_decode_batch_matches_mmap(dir);
    row_hints_follow_the_lock(dir);
    rdna23_direct_dedup_and_parallel_matches_mmap(dir);
    priority_and_cancel_tests(dir);
    cancelled_inflight_then_close_does_not_hang(dir);
    saturated_batch_and_unlocked_issue_tests(dir, fast);
    ple_files_are_told_from_model_shards(dir);     // #6026: which --ple-gguf files stay out of the dense shard list
    bf16_widening_is_exact();                      // BF16's own claim: a shift, exact for every pattern
    bad_sizes_are_refused(dir);
    prefetched_keys_are_reused(dir);
    table_is_consistent_under_concurrent_use(dir, fast);
    table_close_drains_inflight_and_syncs_reopen(dir, fast);
    io_report_during_active_prefetch(dir, fast);
    CHECK(k::ple_format_count() > 0, "no formats");
    for (int i = 0; i < k::ple_format_count(); ++i) {
        const k::PleFormatInfo& f = k::ple_formats()[i];
        CHECK((int) f.id == i, "%s: the table is not in PleFormat order", f.name);
        // NVFP4, NGQ2 and F8_E4M3 are all I8 bytes: the type finds the FP8 entry, `strata.ple.format` picks the others in PleTable::open
        const bool marked = f.id == k::PleFormat::NVFP4 || f.id == k::PleFormat::NGQ2;
        const k::PleFormatInfo* want = marked ? &k::ple_format_info(k::PleFormat::F8_E4M3) : &f;
        CHECK(k::ple_format_for_type(f.gguf_type) == want, "%s: type lookup", f.name);
        format_round_trip(dir, f, fast ? 512u : 2000u, fast);
    }
    CHECK(k::ple_format_for_type("Q6_K") == nullptr, "Q6_K must not be a PLE format");
    ngq2_golden();
    if (g_fail == 0) {
        std::printf("ple formats, both readers vs their dequantizers:");
        for (int i = 0; i < k::ple_format_count(); ++i) std::printf(" %s", k::ple_formats()[i].name);
        std::printf(": OK\n");
    }
}

// row_bytes: ng::ROW_BYTES (90, IQ4_NL) is the production default; 110 (#296, OrcaRouter's Q5_0 PLE rows) is
// run too, through the exact same generic row_bytes path -- nothing here is IQ4_NL-specific, so a second row
// size run here is the correctness evidence for lifting ngram.cpp's "Q5_0 PLE requires --ple-io mmap" refusal.
int selftest(const std::string& dir, uint32_t rb, bool fast = false) {
    const uint32_t N = fast ? 32768u : 500000u;         // 3 MB fast / 45 MB full: thousands of distinct pages
    const int decode_tickets = fast ? 16 : 200;
    const size_t bulk_rows = fast ? 1024u : 20000u;
    const size_t max_straddle = fast ? 16u : 64u;
    const size_t max_straddle_dup = fast ? 40u : 140u;
    const std::string path = dir + "/ple_reader_selftest_" + std::to_string(rb) + ".bin";
    if (!make_table(path, N, rb)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return 2; }
    std::mt19937 rng(7);
    for (bool thr : {false, true})
    for (uint64_t cache : {0ull, 4096ull}) {
        for (uint32_t inflight : {1u, 8u, 64u}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path, HEADER, N, inflight, cache, err, thr, rb), "open: %s", err.c_str());
            // decode-shaped tickets: 16 random rows
            for (int t = 0; t < decode_tickets; ++t) {
                std::vector<uint32_t> rows(16);
                for (auto& r : rows) r = rng() % N;
                check_rows(rd, rows, N, rb, "decode");
            }
            // rows that straddle a page boundary: byte offset of row r is HEADER + rb * r
            const uint64_t page = rd.page_bytes();
            CHECK(page >= ng::PAGE && (page & (page - 1)) == 0, "invalid page_bytes %llu", (unsigned long long) page);
            std::vector<uint32_t> straddle;
            for (uint32_t r = 0; r < N && straddle.size() < max_straddle; ++r) {
                const uint64_t a = HEADER + (uint64_t) r * rb;
                if (a / page != (a + rb - 1) / page) straddle.push_back(r);
            }
            check_rows(rd, straddle, N, rb, "straddle");
            // duplicates, neighbours on one page, the first and last rows, and out-of-range rows
            check_rows(rd, {5, 5, 6, 7, 5, 0, N - 1, N, 0xFFFFFFFFu, 44, 45}, N, rb, "dedup/edges");
            if (cache == 0) {
                // batch sizes around the small-buffer bound (64), empty, one, and well above it; each shape twice, big and
                // small alternating so the reusable overflow vector is reused at a smaller size too
                const std::vector<size_t> sizes = fast
                    ? std::vector<size_t>{0, 1, 16, 63, 64, 65, 128, 65, 1}
                    : std::vector<size_t>{0, 1, 2, 15, 16, 63, 64, 65, 66, 127, 128, 129, 1000, 4096, 65, 1, 300};
                for (size_t n : sizes) {
                    std::vector<uint32_t> rows(n);
                    for (auto& r : rows) r = rng() % N;
                    check_coalescing(rd, rows, N, rb, "random");
                    for (auto& r : rows) r = 1000 + rng() % 200;           // ~200 rows of a few dozen pages: many shared
                    check_coalescing(rd, rows, N, rb, "clustered");
                    for (auto& r : rows) r = 77;                           // one row n times
                    check_coalescing(rd, rows, N, rb, "one row");
                    for (size_t i = 0; i < n; ++i) rows[i] = (uint32_t) (n - 1 - i) * 3;   // descending: the sort reorders them
                    check_coalescing(rd, rows, N, rb, "descending");
                    for (size_t i = 0; i < n; ++i) rows[i] = (i % 5 == 0) ? N + (uint32_t) i : (uint32_t) (i / 2) * 7;   // out of range among misses
                    check_coalescing(rd, rows, N, rb, "out of range mix");
                }
                std::vector<uint32_t> straddle_dup;                        // rows that cross a page, each twice, interleaved
                for (uint32_t r = 0; r < N && straddle_dup.size() < max_straddle_dup; ++r) {
                    const uint64_t at = HEADER + (uint64_t) r * rb;
                    if (at / page != (at + rb - 1) / page) { straddle_dup.push_back(r); straddle_dup.push_back(r); }
                }
                check_coalescing(rd, straddle_dup, N, rb, "straddle twice");
            }
            // a prefill-shaped ticket much larger than the in-flight window
            std::vector<uint32_t> bulk(bulk_rows);
            for (auto& r : bulk) r = rng() % N;
            check_rows(rd, bulk, N, rb, "bulk");
            // two tickets in flight at once, collected in reverse order
            std::vector<uint32_t> a(16), b(16);
            for (auto& r : a) r = rng() % N;
            for (auto& r : b) r = rng() % N;
            std::vector<uint8_t> oa(16 * rb), ob(16 * rb);
            const auto ta = rd.issue(a.data(), 16, oa.data());
            const auto tb = rd.issue(b.data(), 16, ob.data());
            CHECK(rd.collect(tb, err) && rd.collect(ta, err), "two tickets: %s", err.c_str());
            std::vector<uint8_t> want(rb);
            for (int i = 0; i < 16; ++i) {
                expected_row(a[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &oa[i * rb], rb), "ticket a row %d", i);
                expected_row(b[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &ob[i * rb], rb), "ticket b row %d", i);
            }
            if (cache > 0) CHECK(rd.stats().cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }
    // #4682: every row read that completes is a beat for the serve watchdog (a slow drive that still answers is not a stopped engine)
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const uint64_t b0 = strata::core::progress().beats.load();
        check_rows(rd, rows, N, rb, "beats");
        CHECK(strata::core::progress().beats.load() > b0, "no progress beat from 16 completed table reads (threaded %d)", (int) thr);
    }
    // fault injection: a 3 ms delay must be observed, and must not change the bytes
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        rd.set_injected_delay_us(3000);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const double t0 = now_us();
        check_rows(rd, rows, N, rb, "delayed");
        CHECK(now_us() - t0 >= 3000, "injected delay not observed (%.0f us)", now_us() - t0);
        CHECK(rd.stats().late_injected > 0, "no read was held back");
    }
    // keep-alive: while rows are asked for, a page goes out after `period` without a read; it stops once the
    // window after the last issue has passed, starts again with the next issue (even one the row cache serves),
    // and never shows up as a row read or changes a row
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 4096, err, true, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 0.5);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, first ticket");
        const uint64_t reads0 = rd.snapshot().reads;
        const auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
        nap(300);
        const uint64_t k1 = rd.snapshot().keepalive_reads;
        CHECK(k1 >= 8 && k1 <= 20, "keep-alive: %llu reads in 300 ms at a 20 ms period", (unsigned long long) k1);
        CHECK(rd.snapshot().reads == reads0, "keep-alive reads were counted as row reads");
        nap(600);                                          // the 0.5 s window has passed
        const uint64_t k2 = rd.snapshot().keepalive_reads;
        nap(300);
        const uint64_t k3 = rd.snapshot().keepalive_reads;
        CHECK(k3 == k2, "keep-alive went on after the window (%llu -> %llu)", (unsigned long long) k2,
              (unsigned long long) k3);
        CHECK(k2 <= k1 + 20, "keep-alive: %llu reads by the end of a 0.5 s window", (unsigned long long) k2);
        check_rows(rd, rows, N, rb, "keep-alive, cached ticket");   // the row cache serves all 16: no row read
        CHECK(rd.snapshot().reads == reads0, "cached rows were read again");
        nap(200);
        CHECK(rd.snapshot().keepalive_reads >= k3 + 5, "the keep-alive did not start again (%llu -> %llu)",
              (unsigned long long) k3, (unsigned long long) rd.snapshot().keepalive_reads);
        std::vector<uint32_t> more(2000);
        for (auto& r : more) r = rng() % N;
        check_rows(rd, more, N, rb, "keep-alive, rows afterwards");
        rd.set_keepalive(0, 0.5);                           // off
        const uint64_t k4 = rd.snapshot().keepalive_reads;
        nap(200);
        CHECK(rd.snapshot().keepalive_reads <= k4 + 1, "keep-alive went on after it was turned off");
        rd.reset_stats();
        CHECK(rd.snapshot().keepalive_reads == 0 && rd.snapshot().keepalive_us_max == 0, "reset_stats kept keep-alive counts");
    }
    {   // the caller's thread does the reads: no worker, so no keep-alive
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, false, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 1.0);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, caller thread");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(rd.snapshot().keepalive_reads == 0, "keep-alive without the worker thread");
    }
    // Regression: a re-open that opens the file but fails the size check must not wait forever in close() for reads of
    // the previous open (close() kept max_inflight, so its drain loop waited on slots that were never in flight: file.wait(-1)
    // on an empty completion queue).  A watchdog turns the hang into a failure instead of a ctest timeout.
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        rd.close();
        std::atomic<bool> done{false};
        std::thread watchdog([&done, thr] {
            for (int i = 0; i < 300 && !done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (!done.load()) {
                std::fprintf(stderr, "FAIL: a failed re-open hung in close() for 30 s (io_thread=%d)\n", (int) thr);
                std::fflush(stderr);
                std::_Exit(1);
            }
        });
        const bool reopened = rd.open(path, HEADER, (uint64_t) N * 1000, 16, 0, err, thr, rb);
        rd.close();                                        // returned: no hang
        done = true;
        watchdog.join();
        CHECK(!reopened, "a table past the end of the file opened");
    }
    // 8-way LRU retention: with cache_rows = 8 (1 set of 8 ways), filling ways 0..7, re-reading row 0
    // (promoting it to MRU), and then streaming 7 cold rows 8..14 must evict 1..7 while keeping row 0 hot.
    // Round-robin/FIFO would have evicted row 0 on row 8.
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 8, err, thr, rb), "lru open: %s", err.c_str());
        CHECK(rd.cache_capacity() == 8, "lru cache_capacity %llu, want 8", (unsigned long long) rd.cache_capacity());
        for (uint32_t r = 0; r < 8; ++r) check_rows(rd, {r}, N, rb, "lru fill");
        CHECK(rd.cache_size() == 8, "lru cache_size %llu, want 8", (unsigned long long) rd.cache_size());
        const uint64_t hits_before_touch = rd.snapshot().cache_hits;
        const uint64_t reads_before_touch = rd.snapshot().reads;
        check_rows(rd, {0}, N, rb, "lru touch row 0");
        CHECK(rd.snapshot().cache_hits == hits_before_touch + 1 && rd.snapshot().reads == reads_before_touch,
              "lru touch row 0 missed (rb=%u, thr=%d)", rb, (int) thr);
        for (uint32_t r = 8; r < 15; ++r) check_rows(rd, {r}, N, rb, "lru cold stream");
        const uint64_t hits_after_stream = rd.snapshot().cache_hits;
        const uint64_t reads_after_stream = rd.snapshot().reads;
        check_rows(rd, {0}, N, rb, "lru retain hot row 0");
        CHECK(rd.snapshot().cache_hits == hits_after_stream + 1 && rd.snapshot().reads == reads_after_stream,
              "lru failed to retain hot row 0 after 7 cold misses (rb=%u, thr=%d)", rb, (int) thr);
        // Row 1 was the true LRU victim and must now be evicted (miss -> new SSD read).
        const uint64_t reads_before_victim = rd.snapshot().reads;
        check_rows(rd, {1}, N, rb, "lru victim row 1");
        CHECK(rd.snapshot().reads == reads_before_victim + 1,
              "lru victim row 1 unexpectedly hit (rb=%u, thr=%d)", rb, (int) thr);
    }
    std::filesystem::remove(path);
    std::printf("ple_reader selftest (row_bytes=%u): %s\n", rb, g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

int real(const std::string& gguf, int n_random, const std::string& tokens_path, uint32_t inflight, bool direct_first,
         bool direct_only, bool sync_submit) {
    k::PleTable mm, direct;
    std::string err;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    k::PleIoOptions dopt;
    dopt.cache_rows = 0;                               // measure the SSD, not the cache
    dopt.max_inflight = inflight;
    dopt.io_thread = !sync_submit;
    // `--direct-only` measures the direct path with NO mapping of the file alive anywhere in the process: a
    // live section on the same file forces the file system to keep cached and non-cached views coherent.
    if (!direct_only && !mm.open(gguf, err, mo)) { std::fprintf(stderr, "mmap open: %s\n", err.c_str()); return 2; }
    if (!direct.open(gguf, err, dopt)) { std::fprintf(stderr, "direct open: %s\n", err.c_str()); return 2; }
    std::vector<std::vector<uint32_t>> tickets;
    std::mt19937_64 rng(11);
    for (int t = 0; t < n_random / 16; ++t) {
        std::vector<uint32_t> r(16);
        for (auto& x : r) x = (uint32_t) (rng() % direct.rows());
        tickets.push_back(r);
    }
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char& c : text) if (c == ',') c = ' ';
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t v; in >> v;) ids.push_back(v);
        const k::PleConsts C = k::ple_artifact_consts();
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t prev[2] = {i >= 2 ? ids[i - 2] : k::TOKEN_NULL, i >= 1 ? ids[i - 1] : k::TOKEN_NULL};
            std::vector<uint32_t> r(16);
            k::ngram_rows(&ids[i], prev, 1, C, r.data());
            tickets.push_back(r);
        }
    }
    std::vector<float> a(k::NG_N_EMBD), b(k::NG_N_EMBD);
    double t_mm = 0, t_dir = 0, t_issue = 0;
    for (const auto& r : tickets) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool do_direct = (pass == 0) == direct_first;
            const double t0 = now_us();
            if (!do_direct) {
                if (direct_only) continue;
                mm.gather(r.data(), a.data());
                t_mm += now_us() - t0;
            } else {
                const double ti = now_us();
                const bool issued = direct.issue(r.data());
                t_issue += now_us() - ti;
                if (!issued || !direct.collect(b.data(), err)) {
                    std::fprintf(stderr, "direct: %s\n", err.c_str());
                    return 1;
                }
                t_dir += now_us() - t0;
            }
        }
        if (!direct_only)
            CHECK(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), "token rows differ between mmap and direct");
    }
    std::printf("tokens %zu: mmap %.1f us/token, direct %.1f us/token (issue on this thread %.1f us)\n%s\n",
                tickets.size(), t_mm / (double) tickets.size(), t_dir / (double) tickets.size(),
                t_issue / (double) tickets.size(), direct.io_report().c_str());
    std::printf("ple_reader real-table check: %s\n", g_fail ? "FAILED" : "OK (bit-identical)");
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // (progress lines survive a crash)
    std::string gguf, dir = std::filesystem::temp_directory_path().string(), tokens;
    int rows = 20000;
    uint32_t inflight = 64;
    bool direct_first = false;
    bool direct_only = false;
    bool sync_submit = false;
    bool self = false;
    bool self_fast = false;
    std::string make_path, make_fmt, ram_path;   // --make-table PATH FORMAT (uses --rows), --ram-time PATH
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") self = true;
        else if (a == "--selftest-fast") self_fast = true;
        else if (a == "--make-table" && i + 2 < argc) { make_path = argv[i + 1]; make_fmt = argv[i + 2]; i += 2; }
        else if (a == "--ram-time" && i + 1 < argc) ram_path = argv[++i];
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
        else if (a == "--inflight" && i + 1 < argc) inflight = (uint32_t) std::atoi(argv[++i]);
        else if (a == "--direct-first") direct_first = true;
        else if (a == "--direct-only") direct_only = true;
        else if (a == "--sync") sync_submit = true;
        else { std::fprintf(stderr, "usage: ple_reader_test --selftest|--selftest-fast [--dir D] | --gguf SHARD2 [--rows N] [--tokens F]\n"); return 2; }
    }
    if (self || self_fast) {
        const bool fast = self_fast && !self;
        // Isolate temp files per process so parallel CTest runs (e.g. standard + STRATA_RDNA23=1) never collide.
#if defined(_WIN32)
        const long pid = (long) _getpid();
#else
        const long pid = (long) getpid();
#endif
        const std::filesystem::path run_dir = std::filesystem::path(dir) / ("ple_reader_test_" + std::to_string(pid));
        std::error_code dir_ec;
        std::filesystem::create_directories(run_dir, dir_ec);
        if (dir_ec) {
            std::fprintf(stderr, "cannot create temp dir %s: %s\n", run_dir.string().c_str(), dir_ec.message().c_str());
            return 2;
        }
        struct DirGuard {
            std::filesystem::path p;
            ~DirGuard() { std::error_code ec; std::filesystem::remove_all(p, ec); }
        } guard{run_dir};
        const std::string work_dir = run_dir.string();
        // ng::ROW_BYTES (90, IQ4_NL, production default) and 110 (#296, OrcaRouter's Q5_0 PLE rows) through the
        // same generic row_bytes path -- see the comment on selftest().
        all_formats_round_trip(work_dir, fast);    // every format of k::ple_formats(), both readers, vs its dequantizer
        if (g_fail != 0) return 1;
        const int r90 = selftest(work_dir, ng::ROW_BYTES, fast);
        const int r110 = selftest(work_dir, 110, fast);
        return r90 != 0 ? r90 : r110;
    }
    if (!make_path.empty()) {                      // a big synthetic table, for timing --ple-io ram's fault-in
        for (int i = 0; i < k::ple_format_count(); ++i) {
            const k::PleFormatInfo& f = k::ple_formats()[i];
            if (make_fmt != f.name) continue;
            const std::string tmp = write_format_table(std::filesystem::path(make_path).parent_path().string(), f, (uint32_t) rows);
            if (tmp.empty()) return 1;
            std::filesystem::rename(tmp, make_path);
            std::printf("wrote %s: %s, %d rows, %.2f GiB\n", make_path.c_str(), f.name, rows,
                        (double) rows * f.row_bytes / (1024.0 * 1024.0 * 1024.0));
            return 0;
        }
        std::fprintf(stderr, "unknown format %s\n", make_fmt.c_str());
        return 2;
    }
    if (!ram_path.empty()) {                       // open mapped and locked (--ple-io ram): the seconds it takes
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Mmap;
        io.lock = true;
        std::string err;
        const double t0 = now_us();
        const bool ok = t.open(ram_path, err, io);
        std::printf("ram open: %s, format %s, locked %d, %.2f s\n", ok ? "ok" : err.c_str(), ok ? t.format() : "-", ok && t.locked(),
                    (now_us() - t0) / 1e6);
        return ok ? 0 : 1;
    }
    if (!gguf.empty()) return real(gguf, rows, tokens, inflight, direct_first, direct_only, sync_submit);
    std::fprintf(stderr, "nothing to do\n");
    return 2;
}
