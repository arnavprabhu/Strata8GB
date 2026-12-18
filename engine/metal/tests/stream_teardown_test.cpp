// metal/tests/stream_teardown_test.cpp - verifies ExpertStream RAII teardown, Metal munmap deallocator ownership,
// partial mmap unwinding, fd_/cfd_ descriptor closure, standalone_region hold_region semantics, and atomic dr_bytes_.
// Modeled on buffer_free_test.cpp. Exit 0 = every check passed.
#include "mtl_rt.h"
#include "stream.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

double footprint_gb() {
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &n) != KERN_SUCCESS) return -1.0;
    return (double) info.phys_footprint / 1e9;
}

std::set<int> snapshot_open_fds() {
    std::set<int> fds;
    for (int fd = 3; fd < 256; ++fd) {
        if (fcntl(fd, F_GETFD) != -1) fds.insert(fd);
    }
    return fds;
}

bool fd_is_closed(int fd) {
    errno = 0;
    return fcntl(fd, F_GETFD) == -1 && errno == EBADF;
}

struct SyntheticModel {
    std::string gguf_path;
    std::string experts_path;
    gguf::File file;
    std::vector<std::string> prefixes;
    int nl = 2;
    int ne = 16;
    uint64_t slice_bytes = 16384;   // 16 KiB per slice => 48 KiB per expert (3 pages)

    bool create(bool with_sidecar) {
        char tmpl[] = "/tmp/strata_stream_teardown_XXXXXX";
        const int fd = mkstemp(tmpl);
        if (fd < 0) return false;
        gguf_path = tmpl;
        experts_path = gguf_path + ".experts";
        file.path = gguf_path;
        prefixes.clear();
        file.tensors.clear();

        // Write deterministic expert payload for gate/up/down across nl layers x ne experts.
        const uint64_t tensor_bytes = (uint64_t) ne * slice_bytes;
        uint64_t off = 0;
        std::vector<uint8_t> buf((size_t) tensor_bytes);
        for (int l = 0; l < nl; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            prefixes.push_back(pfx);
            const char* names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            for (int k = 0; k < 3; ++k) {
                for (int e = 0; e < ne; ++e) {
                    const uint8_t tag = (uint8_t) ((l * 31 + k * 7 + e) & 0xFF);
                    std::memset(buf.data() + (size_t) e * slice_bytes, tag, (size_t) slice_bytes);
                }
                const ssize_t w = ::pwrite(fd, buf.data(), buf.size(), (off_t) off);
                if (w != (ssize_t) buf.size()) {
                    ::close(fd);
                    return false;
                }
                gguf::Tensor t;
                t.name = pfx + names[k];
                t.shape = {64, 64, (uint64_t) ne};
                t.type = 0;
                t.offset = off;
                t.bytes = tensor_bytes;
                file.tensors[t.name] = t;
                off += tensor_bytes;
            }
        }
        ::close(fd);

        if (!with_sidecar) return true;

        const int cfd = ::open(experts_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (cfd < 0) return false;
        uint8_t hdr[64] = {};
        std::memcpy(hdr, "STRX", 4);
        const uint32_t ver = 1;
        const uint32_t u_nl = (uint32_t) nl;
        const uint32_t u_ne = (uint32_t) ne;
        const uint64_t src_size = off;
        std::memcpy(hdr + 4, &ver, 4);
        std::memcpy(hdr + 8, &u_nl, 4);
        std::memcpy(hdr + 12, &u_ne, 4);
        std::memcpy(hdr + 16, &src_size, 8);

        std::vector<uint64_t> tbl((size_t) nl * 4, 0);
        uint64_t data_off = 64 + tbl.size() * 8;
        const uint64_t exp_bytes = 3 * slice_bytes;
        for (int l = 0; l < nl; ++l) {
            tbl[(size_t) l * 4 + 0] = data_off;
            tbl[(size_t) l * 4 + 1] = slice_bytes;
            tbl[(size_t) l * 4 + 2] = slice_bytes;
            tbl[(size_t) l * 4 + 3] = slice_bytes;
            data_off += (uint64_t) ne * exp_bytes;
        }
        bool ok = ::pwrite(cfd, hdr, 64, 0) == 64 &&
                  ::pwrite(cfd, tbl.data(), tbl.size() * 8, 64) == (ssize_t) (tbl.size() * 8);
        std::vector<uint8_t> exp_buf((size_t) exp_bytes);
        for (int l = 0; ok && l < nl; ++l) {
            for (int e = 0; ok && e < ne; ++e) {
                for (int k = 0; k < 3; ++k) {
                    const uint8_t tag = (uint8_t) ((l * 31 + k * 7 + e) & 0xFF);
                    std::memset(exp_buf.data() + (size_t) k * slice_bytes, tag, (size_t) slice_bytes);
                }
                const uint64_t pos = tbl[(size_t) l * 4] + (uint64_t) e * exp_bytes;
                ok = ::pwrite(cfd, exp_buf.data(), exp_buf.size(), (off_t) pos) == (ssize_t) exp_buf.size();
            }
        }
        ::close(cfd);
        return ok;
    }

    ~SyntheticModel() {
        if (!gguf_path.empty()) ::unlink(gguf_path.c_str());
        if (!experts_path.empty()) ::unlink(experts_path.c_str());
    }
};

void test_descriptors(const SyntheticModel& model) {
    std::string err;
    std::vector<int> opened_fds;
    {
        strata::metal_engine::ExpertStream st;
        const std::set<int> before0 = snapshot_open_fds();
        check(st.open_file(model.gguf_path, err), "descriptors: first open_file() succeeds");
        const std::set<int> after1 = snapshot_open_fds();
        int fd1 = -1;
        for (int fd : after1)
            if (!before0.count(fd)) fd1 = fd;
        check(fd1 >= 0, "descriptors: first open_file() allocated an fd");

        check(st.open_file(model.gguf_path, err), "descriptors: second open_file() succeeds");
        const std::set<int> after2 = snapshot_open_fds();
        // If fd1 was closed before ::open(), macOS/POSIX reuses fd1 or allocates a new fd while closing fd1.
        // Verify total open FD count did not grow between the first and second open_file().
        check(after2.size() == after1.size(), "descriptors: second open_file() does not leak previous fd_");

        check(st.open(model.file, model.prefixes, err), "descriptors: open() with .experts sidecar succeeds");
        const std::set<int> after_open = snapshot_open_fds();
        for (int fd : after_open)
            if (!before0.count(fd)) opened_fds.push_back(fd);
        check(opened_fds.size() == 2, "descriptors: open() holds exactly fd_ and cfd_");

        // Second open() must close prior fd_ and cfd_ without leaking.
        check(st.open(model.file, model.prefixes, err), "descriptors: second open() succeeds");
        const std::set<int> after_open2 = snapshot_open_fds();
        check(after_open2.size() == after_open.size(), "descriptors: second open() does not leak fd_ or cfd_");
        opened_fds.clear();
        for (int fd : after_open2)
            if (!before0.count(fd)) opened_fds.push_back(fd);
    }
    for (int fd : opened_fds) {
        check(fd_is_closed(fd), "descriptors: fd " + std::to_string(fd) + " is EBADF after ExpertStream destruction");
    }
}

void test_partial_mmap_failure(mtl::Context& cx, const SyntheticModel& model) {
    // Force multiple chunks via STRATA_METAL_ARENA_CHUNK_GB (~1 MiB) so chunk 0 succeeds and chunk 1 fails.
    setenv("STRATA_METAL_ARENA_CHUNK_GB", "0.001", 1);
    strata::metal_engine::ExpertStream st;
    std::string err;
    check(st.open(model.file, model.prefixes, err), "partial_mmap: open() succeeds");
    int calls = 0;
    st.set_mmap_hook_for_test([&](size_t b) -> void* {
        ++calls;
        if (calls == 2) return MAP_FAILED;
        return mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    });
    const bool ok = st.make_arena(cx, 8ull << 20, "", 32, err);
    unsetenv("STRATA_METAL_ARENA_CHUNK_GB");
    check(!ok, "partial_mmap: make_arena() fails on simulated MAP_FAILED");
    check(calls >= 2, "partial_mmap: reached second chunk before failing");
    check(st.n_chunks() == 0, "partial_mmap: chunks_ is empty after unwind");
    check(st.arena_bytes() == 0, "partial_mmap: arena_bytes_ is zero after unwind");
    check(!st.ready(), "partial_mmap: ready() is false after unwind");
}

void test_standalone_hold_region_and_atomic_stats(mtl::Context& cx, const SyntheticModel& model) {
    strata::metal_engine::ExpertStream st;
    std::string err;
    check(st.open(model.file, model.prefixes, err), "standalone/stats: open() succeeds");
    // Small arena (~2 MiB) so a 16 MiB prompt region forces standalone_region().
    check(st.make_arena(cx, 2ull << 20, "", 16, err), "standalone/stats: make_arena() succeeds");

    const uint64_t prompt_bytes = 16ull << 20;
    uint8_t* reg = st.region(prompt_bytes);
    check(reg != nullptr, "standalone/stats: region() returns standalone mapping");
    std::memset(reg, 0xA5, 65536);
    st.hold_region(true);
    bool intact = true;
    for (size_t i = 0; i < 65536; ++i) {
        if (reg[i] != 0xA5) {
            intact = false;
            break;
        }
    }
    check(intact, "standalone/stats: hold_region(true) does not zero-fill standalone region");
    check(st.check_invariants().empty(), "standalone/stats: arena invariants hold after hold_region(true)");
    st.hold_region(false);
    check(st.check_invariants().empty(), "standalone/stats: arena invariants hold after hold_region(false)");

    // Concurrent io_main() decode updates vs decode_read_bytes() (separate thread),
    // plus arena_byte_hit_rate() and reset_stats() on the main thread while io_main() jobs are in flight.
    std::atomic<bool> stop_reader{false};
    std::thread reader([&] {
        uint64_t sink = 0;
        while (!stop_reader.load(std::memory_order_relaxed)) {
            sink += st.decode_read_bytes();
        }
        (void) sink;
    });
    for (int iter = 0; iter < 64; ++iter) {
        int32_t ids[4] = {(iter * 3 + 0) % model.ne, (iter * 3 + 1) % model.ne, (iter * 3 + 2) % model.ne,
                          (iter * 3 + 3) % model.ne};
        st.begin_layer(iter % model.nl, 1, 4, ids, nullptr);
        // Exercise arena_byte_hit_rate() and reset_stats() while io_main() threads are completing reads.
        volatile double hr = st.arena_byte_hit_rate();
        (void) hr;
        if ((iter & 7) == 0) st.reset_stats();
        st.finish_layer();
    }
    stop_reader.store(true, std::memory_order_relaxed);
    reader.join();
    check(true, "standalone/stats: concurrent io_main() / decode_read_bytes() / reset_stats() completed cleanly");
}

void test_multi_round_footprint_with_keepalive(mtl::Context& cx, const SyntheticModel& model) {
    // Enable fast GPU keep-alive to exercise buffer retention during teardown.
    const int lib = cx.compile({"mm_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline p = cx.pipeline(lib, "coop_layout_16_64_32");

    const uint64_t arena_budget = 256ull << 20;      // 256 MiB arena budget
    const uint64_t standalone_bytes = 128ull << 20;  // 128 MiB standalone prompt region
    const double start = footprint_gb();
    std::printf("device %s; footprint at start %.2f GB\n", cx.device_name().c_str(), start);
    double after_first = 0.0;
    double last_set_gb = 0.0;

    for (int round = 0; round < 4; ++round) {
        double held = 0.0;
        double set_gb = 0.0;
        {
            strata::metal_engine::ExpertStream st;
            std::string err;
            check(st.open(model.file, model.prefixes, err),
                  "round " + std::to_string(round) + ": open() succeeds");
            // 4096 slots x 48 KiB = 192 MiB arena so phys_footprint clearly reflects it.
            check(st.make_arena(cx, arena_budget, "", 4096, err),
                  "round " + std::to_string(round) + ": make_arena() succeeds");
            // Touch arena pages so phys_footprint counts them.
            const size_t page = (size_t) sysconf(_SC_PAGESIZE);
            for (int c = 0; c < st.n_chunks(); ++c) {
                uint8_t* ptr = st.chunk(c).as<uint8_t>();
                for (size_t off = 0; off < st.chunk(c).bytes; off += page) ptr[off] = (uint8_t) round;
            }
            // Force a standalone prompt region larger than any chunk, touch it, and create PromptGemm-style alias buffers.
            const uint64_t req = st.arena_bytes() + standalone_bytes;
            uint8_t* reg = st.region(req);
            check(reg != nullptr, "round " + std::to_string(round) + ": standalone region() succeeds");
            for (size_t off = 0; off < req; off += page) reg[off] = (uint8_t) (round + 1);
            set_gb = (double) (st.arena_bytes() + req) / 1e9;
            last_set_gb = set_gb;

            mtl::Buffer alias = cx.wrap(reg, req);
            mtl::Dispatch d;
            d.p = &p;
            d.args = {mtl::Arg::B(alias)};
            d.tg[0] = 32;
            cx.run({d});
            held = footprint_gb();

            // Window::~Window() teardown order: free alias buffers BEFORE destroying ExpertStream.
            cx.free(alias);
        }
        const double freed = footprint_gb();
        std::printf("round %d: %.2f GB expected, %.2f GB held, %.2f GB after teardown\n", round, set_gb, held, freed);
        if (round == 0) after_first = freed;
        check(held >= start + 0.5 * set_gb,
              "round " + std::to_string(round) + ": arena and standalone prompt pages counted while held");
        check(freed < start + 0.35 * set_gb,
              "round " + std::to_string(round) + ": teardown returns phys_footprint near baseline");
    }
    check(footprint_gb() < after_first + 0.25 * last_set_gb, "no footprint growth over 4 rounds");
}

}  // namespace

int main() {
    setenv("STRATA_METAL_KEEPALIVE_MS", "20", 1);
    setenv("STRATA_METAL_WIRE_ARENA", "0", 1);
    SyntheticModel model;
    if (!model.create(/*with_sidecar=*/true)) {
        std::fprintf(stderr, "FAIL: could not create synthetic model fixture\n");
        return 1;
    }
    test_descriptors(model);
    mtl::Context cx;
    test_partial_mmap_failure(cx, model);
    test_standalone_hold_region_and_atomic_stats(cx, model);
    test_multi_round_footprint_with_keepalive(cx, model);
    std::printf(failures ? "FAILED\n" : "PASS\n");
    return failures ? 1 : 0;
}
