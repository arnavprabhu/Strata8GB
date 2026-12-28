// CPU-verifiable unit tests for Q4Lite's shared RAII 2-slot async staging pipeline
// (src/q4lite/q4_staging.hpp) against tests/core/mock_cuda/cuda_runtime.h.
//
// Verifies:
// - 2-slot async host-only ping-pong transfers (alternating slots, non-null stream, events, bit-exactness)
// - 2-slot async host+device S8_K repack transfers (stream-ordered without per-matrix device sync,
//   release_device_buffers keeping host pipe alive for subsequent expert upload)
// - Clean 1-slot synchronous fallback on every optional allocation failure (2nd host alloc,
//   2nd device alloc, stream create, event 0 create, event 1 create) with zero leaks
// - Fatal slot-0 allocation failures preserving exact error message prefixes and zero leaks
// - Error-path synchronization before freeing staging memory while a slot is busy
// - verify_upload sync-before-D2H readback pattern
// - coalesce_vram_run contiguity logic for ElasticExperts::init
#include "q4_staging.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

void check_zero_leaks(const char* prefix, size_t expected_live_dev = 0) {
    const auto& c = strata_mock_cuda::counters();
    const std::string p(prefix);
    check(c.live_host_allocs.empty(), (p + ": zero leaked pinned host allocs").c_str());
    check(c.live_device_allocs.size() == expected_live_dev, (p + ": expected live device allocs").c_str());
    check(c.live_streams.empty(), (p + ": zero leaked streams").c_str());
    check(c.live_events.empty(), (p + ": zero leaked events").c_str());
    check(c.null_stream_destroy_calls == 0, (p + ": zero null stream destroys").c_str());
    check(c.invalid_stream_destroy_calls == 0, (p + ": zero invalid stream destroys").c_str());
    check(c.invalid_event_destroy_calls == 0, (p + ": zero invalid event destroys").c_str());
}

void test_async_host_only_ping_pong() {
    std::fprintf(stderr, "[test_async_host_only_ping_pong]\n");
    reset_mock();

    constexpr size_t kChunk = 4096;
    constexpr size_t kTotal = kChunk * 5 + 777;
    std::vector<uint8_t> src(kTotal);
    for (size_t i = 0; i < kTotal; ++i) src[i] = static_cast<uint8_t>((i * 131u + 29u) & 0xFFu);
    std::vector<uint8_t> dst(kTotal, 0);

    std::string err;
    {
        strata::q4lite::AsyncStagingPipe pipe;
        check(pipe.init(kChunk, false, err), "init 2-slot host-only succeeds");
        check(pipe.async_mode, "async_mode enabled");
        check(!pipe.has_dev_stage, "has_dev_stage is false");
        check(pipe.h_buf[0] != nullptr && pipe.h_buf[1] != nullptr && pipe.h_buf[0] != pipe.h_buf[1],
              "two distinct pinned host buffers allocated");
        check(pipe.d_buf[0] == nullptr && pipe.d_buf[1] == nullptr, "no device stage buffers allocated");
        check(pipe.copy_stream() != nullptr, "non-null copy stream");

        int chunk_idx = 0;
        for (size_t done = 0; done < kTotal; done += kChunk, ++chunk_idx) {
            const size_t n = std::min(kChunk, kTotal - done);
            check(pipe.wait_current(err), "wait_current succeeds");
            uint8_t* h = pipe.host_buf();
            check(h == pipe.h_buf[chunk_idx & 1], "alternates between slot 0 and slot 1");
            std::memcpy(h, src.data() + done, n);
            check(pipe.copy_h2d(dst.data() + done, h, n, err, "cudaMemcpy H2D"), "copy_h2d succeeds");
            check(pipe.commit_slot(err), "commit_slot succeeds");
        }
        check(pipe.sync(err, "cudaStreamSynchronize (test)"), "final sync succeeds");

        const auto& c = strata_mock_cuda::counters();
        check(c.host_alloc_calls == 2, "exactly 2 host allocs");
        check(c.device_alloc_calls == 0, "0 device allocs");
        check(c.stream_create_calls == 1, "1 copy stream created");
        check(c.event_create_calls == 2, "2 completion events created");
        check(c.memcpy_async_calls == 6, "6 async H2D copies issued");
        check(c.memcpy_async_nonnull_stream_calls == 6, "all 6 async copies on non-null stream");
        check(c.memcpy_sync_calls == 0, "0 sync copies in async mode");
        check(c.event_record_calls == 6, "6 event records (1 per chunk)");
        // Chunks 0 and 1 find idle slots; chunks 2, 3, 4, 5 wait on their slot's event.
        check(c.event_sync_calls == 4, "4 event synchronizes for slot reuse");
        check(c.stream_sync_calls == 1, "1 final stream synchronize");
    }
    check(std::memcmp(dst.data(), src.data(), kTotal) == 0, "destination bytes match source bit-for-bit");
    check_zero_leaks("async_host_only");
}

void test_async_repack_device_stage_and_release() {
    std::fprintf(stderr, "[test_async_repack_device_stage_and_release]\n");
    reset_mock();

    constexpr size_t kChunk = 2048;
    constexpr int kMats = 4;
    std::vector<uint8_t> src(kChunk * kMats);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 73u + 5u) & 0xFFu);
    std::vector<uint8_t> repacked(kChunk * kMats, 0);
    std::vector<uint8_t> experts_dst(kChunk * 2, 0);

    std::string err;
    {
        strata::q4lite::AsyncStagingPipe pipe;
        check(pipe.init(kChunk, true, err), "init 2-slot host+device succeeds");
        check(pipe.async_mode && pipe.has_dev_stage, "async_mode and has_dev_stage both true");
        check(pipe.d_buf[0] != nullptr && pipe.d_buf[1] != nullptr && pipe.d_buf[0] != pipe.d_buf[1],
              "two distinct device stage buffers allocated");

        for (int m = 0; m < kMats; ++m) {
            check(pipe.wait_current(err), "wait_current for mat succeeds");
            uint8_t* h = pipe.host_buf();
            uint8_t* d = pipe.dev_buf();
            check(h == pipe.h_buf[m & 1] && d == pipe.d_buf[m & 1], "host and device slots stay paired");
            std::memcpy(h, src.data() + static_cast<size_t>(m) * kChunk, kChunk);
            check(pipe.copy_h2d(d, h, kChunk, err, "cudaMemcpy H2D (S8_K stage)"), "H2D to dev stage succeeds");
            // Simulate stream-ordered repack_s8 reading d and writing transformed bytes on pipe.copy_stream().
            check(pipe.copy_stream() != nullptr, "repack_s8 receives non-null copy stream");
            for (size_t j = 0; j < kChunk; ++j) {
                repacked[static_cast<size_t>(m) * kChunk + j] = static_cast<uint8_t>(d[j] ^ 0xA5u);
            }
            check(pipe.commit_slot(err), "commit_slot after repack succeeds");
        }
        check(pipe.sync(err, "repack_s8 (inline)"), "single sync after all matrices succeeds");
        pipe.release_device_buffers();
        check(!pipe.has_dev_stage && pipe.d_buf[0] == nullptr && pipe.d_buf[1] == nullptr,
              "release_device_buffers frees both device buffers");
        check(strata_mock_cuda::counters().live_device_allocs.empty(), "zero live device allocs after release_device_buffers");
        check(pipe.async_mode && pipe.h_buf[0] != nullptr && pipe.h_buf[1] != nullptr && pipe.stream != nullptr,
              "host buffers, stream, and events stay alive for subsequent expert upload");

        // Reuse the same pipe for expert upload.
        for (int c_idx = 0; c_idx < 2; ++c_idx) {
            check(pipe.wait_current(err), "wait_current for experts succeeds");
            uint8_t* h = pipe.host_buf();
            std::memcpy(h, src.data() + static_cast<size_t>(c_idx) * kChunk, kChunk);
            check(pipe.copy_h2d(experts_dst.data() + static_cast<size_t>(c_idx) * kChunk, h, kChunk, err, "cudaMemcpy H2D (experts)"),
                  "experts H2D succeeds");
            check(pipe.commit_slot(err), "experts commit_slot succeeds");
        }
        check(pipe.sync(err, "cudaStreamSynchronize (experts)"), "experts sync succeeds");
    }

    for (size_t i = 0; i < src.size(); ++i) {
        if (repacked[i] != static_cast<uint8_t>(src[i] ^ 0xA5u)) {
            check(false, "repacked output matches expected bytes");
        }
    }
    check(true, "repacked output matches expected bytes");
    check(std::memcmp(experts_dst.data(), src.data(), kChunk * 2) == 0, "experts output matches source");
    check_zero_leaks("async_repack");
}

void run_fallback_case(const char* label, bool need_dev, void (*arm_failure)()) {
    std::fprintf(stderr, "[fallback: %s]\n", label);
    reset_mock();
    arm_failure();

    constexpr size_t kChunk = 1024;
    constexpr size_t kTotal = kChunk * 3 + 123;
    std::vector<uint8_t> src(kTotal);
    for (size_t i = 0; i < kTotal; ++i) src[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
    std::vector<uint8_t> dst(kTotal, 0);

    std::string err;
    {
        strata::q4lite::AsyncStagingPipe pipe;
        check(pipe.init(kChunk, need_dev, err), "init falls back to 1-slot sync without failing");
        check(!pipe.async_mode, "async_mode is false after fallback");
        check(pipe.h_buf[0] != nullptr && pipe.h_buf[1] == nullptr, "only slot 0 host buffer allocated");
        check(pipe.has_dev_stage == need_dev, "has_dev_stage matches request");
        if (need_dev) {
            check(pipe.d_buf[0] != nullptr && pipe.d_buf[1] == nullptr, "only slot 0 device buffer allocated");
        } else {
            check(pipe.d_buf[0] == nullptr && pipe.d_buf[1] == nullptr, "no device buffers allocated");
        }
        check(pipe.stream == nullptr && pipe.done[0] == nullptr && pipe.done[1] == nullptr,
              "no stream or events retained in 1-slot fallback");
        check(pipe.copy_stream() == nullptr, "copy_stream() is nullptr in 1-slot fallback");

        for (size_t done = 0; done < kTotal; done += kChunk) {
            const size_t n = std::min(kChunk, kTotal - done);
            check(pipe.wait_current(err), "wait_current is no-op in 1-slot fallback");
            uint8_t* h = pipe.host_buf();
            check(h == pipe.h_buf[0], "always uses slot 0 in fallback");
            std::memcpy(h, src.data() + done, n);
            if (need_dev) {
                uint8_t* d = pipe.dev_buf();
                check(d == pipe.d_buf[0], "always uses dev slot 0 in fallback");
                check(pipe.copy_h2d(d, h, n, err, "cudaMemcpy H2D (S8_K stage)"), "sync copy to dev stage succeeds");
                std::memcpy(dst.data() + done, d, n);
            } else {
                check(pipe.copy_h2d(dst.data() + done, h, n, err, "cudaMemcpy H2D"), "sync copy succeeds");
            }
            check(pipe.commit_slot(err), "commit_slot is no-op in 1-slot fallback");
        }
        check(pipe.sync(err, "sync"), "sync succeeds in 1-slot fallback");

        const auto& c = strata_mock_cuda::counters();
        check(c.memcpy_sync_calls == 4, "all 4 chunks used synchronous cudaMemcpy");
        check(c.memcpy_async_calls == 0, "0 async copies in 1-slot fallback");
        if (need_dev) {
            check(c.stream_sync_calls >= 1, "sync synchronizes default stream when has_dev_stage is true");
        }
    }
    check(std::memcmp(dst.data(), src.data(), kTotal) == 0, "1-slot fallback transfer is bit-exact");
    check_zero_leaks(label);
}

void test_slot0_fatal_failures() {
    std::fprintf(stderr, "[test_slot0_fatal_failures]\n");

    reset_mock();
    strata_mock_cuda::counters().fail_host_alloc_on = 1;
    {
        std::string err;
        strata::q4lite::AsyncStagingPipe pipe;
        check(!pipe.init(1024, false, err, "stage buffer"), "slot 0 host alloc failure returns false");
        check(err.rfind("stage buffer:", 0) == 0, "preserves host error prefix");
    }
    check_zero_leaks("slot0_host_fail");

    reset_mock();
    strata_mock_cuda::counters().fail_device_alloc_on = 1;
    {
        std::string err;
        strata::q4lite::AsyncStagingPipe pipe;
        check(!pipe.init(1024, true, err, "cudaMallocHost (stage)", "cudaMalloc (S8_K repack stage)"),
              "slot 0 dev alloc failure returns false");
        check(err.rfind("cudaMalloc (S8_K repack stage):", 0) == 0, "preserves dev error prefix");
    }
    check_zero_leaks("slot0_dev_fail");
}

void test_error_path_sync_before_free() {
    std::fprintf(stderr, "[test_error_path_sync_before_free]\n");
    reset_mock();

    constexpr size_t kChunk = 1024;
    std::vector<uint8_t> dst(kChunk, 0);
    std::string err;
    {
        strata::q4lite::AsyncStagingPipe pipe;
        check(pipe.init(kChunk, true, err), "init succeeds");
        check(pipe.wait_current(err), "wait slot 0");
        std::memset(pipe.host_buf(), 0x5A, kChunk);
        check(pipe.copy_h2d(dst.data(), pipe.host_buf(), kChunk, err, "cudaMemcpy H2D"), "queue chunk 0");
        check(pipe.commit_slot(err), "mark slot 0 busy");
        check(strata_mock_cuda::counters().stream_sync_calls == 0, "no stream sync before error return");
        // Simulate early return on read_at error while slot 0 is busy: destructor must sync before freeing.
    }
    check(strata_mock_cuda::counters().stream_sync_calls == 1, "destructor synchronized busy stream before freeing staging memory");
    check_zero_leaks("error_path_sync");
}

void test_verify_upload_sync_before_d2h() {
    std::fprintf(stderr, "[test_verify_upload_sync_before_d2h]\n");
    reset_mock();

    constexpr size_t kChunk = 2048;
    std::vector<uint8_t> src(kChunk);
    for (size_t i = 0; i < kChunk; ++i) src[i] = static_cast<uint8_t>(i & 0xFFu);
    std::vector<uint8_t> dev(kChunk, 0);
    std::vector<uint8_t> back(kChunk, 0);

    std::string err;
    {
        strata::q4lite::AsyncStagingPipe pipe;
        check(pipe.init(kChunk, false, err), "init succeeds");
        check(pipe.wait_current(err), "wait_current");
        uint8_t* h = pipe.host_buf();
        std::memcpy(h, src.data(), kChunk);
        check(pipe.copy_h2d(dev.data(), h, kChunk, err, "cudaMemcpy H2D"), "async H2D");
        check(pipe.sync(err, "cudaStreamSynchronize (verify_upload)"), "sync before D2H readback");
        check(strata_mock_cuda::counters().stream_sync_calls == 1, "stream synced before D2H");
        check(cudaMemcpy(back.data(), dev.data(), kChunk, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H readback");
        check(std::memcmp(back.data(), h, kChunk) == 0, "verify_upload zero mismatches");
    }
    check_zero_leaks("verify_upload");
}

void test_coalesce_vram_run() {
    std::fprintf(stderr, "[test_coalesce_vram_run]\n");
    // 6 slabs in file order:
    //   idx 0, 1, 2: contiguous in both file_off and vmm_off, all <= P -> coalesce into 1 run of 300 B
    //   idx 3: contiguous in file_off, but vmm_off jumps (hotness-reordered) -> separate run of 100 B
    //   idx 4: host RAM slab (vmm_end > P) -> stops coalescing
    //   idx 5: VRAM slab after host slab, non-contiguous file_off -> separate run of 150 B
    const std::vector<uint32_t> by_file = {0, 1, 2, 3, 4, 5};
    const std::vector<uint64_t> body = {100, 100, 100, 100, 100, 150};
    const std::vector<uint64_t> file_off = {0, 100, 200, 300, 400, 600};
    const std::vector<uint64_t> vmm_off = {0, 100, 200, 500, 1000, 600};
    const std::vector<uint64_t> vmm_end = {100, 200, 300, 600, 1100, 750};
    const uint64_t P = 800;

    auto get_b = [&](uint32_t k) { return body[k]; };

    const auto r0 = strata::q4lite::coalesce_vram_run(
        by_file.data(), 0, by_file.size(), file_off.data(), vmm_off.data(), vmm_end.data(), P, get_b);
    check(r0.next_idx == 3 && r0.bytes == 300, "coalesces 3 contiguous VRAM slabs (300 B)");

    const auto r1 = strata::q4lite::coalesce_vram_run(
        by_file.data(), 3, by_file.size(), file_off.data(), vmm_off.data(), vmm_end.data(), P, get_b);
    check(r1.next_idx == 4 && r1.bytes == 100, "stops before host slab (vmm_end > P)");

    // Non-contiguous file_off breaks coalescing even if vmm_off is contiguous
    const std::vector<uint32_t> by_file2 = {0, 1};
    const std::vector<uint64_t> body2 = {100, 100};
    const std::vector<uint64_t> file_off2 = {0, 200};
    const std::vector<uint64_t> vmm_off2 = {0, 100};
    const std::vector<uint64_t> vmm_end2 = {100, 200};
    const auto r2 = strata::q4lite::coalesce_vram_run(
        by_file2.data(), 0, by_file2.size(), file_off2.data(), vmm_off2.data(), vmm_end2.data(), P,
        [&](uint32_t k) { return body2[k]; });
    check(r2.next_idx == 1 && r2.bytes == 100, "does not coalesce when file_off is non-contiguous");
}

}  // namespace

int main() {
    test_async_host_only_ping_pong();
    test_async_repack_device_stage_and_release();

    run_fallback_case("2nd_host_alloc_fail", false, [] { strata_mock_cuda::counters().fail_host_alloc_on = 2; });
    run_fallback_case("2nd_dev_alloc_fail", true, [] { strata_mock_cuda::counters().fail_device_alloc_on = 2; });
    run_fallback_case("stream_create_fail", true, [] { strata_mock_cuda::counters().fail_stream_create_on = 1; });
    run_fallback_case("event0_create_fail", false, [] { strata_mock_cuda::counters().fail_event_create_on = 1; });
    run_fallback_case("event1_create_fail", true, [] { strata_mock_cuda::counters().fail_event_create_on = 2; });

    test_slot0_fatal_failures();
    test_error_path_sync_before_free();
    test_verify_upload_sync_before_d2h();
    test_coalesce_vram_run();

    std::fprintf(stderr, "q4_staging_test: all %d checks passed\n", g_checks);
    return 0;
}
