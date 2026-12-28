// q4_elastic_async_test: CPU-only regression test for ElasticExperts async drain republishing
// and device-side d_usage_snap decoupling.
// Compiles production q4_elastic.cu against mock_cuda and a mock VMM/file backend.
#include <cuda_runtime.h>

// Minimal CUDA runtime declarations needed by headers transitively included via q4_elastic.hpp -> q4_model.hpp.
struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
enum cudaLaunchAttributeID { cudaLaunchAttributeProgrammaticStreamSerialization = 3 };
struct cudaLaunchAttributeValue { int programmaticStreamSerializationAllowed = 0; };
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id = cudaLaunchAttributeProgrammaticStreamSerialization;
    cudaLaunchAttributeValue val{};
};
struct cudaLaunchConfig_t {
    dim3 gridDim{};
    dim3 blockDim{};
    size_t dynamicSmemBytes = 0;
    cudaStream_t stream = nullptr;
    cudaLaunchAttribute* attrs = nullptr;
    unsigned int numAttrs = 0;
};
enum cudaLimit { cudaLimitPersistingL2CacheSize = 6 };
enum cudaAccessProperty { cudaAccessPropertyNormal = 0, cudaAccessPropertyPersisting = 2 };
enum cudaStreamAttrID { cudaStreamAttributeAccessPolicyWindow = 1 };
struct cudaAccessPolicyWindow {
    void* base_ptr = nullptr;
    size_t num_bytes = 0;
    float hitRatio = 0.0f;
    cudaAccessProperty hitProp = cudaAccessPropertyNormal;
    cudaAccessProperty missProp = cudaAccessPropertyNormal;
};
struct cudaStreamAttrValue { cudaAccessPolicyWindow accessPolicyWindow{}; };
template <typename F> inline cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename... KA, typename... A> inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, void (*)(KA...), A...) { return cudaSuccess; }
inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) { return cudaSuccess; }

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

#include "q4_model.hpp"
#include "strata/core/vmm.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/q4lite/q4_file.hpp"

// Expose ElasticExperts::p_ and StrataFileReader/Q4File internals strictly within this white-box unit test.
#define private public
#include "q4_elastic.hpp"
#undef private

#include "q4_elastic.cu"

namespace {

constexpr uint64_t kKiB = 1024ull;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kGran = 2 * kMiB;

struct FakeVmmState {
    bool available = true;
    uint64_t gran = kGran;
    strata::core::VmmChunk next_driver_handle = 1000;
    std::set<strata::core::VmmChunk> live_driver_chunks;
    int bad_free_calls = 0;

    void reset() {
        available = true;
        gran = kGran;
        next_driver_handle = 1000;
        live_driver_chunks.clear();
        bad_free_calls = 0;
    }
};

FakeVmmState& fake_vmm() {
    static FakeVmmState s;
    return s;
}

struct FakeFileStore {
    std::vector<uint8_t> sec4_bytes;
    uint64_t sec4_base = 65536;
};

FakeFileStore& fake_file_store() {
    static FakeFileStore s;
    return s;
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

void reset_mock_cuda(size_t free_bytes = 8 * kGiB, size_t total_bytes = 16 * kGiB) {
    auto& c = strata_mock_cuda::counters();
    c.host_alloc_calls = 0;
    c.host_free_calls = 0;
    c.fail_host_alloc_on = -1;
    c.device_alloc_calls = 0;
    c.device_free_calls = 0;
    c.fail_device_alloc_on = -1;
    c.fail_device_free_on = -1;
    c.stream_sync_calls = 0;
    c.fail_stream_sync_on = -1;
    c.device_sync_calls = 0;
    c.fail_device_sync_on = -1;
    c.stream_create_calls = 0;
    c.stream_destroy_calls = 0;
    c.fail_stream_create_on = -1;
    c.memcpy_sync_calls = 0;
    c.memcpy_async_calls = 0;
    c.memcpy_async_nonnull_stream_calls = 0;
    c.fail_memcpy_sync_on = -1;
    c.fail_memcpy_async_on = -1;
    c.event_create_calls = 0;
    c.event_destroy_calls = 0;
    c.event_record_calls = 0;
    c.event_sync_calls = 0;
    c.fail_event_create_on = -1;
    c.fail_event_record_on = -1;
    c.fail_event_sync_on = -1;
    c.on_set_device = nullptr;
    c.on_stream_query = nullptr;
    c.on_graph_launch = nullptr;
    c.on_memcpy_async = nullptr;
    c.on_memset_async = nullptr;
    c.on_event_record = nullptr;
    c.on_stream_wait_event = nullptr;
    c.on_event_query = nullptr;
    c.mem_free_bytes = free_bytes;
    c.mem_total_bytes = total_bytes;
    c.mem_get_info_err = cudaSuccess;
    c.mem_get_info_calls = 0;
    c.memset_calls = 0;
}

uint32_t slab_magic(uint32_t expert_k, uint32_t word_idx) {
    return 0xA5000000u | ((expert_k & 0xFFu) << 16) | (word_idx & 0xFFFFu);
}

bool check_slab_bytes(const uint8_t* ptr, uint32_t expert_k, size_t body_bytes) {
    if (!ptr || body_bytes < 16) return false;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(ptr);
    const size_t nw = body_bytes / 4;
    return w[0] == slab_magic(expert_k, 0) &&
           w[nw / 2] == slab_magic(expert_k, static_cast<uint32_t>(nw / 2)) &&
           w[nw - 1] == slab_magic(expert_k, static_cast<uint32_t>(nw - 1));
}

}  // namespace

// ---- Minimal mock definitions for VMM, DirectFile, StrataFileReader, Q4File, and GpuModel ----
namespace strata::core {

bool vmm_available() { return fake_vmm().available; }
uint64_t vmm_granularity() { return fake_vmm().available ? fake_vmm().gran : 0; }

VmmChunk vmm_chunk_new() {
    auto& s = fake_vmm();
    if (!s.available) return 0;
    const VmmChunk h = s.next_driver_handle++;
    s.live_driver_chunks.insert(h);
    return h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h == 0) return;
    auto& s = fake_vmm();
    if (s.live_driver_chunks.erase(h) == 0) ++s.bad_free_calls;
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    auto& s = fake_vmm();
    if (!s.available || bytes == 0) return false;
    const uint64_t n = (bytes + s.gran - 1) / s.gran;
    void* mem = std::calloc(static_cast<size_t>(n * s.gran), 1);
    if (!mem) return false;
    base_ = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(mem));
    h_.assign(static_cast<size_t>(n), 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    for (int64_t i = 0; i < chunks(); ++i) {
        const VmmChunk h = unmap(i);
        if (h != 0) vmm_chunk_free(h);
    }
    std::free(reinterpret_cast<void*>(static_cast<uintptr_t>(base_)));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    h_[static_cast<size_t>(i)] = h;
    return true;
}

bool VmmRange::set_access(int64_t, int64_t) { return true; }

bool VmmRange::commit_run(int64_t, int64_t) { return true; }

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const VmmChunk h = h_[static_cast<size_t>(i)];
    h_[static_cast<size_t>(i)] = 0;
    return h;
}

}  // namespace strata::core

namespace strata::platform {
DirectFile::DirectFile() = default;
DirectFile::~DirectFile() = default;
bool DirectFile::open(const std::string&, std::string&) { return false; }
void DirectFile::close() {}
bool DirectFile::is_open() const { return false; }
uint32_t DirectFile::sector_alignment() const { return 4096; }
bool DirectFile::submit_batch(const ReadRequest*, size_t, std::string& err) { err = "unused"; return false; }
int DirectFile::wait(Completion*, int, int) { return 0; }
}  // namespace strata::platform

namespace strata::artifact {
void StrataFileReader::close() { fp_ = nullptr; }
bool StrataFileReader::read_at(uint64_t abs_offset, void* dst, size_t bytes, std::string& err) const {
    const auto& fs = fake_file_store();
    if (abs_offset < fs.sec4_base) { err = "read before sec4"; return false; }
    const uint64_t rel = abs_offset - fs.sec4_base;
    if (rel + bytes > fs.sec4_bytes.size()) { err = "read past sec4"; return false; }
    std::memcpy(dst, fs.sec4_bytes.data() + rel, bytes);
    return true;
}
}  // namespace strata::artifact

namespace strata::q4lite {

bool Q4File::validate_directory(std::string&) const { return true; }

void GpuModel::release() {
    if (d_experts) { cudaFree(d_experts); d_experts = nullptr; }
    if (vram_slab_tab_) { cudaFree(vram_slab_tab_); vram_slab_tab_ = nullptr; }
    d_vram_slab_ptrs = nullptr;
    d_slab_ptrs = nullptr;
    d_sec4 = nullptr;
    if (d_usage) { cudaFree(d_usage); d_usage = nullptr; }
    experts.clear();
    expert_in_vram.clear();
    rdna23_host_slabs.clear();
    rdna23_vram_slabs.clear();
}

bool GpuModel::sync_rdna23_slab_split(std::string& err) {
    const size_t n = rdna23_vram_slabs.size();
    if (n == 0) return true;
    if (!vram_slab_tab_) {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&vram_slab_tab_), n * sizeof(void*));
        if (e != cudaSuccess) { err = "cudaMalloc (rdna23 vram slab table)"; return false; }
    }
    cudaError_t e = cudaMemcpy(vram_slab_tab_, rdna23_vram_slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = "cudaMemcpy (rdna23 vram slab table)"; return false; }
    d_vram_slab_ptrs = vram_slab_tab_;
    return true;
}

}  // namespace strata::q4lite

namespace {

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_bad; } } while (0)

// Exact mirror of SpecMoEOffEngine::sync_slabs (engine/src/q4lite/q4_specmoeoff.cu:L650-L662, called at q4_engine.cu:L980).
struct SyncSlabsMirror {
    std::vector<const uint8_t*> host_slabs;
    void sync_slabs(const strata::q4lite::GpuModel& model) {
        const size_t n = model.experts.size();
        host_slabs.resize(n);
        const bool has_host = model.rdna23_host_slabs.size() == n;
        for (size_t k = 0; k < n; ++k) {
            host_slabs[k] = has_host ? model.rdna23_host_slabs[k] : nullptr;
        }
    }
};

struct TestFixture {
    static constexpr int kLayers = 2;
    static constexpr int kExpPerLayer = 8;
    static constexpr int kTotalExp = kLayers * kExpPerLayer;   // 16 experts
    static constexpr uint32_t kSlabBytes = 512 * kKiB;         // 512 KiB each -> 8 MiB total = 4 VMM chunks

    strata::q4lite::Q4File qf;
    strata::q4lite::GpuModel model;
    strata::q4lite::ElasticExperts elastic;
    cudaStream_t compute_stream = nullptr;

    bool init(uint64_t vram_cap_bytes = 4 * kMiB,
              uint64_t ram_budget_bytes = 6 * kMiB,
              uint64_t kv_reserve_bytes = 2 * kMiB,
              uint64_t test_pin_limit_bytes = 0) {
        model.cfg.n_layers = kLayers;
        model.cfg.n_exp = kExpPerLayer;

        auto& fs = fake_file_store();
        fs.sec4_base = 65536;
        fs.sec4_bytes.assign(static_cast<size_t>(kTotalExp) * kSlabBytes, 0);

        // Populate Q4File's manifest and section directory directly for CPU-only testing.
        auto& man = const_cast<strata::q4lite::Manifest&>(qf.man());
        man.n_moe = kLayers;
        man.n_experts_per_layer = kExpPerLayer;
        man.cfg = model.cfg;

        auto& rd = const_cast<strata::artifact::StrataFileReader&>(qf.reader());
        auto& hdr = const_cast<strata::artifact::StrataHeader&>(rd.header());
        hdr.sections[4].file_offset = fs.sec4_base;
        hdr.sections[4].byte_length = fs.sec4_bytes.size();

        auto& dir = const_cast<std::vector<strata::artifact::StrataExpertEntry>&>(rd.expert_directory());
        dir.clear();
        dir.reserve(kTotalExp);
        for (int il = 0; il < kLayers; ++il) {
            for (int eid = 0; eid < kExpPerLayer; ++eid) {
                const uint32_t k = static_cast<uint32_t>(il * kExpPerLayer + eid);
                strata::artifact::StrataExpertEntry en{};
                en.expert_id = static_cast<uint16_t>(eid);
                en.gu_code_id = 4;
                en.dn_code_id = 4;
                en.body_offset = static_cast<uint64_t>(k) * kSlabBytes;
                en.body_bytes = kSlabBytes;
                en.dn_offset = kSlabBytes / 2;
                dir.push_back(en);

                uint32_t* w = reinterpret_cast<uint32_t*>(fs.sec4_bytes.data() + en.body_offset);
                const size_t nw = kSlabBytes / 4;
                for (size_t wi = 0; wi < nw; ++wi) w[wi] = slab_magic(k, static_cast<uint32_t>(wi));
            }
        }

        strata::q4lite::ElasticOptions opt;
        opt.floor_bytes = 0;
        opt.vram_cap_bytes = vram_cap_bytes;
        opt.ram_budget_bytes = ram_budget_bytes;
        opt.kv_reserve_bytes = kv_reserve_bytes;
        opt.swaps_per_round = 4;
        opt.test_pin_limit_bytes = test_pin_limit_bytes;
        opt.quiet = true;

        std::string err;
        if (!elastic.init(qf, model, opt, err)) {
            std::fprintf(stderr, "TestFixture::init failed: %s\n", err.c_str());
            return false;
        }
        return cudaStreamCreate(&compute_stream) == cudaSuccess;
    }

    void teardown() {
        if (compute_stream) {
            cudaStreamDestroy(compute_stream);
            compute_stream = nullptr;
        }
        elastic.release();
        model.release();
    }

    bool is_async_stage_ptr(const uint8_t* p) const {
        const auto* I = elastic.p_;
        if (!I || !I->async_stage || !p) return false;
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(I->async_stage);
        const uintptr_t hi = lo + static_cast<size_t>(strata::q4lite::ElasticExperts::Impl::kMaxAsyncSwaps) * I->async_stage_stride;
        return a >= lo && a < hi;
    }

    // Verify all routing tables, VRAM/host split arrays, SyncSlabsMirror, and slab bytes match off[]/end[].
    void verify_consistency() const {
        const auto& I = *elastic.p_;
        const uint64_t prefix = I.prefix_bytes(elastic.mapped_chunks(), elastic.granularity());
        const uint8_t* vbase = I.range.base();
        SyncSlabsMirror mirror;
        mirror.sync_slabs(model);

        for (int k = 0; k < kTotalExp; ++k) {
            const size_t z = static_cast<size_t>(k);
            const bool in_vram = I.end[z] <= prefix;
            const uint8_t* expected = in_vram ? (vbase + I.off[z]) : I.ap_dev(I.off[z]);

            CHECK(I.h_tab[z] == expected);
            CHECK(I.d_tab[z] == expected);
            CHECK(model.expert_in_vram[z] == (in_vram ? 1 : 0));
            CHECK(model.rdna23_vram_slabs[z] == (in_vram ? expected : nullptr));
            CHECK(model.rdna23_host_slabs[z] == (in_vram ? nullptr : expected));
            CHECK(model.d_vram_slab_ptrs != nullptr);
            CHECK(model.d_vram_slab_ptrs[z] == (in_vram ? expected : nullptr));

            CHECK(!is_async_stage_ptr(I.h_tab[z]));
            CHECK(!is_async_stage_ptr(I.d_tab[z]));
            CHECK(!is_async_stage_ptr(model.rdna23_vram_slabs[z]));
            CHECK(!is_async_stage_ptr(model.rdna23_host_slabs[z]));
            CHECK(!is_async_stage_ptr(mirror.host_slabs[z]));

            // Check SpecMoEOffEngine::sync_slabs mirror sees exact host slab pointer and bytes.
            if (in_vram) {
                CHECK(mirror.host_slabs[z] == nullptr);
            } else {
                CHECK(mirror.host_slabs[z] == expected);
                CHECK(check_slab_bytes(mirror.host_slabs[z], static_cast<uint32_t>(k), kSlabBytes));
            }
            CHECK(check_slab_bytes(expected, static_cast<uint32_t>(k), kSlabBytes));
        }
    }

    // Drive ElasticExperts into target async state (DemoteCopy, PromoteCopy, or FinalizeA) with active swaps.
    bool drive_to_state(strata::q4lite::ElasticExperts::Impl::AsyncState target) {
        auto& I = *elastic.p_;
        auto& c = strata_mock_cuda::counters();
        std::string err;

        // First tick initializes async resources and seeds prev_n.
        // Record heavy routing picks on host experts (indices 8..11: layer 1, eid 0..3) and zero on card experts (0..3).
        const int hot_ridx[8] = {0, 1, 2, 3, 0, 1, 2, 3};
        for (int r = 0; r < 10; ++r) {
            strata::q4lite::elastic_count_route(hot_ridx, 8, /*il=*/1, kExpPerLayer, model.d_usage, compute_stream);
        }

        // Advance Idle -> UsageInFlight (needs tokens_pending >= 256).
        c.on_event_query = [](cudaEvent_t) { return cudaSuccess; };
        if (!elastic.tick(300, compute_stream, err)) return false;   // prev_n = 300
        if (!elastic.tick(1, compute_stream, err)) return false;     // tokens_pending = 300 -> Idle -> UsageInFlight
        CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::UsageInFlight);

        // UsageInFlight -> DemoteCopy
        if (!elastic.tick(1, compute_stream, err)) return false;
        CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::DemoteCopy);
        CHECK(!I.active_swaps.empty());
        if (target == strata::q4lite::ElasticExperts::Impl::AsyncState::DemoteCopy) {
            c.on_event_query = [](cudaEvent_t) { return cudaErrorNotReady; };
            return true;
        }

        // DemoteCopy -> PromoteCopy
        if (!elastic.tick(1, compute_stream, err)) return false;
        CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::PromoteCopy);
        CHECK(!I.active_swaps.empty());
        if (target == strata::q4lite::ElasticExperts::Impl::AsyncState::PromoteCopy) {
            c.on_event_query = [](cudaEvent_t) { return cudaErrorNotReady; };
            return true;
        }

        // PromoteCopy -> FinalizeA
        if (!elastic.tick(1, compute_stream, err)) return false;
        CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::FinalizeA);
        CHECK(!I.active_swaps.empty());
        c.on_event_query = [](cudaEvent_t) { return cudaErrorNotReady; };
        return target == strata::q4lite::ElasticExperts::Impl::AsyncState::FinalizeA;
    }
};

// 1. Drain + republish across DemoteCopy, PromoteCopy, and FinalizeA when take() fails on RAM budget exhaustion (lo < arena_lo).
void test_drain_republish_on_ram_budget_exhaustion() {
    using AS = strata::q4lite::ElasticExperts::Impl::AsyncState;
    const AS states[3] = {AS::DemoteCopy, AS::PromoteCopy, AS::FinalizeA};

    for (AS target : states) {
        fake_vmm().reset();
        reset_mock_cuda();

        TestFixture f;
        // 2 chunks mapped (4 MiB), kv_reserve = 2 MiB -> arena_lo = 2 MiB, arena_hi = 8 MiB.
        CHECK(f.init(/*vram_cap=*/4 * kMiB, /*ram_budget=*/6 * kMiB, /*kv_reserve=*/2 * kMiB));
        CHECK(f.elastic.mapped_chunks() == 2);
        CHECK(f.elastic.p_->arena_lo == 2 * kMiB);

        CHECK(f.drive_to_state(target));
        const auto off_before = f.elastic.p_->off;
        const auto end_before = f.elastic.p_->end;
        const uint64_t swaps_before = f.elastic.p_->swaps;

        // take(2) requests new_mapped = 0 -> lo = 0 < arena_lo (2 MiB) -> returns false at L676.
        std::vector<unsigned long long> out;
        CHECK(!f.elastic.take(2, out));
        CHECK(out.empty());
        CHECK(f.elastic.mapped_chunks() == 2);
        CHECK(f.elastic.p_->async_st == AS::Idle);
        CHECK(f.elastic.p_->active_swaps.empty());

        if (target == AS::DemoteCopy) {
            // Unstarted promotion aborted cleanly without mutating off[]/end[].
            CHECK(f.elastic.p_->off == off_before);
            CHECK(f.elastic.p_->end == end_before);
            CHECK(f.elastic.p_->swaps == swaps_before);
        } else {
            // PromoteCopy and FinalizeA completed swap and republished all tables.
            CHECK(f.elastic.p_->off != off_before);
            CHECK(f.elastic.p_->end != end_before);
            CHECK(f.elastic.p_->swaps > swaps_before);
        }

        // Verify all tables, SpecMoEOffEngine::sync_slabs mirror, and slab bytes match off[]/end[] with no async_stage pointers.
        f.verify_consistency();

        f.teardown();
        CHECK(strata_mock_cuda::counters().live_device_allocs.empty());
        CHECK(strata_mock_cuda::counters().live_host_allocs.empty());
        CHECK(strata_mock_cuda::counters().live_streams.empty());
        CHECK(strata_mock_cuda::counters().live_events.empty());
        CHECK(fake_vmm().live_driver_chunks.empty());
        CHECK(fake_vmm().bad_free_calls == 0);
    }
}

// 2. Drain + republish when take() fails on cudaMallocHost failure, cudaMemcpy D2H failure, and cudaDeviceSynchronize failure.
void test_drain_republish_on_cuda_failures() {
    using AS = strata::q4lite::ElasticExperts::Impl::AsyncState;
    const AS states[3] = {AS::DemoteCopy, AS::PromoteCopy, AS::FinalizeA};

    // Part A: take(1) fails on D2H cudaMemcpy (L681) after drain_async publishes.
    for (AS target : states) {
        fake_vmm().reset();
        reset_mock_cuda();

        TestFixture f;
        CHECK(f.init(/*vram_cap=*/4 * kMiB, /*ram_budget=*/6 * kMiB, /*kv_reserve=*/2 * kMiB));
        CHECK(f.drive_to_state(target));

        auto& c = strata_mock_cuda::counters();
        // publish() inside drain_async does 2 sync memcpys (d_tab + vram_slab_tab_) for PromoteCopy/FinalizeA, and 0 for DemoteCopy.
        const int publish_memcpys = (target == AS::DemoteCopy) ? 0 : 2;
        c.fail_memcpy_sync_on = c.memcpy_sync_calls + publish_memcpys + 1;

        std::vector<unsigned long long> out;
        CHECK(!f.elastic.take(1, out));
        CHECK(out.empty());
        CHECK(f.elastic.mapped_chunks() == 2);
        CHECK(f.elastic.p_->async_st == AS::Idle);

        c.fail_memcpy_sync_on = -1;
        f.verify_consistency();
        f.teardown();
        CHECK(c.live_device_allocs.empty());
        CHECK(c.live_host_allocs.empty());
    }

    // Part B: take(1) fails on cudaDeviceSynchronize (L615) after drain_async publishes.
    for (AS target : states) {
        fake_vmm().reset();
        reset_mock_cuda();

        TestFixture f;
        CHECK(f.init(/*vram_cap=*/4 * kMiB, /*ram_budget=*/6 * kMiB, /*kv_reserve=*/2 * kMiB));
        CHECK(f.drive_to_state(target));

        auto& c = strata_mock_cuda::counters();
        // drain_async calls cudaDeviceSynchronize once (call +1); take() calls cudaDeviceSynchronize at L614 (call +2).
        c.fail_device_sync_on = c.device_sync_calls + 2;

        std::vector<unsigned long long> out;
        CHECK(!f.elastic.take(1, out));
        CHECK(out.empty());
        CHECK(f.elastic.p_->async_st == AS::Idle);

        c.fail_device_sync_on = -1;
        f.verify_consistency();
        f.teardown();
        CHECK(c.live_device_allocs.empty());
        CHECK(c.live_host_allocs.empty());
    }

    // Part C: take(1) fails on cudaMallocHost (L670) when all experts initially fit on card (I.arena == nullptr).
    {
        fake_vmm().reset();
        reset_mock_cuda();

        TestFixture f;
        // All 4 chunks (8 MiB) fit on card, test_pin_limit_bytes = 1 forces I.arena == nullptr in init().
        CHECK(f.init(/*vram_cap=*/8 * kMiB, /*ram_budget=*/0, /*kv_reserve=*/0, /*test_pin_limit_bytes=*/1));
        CHECK(f.elastic.mapped_chunks() == 4);
        CHECK(f.elastic.p_->arena == nullptr);

        auto& c = strata_mock_cuda::counters();
        c.fail_host_alloc_on = c.host_alloc_calls + 1;

        std::vector<unsigned long long> out;
        CHECK(!f.elastic.take(1, out));
        CHECK(out.empty());
        CHECK(f.elastic.mapped_chunks() == 4);
        CHECK(f.elastic.p_->arena == nullptr);

        c.fail_host_alloc_on = -1;
        f.verify_consistency();
        f.teardown();
        CHECK(c.live_device_allocs.empty());
        CHECK(c.live_host_allocs.empty());
        CHECK(fake_vmm().live_driver_chunks.empty());
    }
}

// 3. Usage snapshot stream ordering, zero waits on compute stream s, fixed d_usage address, and concurrent count integrity.
void test_usage_snapshot_stream_ordering_and_integrity() {
    fake_vmm().reset();
    reset_mock_cuda();

    TestFixture f;
    CHECK(f.init(/*vram_cap=*/4 * kMiB, /*ram_budget=*/6 * kMiB, /*kv_reserve=*/2 * kMiB));

    float* const initial_d_usage = f.model.d_usage;
    CHECK(initial_d_usage != nullptr);

    // First tick initializes async resources (no usage collection yet since tokens_pending == 0).
    std::string err;
    CHECK(f.elastic.tick(256, f.compute_stream, err));
    const auto& I = *f.elastic.p_;
    CHECK(I.d_usage_snap != nullptr);
    CHECK(I.d_usage_snap != initial_d_usage);
    CHECK(I.promo_stream != nullptr);
    CHECK(I.promo_stream != f.compute_stream);

    // Record window 1 routing picks on d_usage.
    const int ridx_win1[4] = {2, 2, 5, 7};
    strata::q4lite::elastic_count_route(ridx_win1, 4, /*il=*/0, TestFixture::kExpPerLayer, f.model.d_usage, f.compute_stream);

    struct TraceOp {
        enum Kind { MemcpyD2D, MemcpyD2H, Memset, EventRecord, StreamWait } kind;
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
        cudaStream_t stream = nullptr;
        cudaEvent_t event = nullptr;
    };
    std::vector<TraceOp> trace;
    auto& c = strata_mock_cuda::counters();
    const int syncs_before = c.stream_sync_calls;

    c.on_memcpy_async = [&](void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st) {
        if (k == cudaMemcpyDeviceToDevice) trace.push_back({TraceOp::MemcpyD2D, d, s, n, st, nullptr});
        else if (k == cudaMemcpyDeviceToHost) trace.push_back({TraceOp::MemcpyD2H, d, s, n, st, nullptr});
    };
    c.on_memset_async = [&](void* d, int, size_t n, cudaStream_t st) {
        trace.push_back({TraceOp::Memset, d, nullptr, n, st, nullptr});
    };
    c.on_event_record = [&](cudaEvent_t ev, cudaStream_t st) {
        trace.push_back({TraceOp::EventRecord, nullptr, nullptr, 0, st, ev});
    };
    c.on_stream_wait_event = [&](cudaStream_t st, cudaEvent_t ev) {
        trace.push_back({TraceOp::StreamWait, nullptr, nullptr, 0, st, ev});
    };

    // Trigger Idle -> UsageInFlight usage snapshot.
    CHECK(f.elastic.tick(1, f.compute_stream, err));
    CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::UsageInFlight);
    CHECK(f.model.d_usage == initial_d_usage);
    CHECK(c.stream_sync_calls == syncs_before);   // Zero cudaStreamSynchronize on s!

    // Verify exact 6-op sequence:
    // 0: D2D d_usage -> d_usage_snap on compute_stream
    // 1: Memset d_usage = 0 on compute_stream
    // 2: EventRecord ev_usage_ready on compute_stream
    // 3: StreamWaitEvent promo_stream waits on ev_usage_ready
    // 4: D2H d_usage_snap -> h_delta_pinned on promo_stream
    // 5: EventRecord ev_promo_done on promo_stream
    CHECK(trace.size() == 6);
    if (trace.size() == 6) {
        const size_t expected_bytes = static_cast<size_t>(TestFixture::kTotalExp) * sizeof(float);
        CHECK(trace[0].kind == TraceOp::MemcpyD2D && trace[0].dst == I.d_usage_snap && trace[0].src == initial_d_usage && trace[0].bytes == expected_bytes && trace[0].stream == f.compute_stream);
        CHECK(trace[1].kind == TraceOp::Memset && trace[1].dst == initial_d_usage && trace[1].bytes == expected_bytes && trace[1].stream == f.compute_stream);
        CHECK(trace[2].kind == TraceOp::EventRecord && trace[2].event == I.ev_usage_ready && trace[2].stream == f.compute_stream);
        CHECK(trace[3].kind == TraceOp::StreamWait && trace[3].stream == I.promo_stream && trace[3].event == I.ev_usage_ready);
        CHECK(trace[4].kind == TraceOp::MemcpyD2H && trace[4].dst == I.h_delta_pinned && trace[4].src == I.d_usage_snap && trace[4].bytes == expected_bytes && trace[4].stream == I.promo_stream);
        CHECK(trace[5].kind == TraceOp::EventRecord && trace[5].event == I.ev_promo_done && trace[5].stream == I.promo_stream);
    }
    // Compute stream s must NEVER wait on any event from promo_stream.
    for (const auto& op : trace) {
        if (op.kind == TraceOp::StreamWait) CHECK(op.stream != f.compute_stream);
    }

    // While UsageInFlight is still pending (ev_promo_done not ready), simulate concurrent compute on stream s updating d_usage.
    c.on_event_query = [](cudaEvent_t) { return cudaErrorNotReady; };
    const int ridx_win2[3] = {1, 1, 1};
    strata::q4lite::elastic_count_route(ridx_win2, 3, /*il=*/0, TestFixture::kExpPerLayer, f.model.d_usage, f.compute_stream);

    trace.clear();
    // Even with > 256 tokens pending, d_usage_snap must NOT be overwritten while async_st != Idle.
    CHECK(f.elastic.tick(300, f.compute_stream, err));
    CHECK(f.elastic.tick(1, f.compute_stream, err));
    CHECK(trace.empty());
    CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::UsageInFlight);
    // Window 1 snapshot in d_usage_snap and h_delta_pinned must still hold exact window 1 counts (2, 0, 0, 1, 0, 1).
    CHECK(I.h_delta_pinned[2] == 2.0f && I.h_delta_pinned[5] == 1.0f && I.h_delta_pinned[7] == 1.0f && I.h_delta_pinned[1] == 0.0f);

    // Complete window 1 (ev_promo_done ready) -> transitions back to Idle (no swaps since only card experts were picked).
    c.on_event_query = [](cudaEvent_t) { return cudaSuccess; };
    CHECK(f.elastic.tick(1, f.compute_stream, err));
    CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::Idle);
    CHECK(I.picks == 4);

    // Next tick in Idle snapshots window 2 -> exact 3 picks on expert 1, zero dropped or torn picks!
    CHECK(f.elastic.tick(1, f.compute_stream, err));
    CHECK(I.async_st == strata::q4lite::ElasticExperts::Impl::AsyncState::UsageInFlight);
    CHECK(I.h_delta_pinned[1] == 3.0f && I.h_delta_pinned[2] == 0.0f);
    CHECK(f.model.d_usage == initial_d_usage);

    // Finish window 2.
    CHECK(f.elastic.tick(1, f.compute_stream, err));
    CHECK(I.picks == 7);

    f.teardown();
    CHECK(c.live_device_allocs.empty());
    CHECK(c.live_host_allocs.empty());
    CHECK(c.live_streams.empty());
    CHECK(c.live_events.empty());
    CHECK(fake_vmm().live_driver_chunks.empty());
}

// 4. d_usage_snap freed on release() (without uploading tables) and on partial async init failure with clean sync fallback.
void test_d_usage_snap_lifecycle_and_partial_init_failure() {
    using AS = strata::q4lite::ElasticExperts::Impl::AsyncState;

    // Case A: release() in PromoteCopy drains with republish=false (no d_tab upload) and frees d_usage_snap.
    {
        fake_vmm().reset();
        reset_mock_cuda();

        TestFixture f;
        CHECK(f.init(/*vram_cap=*/4 * kMiB, /*ram_budget=*/6 * kMiB, /*kv_reserve=*/2 * kMiB));
        CHECK(f.drive_to_state(AS::PromoteCopy));
        CHECK(f.elastic.p_->d_usage_snap != nullptr);

        auto& c = strata_mock_cuda::counters();
        const int sync_memcpys_before_release = c.memcpy_sync_calls;
        f.teardown();
        CHECK(c.memcpy_sync_calls == sync_memcpys_before_release);   // release() must NOT call publish()!
        CHECK(c.live_device_allocs.empty());
        CHECK(c.live_host_allocs.empty());
        CHECK(c.live_streams.empty());
        CHECK(c.live_events.empty());
        CHECK(fake_vmm().live_driver_chunks.empty());
    }

    // Case B: cudaMalloc fails for d_usage_snap -> async_failed = true, zero leaked streams/events, clean sync fallback.
    {
        fake_vmm().reset();
        reset_mock_cuda();

        TestFixture f;
        CHECK(f.init(/*vram_cap=*/4 * kMiB, /*ram_budget=*/6 * kMiB, /*kv_reserve=*/2 * kMiB));
        auto& c = strata_mock_cuda::counters();
        c.fail_device_alloc_on = c.device_alloc_calls + 1;   // Fail d_usage_snap cudaMalloc.

        std::string err;
        CHECK(f.elastic.tick(300, f.compute_stream, err));
        CHECK(f.elastic.p_->async_failed);
        CHECK(f.elastic.p_->d_usage_snap == nullptr);
        CHECK(f.elastic.p_->promo_stream == nullptr);
        CHECK(f.elastic.p_->ev_usage_ready == nullptr);
        CHECK(f.elastic.p_->ev_promo_done == nullptr);
        CHECK(f.elastic.p_->ev_s_rerouted == nullptr);

        // Synchronous fallback works on the next tick.
        c.fail_device_alloc_on = -1;
        const int ridx[2] = {0, 1};
        strata::q4lite::elastic_count_route(ridx, 2, 0, TestFixture::kExpPerLayer, f.model.d_usage, f.compute_stream);
        CHECK(f.elastic.tick(1, f.compute_stream, err));
        CHECK(f.elastic.p_->rounds == 1 && f.elastic.p_->picks == 2);

        f.teardown();
        CHECK(c.live_device_allocs.empty());
        CHECK(c.live_host_allocs.empty());
        CHECK(c.live_streams.empty());
        CHECK(c.live_events.empty());
    }

    // Case C: d_usage_snap cudaMalloc succeeds, then h_delta_pinned cudaMallocHost fails -> d_usage_snap is freed!
    {
        fake_vmm().reset();
        reset_mock_cuda();

        TestFixture f;
        CHECK(f.init(/*vram_cap=*/4 * kMiB, /*ram_budget=*/6 * kMiB, /*kv_reserve=*/2 * kMiB));
        auto& c = strata_mock_cuda::counters();
        const size_t dev_allocs_before = c.live_device_allocs.size();
        c.fail_host_alloc_on = c.host_alloc_calls + 1;   // Fail h_delta_pinned after d_usage_snap succeeded.

        std::string err;
        CHECK(f.elastic.tick(300, f.compute_stream, err));
        CHECK(f.elastic.p_->async_failed);
        CHECK(f.elastic.p_->d_usage_snap == nullptr);
        CHECK(c.live_device_allocs.size() == dev_allocs_before);   // d_usage_snap was freed immediately!

        c.fail_host_alloc_on = -1;
        f.teardown();
        CHECK(c.live_device_allocs.empty());
        CHECK(c.live_host_allocs.empty());
        CHECK(c.live_streams.empty());
        CHECK(c.live_events.empty());
    }
}

}  // namespace

int main() {
    set_env_var("STRATA_Q4_ASYNC_ELASTIC", "1");
    set_env_var("STRATA_Q4_SPECMOEOFF", "1");

    test_drain_republish_on_ram_budget_exhaustion();
    test_drain_republish_on_cuda_failures();
    test_usage_snapshot_stream_ordering_and_integrity();
    test_d_usage_snap_lifecycle_and_partial_init_failure();

    std::printf("q4_elastic_async_test: %s\n", g_bad ? "FAILED" : "ok");
    return g_bad ? 1 : 0;
}
