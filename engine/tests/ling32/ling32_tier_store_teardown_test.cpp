// tests/ling32/ling32_tier_store_teardown_test.cpp - verifies ExpertStore teardown
// closes DirectFile before freeing host/ring buffers (no UAF under queued SSD reads)
// and destroys route_ev (no leaked CUDA events), including on partial init failure.
#include "ling32_tier_store.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace strata::ling32 {
// GpuModel::~GpuModel calls release(); provide a no-op stub for this CPU-only test
// since ling32_model.cu is not linked.
void GpuModel::release() {}
}  // namespace strata::ling32

using namespace strata::ling32;

namespace {

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// Wrap a raw payload in an RFC 8878 single-segment ZSTD frame with one raw block
// (no zstd compressor required; readable by ZSTD_decompress).
std::vector<uint8_t> make_zstd_raw_frame(const std::string& payload) {
    const uint32_t n = static_cast<uint32_t>(payload.size());
    check(n <= 128 * 1024, "manifest too large for single raw zstd block");
    std::vector<uint8_t> out;
    out.reserve(12 + n);
    // Magic 0xFD2FB528 little-endian
    out.push_back(0x28); out.push_back(0xB5); out.push_back(0x2F); out.push_back(0xFD);
    // FHD: FCS_Flag=2 (4-byte FCS), Single_Segment_Flag=1 -> 0xA0
    out.push_back(0xA0);
    // 4-byte Frame_Content_Size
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

// Write a minimal valid Ling-3.2-Air .strata v1.1 (Page16K) fixture file on disk.
void write_fixture(const std::string& path, int n_moe, int n_exp, uint32_t slab_bytes,
                   std::vector<ExpertDesc>& out_descs) {
    constexpr int kFirstDense = 2;
    const int n_layers = kFirstDense + n_moe;
    const int total_exp = n_moe * n_exp;

    const std::string manifest =
        "{"
        "\"strata_family\":\"bailing_moe_v3\","
        "\"expert_count\":" + std::to_string(total_exp) + ","
        "\"config\":{\"model_type\":\"bailing_moe_v3\",\"text_config\":{"
        "\"num_hidden_layers\":" + std::to_string(n_layers) + ","
        "\"first_k_dense_replace\":" + std::to_string(kFirstDense) + ","
        "\"layer_group_size\":6,"
        "\"hidden_size\":256,"
        "\"intermediate_size\":256,"
        "\"moe_intermediate_size\":256,"
        "\"moe_shared_expert_intermediate_size\":256,"
        "\"vocab_size\":1024,"
        "\"num_attention_heads\":4,"
        "\"head_dim\":64,"
        "\"kv_lora_rank\":64,"
        "\"qk_nope_head_dim\":32,"
        "\"qk_rope_head_dim\":32,"
        "\"v_head_dim\":64,"
        "\"num_experts\":" + std::to_string(n_exp) + ","
        "\"num_experts_per_tok\":4,"
        "\"n_group\":4,"
        "\"topk_group\":2"
        "}},"
        "\"n_moe_layers\":" + std::to_string(n_moe) + ","
        "\"n_experts_per_layer\":" + std::to_string(n_exp) + ","
        "\"trunk_tensors\":[{\"name\":\"dummy\",\"format\":\"F32\",\"shape\":[1],\"offset\":0,\"bytes\":4}],"
        "\"section2_tensors\":[]"
        "}";

    const std::vector<uint8_t> s0_frame = make_zstd_raw_frame(manifest);
    const uint64_t s0_off = 16384;
    const uint64_t s0_len = align16k(s0_frame.size());

    // Section 3: expert directory in physical (rank, layer) order.
    std::vector<strata::artifact::StrataExpertEntry> dir(static_cast<size_t>(total_exp));
    out_descs.resize(static_cast<size_t>(total_exp));
    uint64_t off = 0;
    for (int r = 0; r < n_exp; ++r) {
        for (int l = 0; l < n_moe; ++l) {
            const int eid = r;  // rank == eid for simple deterministic selection of SSD experts
            const size_t gi = static_cast<size_t>(l * n_exp + eid);
            auto& e = dir[gi];
            std::memset(&e, 0, sizeof(e));
            e.expert_id = static_cast<uint16_t>(eid);
            e.aux_offsets[0] = static_cast<uint32_t>(r);
            e.body_offset = off;
            e.body_bytes = slab_bytes;

            ExpertDesc d{};
            d.off = off;
            d.body_bytes = slab_bytes;
            d.gu_code = 4;
            d.dn_code = 4;
            d.dn_off = slab_bytes / 2;
            out_descs[gi] = d;
            off += slab_bytes;
        }
    }
    const uint64_t s3_off = s0_off + s0_len;
    const uint64_t s3_raw_bytes = dir.size() * sizeof(strata::artifact::StrataExpertEntry);
    const uint64_t s3_len = align16k(s3_raw_bytes);

    const uint64_t s4_off = s3_off + s3_len;
    const uint64_t s4_len = off;

    // 16 KiB header page (section table at 0x20).
    std::vector<uint8_t> hdr(16384, 0);
    const uint8_t magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
    std::memcpy(hdr.data(), magic, 8);
    const uint32_t flags = 0;
    const uint16_t profile = 0;
    const uint16_t num_sections = strata::artifact::STRATA_NUM_SECTIONS;
    std::memcpy(hdr.data() + 8, &flags, 4);
    std::memcpy(hdr.data() + 12, &profile, 2);
    std::memcpy(hdr.data() + 14, &num_sections, 2);

    strata::artifact::StrataSectionEntry secs[strata::artifact::STRATA_NUM_SECTIONS]{};
    for (int i = 0; i < strata::artifact::STRATA_NUM_SECTIONS; ++i) secs[i].section_id = static_cast<uint32_t>(i);
    secs[0].file_offset = s0_off; secs[0].byte_length = s0_len;
    secs[3].file_offset = s3_off; secs[3].byte_length = s3_len;
    secs[4].file_offset = s4_off; secs[4].byte_length = s4_len;
    std::memcpy(hdr.data() + strata::artifact::STRATA_TABLE_OFFSET_16K, secs, sizeof(secs));

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    check(out.good(), "failed to open fixture for writing");
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::vector<uint8_t> s0_buf(static_cast<size_t>(s0_len), 0);
    std::memcpy(s0_buf.data(), s0_frame.data(), s0_frame.size());
    out.write(reinterpret_cast<const char*>(s0_buf.data()), static_cast<std::streamsize>(s0_buf.size()));

    std::vector<uint8_t> s3_buf(static_cast<size_t>(s3_len), 0);
    std::memcpy(s3_buf.data(), dir.data(), s3_raw_bytes);
    out.write(reinterpret_cast<const char*>(s3_buf.data()), static_cast<std::streamsize>(s3_buf.size()));

    // Write patterned Section 4 slab data.
    std::vector<uint8_t> slab(slab_bytes, 0x5A);
    for (int i = 0; i < total_exp; ++i) {
        slab[0] = static_cast<uint8_t>(i & 0xFF);
        out.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(slab.size()));
    }
    check(out.good(), "failed to write fixture");
}

TierPlan make_mode_c_plan(const RankTable& rt, int vr, int rr, int dyn_slots, int ring_slots) {
    TierPlan plan{};
    plan.ok = true;
    plan.mode = TierMode::C;
    plan.vram_ranks = vr;
    plan.ram_ranks = rr;
    plan.vram_prefix_bytes = rt.bytes_of_ranks(vr);
    plan.ram_prefix_bytes = rt.bytes_of_ranks(vr + rr) - plan.vram_prefix_bytes;
    plan.ssd_bytes = rt.total - plan.vram_prefix_bytes - plan.ram_prefix_bytes;
    plan.lookahead_k = 4;
    plan.prefetch = true;
    plan.prefetch_width = 16;
    plan.io_qd = 16;
    plan.dyn_slots = dyn_slots;
    plan.slot_bytes = rt.max_slab;
    plan.dyn_bytes = static_cast<uint64_t>(dyn_slots) * rt.max_slab;
    plan.ring_slots = ring_slots;
    plan.ring_bytes = static_cast<uint64_t>(ring_slots) * rt.max_slab;
    return plan;
}

}  // namespace

int main() {
    char tmp_path[] = "/tmp/strata-ling32-teardown-XXXXXX";
    const int fd = mkstemp(tmp_path);
    if (fd < 0) return 1;
    close(fd);

    const std::string path(tmp_path);
    try {
        constexpr int kNMoe = 4;
        constexpr int kNExp = 32;
        constexpr uint32_t kSlabBytes = 65536;  // 64 KiB per slab -> 8 MiB Section 4

        std::vector<ExpertDesc> descs;
        write_fixture(path, kNMoe, kNExp, kSlabBytes, descs);

        // Allow immediate prefetch dispatch without waiting for compute layer advance.
        setenv("STRATA_L32_PF_LEAD", "0", 1);
        setenv("STRATA_L32_PF_SCAN", "32", 1);
        setenv("STRATA_IO_THREADS", "4", 1);

        Ling32File f;
        std::string err;
        const bool opened = f.open(path, err);
        check(opened, err.c_str());

        RankTable rt;
        const auto& dir = f.reader().expert_directory();
        const bool built = build_rank_table(dir.data(), dir.size(), kNExp, rt, err);
        check(built, err.c_str());

        GpuModel M;
        M.experts = descs;

        // Mode C: 2 ranks on card, 4 in RAM, 26 ranks (eids 6..31) on SSD.
        const TierPlan plan = make_mode_c_plan(rt, /*vr=*/2, /*rr=*/4, /*dyn_slots=*/16, /*ring_slots=*/16);
        StoreOptions so{};
        so.max_tokens = 16;
        so.zero_copy = false;
        so.verify = false;
        so.quiet = true;

        // 1. Repeated create -> queue SSD prefetch reads into ringb -> immediate teardown.
        // Without df.close() before freeing ringb, DirectFile worker threads write into
        // freed ringb memory (heap-use-after-free under ASan/Valgrind).
        // Without cudaEventDestroy(route_ev), live_events is non-empty after destruction.
        std::vector<int> ssd_ranked;
        for (int e = 6; e < kNExp; ++e) ssd_ranked.push_back(e);

        auto& st = strata_ling32_mock_cuda::state();
        for (int iter = 0; iter < 12; ++iter) {
            st.reset();
            auto store = ExpertStore::create(f, M, plan, rt, so, err);
            check(store != nullptr, err.c_str());

            store->begin_forward(1);
            for (int l = 0; l < kNMoe; ++l) {
                const int il = f.cfg().first_k_dense + l;
                store->on_prediction(il, 4, ssd_ranked.data(), 1, static_cast<int>(ssd_ranked.size()));
            }
            // Give the prefetch worker a brief chance to submit reads to DirectFile before tearing down.
            if (iter % 2 == 0) usleep(1000);
            store.reset();

            check(st.invalid_event_destroys == 0, "invalid cudaEventDestroy call during teardown");
            check(st.invalid_stream_destroys == 0, "invalid cudaStreamDestroy call during teardown");
            check(st.live_events.empty(), "leaked CUDA event (route_ev or slot/ring event) on teardown");
            check(st.live_streams.empty(), "leaked CUDA stream on teardown");
            check(st.live_host_allocs.empty(), "leaked host allocation on teardown");
            check(st.live_device_allocs.empty(), "leaked device allocation on teardown");
        }

        // 2. Partial initialization failure: fail cudaHostAlloc for h_ridx (after df.open(),
        // host, and ringb allocation, before route_ev creation). Verify idempotent df.close(),
        // null-safe route_ev cleanup, and zero leaked resources.
        {
            st.reset();
            // Allocation order in init():
            // host_alloc #1: fill_vram or host_region(host), #2: host_region(ringb), #3: h_ridx
            st.fail_host_alloc_on = 3;
            auto store = ExpertStore::create(f, M, plan, rt, so, err);
            check(store == nullptr, "expected ExpertStore::create to fail on injected host alloc error");
            check(st.invalid_event_destroys == 0, "invalid cudaEventDestroy on partial init failure");
            check(st.invalid_stream_destroys == 0, "invalid cudaStreamDestroy on partial init failure");
            check(st.live_events.empty(), "leaked CUDA event on partial init failure");
            check(st.live_streams.empty(), "leaked CUDA stream on partial init failure");
            check(st.live_host_allocs.empty(), "leaked host allocation on partial init failure");
            check(st.live_device_allocs.empty(), "leaked device allocation on partial init failure");
        }

        // 3. ExpertStore::grow_bytes respects propagated StoreOptions::vram_reserve_bytes (e.g. 1536 MiB WDDM floor)
        // instead of eroding free VRAM down to the 192 MiB STRATA_L32_REGROW_RESERVE_MB default.
        {
            st.reset();
            unsetenv("STRATA_L32_REGROW_RESERVE_MB");
            constexpr size_t kMiB = 1048576ull;
            // 192 dynamic slots = 3 chunks of 64 slots (each chunk = 64 * 64 KiB = 4 MiB).
            const TierPlan regrow_plan = make_mode_c_plan(rt, /*vr=*/2, /*rr=*/4, /*dyn_slots=*/192, /*ring_slots=*/16);
            StoreOptions so_floor = so;
            so_floor.vram_reserve_bytes = 1536ull * kMiB;
            auto store = ExpertStore::create(f, M, regrow_plan, rt, so_floor, err);
            check(store != nullptr, err.c_str());

            // Release 2 chunks (8 MiB), leaving 64 slots live (>= 32 minimum).
            const size_t freed = store->release_bytes(8ull * kMiB);
            check(freed == 8ull * kMiB, "expected release_bytes to free 2 chunks (8 MiB)");

            // With 1536 MiB + 5 MiB free, grow_bytes may only take 1 chunk (4 MiB) and must stop above 1536 MiB.
            st.mock_free_vram = 1536ull * kMiB + 5ull * kMiB;
            st.track_vram_usage = true;
            const size_t taken1 = store->grow_bytes(~static_cast<size_t>(0));
            check(taken1 == 4ull * kMiB, "expected grow_bytes to take exactly 1 chunk (4 MiB) above 1536 MiB floor");
            check(st.mock_free_vram >= 1536ull * kMiB, "grow_bytes eroded free VRAM below propagated 1536 MiB floor");

            // A second grow_bytes call with only 1 MiB above the 1536 MiB floor must take 0 bytes.
            const size_t taken2 = store->grow_bytes(~static_cast<size_t>(0));
            check(taken2 == 0, "expected grow_bytes to take 0 bytes when next chunk would drop below 1536 MiB floor");

            store.reset();
            check(st.live_device_allocs.empty(), "leaked device allocation after grow_bytes floor test");
        }

        f.close();
        unlink(path.c_str());
        std::cout << "ling32_tier_store_teardown_test: passed active SSD teardown, route_ev cleanup, partial init failure, and grow_bytes reserve floor\n";
        return 0;
    } catch (const std::exception& e) {
        unlink(path.c_str());
        std::cerr << "ling32_tier_store_teardown_test FAILED: " << e.what() << '\n';
        return 1;
    }
}
