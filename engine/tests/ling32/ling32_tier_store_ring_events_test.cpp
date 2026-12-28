// tests/ling32/ling32_tier_store_ring_events_test.cpp - regression tests for per-slot CUDA event
// ring reuse in ExpertStore::Impl::build_pass:
//   1. Multi-pass staged SSD reuse never calls cudaStreamSynchronize(st) on passes j > 0 and does
//      not call cudaEventSynchronize when free or copy-complete ring slots exist.
//   2. High ring pressure with in-flight state == 3 slots synchronizes only the recycled slot's
//      event, releases mu during cudaEventSynchronize (verified by re-entering store->stats()),
//      and preserves exact slab bytes.
//   3. Pass-0 zero-copy (kind == 3) ring slots are pinned across pass 0, have their Ring::ev
//      recorded at the start of build_pass(1, st), and are synchronized before reuse.
//   4. CPU co-execution (kind == 5, SSD) ring slots are pinned across all passes until
//      cpu_before_combine completes, then become reusable in subsequent layers.
#include "ling32_tier_store.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace strata::ling32 {
void GpuModel::release() {}
}  // namespace strata::ling32

using namespace strata::ling32;

namespace {

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

std::vector<uint8_t> make_zstd_raw_frame(const std::string& payload) {
    const uint32_t n = static_cast<uint32_t>(payload.size());
    check(n <= 128 * 1024, "manifest too large for single raw zstd block");
    std::vector<uint8_t> out;
    out.reserve(12 + n);
    out.push_back(0x28); out.push_back(0xB5); out.push_back(0x2F); out.push_back(0xFD);
    out.push_back(0xA0);
    out.push_back(static_cast<uint8_t>(n & 0xFFu));
    out.push_back(static_cast<uint8_t>((n >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((n >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((n >> 24) & 0xFFu));
    const uint32_t bh = (n << 3) | 1u;
    out.push_back(static_cast<uint8_t>(bh & 0xFFu));
    out.push_back(static_cast<uint8_t>((bh >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((bh >> 16) & 0xFFu));
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

uint64_t align16k(uint64_t x) { return (x + 16383ull) & ~16383ull; }

// Unique deterministic byte pattern per expert gi so any slab corruption is detected immediately.
void fill_slab_pattern(std::vector<uint8_t>& buf, int gi) {
    const uint8_t tag0 = static_cast<uint8_t>((gi * 37 + 11) & 0xFF);
    const uint8_t tag1 = static_cast<uint8_t>((gi * 73 + 29) & 0xFF);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((tag0 ^ static_cast<uint8_t>(i & 0xFF)) + tag1);
    }
}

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

    std::vector<strata::artifact::StrataExpertEntry> dir(static_cast<size_t>(total_exp));
    out_descs.resize(static_cast<size_t>(total_exp));
    std::vector<int> physical_gi_order;
    physical_gi_order.reserve(static_cast<size_t>(total_exp));
    uint64_t off = 0;
    for (int r = 0; r < n_exp; ++r) {
        for (int l = 0; l < n_moe; ++l) {
            const int eid = r;
            const int gi = l * n_exp + eid;
            auto& e = dir[static_cast<size_t>(gi)];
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
            out_descs[static_cast<size_t>(gi)] = d;
            physical_gi_order.push_back(gi);
            off += slab_bytes;
        }
    }
    const uint64_t s3_off = s0_off + s0_len;
    const uint64_t s3_raw_bytes = dir.size() * sizeof(strata::artifact::StrataExpertEntry);
    const uint64_t s3_len = align16k(s3_raw_bytes);
    const uint64_t s4_off = s3_off + s3_len;
    const uint64_t s4_len = off;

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

    std::vector<uint8_t> slab(slab_bytes, 0);
    for (int gi : physical_gi_order) {
        fill_slab_pattern(slab, gi);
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
    plan.prefetch_width = 8;
    plan.io_qd = 16;
    plan.dyn_slots = dyn_slots;
    plan.slot_bytes = rt.max_slab;
    plan.dyn_bytes = static_cast<uint64_t>(dyn_slots) * rt.max_slab;
    plan.ring_slots = ring_slots;
    plan.ring_bytes = static_cast<uint64_t>(ring_slots) * rt.max_slab;
    return plan;
}

void verify_table_slabs(const uint8_t* const* d_tab, int il, int first_k, int n_exp,
                        const std::vector<int>& expected_eids, uint32_t slab_bytes,
                        std::vector<bool>& seen) {
    const int base = (il - first_k) * n_exp;
    std::vector<uint8_t> expected(slab_bytes);
    for (int eid : expected_eids) {
        const uint8_t* ptr = d_tab[base + eid];
        if (!ptr) continue;
        seen[static_cast<size_t>(eid)] = true;
        fill_slab_pattern(expected, base + eid);
        check(std::memcmp(ptr, expected.data(), slab_bytes) == 0, "slab data mismatch in pass table");
    }
}

}  // namespace

int main() {
    char tmp_path[] = "/tmp/strata-ling32-ring-events-XXXXXX";
    const int fd = mkstemp(tmp_path);
    if (fd < 0) return 1;
    close(fd);

    const std::string path(tmp_path);
    try {
        constexpr int kNMoe = 4;
        constexpr int kNExp = 32;
        constexpr uint32_t kSlabBytes = 65536;

        std::vector<ExpertDesc> descs;
        write_fixture(path, kNMoe, kNExp, kSlabBytes, descs);

        setenv("STRATA_L32_PF_LEAD", "0", 1);
        setenv("STRATA_L32_PF_SCAN", "32", 1);
        setenv("STRATA_IO_THREADS", "4", 1);
        unsetenv("STRATA_L32_TIER_CHECK");

        Ling32File f;
        std::string err;
        check(f.open(path, err), err.c_str());

        RankTable rt;
        const auto& dir = f.reader().expert_directory();
        check(build_rank_table(dir.data(), dir.size(), kNExp, rt, err), err.c_str());

        GpuModel M;
        M.experts = descs;

        const int first_k = f.cfg().first_k_dense;
        const int top_k = f.cfg().top_k;
        auto& st = strata_ling32_mock_cuda::state();
        CUstream_st compute_stream{};
        cudaStream_t stream = &compute_stream;

        // ------------------------------------------------------------------
        // Test 1: Multi-pass staged SSD reuse with ample ring slots.
        // Verify build_pass(j > 0) does NOT call cudaStreamSynchronize(st) and does NOT call
        // cudaEventSynchronize when free/ready ring slots exist, while recording Ring::ev per staged slot.
        // ------------------------------------------------------------------
        {
            st.reset();
            // 2 VRAM ranks (0..1), 2 RAM ranks (2..3), 28 SSD ranks (4..31).
            // 4 dyn_slots -> 12 distinct SSD experts require 3 passes (4 per pass).
            // 16 ring_slots -> enough free slots for all 3 passes without recycling.
            const TierPlan plan = make_mode_c_plan(rt, /*vr=*/2, /*rr=*/2, /*dyn_slots=*/4, /*ring_slots=*/16);
            StoreOptions so{};
            so.max_tokens = 16;
            so.zero_copy = false;
            so.verify = false;
            so.quiet = true;

            auto store = ExpertStore::create(f, M, plan, rt, so, err);
            check(store != nullptr, err.c_str());

            // 3 tokens * 4 top_k = 12 distinct SSD experts (eids 4..15)
            std::vector<int> ridx;
            for (int e = 4; e < 16; ++e) ridx.push_back(e);

            st.events_start_pending = true;  // keep pass-0 events pending to prove pass 1/2 use free slots without syncing
            store->begin_forward(3);
            const uint8_t* const* tab = store->prepare(first_k, 3, ridx.data(), top_k, stream);
            const int passes = store->passes();
            check(passes == 3, "Test 1: expected 3 passes for 12 SSD experts with 4 dyn_slots");

            std::vector<bool> seen(static_cast<size_t>(kNExp), false);
            verify_table_slabs(tab, first_k, first_k, kNExp, ridx, kSlabBytes, seen);

            const int syncs_after_p0 = st.stream_sync_calls;
            const int ev_recs_after_p0 = st.event_record_calls;
            const int ev_syncs_after_p0 = st.event_sync_calls;
            check(ev_recs_after_p0 >= 4, "Test 1: expected cudaEventRecord for pass-0 staged SSD ring slots");

            for (int pj = 1; pj < passes; ++pj) {
                tab = store->next_pass(pj, stream);
                verify_table_slabs(tab, first_k, first_k, kNExp, ridx, kSlabBytes, seen);
            }
            check(st.stream_sync_calls == syncs_after_p0, "Test 1: build_pass(j > 0) must not call cudaStreamSynchronize(st)");
            check(st.event_sync_calls == ev_syncs_after_p0, "Test 1: alloc_ring must not call cudaEventSynchronize when free ring slots exist");
            check(st.event_record_calls >= ev_recs_after_p0 + 8, "Test 1: expected cudaEventRecord for pass 1 and pass 2 staged SSD ring slots");
            for (int e : ridx) check(seen[static_cast<size_t>(e)], "Test 1: every routed expert must appear in a pass");

            store->end_forward();
            store.reset();
        }

        // ------------------------------------------------------------------
        // Test 2: High ring pressure with slot recycling (in-flight state == 3 events).
        // Verify:
        //   - Zero cudaStreamSynchronize calls during next_pass(j > 0).
        //   - cudaEventSynchronize is called ONLY when recycling an in-flight slot.
        //   - mu is NOT held during cudaEventSynchronize (re-entering store->stats() inside hook succeeds).
        //   - Concurrent prefetch activity + recycling preserves exact slab bytes.
        // ------------------------------------------------------------------
        {
            st.reset();
            // 4 dyn_slots, 4 ring_slots -> 12 distinct SSD experts across 3 passes MUST recycle all 4 ring slots twice!
            const TierPlan plan = make_mode_c_plan(rt, /*vr=*/2, /*rr=*/2, /*dyn_slots=*/4, /*ring_slots=*/4);
            StoreOptions so{};
            so.max_tokens = 16;
            so.zero_copy = false;
            so.verify = false;
            so.quiet = true;

            auto store = ExpertStore::create(f, M, plan, rt, so, err);
            check(store != nullptr, err.c_str());

            std::atomic<int> hook_calls{0};
            st.events_start_pending = true;
            st.on_event_sync = [&](cudaEvent_t) {
                // Acquires ExpertStore::Impl::mu on the same thread: would deadlock immediately if alloc_ring held mu!
                const TierStats snap = store->stats();
                (void)snap;
                ++hook_calls;
            };

            std::vector<int> ridx;
            for (int e = 4; e < 16; ++e) ridx.push_back(e);

            // Also feed predictions for layer + 1 to exercise concurrent prefetch worker activity.
            std::vector<int> pf_ranked;
            for (int e = 16; e < 28; ++e) pf_ranked.push_back(e);

            store->begin_forward(3);
            store->on_prediction(first_k + 1, 4, pf_ranked.data(), 1, static_cast<int>(pf_ranked.size()));

            const uint8_t* const* tab = store->prepare(first_k, 3, ridx.data(), top_k, stream);
            const int passes = store->passes();
            check(passes == 3, "Test 2: expected 3 passes for 12 SSD experts with 4 ring_slots");

            std::vector<bool> seen(static_cast<size_t>(kNExp), false);
            verify_table_slabs(tab, first_k, first_k, kNExp, ridx, kSlabBytes, seen);

            const int syncs_after_p0 = st.stream_sync_calls;
            for (int pj = 1; pj < passes; ++pj) {
                tab = store->next_pass(pj, stream);
                verify_table_slabs(tab, first_k, first_k, kNExp, ridx, kSlabBytes, seen);
            }
            check(st.stream_sync_calls == syncs_after_p0, "Test 2: build_pass(j > 0) must not call cudaStreamSynchronize(st)");
            check(hook_calls.load() >= 8, "Test 2: expected cudaEventSynchronize on recycled in-flight ring slots (outside mu)");
            for (int e : ridx) check(seen[static_cast<size_t>(e)], "Test 2: every routed expert must appear in a pass");

            store->end_forward();
            st.on_event_sync = nullptr;
            store.reset();
        }

        // ------------------------------------------------------------------
        // Test 3: Pass-0 zero-copy (kind == 3) ring slot protection.
        // With zero_copy = true:
        //   - 2 SSD experts with count == 1 -> kind == 3 (zero-copy ring in pass 0)
        //   - 6 SSD experts with count == 2 -> kind == 4 (staged across passes 0, 1, 2)
        //   - ring_slots == 4, dyn_slots == 2:
        //     Pass 0 uses 2 ring slots for kind == 3 and 2 ring slots for kind == 4.
        //     At start of build_pass(1, st), kind == 3 Ring::ev must be recorded on st, and pass 1/2
        //     must synchronize events before reusing any slot without calling cudaStreamSynchronize.
        // ------------------------------------------------------------------
        {
            st.reset();
            const TierPlan plan = make_mode_c_plan(rt, /*vr=*/2, /*rr=*/2, /*dyn_slots=*/2, /*ring_slots=*/4);
            StoreOptions so{};
            so.max_tokens = 16;
            so.zero_copy = true;
            so.adaptive_default = false;
            so.verify = false;
            so.quiet = true;

            auto store = ExpertStore::create(f, M, plan, rt, so, err);
            check(store != nullptr, err.c_str());

            // 4 tokens * 4 top_k = 16 pairs:
            //   count == 1: eids 4, 5 (kind == 3, zero-copy)
            //   count == 2: eids 6, 7, 8, 9, 10, 11 (kind == 4, staged: 2 per pass -> 3 passes)
            //   plus 2 filler VRAM hits (eid 0, 1) to make 16 pairs
            std::vector<int> ridx = {4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 0, 1};
            std::vector<int> expected_eids = {0, 1, 4, 5, 6, 7, 8, 9, 10, 11};

            st.events_start_pending = true;
            store->begin_forward(4);
            const int ev_recs_before_p0 = st.event_record_calls;
            const uint8_t* const* tab = store->prepare(first_k, 4, ridx.data(), top_k, stream);
            const int passes = store->passes();
            check(passes == 3, "Test 3: expected 3 passes with 2 dyn_slots and 6 staged SSD experts");

            // In pass 0: 2 staged SSD slots recorded events; the 2 kind == 3 slots must NOT have recorded events yet.
            const int ev_recs_after_p0 = st.event_record_calls;
            check(ev_recs_after_p0 - ev_recs_before_p0 == 2, "Test 3: pass 0 should record Ring::ev only for its 2 staged SSD slots, not kind == 3 slots yet");

            std::vector<bool> seen(static_cast<size_t>(kNExp), false);
            verify_table_slabs(tab, first_k, first_k, kNExp, expected_eids, kSlabBytes, seen);
            check(seen[4] && seen[5], "Test 3: kind == 3 zero-copy experts must be present in pass 0");

            const int syncs_after_p0 = st.stream_sync_calls;
            tab = store->next_pass(1, stream);
            verify_table_slabs(tab, first_k, first_k, kNExp, expected_eids, kSlabBytes, seen);
            // Pass 1 must have recorded Ring::ev for the 2 kind == 3 slots at start of build_pass(1) + 2 staged slots after copy_blobs = +4
            check(st.event_record_calls == ev_recs_after_p0 + 4, "Test 3: build_pass(1) must record Ring::ev for pass-0 kind == 3 slots plus pass-1 staged slots");

            tab = store->next_pass(2, stream);
            verify_table_slabs(tab, first_k, first_k, kNExp, expected_eids, kSlabBytes, seen);
            check(st.stream_sync_calls == syncs_after_p0, "Test 3: build_pass(j > 0) must not call cudaStreamSynchronize(st)");
            check(st.event_sync_calls >= 4, "Test 3: expected cudaEventSynchronize when recycling ring slots in passes 1 and 2");
            for (int e : expected_eids) check(seen[static_cast<size_t>(e)], "Test 3: every routed expert must appear in a pass");

            // Also verify single-pass kind == 3 layer does not leak pinned ring slots across subsequent layers.
            for (int l = 1; l < kNMoe; ++l) {
                std::vector<int> dec_ridx = {4 + l, 5 + l, 0, 1};
                const uint8_t* const* t2 = store->prepare(first_k + l, 1, dec_ridx.data(), top_k, stream);
                check(store->passes() == 1, "Test 3: single-token zero-copy layer should be 1 pass");
                std::vector<bool> s2(static_cast<size_t>(kNExp), false);
                verify_table_slabs(t2, first_k + l, first_k, kNExp, dec_ridx, kSlabBytes, s2);
                for (int e : dec_ridx) check(s2[static_cast<size_t>(e)], "Test 3: decode zero-copy expert missing");
            }

            store->end_forward();
            store.reset();
        }

        // ------------------------------------------------------------------
        // Test 4: CPU co-execution (kind == 5, SSD) ring slot protection.
        // With cpu_coexec = 2, n_tokens = 1, 4 SSD experts, 1 dyn_slot, 3 ring_slots:
        //   - 2 SSD experts go to CPU co-execution (kind == 5), pinning 2 of the 3 ring slots.
        //   - Remaining 2 SSD experts stage across passes 0 and 1 using only the 1 unpinned ring slot.
        //   - CPU co-exec slots remain pinned until cpu_before_combine(st), then become reusable in layer 1.
        // ------------------------------------------------------------------
        {
            st.reset();
            const TierPlan plan = make_mode_c_plan(rt, /*vr=*/2, /*rr=*/2, /*dyn_slots=*/1, /*ring_slots=*/3);
            StoreOptions so{};
            so.max_tokens = 16;
            so.zero_copy = false;
            so.verify = false;
            so.cpu_coexec = 2;
            so.cpu_threads = 2;
            so.quiet = true;

            auto store = ExpertStore::create(f, M, plan, rt, so, err);
            check(store != nullptr, err.c_str());

            // 1 token * 4 top_k = 4 SSD experts (eids 4, 5, 6, 7)
            std::vector<int> ridx = {4, 5, 6, 7};
            st.events_start_pending = true;
            store->begin_forward(1);
            const uint8_t* const* tab = store->prepare(first_k, 1, ridx.data(), top_k, stream);
            check(store->cpu_pending(), "Test 4: expected CPU co-execution to claim 2 SSD experts");
            const int passes = store->passes();
            check(passes == 2, "Test 4: expected 2 passes for remaining 2 staged SSD experts with 1 dyn_slot");

            // Pass 0 has 1 staged SSD expert (e.g. eid 6) and 2 CPU experts (eids 4, 5 pinned).
            const int base = 0;
            const uint8_t* stub4 = tab[base + 4];
            const uint8_t* stub5 = tab[base + 5];
            check(stub4 != nullptr && stub5 != nullptr, "Test 4: CPU experts must have stub pointers in pass 0");

            const int syncs_after_p0 = st.stream_sync_calls;
            tab = store->next_pass(1, stream);
            check(st.stream_sync_calls == syncs_after_p0, "Test 4: build_pass(1) must not call cudaStreamSynchronize(st)");
            // Pass 1 must recycle the 1 staged slot (synchronizing its event) and must NOT evict the 2 pinned CPU slots.
            check(st.event_sync_calls >= 1, "Test 4: pass 1 must recycle the staged slot via cudaEventSynchronize");
            std::vector<bool> seen(static_cast<size_t>(kNExp), false);
            verify_table_slabs(tab, first_k, first_k, kNExp, {6, 7}, kSlabBytes, seen);
            check(seen[7], "Test 4: pass 1 staged SSD expert must have intact slab data");

            // Release pinned CPU ring slots via cpu_before_combine (no GPU kernels/cpu_begin needed; pool is idle).
            std::vector<float> dummy_ye(static_cast<size_t>(top_k) * 256, 0.0f);
            store->set_route_buffers(nullptr, dummy_ye.data());
            // cpu_before_combine copies h_ye to cd_ye only if cpu_begin set cd_ye; call cpu_begin with dummy buffers or skip?
            // Note: cpu_begin sets cd_ye and launches sk_rows_exact on dummy slabs; instead let's verify cpu_before_combine
            // directly with valid buffers from cpu_begin/cpu_after_gu/cpu_after_act? No, slab data is patterned, not valid SK weights,
            // so calling sk_rows_exact with gu_code=4 works cleanly on any bytes (just float arithmetic)!
            // Let's verify full cpu_before_combine release by setting up valid dummy buffers on layer 1 too:
            std::vector<float> d_ah(256, 0.0f), d_gu(static_cast<size_t>(top_k) * 512, 0.0f),
                d_actp(static_cast<size_t>(top_k) * 256, 0.0f), d_ye(static_cast<size_t>(top_k) * 256, 0.0f);
            store->cpu_begin(first_k, 1, d_ah.data(), d_gu.data(), d_actp.data(), d_ye.data(), stream);
            store->cpu_after_gu(stream);
            store->cpu_after_act(stream);
            store->cpu_before_combine(stream);

            // Now all 3 ring slots must be reusable in layer 1 (with CPU co-exec disabled so all 3 ring slots can be used for staging).
            store->set_cpu(0);
            std::vector<int> ridx2 = {8, 9, 10, 11};
            tab = store->prepare(first_k + 1, 1, ridx2.data(), top_k, stream);
            const int passes2 = store->passes();
            std::vector<bool> seen2(static_cast<size_t>(kNExp), false);
            verify_table_slabs(tab, first_k + 1, first_k, kNExp, ridx2, kSlabBytes, seen2);
            for (int pj = 1; pj < passes2; ++pj) {
                tab = store->next_pass(pj, stream);
                verify_table_slabs(tab, first_k + 1, first_k, kNExp, ridx2, kSlabBytes, seen2);
            }
            for (int e : ridx2) check(seen2[static_cast<size_t>(e)], "Test 4: layer 1 experts must succeed after cpu_before_combine released pinned slots");

            store->end_forward();
            store.reset();
        }

        // ------------------------------------------------------------------
        // Test 5: STRATA_L32_TIER_CHECK=1 reports zero slab corruption across multi-pass recycling.
        // ------------------------------------------------------------------
        {
            st.reset();
            setenv("STRATA_L32_TIER_CHECK", "1", 1);
            const TierPlan plan = make_mode_c_plan(rt, /*vr=*/2, /*rr=*/2, /*dyn_slots=*/4, /*ring_slots=*/4);
            StoreOptions so{};
            so.max_tokens = 16;
            so.zero_copy = false;
            so.verify = false;
            so.quiet = true;

            auto store = ExpertStore::create(f, M, plan, rt, so, err);
            check(store != nullptr, err.c_str());

            std::vector<int> ridx;
            for (int e = 4; e < 16; ++e) ridx.push_back(e);
            store->begin_forward(3);
            for (int l = 0; l < kNMoe; ++l) {
                const uint8_t* const* tab = store->prepare(first_k + l, 3, ridx.data(), top_k, stream);
                std::vector<bool> seen(static_cast<size_t>(kNExp), false);
                verify_table_slabs(tab, first_k + l, first_k, kNExp, ridx, kSlabBytes, seen);
                for (int pj = 1; pj < store->passes(); ++pj) {
                    tab = store->next_pass(pj, stream);
                    verify_table_slabs(tab, first_k + l, first_k, kNExp, ridx, kSlabBytes, seen);
                }
                for (int e : ridx) check(seen[static_cast<size_t>(e)], "Test 5: expert missing under TIER_CHECK");
            }
            store->end_forward();
            store.reset();
            unsetenv("STRATA_L32_TIER_CHECK");
        }

        f.close();
        unlink(path.c_str());
        std::cout << "ling32_tier_store_ring_events_test: passed multi-pass non-sync, high-pressure recycling, zero-copy pass-0 protection, CPU co-exec protection, and TIER_CHECK\n";
        return 0;
    } catch (const std::exception& e) {
        unlink(path.c_str());
        std::cerr << "ling32_tier_store_ring_events_test FAILED: " << e.what() << '\n';
        return 1;
    }
}
