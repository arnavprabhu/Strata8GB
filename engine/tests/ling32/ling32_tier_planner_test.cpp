// ling32_tier_planner_test: the memory-tier planner on a synthetic Section 3 and on the fixture's directory.
#include "strata/ling32/ling32_file.hpp"
#include "strata/ling32/ling32_kv_grow.hpp"
#include "strata/ling32/ling32_tier_planner.hpp"
#include "ling32_latent.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace strata::ling32;

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } \
    } while (0)

// n_moe layers x n_exp experts, rank r slab = (3 + r % 3) * 16 KiB * scale; physical order (rank, layer); expert id = (rank * 7 + layer) % n_exp
static std::vector<strata::artifact::StrataExpertEntry> synth(int n_moe, int n_exp, uint64_t scale, bool break_order) {
    std::vector<strata::artifact::StrataExpertEntry> d(static_cast<size_t>(n_moe) * n_exp);
    uint64_t off = 0;
    for (int r = 0; r < n_exp; ++r)
        for (int l = 0; l < n_moe; ++l) {
            const int eid = (r * 7 + l * 3) % n_exp;   // a permutation per layer when gcd(7, n_exp) = 1
            auto& e = d[static_cast<size_t>(l) * n_exp + eid];
            std::memset(&e, 0, sizeof e);
            e.expert_id = static_cast<uint16_t>(eid);
            e.aux_offsets[0] = static_cast<uint32_t>(r);
            e.body_bytes = static_cast<uint32_t>((3 + r % 3) * 16384 * scale);
            e.body_offset = off;
            off += e.body_bytes;
        }
    if (break_order) d[5].body_offset += 16384;
    return d;
}

int main(int argc, char** argv) {
    constexpr uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    {   // the table
        const int n_moe = 6, n_exp = 32;
        auto d = synth(n_moe, n_exp, 16, false);
        RankTable rt;
        std::string err;
        CHECK(build_rank_table(d.data(), d.size(), n_exp, rt, err));
        CHECK(rt.prefix.size() == n_exp + 1u);
        CHECK(rt.prefix[0] == 0);
        for (int r = 0; r < n_exp; ++r) CHECK(rt.prefix[r + 1] - rt.prefix[r] == static_cast<uint64_t>(n_moe) * (3 + r % 3) * 16384 * 16);
        CHECK(rt.ranks_fitting(rt.prefix[10]) == 10);
        CHECK(rt.ranks_fitting(rt.prefix[10] - 1) == 9);
        CHECK(rt.ranks_fitting(~0ull) == n_exp);
        CHECK(rt.ranks_fitting(0) == 0);
        auto bad = synth(n_moe, n_exp, 16, true);
        RankTable rb;
        CHECK(!build_rank_table(bad.data(), bad.size(), n_exp, rb, err));
    }
    {   // plans on a real-sized synthetic table: 512 ranks x 40 layers, slabs 3.0..5.8 MiB (about 77 GiB), rank sizes growing towards the hot ranks
        const int n_moe = 40, n_exp = 512;
        std::vector<strata::artifact::StrataExpertEntry> d(static_cast<size_t>(n_moe) * n_exp);
        uint64_t off = 0;
        for (int r = 0; r < n_exp; ++r)
            for (int l = 0; l < n_moe; ++l) {
                const int eid = (r * 13 + l * 5) % n_exp;
                auto& e = d[static_cast<size_t>(l) * n_exp + eid];
                std::memset(&e, 0, sizeof e);
                e.expert_id = static_cast<uint16_t>(eid);
                e.aux_offsets[0] = static_cast<uint32_t>(r);
                e.body_bytes = static_cast<uint32_t>(((r < 64 ? 6045696ull : r < 200 ? 4521984ull : 3096576ull) + 16383) / 16384 * 16384);
                e.body_offset = off;
                off += e.body_bytes;
            }
        RankTable rt;
        std::string err;
        CHECK(build_rank_table(d.data(), d.size(), n_exp, rt, err));
        CHECK(rt.total == off);
        TierSizes sz;
        sz.trunk_bytes = 3900 * MiB;
        sz.latent_bytes = 8192ull * 7 * 576 * 4;
        TierHardware hw;
        TierRequestOpts rq;
        // a 96 GiB card: Mode A
        hw.vram_bytes = 96 * GiB; hw.ram_bytes = 64 * GiB;
        TierPlan p = plan_tier(hw, rq, rt, sz);
        CHECK(p.ok && p.mode == TierMode::A && p.vram_ranks == n_exp && p.lookahead_k == 0);
        // a 24 GiB card + 128 GiB RAM: Mode B, everything else in RAM
        hw.vram_bytes = 24 * GiB; hw.ram_bytes = 128 * GiB;
        p = plan_tier(hw, rq, rt, sz);
        std::printf("%s\n", p.describe().c_str());
        // the default for cards up to 30 GiB is the pool layout: no static prefix, every card byte for experts is a slot
        CHECK(p.ok && p.mode == TierMode::B && p.lookahead_k == 2 && p.pool_mode && p.vram_ranks == 0 && p.dyn_slots > 1000);
        CHECK(p.vram_prefix_bytes == 0 && p.ram_prefix_bytes == rt.total && p.ssd_bytes == 0 && p.ring_slots == 0);
        CHECK(p.vram_total_planned <= p.vram_budget);
        // the old layout (hot prefix + a small pool) is --tier-pool off
        rq.pool = 0;
        p = plan_tier(hw, rq, rt, sz);
        std::printf("%s\n", p.describe().c_str());
        CHECK(p.ok && p.mode == TierMode::B && p.lookahead_k == 4 && !p.pool_mode && p.vram_ranks > 0 && p.vram_ranks < n_exp);
        CHECK(p.vram_prefix_bytes + p.ram_prefix_bytes == rt.total && p.ssd_bytes == 0 && p.ring_slots == 0);
        CHECK(p.vram_total_planned <= p.vram_budget);
        rq.pool = -1;
        // a 32 GiB card (RTX 5090, R9700): pool mode by default (budget 31.75 GiB <= the 32.5 GiB auto line); --tier-pool off gives the static prefix;
        // a 48 GiB card is above the line (not measured): static prefix
        {
            TierHardware h32 = hw;
            h32.vram_bytes = 32 * GiB;
            TierRequestOpts r32;
            TierPlan a32 = plan_tier(h32, r32, rt, sz);
            CHECK(a32.ok && a32.pool_mode && a32.vram_ranks == 0 && a32.dyn_slots > 3000 && a32.vram_total_planned <= a32.vram_budget);
            r32.pool = 0;
            TierPlan c32 = plan_tier(h32, r32, rt, sz);
            CHECK(c32.ok && !c32.pool_mode && c32.vram_ranks > 0);
            TierHardware h48 = hw;
            h48.vram_bytes = 48 * GiB;
            TierRequestOpts r48;
            TierPlan a48 = plan_tier(h48, r48, rt, sz);
            CHECK(a48.ok && !a48.pool_mode);
            r48.pool_auto_max = 64ull << 30;
            TierPlan b48 = plan_tier(h48, r48, rt, sz);
            CHECK(b48.ok && b48.pool_mode && b48.vram_total_planned <= b48.vram_budget);
        }
        // an MTP sidecar takes its bytes out of the pool
        {
            const int s0 = p.dyn_slots;
            (void)s0;
            TierPlan q0 = plan_tier(hw, rq, rt, sz);
            rq.mtp_bytes = 1ull * GiB;
            TierPlan q1 = plan_tier(hw, rq, rt, sz);
            rq.mtp_bytes = 0;
            CHECK(q1.dyn_slots < q0.dyn_slots && q1.vram_total_planned <= q1.vram_budget);
        }
        // 8 GiB card + 16 GiB RAM budget: Mode C, ring, SSD share
        hw.vram_bytes = 8 * GiB; hw.ram_bytes = 64 * GiB;
        rq.ram_budget = 16 * GiB;
        p = plan_tier(hw, rq, rt, sz);
        std::printf("%s\n", p.describe().c_str());
        CHECK(p.ok && p.mode == TierMode::C && p.lookahead_k == 4 && p.ring_slots >= 40 && p.ssd_bytes > 0);
        CHECK(p.vram_prefix_bytes + p.ram_prefix_bytes + p.ssd_bytes == rt.total);
        CHECK(p.ram_total_planned <= p.ram_budget);
        CHECK(!p.turbo_ssd);   // never the default
        rq.turbo_ssd = true;
        p = plan_tier(hw, rq, rt, sz);
        CHECK(p.turbo_ssd);
        rq.turbo_ssd = false;
        // forced hybrid that cannot fit
        rq.tier = TierRequest::Hybrid;
        p = plan_tier(hw, rq, rt, sz);
        CHECK(!p.ok && !p.error.empty());
        // forced vram on a small card
        rq.tier = TierRequest::Vram;
        p = plan_tier(hw, rq, rt, sz);
        CHECK(!p.ok);
        // --vram-budget-gib on a big card simulates a small one
        rq = TierRequestOpts{};
        hw.vram_bytes = 96 * GiB; hw.ram_bytes = 128 * GiB;
        rq.vram_budget = 12 * GiB; rq.ram_budget = 24 * GiB; rq.tier = TierRequest::Nvme;
        p = plan_tier(hw, rq, rt, sz);
        std::printf("%s\n", p.describe().c_str());
        CHECK(p.ok && p.mode == TierMode::C && p.vram_total_planned <= 12 * GiB);
        // monotone: a bigger card holds at least as many ranks
        int last = -1;
        for (int g : {8, 10, 12, 16, 24, 32, 48, 64}) {
            hw.vram_bytes = static_cast<uint64_t>(g) * GiB;
            hw.ram_bytes = 128 * GiB;
            rq = TierRequestOpts{};
            p = plan_tier(hw, rq, rt, sz);
            CHECK(p.ok && p.vram_ranks >= last);
            last = p.vram_ranks;
        }
    }
    if (argc > 1) {   // the fixture's real Section 3
        Ling32File f;
        std::string err;
        CHECK(f.open(argv[1], err, false));
        const auto& dir = f.reader().expert_directory();
        RankTable rt;
        CHECK(build_rank_table(dir.data(), dir.size(), f.cfg().n_exp, rt, err));
        std::printf("fixture: %d ranks, %d layers, Section 4 %llu B, slab %llu..%llu B\n", rt.n_exp, rt.n_moe, static_cast<unsigned long long>(rt.total), static_cast<unsigned long long>(rt.min_slab),
                    static_cast<unsigned long long>(rt.max_slab));
        CHECK(rt.total == f.section_bytes(4));
    }
    {   // --mtp-auto: the measured rows (see mtp_auto_pays)
        std::string why;
        CHECK(mtp_auto_pays(TierMode::A, false, 0.0, &why) && !why.empty());           // everything resident: pays (5090 tier A, PRO 6000, Spark)
        CHECK(mtp_auto_pays(TierMode::B, true, 0.0));                                  // unified memory (Mac, Spark, Strix): pays
        CHECK(mtp_auto_pays(TierMode::B, false, 46.0, &why));                          // RTX 5090, PCIe 5.0 x16: +11 % decode
        CHECK(mtp_auto_pays(TierMode::B, false, 32.0));                                // the threshold itself
        CHECK(mtp_auto_pays(TierMode::B, false, 46.0, &why, 5466));                    // RTX 5090: 5466 slots
        CHECK(!mtp_auto_pays(TierMode::B, false, 39.0, &why, 2413) && !why.empty());   // RTX 5070 Ti 16 GB on PCIe 5.0: 2413 slots, -0.7 %
        CHECK(!mtp_auto_pays(TierMode::B, false, 46.0, &why, 1485));                   // 12 GB emulation: -2.4 %
        CHECK(mtp_auto_pays(TierMode::B, false, 46.0, &why, kMtpAutoMinCardExperts));  // the cut itself
        CHECK(mtp_auto_pays(TierMode::B, false, 25.0, &why, 5958) && !why.empty());    // AMD R9700 (PCIe 4.0, 24-26 GB/s, 5958 slots): MTP +11..14 % measured, the pool size decides, not the link
        CHECK(!mtp_auto_pays(TierMode::B, false, 21.5, &why, 4076));                   // RTX 3090 / 4090: 4076 slots, forced MTP never gains
        CHECK(!mtp_auto_pays(TierMode::B, false, 12.0, &why, 6000) && !why.empty());   // PCIe 3.0 x16 with a big pool: not measured, below the floor
        CHECK(!mtp_auto_pays(TierMode::B, false, 0.0, &why, 6000));                    // link not measured: not loaded whatever the pool
        CHECK(mtp_auto_pays(TierMode::B, true, 0.0, &why, 100));                       // unified memory ignores the pool size
        CHECK(mtp_auto_pays(TierMode::A, false, 0.0, &why, 100));                      // tier A: everything is resident
        CHECK(!mtp_auto_pays(TierMode::B, false, 24.4, &why) && !why.empty());         // RTX 3090 / 4090, PCIe 4.0 x16: 1.00 tokens per verify
        CHECK(!mtp_auto_pays(TierMode::B, false, 12.0));                               // PCIe 3.0 x16 / 4.0 x8 (5060 Ti, 5080 16 GB): -3 %
        CHECK(!mtp_auto_pays(TierMode::B, false, 0.0, &why) && !why.empty());          // link not measured: not loaded (--mtp forces it)
        CHECK(!mtp_auto_pays(TierMode::C, false, 50.0));                               // SSD tier: never
        CHECK(kMtpAutoMinLinkGbps > 24.4 && kMtpAutoMinLinkGbps < 45.0);
    }
    {   // Guardrail 1: 8 GB VRAM planning retains the 600 MiB safety reserve and full vram_fixed (no aggressive tight-pool reduction)
        const int n_moe = 40, n_exp = 512;
        std::vector<strata::artifact::StrataExpertEntry> d(static_cast<size_t>(n_moe) * n_exp);
        uint64_t off = 0;
        for (int r = 0; r < n_exp; ++r)
            for (int l = 0; l < n_moe; ++l) {
                const int eid = (r * 13 + l * 5) % n_exp;
                auto& e = d[static_cast<size_t>(l) * n_exp + eid];
                std::memset(&e, 0, sizeof e);
                e.expert_id = static_cast<uint16_t>(eid);
                e.aux_offsets[0] = static_cast<uint32_t>(r);
                e.body_bytes = static_cast<uint32_t>(((r < 64 ? 6045696ull : r < 200 ? 4521984ull : 3096576ull) + 16383) / 16384 * 16384);
                e.body_offset = off;
                off += e.body_bytes;
            }
        RankTable rt;
        std::string err;
        CHECK(build_rank_table(d.data(), d.size(), n_exp, rt, err));
        TierSizes sz;
        sz.trunk_bytes = 3900 * MiB;
        sz.latent_bytes = 7ull * latent_layer_bytes(LatentFmt::F32, 16384);

        TierHardware hw8;
        hw8.vram_bytes = 8 * GiB;
        hw8.ram_bytes = 30 * GiB;
        TierRequestOpts rq_auto;
        TierRequestOpts rq_nopool;
        rq_nopool.pool = 0;
        const TierPlan p8_nopool = plan_tier(hw8, rq_nopool, rt, sz);

        // Default (opt-in OFF): preserves prior tight-pool defaults on 8 GB cards (256 MiB reserve, fixed - 512 MiB)
        const TierPlan p8_default = plan_tier(hw8, rq_auto, rt, sz);
        CHECK(p8_default.ok && p8_default.pool_mode && p8_default.vram_ranks == 0);
        CHECK(p8_default.vram_reserve == 256 * MiB);
        CHECK(p8_default.vram_budget == 8 * GiB - 256 * MiB);
        CHECK(p8_default.vram_fixed + 512 * MiB == p8_nopool.vram_fixed);

        // Opt-in (safe_low_vram_reserve = true): keeps the 600 MiB safety reserve and full vram_fixed
        TierRequestOpts rq_safe;
        rq_safe.safe_low_vram_reserve = true;
        const TierPlan p8 = plan_tier(hw8, rq_safe, rt, sz);
        CHECK(p8.ok && p8.pool_mode && p8.vram_ranks == 0);
        CHECK(p8.vram_reserve == 600 * MiB);
        CHECK(p8.vram_budget == 8 * GiB - 600 * MiB);
        CHECK(p8.vram_fixed == p8_nopool.vram_fixed);   // opt-in 8 GB must not drop 512 MiB from vram_fixed
        CHECK(p8.vram_total_planned <= p8.vram_budget);

        // Emulating an 8 GB card via --vram-budget-gib 8 with opt-in also retains the 600 MiB reserve
        TierHardware hw24;
        hw24.vram_bytes = 24 * GiB;
        hw24.ram_bytes = 128 * GiB;
        TierRequestOpts rq_emul8;
        rq_emul8.vram_budget = 8 * GiB;
        rq_emul8.safe_low_vram_reserve = true;
        const TierPlan pe8 = plan_tier(hw24, rq_emul8, rt, sz);
        CHECK(pe8.ok && pe8.pool_mode && pe8.vram_reserve == 600 * MiB && pe8.vram_fixed == p8_nopool.vram_fixed);

        // 12 GB and 24 GB cards retain tight-pool behavior (256 MiB reserve) even with opt-in
        const TierPlan p24 = plan_tier(hw24, rq_safe, rt, sz);
        CHECK(p24.ok && p24.pool_mode && p24.vram_reserve == 256 * MiB && p24.vram_fixed + 512 * MiB == p8_nopool.vram_fixed);

        // Guardrail 2: Synthetic 30 GiB Linux cgroup v2 and v1 fixtures on a 128 GiB host clamp host RAM and plan_tier
        namespace fs = std::filesystem;
        auto write_text = [](const fs::path& path, const std::string& s) {
            fs::create_directories(path.parent_path());
            std::ofstream f(path);
            CHECK(static_cast<bool>(f));
            f << s;
        };
        const long pid =
#if defined(_WIN32)
            4242;
#else
            static_cast<long>(::getpid());
#endif
        const fs::path tmp = fs::temp_directory_path() / ("strata_ling32_cgroup_test_" + std::to_string(pid));
        fs::remove_all(tmp);

        const fs::path meminfo = tmp / "meminfo";
        // Host has 128 GiB total, 96 GiB MemAvailable
        write_text(meminfo, "MemTotal:       134217728 kB\nMemFree:        67108864 kB\nMemAvailable:   100663296 kB\n");

        // cgroup v2: 30 GiB limit, 4 GiB current, 2 GiB clean unmapped inactive_file -> 28 GiB available
        {
            const fs::path cg_root = tmp / "cg_v2";
            const fs::path self_cg = tmp / "self_cg_v2";
            write_text(self_cg, "0::/kubepods.slice/pod-l32/ctr-l32\n");
            write_text(cg_root / "kubepods.slice/pod-l32/ctr-l32/memory.max", std::to_string(30ull * GiB) + "\n");
            write_text(cg_root / "kubepods.slice/pod-l32/ctr-l32/memory.current", std::to_string(4ull * GiB) + "\n");
            write_text(cg_root / "kubepods.slice/pod-l32/ctr-l32/memory.stat",
                       "inactive_file " + std::to_string(2ull * GiB) + "\n"
                       "active_file 0\n"
                       "file_mapped 0\n"
                       "file_dirty 0\n"
                       "file_writeback 0\n");
            // Default (use_cgroup = false): ignores cgroup limit and returns host MemAvailable (96 GiB)
            const uint64_t avail_default = probe_linux_host_ram_available(meminfo.string(), self_cg.string(), cg_root.string());
            CHECK(avail_default == 96ull * GiB);
            // Opt-in (use_cgroup = true): clamps to cgroup v2 available headroom (28 GiB)
            const uint64_t avail = probe_linux_host_ram_available(meminfo.string(), self_cg.string(), cg_root.string(), /*use_cgroup=*/true);
            CHECK(avail == 28ull * GiB);
            TierHardware hw_cg;
            hw_cg.vram_bytes = 8 * GiB;
            hw_cg.ram_bytes = avail;
            const TierPlan pcg = plan_tier(hw_cg, rq_auto, rt, sz);
            CHECK(pcg.ok && pcg.mode == TierMode::C);
            CHECK(pcg.ram_budget == 22ull * GiB);   // 28 GiB - 6 GiB headroom
            CHECK(pcg.ram_budget <= 30ull * GiB);
            CHECK(pcg.ram_prefix_bytes <= pcg.ram_budget);
            CHECK(pcg.ram_total_planned <= pcg.ram_budget);
        }

        // cgroup v1: 30 GiB limit, 2 GiB usage, 0 reclaimable -> 28 GiB available
        {
            const fs::path cg_root = tmp / "cg_v1";
            const fs::path self_cg = tmp / "self_cg_v1";
            write_text(self_cg, "6:memory:/docker/ling32_30g\n");
            write_text(cg_root / "memory/memory.limit_in_bytes", "9223372036854771712\n");
            write_text(cg_root / "memory/docker/ling32_30g/memory.limit_in_bytes", std::to_string(30ull * GiB) + "\n");
            write_text(cg_root / "memory/docker/ling32_30g/memory.usage_in_bytes", std::to_string(2ull * GiB) + "\n");
            write_text(cg_root / "memory/docker/ling32_30g/memory.stat", "total_inactive_file 0\ntotal_mapped_file 0\n");
            const uint64_t avail = probe_linux_host_ram_available(meminfo.string(), self_cg.string(), cg_root.string(), /*use_cgroup=*/true);
            CHECK(avail == 28ull * GiB);
            TierHardware hw_cg;
            hw_cg.vram_bytes = 8 * GiB;
            hw_cg.ram_bytes = avail;
            const TierPlan pcg = plan_tier(hw_cg, rq_auto, rt, sz);
            CHECK(pcg.ok && pcg.mode == TierMode::C);
            CHECK(pcg.ram_budget <= 30ull * GiB);
            CHECK(pcg.ram_prefix_bytes <= pcg.ram_budget);
            CHECK(pcg.ram_total_planned <= pcg.ram_budget);
        }

        // Unlimited cgroup: falls back to host MemAvailable (96 GiB)
        {
            const fs::path cg_root = tmp / "cg_unlim";
            const fs::path self_cg = tmp / "self_cg_unlim";
            write_text(self_cg, "0::/user.slice\n");
            write_text(cg_root / "user.slice/memory.max", "max\n");
            const uint64_t avail = probe_linux_host_ram_available(meminfo.string(), self_cg.string(), cg_root.string(), /*use_cgroup=*/true);
            CHECK(avail == 96ull * GiB);
        }

        fs::remove_all(tmp);
    }
    {   // Guardrail 3: grow_kv peak-byte math, pre-flight headroom admission, and atomic rollback on mid-loop failure
        const size_t row_f32 = latent_row_bytes(LatentFmt::F32, 512, 64);
        CHECK(row_f32 == 2304u);

        // 7 MLA layers at 16,384 rows
        std::vector<void*> cache(42, nullptr);
        std::vector<int> kv_cap_l(43, 0);
        const std::vector<size_t> mla_layers = {5, 11, 17, 23, 29, 35, 41};
        std::set<void*> live_allocs;
        auto mock_alloc_raw = [&](size_t bytes) -> void* {
            void* p = std::calloc(bytes > 0 ? bytes : 1, 1);
            if (p) live_allocs.insert(p);
            return p;
        };
        auto mock_free_raw = [&](void* p) {
            if (!p) return;
            CHECK(live_allocs.erase(p) == 1);
            std::free(p);
        };

        // Use small synthetic row_bytes for actual buffer allocation tests, and real row_f32 for peak math
        for (size_t il : mla_layers) {
            cache[il] = reinterpret_cast<void*>(0x1000u + il * 16u);
            kv_cap_l[il] = 16384;
        }
        const size_t peak_200k = kv_grow_peak_bytes(cache, kv_cap_l, 200000, row_f32);
        const size_t expected_200k = 7ull * (200000ull - 16384ull) * row_f32 + 16384ull * row_f32;
        CHECK(peak_200k == expected_200k);
        for (size_t il : mla_layers) kv_cap_l[il] = 200000;
        const size_t peak_262k = kv_grow_peak_bytes(cache, kv_cap_l, 262144, row_f32);
        const size_t expected_262k = 7ull * (262144ull - 200000ull) * row_f32 + 200000ull * row_f32;
        CHECK(peak_262k == expected_262k);

        // Overflow-safe headroom check
        CHECK(kv_grow_fits(2000, 1000, 1000));
        CHECK(!kv_grow_fits(1999, 1000, 1000));
        CHECK(!kv_grow_fits(500, ~size_t{0} - 100, 1000));

        // Now allocate real small buffers for the 7 MLA layers to exercise kv_grow_staged end-to-end
        const size_t test_row = 64;   // 64 B/row
        const int init_cap = 16;
        const int next_cap = 32;
        const int max_ctx = 64;
        for (size_t il : mla_layers) {
            void* buf = mock_alloc_raw(static_cast<size_t>(init_cap) * test_row);
            std::memset(buf, static_cast<int>(il), static_cast<size_t>(init_cap) * test_row);
            cache[il] = buf;
            kv_cap_l[il] = init_cap;
        }
        int kv_cap = init_cap;
        const std::vector<void*> orig_ptrs = cache;
        const std::vector<int> orig_caps = kv_cap_l;

        // Case A: Pre-flight headroom rejection restores released pool chunks and makes zero alloc calls
        {
            const size_t floor_b = 1536 * MiB;
            size_t mock_free = 1500 * MiB;
            size_t pool_releasable = 16 * MiB;   // not enough to reach floor + peak
            size_t pool_regrown = 0;
            int alloc_calls = 0;
            std::string err;
            const bool ok = kv_grow_staged(
                cache, kv_cap_l, kv_cap, next_cap, max_ctx, test_row, floor_b, /*initial_released=*/0,
                [&](size_t& fr, size_t& tot) { fr = mock_free; tot = 8 * GiB; return true; },
                [&](size_t) -> size_t { return 0; },
                [&](void** pp, size_t bytes, std::string&) { ++alloc_calls; *pp = mock_alloc_raw(bytes); return *pp != nullptr; },
                [&](void* p) { mock_free_raw(p); },
                [&](void* dst, const void* src, int old_cap, int new_cap) {
                    const size_t old_b = static_cast<size_t>(old_cap) * test_row;
                    const size_t zero_b = static_cast<size_t>(new_cap - old_cap) * test_row;
                    if (old_b) std::memcpy(dst, src, old_b);
                    if (zero_b) std::memset(static_cast<char*>(dst) + old_b, 0, zero_b);
                },
                []() {},
                [&](size_t need) -> size_t {
                    const size_t give = std::min(need, pool_releasable);
                    pool_releasable -= give;
                    mock_free += give;
                    return give;
                },
                [&](size_t max_b) -> size_t {
                    pool_regrown += max_b;
                    pool_releasable += max_b;
                    mock_free -= std::min(mock_free, max_b);
                    return max_b;
                },
                err);
            CHECK(!ok && !err.empty());
            CHECK(alloc_calls == 0);
            CHECK(pool_regrown == 16 * MiB);
            CHECK(kv_cap == init_cap && cache == orig_ptrs && kv_cap_l == orig_caps);
            CHECK(live_allocs.size() == mla_layers.size());
        }

        // Case B: Injected allocation failure at MLA layer il > 0 (4th MLA layer, index 3) rolls back atomically
        {
            const size_t floor_b = 600 * MiB;
            size_t mock_free = 600 * MiB;   // forces upfront pool release before staging
            size_t pool_releasable = 64 * MiB;
            size_t pool_released = 0;
            size_t pool_regrown = 0;
            int alloc_calls = 0;
            std::string err;
            const bool ok = kv_grow_staged(
                cache, kv_cap_l, kv_cap, next_cap, max_ctx, test_row, floor_b, /*initial_released=*/0,
                [&](size_t& fr, size_t& tot) { fr = mock_free; tot = 8 * GiB; return true; },
                [&](size_t) -> size_t { return 0; },
                [&](void** pp, size_t bytes, std::string& aerr) -> bool {
                    ++alloc_calls;
                    if (alloc_calls >= 4) { aerr = "injected OOM at layer 3"; return false; }
                    *pp = mock_alloc_raw(bytes);
                    return *pp != nullptr;
                },
                [&](void* p) { mock_free_raw(p); },
                [&](void* dst, const void* src, int old_cap, int new_cap) {
                    const size_t old_b = static_cast<size_t>(old_cap) * test_row;
                    const size_t zero_b = static_cast<size_t>(new_cap - old_cap) * test_row;
                    if (old_b) std::memcpy(dst, src, old_b);
                    if (zero_b) std::memset(static_cast<char*>(dst) + old_b, 0, zero_b);
                },
                []() {},
                [&](size_t need) -> size_t {
                    const size_t give = std::min(need, pool_releasable);
                    pool_releasable -= give;
                    pool_released += give;
                    mock_free += give;
                    return give;
                },
                [&](size_t max_b) -> size_t {
                    const size_t take = std::min(max_b, pool_released);
                    pool_regrown += take;
                    return take;
                },
                err);
            CHECK(!ok && err.find("injected OOM") != std::string::npos);
            CHECK(kv_cap == init_cap);
            CHECK(cache == orig_ptrs);
            CHECK(kv_cap_l == orig_caps);
            CHECK(live_allocs.size() == mla_layers.size());   // zero leaked staged buffers
            CHECK(pool_released > 0 && pool_regrown == pool_released);
        }

        // Case C: Successful growth commits all layers, preserves data, zeroes tail, and frees old buffers
        {
            const size_t floor_b = 600 * MiB;
            size_t mock_free = 2 * GiB;
            std::string err;
            const bool ok = kv_grow_staged(
                cache, kv_cap_l, kv_cap, next_cap, max_ctx, test_row, floor_b, /*initial_released=*/0,
                [&](size_t& fr, size_t& tot) { fr = mock_free; tot = 8 * GiB; return true; },
                [&](size_t) -> size_t { return 0; },
                [&](void** pp, size_t bytes, std::string&) { *pp = mock_alloc_raw(bytes); return *pp != nullptr; },
                [&](void* p) { mock_free_raw(p); },
                [&](void* dst, const void* src, int old_cap, int new_cap) {
                    const size_t old_b = static_cast<size_t>(old_cap) * test_row;
                    const size_t zero_b = static_cast<size_t>(new_cap - old_cap) * test_row;
                    if (old_b) std::memcpy(dst, src, old_b);
                    if (zero_b) std::memset(static_cast<char*>(dst) + old_b, 0, zero_b);
                },
                []() {},
                [](size_t) -> size_t { return 0; },
                [](size_t) -> size_t { return 0; },
                err);
            CHECK(ok && err.empty());
            CHECK(kv_cap == next_cap);
            CHECK(live_allocs.size() == mla_layers.size());
            for (size_t il : mla_layers) {
                CHECK(kv_cap_l[il] == next_cap);
                CHECK(cache[il] != orig_ptrs[il]);
                const auto* bytes = static_cast<const unsigned char*>(cache[il]);
                CHECK(bytes[0] == static_cast<unsigned char>(il));
                CHECK(bytes[static_cast<size_t>(init_cap) * test_row - 1] == static_cast<unsigned char>(il));
                CHECK(bytes[static_cast<size_t>(init_cap) * test_row] == 0);
                CHECK(bytes[static_cast<size_t>(next_cap) * test_row - 1] == 0);
            }
        }

        for (size_t il : mla_layers) mock_free_raw(cache[il]);
        CHECK(live_allocs.empty());

        // Case D: LatentFmt::Q8 (672 B/row) planar copy-and-zero across regular MLA layers + MTP sidecar cache (il = 32),
        // verifying all three planes (lat, scales, pe) survive growth and OOM rollback cleanly.
        {
            const int kv_lora = 512, rope = 64;
            const size_t row_q8 = latent_row_bytes(LatentFmt::Q8, kv_lora, rope);
            CHECK(row_q8 == 672);
            const std::vector<size_t> q8_layers = {3, 7, 11, 15, 19, 23, 27, 32};   // 7 MLA layers + MTP sidecar at index 32
            std::vector<void*> q8_cache(33, nullptr);
            std::vector<int> q8_cap_l(33, 0);
            const int q8_init = 16, q8_next = 48, q8_max = 128;

            auto lat_val = [](size_t il, int r, int c) -> int8_t {
                return static_cast<int8_t>(((il * 17 + r * 31 + c * 7) % 251) - 125);
            };
            auto sc_val = [](size_t il, int r, int b) -> uint16_t {
                return static_cast<uint16_t>(0x3000u + ((il * 29 + r * 13 + b * 5) & 0x0FFFu));
            };
            auto pe_val = [](size_t il, int r, int k) -> uint16_t {
                return static_cast<uint16_t>(0x4000u + ((il * 41 + r * 19 + k * 3) & 0x0FFFu));
            };
            auto check_q8_planes = [&](void* buf, size_t il, int cap, int populated_rows) {
                const LatentQ8Planes pl = latent_q8_planes(buf, cap, kv_lora, rope);
                for (int r = 0; r < populated_rows; ++r) {
                    for (int c = 0; c < kv_lora; ++c)
                        if (pl.lat[static_cast<size_t>(r) * kv_lora + c] != lat_val(il, r, c)) return false;
                    for (int b = 0; b < kv_lora / 32; ++b)
                        if (pl.scales[static_cast<size_t>(r) * (kv_lora / 32) + b] != sc_val(il, r, b)) return false;
                    for (int k = 0; k < rope; ++k)
                        if (pl.pe[static_cast<size_t>(r) * rope + k] != pe_val(il, r, k)) return false;
                }
                for (int r = populated_rows; r < cap; ++r) {
                    for (int c = 0; c < kv_lora; ++c)
                        if (pl.lat[static_cast<size_t>(r) * kv_lora + c] != 0) return false;
                    for (int b = 0; b < kv_lora / 32; ++b)
                        if (pl.scales[static_cast<size_t>(r) * (kv_lora / 32) + b] != 0) return false;
                    for (int k = 0; k < rope; ++k)
                        if (pl.pe[static_cast<size_t>(r) * rope + k] != 0) return false;
                }
                return true;
            };

            for (size_t il : q8_layers) {
                void* buf = mock_alloc_raw(latent_layer_bytes(LatentFmt::Q8, q8_init, kv_lora, rope));
                const LatentQ8Planes pl = latent_q8_planes(buf, q8_init, kv_lora, rope);
                for (int r = 0; r < q8_init; ++r) {
                    for (int c = 0; c < kv_lora; ++c) pl.lat[static_cast<size_t>(r) * kv_lora + c] = lat_val(il, r, c);
                    for (int b = 0; b < kv_lora / 32; ++b) pl.scales[static_cast<size_t>(r) * (kv_lora / 32) + b] = sc_val(il, r, b);
                    for (int k = 0; k < rope; ++k) pl.pe[static_cast<size_t>(r) * rope + k] = pe_val(il, r, k);
                }
                q8_cache[il] = buf;
                q8_cap_l[il] = q8_init;
            }
            int q8_cap = q8_init;
            const std::vector<void*> q8_orig_ptrs = q8_cache;
            const std::vector<int> q8_orig_caps = q8_cap_l;

            auto q8_copy_zero = [&](void* dst, const void* src, int old_cap, int new_cap) {
                latent_copy_and_zero(
                    LatentFmt::Q8, dst, src, old_cap, new_cap,
                    [](void* d, const void* s, size_t bytes) { std::memcpy(d, s, bytes); },
                    [](void* d, size_t bytes) { std::memset(d, 0, bytes); },
                    kv_lora, rope);
            };

            // Q8 OOM rollback at the MTP sidecar layer (8th allocation) leaves all 3 planes untouched
            {
                int alloc_calls = 0;
                std::string err;
                const bool ok = kv_grow_staged(
                    q8_cache, q8_cap_l, q8_cap, q8_next, q8_max, row_q8, 600 * MiB, /*initial_released=*/0,
                    [](size_t& fr, size_t& tot) { fr = 2 * GiB; tot = 8 * GiB; return true; },
                    [](size_t) -> size_t { return 0; },
                    [&](void** pp, size_t bytes, std::string& aerr) -> bool {
                        ++alloc_calls;
                        if (alloc_calls >= 8) { aerr = "injected Q8 OOM at MTP layer"; return false; }
                        *pp = mock_alloc_raw(bytes);
                        return *pp != nullptr;
                    },
                    [&](void* p) { mock_free_raw(p); },
                    q8_copy_zero,
                    []() {},
                    [](size_t) -> size_t { return 0; },
                    [](size_t) -> size_t { return 0; },
                    err);
                CHECK(!ok && err.find("injected Q8 OOM") != std::string::npos);
                CHECK(q8_cap == q8_init && q8_cache == q8_orig_ptrs && q8_cap_l == q8_orig_caps);
                CHECK(live_allocs.size() == q8_layers.size());
                for (size_t il : q8_layers) CHECK(check_q8_planes(q8_cache[il], il, q8_init, q8_init));
            }

            // Q8 successful growth preserves all 3 planes and zero-fills each plane's tail
            {
                std::string err;
                const bool ok = kv_grow_staged(
                    q8_cache, q8_cap_l, q8_cap, q8_next, q8_max, row_q8, 600 * MiB, /*initial_released=*/0,
                    [](size_t& fr, size_t& tot) { fr = 2 * GiB; tot = 8 * GiB; return true; },
                    [](size_t) -> size_t { return 0; },
                    [&](void** pp, size_t bytes, std::string&) {
                        *pp = mock_alloc_raw(bytes);
                        if (*pp) std::memset(*pp, 0xAA, bytes);   // poison newly allocated buffer to catch missed tail zeroes
                        return *pp != nullptr;
                    },
                    [&](void* p) { mock_free_raw(p); },
                    q8_copy_zero,
                    []() {},
                    [](size_t) -> size_t { return 0; },
                    [](size_t) -> size_t { return 0; },
                    err);
                CHECK(ok && err.empty());
                CHECK(q8_cap == q8_next);
                CHECK(live_allocs.size() == q8_layers.size());
                for (size_t il : q8_layers) {
                    CHECK(q8_cap_l[il] == q8_next);
                    CHECK(q8_cache[il] != q8_orig_ptrs[il]);
                    CHECK(check_q8_planes(q8_cache[il], il, q8_next, q8_init));
                }
            }

            // Edge cases for latent_copy_and_zero: old_cap == 0 and new_cap == old_cap skip zero-byte ops
            {
                std::vector<unsigned char> dst(latent_layer_bytes(LatentFmt::Q8, 8, kv_lora, rope), 0xCD);
                int copies = 0, zeroes = 0;
                latent_copy_and_zero(
                    LatentFmt::Q8, dst.data(), nullptr, 0, 8,
                    [&](void*, const void*, size_t) { ++copies; },
                    [&](void* d, size_t n) { ++zeroes; std::memset(d, 0, n); },
                    kv_lora, rope);
                CHECK(copies == 0 && zeroes == 3);
                bool all_zero = true;
                for (unsigned char b : dst) if (b != 0) all_zero = false;
                CHECK(all_zero);

                copies = 0; zeroes = 0;
                std::vector<unsigned char> dst2(latent_layer_bytes(LatentFmt::Q8, q8_next, kv_lora, rope), 0xEF);
                latent_copy_and_zero(
                    LatentFmt::Q8, dst2.data(), q8_cache[3], q8_next, q8_next,
                    [&](void* d, const void* s, size_t n) { ++copies; std::memcpy(d, s, n); },
                    [&](void*, size_t) { ++zeroes; },
                    kv_lora, rope);
                CHECK(copies == 3 && zeroes == 0);
                CHECK(check_q8_planes(dst2.data(), 3, q8_next, q8_init));

                // Contiguous format (F32) still uses 1 flat copy + 1 tail zero
                copies = 0; zeroes = 0;
                std::vector<unsigned char> fsrc(latent_layer_bytes(LatentFmt::F32, 4, kv_lora, rope), 0x5A);
                std::vector<unsigned char> fdst(latent_layer_bytes(LatentFmt::F32, 8, kv_lora, rope), 0xAA);
                latent_copy_and_zero(
                    LatentFmt::F32, fdst.data(), fsrc.data(), 4, 8,
                    [&](void* d, const void* s, size_t n) { ++copies; std::memcpy(d, s, n); },
                    [&](void* d, size_t n) { ++zeroes; std::memset(d, 0, n); },
                    kv_lora, rope);
                CHECK(copies == 1 && zeroes == 1);
                CHECK(fdst[0] == 0x5A && fdst[fsrc.size() - 1] == 0x5A);
                CHECK(fdst[fsrc.size()] == 0 && fdst.back() == 0);
            }

            for (size_t il : q8_layers) mock_free_raw(q8_cache[il]);
            CHECK(live_allocs.empty());
        }
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ling32_tier_planner_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
