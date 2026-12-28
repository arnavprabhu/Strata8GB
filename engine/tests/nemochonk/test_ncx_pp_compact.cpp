// engine/tests/nemochonk/test_ncx_pp_compact.cpp
// Pure-CPU host tests for NCX compact prefill guards, pp_begin RAII flag cleanup,
// NCX_PP_ALIAS non-overlap arena layout math, and NCX_SSD_PAR offset-sorted parallel read parity.

#include "ncx_pack.hpp"
#include "ncx_pp_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// 1. Exhaustive eligibility matrix for ncx::compact_prefill_allowed.
void test_compact_eligibility() {
    for (int env = 0; env <= 1; ++env) {
        for (int gp = 0; gp <= 1; ++gp) {
            for (int i8 : {0, 1, 2}) {
                for (int bw = 0; bw <= 1; ++bw) {
                    for (int f16 = 0; f16 <= 1; ++f16) {
                        for (int hip = 0; hip <= 1; ++hip) {
                            const bool got = ncx::compact_prefill_allowed(
                                env != 0, gp != 0, i8, bw != 0, f16 != 0, hip != 0);
                            const bool expect = (env != 0) && (gp != 0) && (i8 > 0) &&
                                                (bw == 0) && (f16 == 0) && (hip == 0);
                            if (got != expect) {
                                std::fprintf(stderr,
                                             "FAIL: compact_prefill_allowed(env=%d gp=%d i8=%d bw=%d f16=%d hip=%d) = %d, expected %d\n",
                                             env, gp, i8, bw, f16, hip, got ? 1 : 0, expect ? 1 : 0);
                                ++g_failures;
                            }
                        }
                    }
                }
            }
        }
    }
    // Explicit sm_120 + NCX_BW=1 case: grouped_i8 stays 1 while bw_experts becomes true.
    check(!ncx::compact_prefill_allowed(true, true, 1, /*bw_experts=*/true, false, false),
          "sm_120 with bw_experts=true must reject compact prefill");
    // Explicit HIP case: must always reject compact prefill.
    check(!ncx::compact_prefill_allowed(true, true, 1, false, false, /*is_hip=*/true),
          "STRATA_USE_HIP must reject compact prefill");
    // Explicit sm_70/75 f16tc case: must reject compact prefill.
    check(!ncx::compact_prefill_allowed(true, true, 1, false, /*f16tc=*/true, false),
          "f16tc must reject compact prefill");
    // Valid sm_80/86/89/120 (without BW) case: allowed.
    check(ncx::compact_prefill_allowed(true, true, 1, false, false, false),
          "valid CUDA grouped_i8=1 without bw/f16tc must allow compact prefill");
    check(ncx::compact_prefill_allowed(true, true, 2, false, false, false),
          "valid CUDA grouped_i8=2 without bw/f16tc must allow compact prefill");
}

// 2. Dispatch decision guard tests matching launch_expert_pairs_grouped in ncx_expert_grouped.inc.
void test_grouped_dispatch_guards() {
    using A = ncx::GroupedDispatchAction;
    constexpr int MIN_T = 32;

    // Prefill tail chunk 8 < T < 32 with sc.compact=true must still allow per-pair fallback
    // (31 * 10 = 310 < 512 minimum pp_grp_cap).
    check(ncx::grouped_dispatch_decision(true, 31, MIN_T, 310, 0, true, false, 1, false, false, true, true) ==
              A::FallbackPerPair,
          "compact tail chunk T=31 must fall back to per-pair");
    check(ncx::grouped_dispatch_decision(true, 9, MIN_T, 90, 0, true, false, 1, false, false, true, true) ==
              A::FallbackPerPair,
          "compact tail chunk T=9 must fall back to per-pair");

    // Compact at T >= 32 with valid CUDA grouped_i8 and alloc OK -> RunGroupedI8.
    check(ncx::grouped_dispatch_decision(true, 32, MIN_T, 320, 0, true, false, 1, false, false, true, true) ==
              A::RunGroupedI8,
          "compact T=32 with grouped_i8=1 and sc.a==nullptr must run grouped i8");

    // Compact at T >= 32 under HIP -> AbortUnsafe.
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, true, true, 0, false, false, false, true) ==
              A::AbortUnsafe,
          "compact T=64 under HIP must abort");

    // Compact at T >= 32 with bw_on=true -> AbortUnsafe (must not enter BW/TF32 kernels).
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, true, false, 1, true, false, true, true) ==
              A::AbortUnsafe,
          "compact T=64 with bw_on=true must abort");

    // Compact at T >= 32 with grouped_i8=0 -> AbortUnsafe.
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, true, false, 0, false, false, true, true) ==
              A::AbortUnsafe,
          "compact T=64 with grouped_i8=0 must abort");

    // Compact at T >= 32 with cudaMalloc failure -> AbortUnsafe (must not fall back to per-pair).
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, true, false, 1, false, false, true, false) ==
              A::AbortUnsafe,
          "compact T=64 on scratch alloc failure must abort");

    // Compact at T >= 32 with grouped_on=false -> AbortUnsafe.
    check(ncx::grouped_dispatch_decision(false, 64, MIN_T, 640, 0, true, false, 1, false, false, true, true) ==
              A::AbortUnsafe,
          "compact T=64 with grouped_on=false must abort");

    // Non-compact HIP with sc.a == nullptr -> FallbackPerPair; with sc.a != nullptr -> RunGroupedOther.
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, false, true, 0, false, false, false, true) ==
              A::FallbackPerPair,
          "non-compact HIP with sc.a==nullptr must fall back");
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, false, true, 0, false, true, false, true) ==
              A::RunGroupedOther,
          "non-compact HIP with sc.a!=nullptr must run HIP WMMA grouped path");

    // Non-compact CUDA with bw_on=true and sc.a!=nullptr -> RunGroupedOther (unchanged default/BW behavior).
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, false, false, 1, true, true, true, true) ==
              A::RunGroupedOther,
          "non-compact CUDA with bw_on=true must run BW grouped path");

    // Non-compact CUDA on cudaMalloc failure -> FallbackPerPair (unchanged behavior).
    check(ncx::grouped_dispatch_decision(true, 64, MIN_T, 640, 0, false, false, 1, false, true, true, false) ==
              A::FallbackPerPair,
          "non-compact CUDA on scratch alloc failure must fall back to per-pair");
}

// 3. RAII PpAllocFlagGuard cleanup across normal exit, early returns (L1568 / L1572), and exception unwind.
void test_pp_begin_flag_cleanup() {
    int pp_alloc_compact = 0;
    bool pp_alloc_alias = false;

    auto sim_pp_begin = [&](int exit_point) {
        ncx::PpAllocFlagGuard guard(pp_alloc_compact, pp_alloc_alias, 2048, true);
        check(pp_alloc_compact == 2048 && pp_alloc_alias, "guard must set flags on entry");
        if (exit_point == 1) return 512;  // early return at L1568 (T <= tmax || need > frac * hot_end)
        if (exit_point == 2) return 512;  // early return at L1572 (hot_end - start < need)
        if (exit_point == 3) throw std::runtime_error("simulated error");
        return 2048;  // normal exit
    };

    check(sim_pp_begin(1) == 512, "early return 1 result");
    check(pp_alloc_compact == 0 && !pp_alloc_alias, "flags cleared on early return 1 (L1568)");

    check(sim_pp_begin(2) == 512, "early return 2 result");
    check(pp_alloc_compact == 0 && !pp_alloc_alias, "flags cleared on early return 2 (L1572)");

    bool caught = false;
    try {
        (void)sim_pp_begin(3);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    check(caught, "exception unwind caught");
    check(pp_alloc_compact == 0 && !pp_alloc_alias, "flags cleared on exception unwind");

    check(sim_pp_begin(0) == 2048, "normal exit result");
    check(pp_alloc_compact == 0 && !pp_alloc_alias, "flags cleared on normal exit");
}

// 4. NCX_PP_ALIAS non-overlap offset math from ncx_main.cu:L1167-L1245.
struct Range {
    const char* name;
    size_t lo;
    size_t hi;
};

bool ranges_disjoint(const std::vector<Range>& rs, std::string& err) {
    for (size_t i = 0; i < rs.size(); ++i) {
        if (rs[i].lo % 256 != 0) {
            err = std::string(rs[i].name) + " is not 256-byte aligned";
            return false;
        }
        if (rs[i].hi < rs[i].lo) {
            err = std::string(rs[i].name) + " has inverted range";
            return false;
        }
        for (size_t j = i + 1; j < rs.size(); ++j) {
            if (rs[i].lo < rs[j].hi && rs[j].lo < rs[i].hi) {
                err = std::string(rs[i].name) + " overlaps " + rs[j].name;
                return false;
            }
        }
    }
    return true;
}

size_t verify_row_scratch_layout(size_t T, int pp_alloc_compact, bool pp_alloc_alias) {
    constexpr size_t H = 3072, R = 3, LAT = 768, IDIM = 4096, NEXP = 512, TOPK = 10;
    constexpr size_t GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
    constexpr size_t DQ = GDP_HEADS * GDP_QK, DK = GDP_HEADS * GDP_HH * GDP_QK;
    constexpr size_t DV = GDP_HEADS * GDP_HH * GDP_V, DG = GDP_HEADS * GDP_V;
    constexpr size_t DD = GDP_HEADS, DB = GDP_HEADS * GDP_HH;
    constexpr size_t GDP_FUSED = DQ + DK + DV + DG + DD + DB;
    constexpr size_t ATT_HEADS = 16, ATT_HD = 256, IDX_HEADS = 4, IDX_HD = 128, DSA_TOPK = 2048;
    constexpr size_t emb_row_bytes = H * 2;  // BF16 worst-case row size

    size_t arena_used = 0;
    auto alloc = [&](const char* name, size_t elems, size_t elem_bytes) -> Range {
        const size_t b = (elems * elem_bytes + 255) & ~(size_t)255;
        const Range r{name, arena_used, arena_used + b};
        arena_used += b;
        return r;
    };

    std::vector<Range> always_live;
    always_live.push_back(alloc("d_emb_raw", T * emb_row_bytes, 1));
    always_live.push_back(alloc("d_streams", T * R * H, 4));
    always_live.push_back(alloc("d_ids", T, 4));
    always_live.push_back(alloc("d_emb", T * H, 2));
    always_live.push_back(alloc("d_normed", T * H, 2));
    always_live.push_back(alloc("d_shortcut", T * H, 2));
    always_live.push_back(alloc("d_mixer", T * H, 2));
    always_live.push_back(alloc("d_ffn_in", T * H, 2));
    always_live.push_back(alloc("d_ffn_out", T * H, 2));
    always_live.push_back(alloc("d_shared_out", T * H, 2));
    always_live.push_back(alloc("d_routed_out", T * H, 2));

    const bool do_alias = pp_alloc_alias;
    const size_t u_base = do_alias ? arena_used : 0;
    size_t u_peak = u_base;

    if (do_alias) arena_used = u_base;
    const Range r_shared_inter = alloc("d_shared_inter", T * IDIM, 2);
    if (do_alias) { u_peak = std::max(u_peak, arena_used); arena_used = u_base; }

    const Range r_dense_inter = alloc("d_dense_inter", T * 12288, 2);
    if (do_alias) { u_peak = std::max(u_peak, arena_used); arena_used = u_base; }

    std::vector<Range> gdp_arm;
    gdp_arm.push_back(alloc("d_gdp_fused", T * GDP_FUSED, 2));
    gdp_arm.push_back(alloc("d_gdp_q", T * DQ, 2));
    gdp_arm.push_back(alloc("d_gdp_k", T * DK, 2));
    gdp_arm.push_back(alloc("d_gdp_v", T * DV, 2));
    gdp_arm.push_back(alloc("d_gdp_qc", T * DQ, 2));
    gdp_arm.push_back(alloc("d_gdp_kc", T * DK, 2));
    gdp_arm.push_back(alloc("d_gdp_vc", T * DV, 2));
    gdp_arm.push_back(alloc("d_gdp_gate", T * DG, 2));
    gdp_arm.push_back(alloc("d_gdp_decay", T * DD, 2));
    gdp_arm.push_back(alloc("d_gdp_beta", T * DB, 2));
    gdp_arm.push_back(alloc("d_gdp_o", T * DG, 2));
    gdp_arm.push_back(alloc("d_gdp_onorm", T * DG, 2));
    if (do_alias) { u_peak = std::max(u_peak, arena_used); arena_used = u_base; }

    std::vector<Range> dsa_arm;
    dsa_arm.push_back(alloc("d_dsa_q", T * ATT_HEADS * ATT_HD, 2));
    dsa_arm.push_back(alloc("d_dsa_k", T * ATT_HD, 2));
    dsa_arm.push_back(alloc("d_dsa_v", T * ATT_HD, 2));
    dsa_arm.push_back(alloc("d_dsa_o", T * ATT_HEADS * ATT_HD, 2));
    dsa_arm.push_back(alloc("d_idx_qin", T * H, 2));
    dsa_arm.push_back(alloc("d_idx_q", T * IDX_HEADS * IDX_HD, 2));
    dsa_arm.push_back(alloc("d_idx_k", T * IDX_HD, 2));
    dsa_arm.push_back(alloc("d_idx_kn", T * IDX_HD, 2));
    dsa_arm.push_back(alloc("d_idx_w", T * IDX_HEADS, 2));
    dsa_arm.push_back(alloc("d_idx_topk", T * DSA_TOPK, 4));
    const size_t split_slots = std::max<size_t>(T, 256);
    dsa_arm.push_back(alloc("d_split_o", split_slots * ATT_HEADS * ATT_HD, 4));
    dsa_arm.push_back(alloc("d_split_ml", split_slots * ATT_HEADS * 2, 4));
    if (do_alias) { u_peak = std::max(u_peak, arena_used); arena_used = u_peak; }

    always_live.push_back(alloc("d_router", T * NEXP, 4));
    always_live.push_back(alloc("d_topk_ids", T * TOPK, 4));
    always_live.push_back(alloc("d_topk_wts", T * TOPK, 4));
    always_live.push_back(alloc("d_latent", T * LAT, 2));
    always_live.push_back(alloc("d_zroute", T * LAT, 2));
    always_live.push_back(alloc("d_znorm", T * LAT, 2));
    always_live.push_back(alloc("xs.zp", T * LAT, 4));
    always_live.push_back(alloc("xs.zh", T * LAT, 4));
    if (pp_alloc_compact > 0) {
        const size_t P = (size_t)pp_alloc_compact;
        always_live.push_back(alloc("xs.h", P * IDIM, 4));
        always_live.push_back(alloc("xs.aq", P * 8192, 1));
        always_live.push_back(alloc("xs.as", P * 32, 4));
    } else {
        always_live.push_back(alloc("xs.h", T * TOPK * IDIM, 4));
        always_live.push_back(alloc("xs.a", T * TOPK * IDIM, 4));
        always_live.push_back(alloc("xs.aq", T * TOPK * 8192, 1));
        always_live.push_back(alloc("xs.as", T * TOPK * 32, 4));
    }

    Range r_xs_y;
    if (do_alias) {
        const size_t tail_end = arena_used;
        arena_used = u_base;
        r_xs_y = alloc("xs.y", T * TOPK * LAT, 4);
        // Critical invariant: xs.y placed at u_base must stay <= u_peak so it cannot overlap d_router..xs.as.
        check(r_xs_y.hi <= u_peak, "aliased xs.y must fit within [u_base, u_peak) without overlapping tail");
        arena_used = std::max(tail_end, std::max(u_peak, arena_used));
    } else {
        r_xs_y = alloc("xs.y", T * TOPK * LAT, 4);
    }

    always_live.push_back(alloc("d_final_h", T * H, 2));
    always_live.push_back(alloc("d_pairs", T * TOPK, 4));

    auto check_phase = [&](const char* phase_name, const std::vector<Range>& arm) {
        std::vector<Range> all = always_live;
        all.insert(all.end(), arm.begin(), arm.end());
        std::string err;
        if (!ranges_disjoint(all, err)) {
            std::fprintf(stderr, "FAIL: phase %s (T=%zu compact=%d alias=%d): %s\n",
                         phase_name, T, pp_alloc_compact, pp_alloc_alias ? 1 : 0, err.c_str());
            ++g_failures;
        }
    };

    check_phase("shared_inter", {r_shared_inter});
    check_phase("dense_inter", {r_dense_inter});
    check_phase("gdp", gdp_arm);
    check_phase("dsa", dsa_arm);
    check_phase("routed_y", {r_xs_y});

    return arena_used;
}

void test_alias_layout_math() {
    for (size_t T : {size_t{16}, size_t{32}, size_t{64}, size_t{512}, size_t{1024}, size_t{2048}, size_t{4096}}) {
        for (int cmp : {0, 512, 1024, 2048}) {
            const size_t no_alias_bytes = verify_row_scratch_layout(T, cmp, false);
            const size_t alias_bytes = verify_row_scratch_layout(T, cmp, true);
            check(alias_bytes < no_alias_bytes, "NCX_PP_ALIAS must strictly reduce total arena bytes");
        }
    }
}

// 5. NCX_SSD_PAR offset-sorted parallel read parity against sequential ncx::Pack::pread_all.
void test_ssd_par_read_parity() {
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "strata_ncx_ssd_par_parity_test.bin";
    constexpr size_t FILE_SIZE = 2 * 1024 * 1024;  // 2 MiB synthetic slab store
    std::vector<uint8_t> file_data(FILE_SIZE);
    uint32_t rng = 0x51A7A8B0u;
    for (size_t i = 0; i < FILE_SIZE; ++i) {
        rng = rng * 1664525u + 1013904223u;
        file_data[i] = (uint8_t)((rng >> 24) ^ (i * 131u));
    }
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        check(ofs.good(), "open synthetic SSD parity file for writing");
        ofs.write(reinterpret_cast<const char*>(file_data.data()), (std::streamsize)file_data.size());
        ofs.close();
    }

    ncx::Pack pack;
#if defined(_WIN32)
    pack.win_file = ::CreateFileA(tmp_path.string().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    check(pack.win_file != INVALID_HANDLE_VALUE, "open synthetic file handle (Windows)");
#else
    pack.fd = ::open(tmp_path.c_str(), O_RDONLY);
    check(pack.fd >= 0, "open synthetic file fd (POSIX)");
#endif

    // Build 75 slabs with scrambled offsets and varying sizes (including unaligned sizes).
    constexpr int N_SLABS = 75;
    constexpr size_t MAX_SLAB = 24576;
    std::vector<ncx::SsdReadJob> jobs;
    jobs.reserve(N_SLABS);
    for (int i = 0; i < N_SLABS; ++i) {
        const uint32_t sz = (uint32_t)(4096 + ((i * 3571) % (int)(MAX_SLAB - 4096)));
        const uint64_t off = (uint64_t)(((i * 97813ull) % (FILE_SIZE - MAX_SLAB)));
        jobs.push_back(ncx::SsdReadJob{i, off, sz, 0});
    }

    // Reference: sequential Pack::pread_all.
    std::vector<std::vector<uint8_t>> ref_bytes(N_SLABS);
    for (const auto& jb : jobs) {
        ref_bytes[(size_t)jb.id].resize(jb.bytes);
        check(pack.pread_all(ref_bytes[(size_t)jb.id].data(), jb.off, jb.bytes),
              "sequential Pack::pread_all must succeed");
    }

    // Compare offset-sorted parallel wave reads across multiple thread counts and staging ring sizes.
    for (int n_threads : {1, 4, 8, 16}) {
        for (int nstage : {4, 16, 32}) {
            std::vector<uint8_t> h_stage((size_t)nstage * MAX_SLAB, 0);
            std::vector<std::vector<uint8_t>> par_bytes(N_SLABS);
            std::vector<uint64_t> observed_offsets;
            observed_offsets.reserve(N_SLABS);

            const bool ok = ncx::run_ssd_par_waves(
                jobs, /*sort_by_offset=*/true, n_threads, nstage, MAX_SLAB, h_stage.data(),
                [&](uint8_t* dst, uint64_t off, uint32_t bytes) {
                    return pack.pread_all(dst, off, bytes);
                },
                [&](const ncx::SsdReadJob& jb, const uint8_t* src) {
                    observed_offsets.push_back(jb.off);
                    par_bytes[(size_t)jb.id].assign(src, src + jb.bytes);
                });
            check(ok, "run_ssd_par_waves must succeed");
            check(observed_offsets.size() == (size_t)N_SLABS, "all slabs must be delivered");
            check(std::is_sorted(observed_offsets.begin(), observed_offsets.end()),
                  "offset-sorted waves must deliver jobs in non-decreasing file offset order");
            for (int i = 0; i < N_SLABS; ++i) {
                if (par_bytes[(size_t)i] != ref_bytes[(size_t)i]) {
                    std::fprintf(stderr, "FAIL: SSD par mismatch on slab %d (thr=%d nstage=%d)\n",
                                 i, n_threads, nstage);
                    ++g_failures;
                    break;
                }
            }
        }
    }

    pack.close();
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

}  // namespace

int main() {
    test_compact_eligibility();
    test_grouped_dispatch_guards();
    test_pp_begin_flag_cleanup();
    test_alias_layout_math();
    test_ssd_par_read_parity();

    if (g_failures != 0) {
        std::fprintf(stderr, "ncx_pp_compact_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ncx_pp_compact_test: ALL PASS\n");
    return 0;
}
