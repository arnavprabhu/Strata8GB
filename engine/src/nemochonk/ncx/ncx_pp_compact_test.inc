// ncx_pp_compact_test.inc - CUDA compact grouped-i8 parity test (no model weights required).
// Compares launch_expert_pairs_grouped output sc.y with sc.compact = true (sc.a == nullptr,
// sc.h/aq/as sized to np) against sc.compact = false (sc.h/a/aq/as sized to T * TOPK) for both
// 1-plane (grouped_i8 = 1) and 2-plane (grouped_i8 = 2) modes.
// Included by ncx_main.cu before main().
#if !defined(STRATA_USE_HIP)
static int cmd_pp_compact_test() {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::printf("ppcompacttest: no CUDA device\n");
        return 2;
    }
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major < 8) {
        std::printf("ppcompacttest: needs sm_80+ (got sm_%d%d)\n", major, minor);
        return 2;
    }

    constexpr int T_TEST = 64;     // >= NCX_GROUPED_MIN_T (32)
    constexpr int K10 = TOPK;      // 10
    constexpr int TOTAL_P = T_TEST * K10;  // 640
    constexpr int N_TEST_EXP = 8;
    const uint64_t w1_bytes = ncx::matrix_bytes(ncx::C_MXFP4, IDIM, LAT);  // [4096, 768]
    const uint64_t w2_bytes = ncx::matrix_bytes(ncx::C_MXFP4, LAT, IDIM);  // [768, 4096]
    const uint64_t slab_bytes = w1_bytes + w2_bytes;

    uint32_t rng = 0xC0FFEE42u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f = [&]() { return ((float)((next_u32() >> 8) & 0xFFFFu) / 65536.f) - 0.5f; };

    // Build synthetic MXFP4 slabs with valid E8M0 exponents (124..127) and non-zero nibbles.
    std::vector<uint8_t> h_slabs((size_t)N_TEST_EXP * (size_t)slab_bytes);
    for (int e = 0; e < N_TEST_EXP; ++e) {
        uint8_t* base = h_slabs.data() + (size_t)e * (size_t)slab_bytes;
        auto fill_mx = [&](uint8_t* dst, uint64_t rows, uint64_t cols) {
            const uint64_t n = rows * cols;
            const uint64_t data_bytes = n / 2;
            const uint64_t scale_bytes = n / 32;
            for (uint64_t i = 0; i < data_bytes; ++i) dst[i] = (uint8_t)(next_u32() & 0xFFu);
            for (uint64_t i = 0; i < scale_bytes; ++i) dst[data_bytes + i] = (uint8_t)(123 + (next_u32() & 3u));
        };
        fill_mx(base, IDIM, LAT);
        fill_mx(base + w1_bytes, LAT, IDIM);
    }

    // Build router ids [T_TEST * K10] and a sparse subset of np pairs with global pair IDs > np
    // so any global-vs-compact indexing bug would immediately corrupt output or fault.
    std::vector<int> h_ids(TOTAL_P);
    std::vector<int> h_pairs;
    for (int p = 0; p < TOTAL_P; ++p) {
        h_ids[p] = (int)(next_u32() % (uint32_t)N_TEST_EXP);
        if ((p % 3) != 0) h_pairs.push_back(p);  // ~426 pairs spanning [1, 639], many > np
    }
    const int np = (int)h_pairs.size();

    std::vector<uint16_t> h_z((size_t)T_TEST * LAT);
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = f2bf(next_f() * 2.0f);

    uint8_t* d_slabs = nullptr;
    uint8_t* d_e8p = nullptr;
    ncx::ExpDesc* d_tab = nullptr;
    int* d_ids = nullptr;
    int* d_pairs = nullptr;
    bf16* d_z = nullptr;
    CK(cudaMalloc(&d_slabs, h_slabs.size()));
    CK(cudaMalloc(&d_e8p, 256 * 8));
    CK(cudaMalloc(&d_tab, (size_t)NEXP * sizeof(ncx::ExpDesc)));
    CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
    CK(cudaMalloc(&d_pairs, h_pairs.size() * sizeof(int)));
    CK(cudaMalloc(&d_z, h_z.size() * sizeof(uint16_t)));

    CK(cudaMemcpy(d_slabs, h_slabs.data(), h_slabs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_e8p, 0, 256 * 8));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pairs, h_pairs.data(), h_pairs.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    std::vector<ncx::ExpDesc> h_tab((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
    for (int e = 0; e < N_TEST_EXP; ++e) {
        h_tab[(size_t)e].base = d_slabs + (size_t)e * (size_t)slab_bytes;
        h_tab[(size_t)e].w2off = (uint32_t)w1_bytes;
        h_tab[(size_t)e].c1 = (uint8_t)ncx::C_MXFP4;
        h_tab[(size_t)e].c2 = (uint8_t)ncx::C_MXFP4;
        h_tab[(size_t)e].flags = 0;
    }
    CK(cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));

    ncx::ExpertScratch sc_full{};
    sc_full.compact = false;
    CK(cudaMalloc(&sc_full.h, (size_t)TOTAL_P * IDIM * sizeof(float)));
    CK(cudaMalloc(&sc_full.a, (size_t)TOTAL_P * IDIM * sizeof(float)));
    CK(cudaMalloc(&sc_full.aq, (size_t)TOTAL_P * 8192));
    CK(cudaMalloc(&sc_full.as, (size_t)TOTAL_P * 32 * sizeof(float)));
    CK(cudaMalloc(&sc_full.y, (size_t)TOTAL_P * LAT * sizeof(float)));

    ncx::ExpertScratch sc_cmp{};
    sc_cmp.compact = true;
    sc_cmp.a = nullptr;  // compact mode must not dereference sc.a
    CK(cudaMalloc(&sc_cmp.h, (size_t)np * IDIM * sizeof(float)));
    CK(cudaMalloc(&sc_cmp.aq, (size_t)np * 8192));
    CK(cudaMalloc(&sc_cmp.as, (size_t)np * 32 * sizeof(float)));
    CK(cudaMalloc(&sc_cmp.y, (size_t)TOTAL_P * LAT * sizeof(float)));

    cudaStream_t st = nullptr;
    std::vector<float> y_full((size_t)TOTAL_P * LAT);
    std::vector<float> y_cmp((size_t)TOTAL_P * LAT);

    ncx::set_grouped_prefill(true);
    ncx::set_bw_experts(false);
    ncx::set_expert_rows(T_TEST);

    int bad = 0;
    for (int i8_mode = 1; i8_mode <= 2; ++i8_mode) {
        ncx::set_grouped_i8(i8_mode);
        CK(cudaMemset(sc_full.y, 0, (size_t)TOTAL_P * LAT * sizeof(float)));
        CK(cudaMemset(sc_cmp.y, 0, (size_t)TOTAL_P * LAT * sizeof(float)));

        ncx::launch_expert_prep(d_z, T_TEST, sc_full, st);
        ncx::launch_expert_pairs(d_tab, d_ids, d_pairs, np, K10, CLAMP, d_e8p, sc_full, st);
        ncx::launch_expert_prep(d_z, T_TEST, sc_cmp, st);
        ncx::launch_expert_pairs(d_tab, d_ids, d_pairs, np, K10, CLAMP, d_e8p, sc_cmp, st);
        CK(cudaDeviceSynchronize());

        CK(cudaMemcpy(y_full.data(), sc_full.y, y_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_cmp.data(), sc_cmp.y, y_cmp.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double max_abs = 0.0;
        double sum_sq = 0.0;
        int non_finite = 0;
        for (int p : h_pairs) {
            for (int j = 0; j < LAT; ++j) {
                const float a = y_full[(size_t)p * LAT + j];
                const float b = y_cmp[(size_t)p * LAT + j];
                if (!std::isfinite(a) || !std::isfinite(b)) { ++non_finite; continue; }
                sum_sq += (double)a * (double)a;
                const double diff = std::fabs((double)a - (double)b);
                if (diff > max_abs) max_abs = diff;
            }
        }
        const bool ok = (non_finite == 0) && (sum_sq > 0.0) && (max_abs <= 1e-5);
        std::printf("ppcompacttest grouped_i8=%d (T=%d np=%d/%d): max_abs=%.3e non_finite=%d %s\n",
                    i8_mode, T_TEST, np, TOTAL_P, max_abs, non_finite, ok ? "PASS" : "FAIL");
        if (!ok) ++bad;
    }

    ncx::set_grouped_i8(0);
    ncx::set_grouped_prefill(false);

    cudaFree(sc_full.h); cudaFree(sc_full.a); cudaFree(sc_full.aq); cudaFree(sc_full.as); cudaFree(sc_full.y);
    cudaFree(sc_cmp.h); cudaFree(sc_cmp.aq); cudaFree(sc_cmp.as); cudaFree(sc_cmp.y);
    cudaFree(d_slabs); cudaFree(d_e8p); cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_pairs); cudaFree(d_z);
    return bad ? 1 : 0;
}
#else
static int cmd_pp_compact_test() { std::printf("ppcompacttest: CUDA only\n"); return 2; }
#endif
