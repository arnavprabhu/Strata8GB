// lm_budget_rule_test.cpp - GPU-free unit tests for small_card_prompt_path, in-process layer-major override
// precedence, VRAM reserve / Windows WDDM floor margin calculation, and host-buffer release state resets.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "strata/core/low_vram_rules.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/prefill/lm_budget_rule.hpp"
#include "strata/prefill/lm_override.hpp"

using strata::prefill::kLmAutoDefaultMarginMib;
using strata::prefill::kLmOverrideOff;
using strata::prefill::kLmOverrideSmallCard;
using strata::prefill::kLmOverrideUnset;
using strata::prefill::kLmUserExplicitMarginMib;
using strata::prefill::LmActivation;
using strata::prefill::lm_activation_enabled;
using strata::prefill::lm_activation_is_automatic;
using strata::prefill::lm_activation_resolve;
using strata::prefill::lm_effective_margin_bytes;
using strata::prefill::lm_effective_margin_mib;
using strata::prefill::lm_override;
using strata::prefill::lm_release_host_bufs;
using strata::prefill::lm_target_tokens;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // 1. small_card_prompt_path activation rules
    {
        const auto on_8gb = strata::small_card_prompt_path(2048, /*hip=*/false, /*stages=*/1, /*native_pack=*/true,
                                                           /*v026=*/false, /*fused_env_set=*/false, /*lm_env_set=*/false);
        CHECK(on_8gb.fused_off);
        CHECK(on_8gb.layer_major);
        CHECK(on_8gb.any());

        // >= 8192 tokens: stays on default path
        const auto big_chunk = strata::small_card_prompt_path(8192, false, 1, true, false, false, false);
        CHECK(!big_chunk.any());

        // User-named STRATA_PREFILL_LAYER_MAJOR leaves layer_major off in small_card_prompt_path
        const auto lm_named = strata::small_card_prompt_path(2048, false, 1, true, false, false, /*lm_env_set=*/true);
        CHECK(lm_named.fused_off);
        CHECK(!lm_named.layer_major);

        // User-named STRATA_PF_FUSED leaves both off
        const auto fused_named = strata::small_card_prompt_path(2048, false, 1, true, false, /*fused_env_set=*/true, false);
        CHECK(!fused_named.any());

        // Multi-GPU, HIP, non-native, or v026 stay off
        CHECK(!strata::small_card_prompt_path(2048, true, 1, true, false, false, false).any());
        CHECK(!strata::small_card_prompt_path(2048, false, 2, true, false, false, false).any());
        CHECK(!strata::small_card_prompt_path(2048, false, 1, false, false, false, false).any());
        CHECK(!strata::small_card_prompt_path(2048, false, 1, true, true, false, false).any());
    }

    // 2. In-process override atomic switch & precedence
    {
        CHECK(lm_override().load() == kLmOverrideUnset);

        // Small-card in-process override activates kSmallCardAuto (automatic, 8,192 target tokens)
        lm_override().store(kLmOverrideSmallCard);
        const LmActivation sc = lm_activation_resolve(nullptr, lm_override().load(), /*default_on=*/false);
        CHECK(sc == LmActivation::kSmallCardAuto);
        CHECK(lm_activation_enabled(sc));
        CHECK(lm_activation_is_automatic(sc));
        CHECK(lm_target_tokens(0, sc, 8192, 32768) == 8192);
        CHECK(lm_target_tokens(16384, sc, 8192, 32768) == 16384);

        // Empty env string behaves as unset
        CHECK(lm_activation_resolve("", lm_override().load(), false) == LmActivation::kSmallCardAuto);

        // Explicit user env always wins over in-process override and default rule
        const LmActivation user_on = lm_activation_resolve("1", kLmOverrideUnset, false);
        CHECK(user_on == LmActivation::kUserEnv);
        CHECK(lm_activation_enabled(user_on));
        CHECK(!lm_activation_is_automatic(user_on));
        CHECK(lm_target_tokens(0, user_on, 8192, 32768) == 8192);

        CHECK(lm_activation_resolve("1", kLmOverrideSmallCard, true) == LmActivation::kUserEnv);
        CHECK(lm_activation_resolve("1", kLmOverrideOff, false) == LmActivation::kUserEnv);
        CHECK(lm_activation_resolve("0", kLmOverrideSmallCard, true) == LmActivation::kOff);

        // In-process off suppresses default rule when env is unset
        lm_override().store(kLmOverrideOff);
        CHECK(lm_activation_resolve(nullptr, lm_override().load(), /*default_on=*/true) == LmActivation::kOff);

        // Unset override falls through to default rule (32,768 target tokens)
        lm_override().store(kLmOverrideUnset);
        const LmActivation def_on = lm_activation_resolve(nullptr, lm_override().load(), /*default_on=*/true);
        CHECK(def_on == LmActivation::kDefaultRule);
        CHECK(lm_activation_enabled(def_on));
        CHECK(lm_activation_is_automatic(def_on));
        CHECK(lm_target_tokens(0, def_on, 8192, 32768) == 32768);
        CHECK(lm_target_tokens(4096, def_on, 8192, 32768) == 4096);

        const LmActivation def_off = lm_activation_resolve(nullptr, lm_override().load(), /*default_on=*/false);
        CHECK(def_off == LmActivation::kOff);
        CHECK(!lm_activation_enabled(def_off));
        CHECK(!lm_activation_is_automatic(def_off));
    }

    // 3. VRAM reserve & Windows WDDM floor margin policy
    {
        constexpr uint64_t k4GiB  = 4ull << 30;
        constexpr uint64_t k8GiB  = 8ull << 30;
        constexpr uint64_t k12GiB = 12ull << 30;
        constexpr uint64_t k16GiB = 16ull << 30;

        // Linux 8 GB automatic: 480 MiB reserve < 512 MiB default -> 512 MiB
        CHECK(lm_effective_margin_mib(nullptr, true, strata::core::kLowVram8ReserveMib, false, k8GiB) == kLmAutoDefaultMarginMib);
        CHECK(lm_effective_margin_bytes(nullptr, true, strata::core::kLowVram8ReserveMib, false, k8GiB) == (512ll << 20));

        // Windows WDDM 8 GB automatic: 640 MiB floor beats 512 MiB default and 480 MiB reserve
        CHECK(lm_effective_margin_mib(nullptr, true, strata::core::kLowVram8ReserveMib, true, k8GiB) == strata::core::kWddmFloor6To8GMib);
        CHECK(lm_effective_margin_bytes(nullptr, true, strata::core::kLowVram8ReserveMib, true, k8GiB) == (640ll << 20));

        // Windows WDDM 12 GB and 16 GB automatic: 960 MiB / 1280 MiB floors apply
        CHECK(lm_effective_margin_mib(nullptr, true, strata::core::kLowVram12ReserveMib, true, k12GiB) == strata::core::kWddmFloor10To12GMib);
        CHECK(lm_effective_margin_mib(nullptr, true, strata::core::kDefaultReserveMib, true, k16GiB) == strata::core::kWddmFloor16GPlusMib);

        // Windows WDDM 4 GB automatic: 512 MiB default beats 448 MiB 4 GB WDDM floor
        CHECK(lm_effective_margin_mib(nullptr, true, strata::core::kLowVram8ReserveMib, true, k4GiB) == kLmAutoDefaultMarginMib);

        // Higher --vram-reserve-mib wins over both 512 MiB default and 640 MiB WDDM floor
        CHECK(lm_effective_margin_mib(nullptr, true, 1024, false, k8GiB) == 1024);
        CHECK(lm_effective_margin_mib(nullptr, true, 1024, true, k8GiB) == 1024);

        // STRATA_WDDM_VRAM_FLOOR="0" disables the WDDM floor while keeping max(512, reserve)
        CHECK(lm_effective_margin_mib(nullptr, true, strata::core::kLowVram8ReserveMib, true, k8GiB, "0") == kLmAutoDefaultMarginMib);
        CHECK(lm_effective_margin_mib(nullptr, true, 700, true, k12GiB, "0") == 700);
        CHECK(lm_effective_margin_mib(nullptr, true, strata::core::kLowVram8ReserveMib, true, k8GiB, "1") == strata::core::kWddmFloor6To8GMib);

        // Explicit user STRATA_PREFILL_LAYER_MAJOR=1 (automatic=false) keeps 96 MiB margin
        CHECK(lm_effective_margin_mib(nullptr, false, 1024, true, k8GiB) == kLmUserExplicitMarginMib);
        CHECK(lm_effective_margin_bytes(nullptr, false, 1024, true, k8GiB) == (96ll << 20));

        // Explicit STRATA_PREFILL_LM_MARGIN_MIB overrides everything (automatic, reserve, WDDM floor, user mode)
        CHECK(lm_effective_margin_mib("128", true, 1024, true, k16GiB) == 128);
        CHECK(lm_effective_margin_mib("128", false, 1024, true, k16GiB) == 128);
        CHECK(lm_effective_margin_mib("0", true, 1024, true, k8GiB) == 0);
        // Empty string is treated as unset
        CHECK(lm_effective_margin_mib("", true, strata::core::kLowVram8ReserveMib, true, k8GiB) == strata::core::kWddmFloor6To8GMib);
    }

    // 4. Host-buffer release state resets
    {
        float r_dummy = 0.0f;
        int32_t tab_dummy = 0;
        int32_t idsw_dummy = 0;

        float* R_host = &r_dummy;
        size_t R_host_n = 1024;
        int32_t* tab_host = &tab_dummy;
        size_t tab_host_n = 2048;
        int32_t* idsw_host = &idsw_dummy;
        size_t idsw_host_n = 512;

        std::vector<void*> freed;
        auto track_free = [&](void* p) { freed.push_back(p); };

        // Full release frees all three buffers and zeroes pointers + element counts
        lm_release_host_bufs(R_host, R_host_n, tab_host, tab_host_n, idsw_host, idsw_host_n, track_free);
        CHECK(freed.size() == 3);
        CHECK(freed[0] == (void*) &r_dummy);
        CHECK(freed[1] == (void*) &tab_dummy);
        CHECK(freed[2] == (void*) &idsw_dummy);
        CHECK(R_host == nullptr && R_host_n == 0);
        CHECK(tab_host == nullptr && tab_host_n == 0);
        CHECK(idsw_host == nullptr && idsw_host_n == 0);

        // Idempotent second release invokes zero frees
        freed.clear();
        lm_release_host_bufs(R_host, R_host_n, tab_host, tab_host_n, idsw_host, idsw_host_n, track_free);
        CHECK(freed.empty());
        CHECK(R_host == nullptr && R_host_n == 0);
        CHECK(tab_host == nullptr && tab_host_n == 0);
        CHECK(idsw_host == nullptr && idsw_host_n == 0);

        // Partial allocation (e.g., VRAM residual mode or partial host_grow failure) frees only non-null pointers
        R_host = nullptr;
        R_host_n = 0;
        tab_host = &tab_dummy;
        tab_host_n = 4096;
        idsw_host = &idsw_dummy;
        idsw_host_n = 1024;
        lm_release_host_bufs(R_host, R_host_n, tab_host, tab_host_n, idsw_host, idsw_host_n, track_free);
        CHECK(freed.size() == 2);
        CHECK(freed[0] == (void*) &tab_dummy);
        CHECK(freed[1] == (void*) &idsw_dummy);
        CHECK(R_host == nullptr && R_host_n == 0);
        CHECK(tab_host == nullptr && tab_host_n == 0);
        CHECK(idsw_host == nullptr && idsw_host_n == 0);
    }

    if (failed) {
        std::fprintf(stderr, "lm_budget_rule_test: %d failed\n", failed);
        return 1;
    }
    std::printf("lm_budget_rule_test: ok\n");
    return 0;
}
