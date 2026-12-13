// src/kernels/cpu/synthetic_q2_blob.hpp - Deterministic synthetic Q2_0 expert blob generator for CPU tests.
// Test-only header; never compiled when STRATA_BUILD_TESTS=OFF.
#pragma once

#include "strata/kernels/cpu/expert.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels::cpu::test_util {

/// Fill a single Q2_0 expert blob (`BLOB` bytes) with deterministic 2-bit codes (`0..O_GU_SCALES`)
/// and finite, non-zero FP16 scales (`O_GU_SCALES..BLOB`, ~0.004-0.016).
inline void fill_synthetic_q2_blob(uint8_t* blob, std::mt19937& rng) {
    for (size_t i = 0; i < O_GU_SCALES; ++i) blob[i] = static_cast<uint8_t>(rng());
    for (size_t i = O_GU_SCALES; i < BLOB; i += 2) {
        const uint16_t h = static_cast<uint16_t>(0x1C00u + (rng() % 0x0800u));
        std::memcpy(blob + i, &h, 2);
    }
}

/// Allocate and deterministically fill one synthetic Q2_0 expert blob from `seed`.
inline std::vector<uint8_t> make_synthetic_q2_blob(uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> blob(BLOB);
    fill_synthetic_q2_blob(blob.data(), rng);
    return blob;
}

}  // namespace strata::kernels::cpu::test_util
