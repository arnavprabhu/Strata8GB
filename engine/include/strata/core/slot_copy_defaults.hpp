#pragma once

#include <cstdlib>

namespace strata::core {

/// Default-on switches for direct batched slot copy, batch sync, turn-checkpoint direct KV copy,
/// and streamed KV residency preservation. Enabled when unset, empty, or non-zero; disabled only
/// when explicitly set to "0".

inline bool slot_copy_direct_resolve(const char* v) noexcept {
    return v == nullptr || v[0] != '0';
}

inline bool slot_copy_direct_env() noexcept {
    const char* v = std::getenv("STRATA_SLOT_COPY_DIRECT");
    return v == nullptr || v[0] != '0';
}

inline bool slot_copy_batchsync_resolve(const char* v) noexcept {
    return v == nullptr || v[0] != '0';
}

inline bool slot_copy_batchsync_env_default() noexcept {
    const char* v = std::getenv("STRATA_SLOT_COPY_BATCHSYNC");
    return v == nullptr || v[0] != '0';
}

inline bool slot_ckpt_kv_direct_resolve(const char* v) noexcept {
    return v == nullptr || v[0] != '0';
}

inline bool slot_ckpt_kv_direct_env() noexcept {
    const char* v = std::getenv("STRATA_SLOT_CKPT_KV_DIRECT");
    return v == nullptr || v[0] != '0';
}

inline bool kv_copy_resident_resolve(const char* v) noexcept {
    return v == nullptr || v[0] != '0';
}

inline bool kv_copy_resident_env() noexcept {
    const char* v = std::getenv("STRATA_KV_COPY_RESIDENT");
    return v == nullptr || v[0] != '0';
}

}  // namespace strata::core
