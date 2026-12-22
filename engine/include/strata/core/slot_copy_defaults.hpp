#pragma once

#include <cstdlib>

namespace strata::core {

/// Opt-in switches (default off) for direct batched slot copy, batch sync, turn-checkpoint direct KV copy,
/// and streamed KV residency preservation. Enabled only when set to a non-empty value not starting with "0"
/// (architecture default tables such as parallel_default_env / parallel_default_env_cuda may still set them).

inline bool slot_copy_direct_resolve(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool slot_copy_direct_env() noexcept {
    return slot_copy_direct_resolve(std::getenv("STRATA_SLOT_COPY_DIRECT"));
}

inline bool slot_copy_batchsync_resolve(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool slot_copy_batchsync_env_default() noexcept {
    return slot_copy_batchsync_resolve(std::getenv("STRATA_SLOT_COPY_BATCHSYNC"));
}

inline bool slot_ckpt_kv_direct_resolve(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool slot_ckpt_kv_direct_env() noexcept {
    return slot_ckpt_kv_direct_resolve(std::getenv("STRATA_SLOT_CKPT_KV_DIRECT"));
}

inline bool kv_copy_resident_resolve(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool kv_copy_resident_env() noexcept {
    return kv_copy_resident_resolve(std::getenv("STRATA_KV_COPY_RESIDENT"));
}

}  // namespace strata::core
