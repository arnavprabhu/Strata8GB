// Shared startup warning helper for CUDA-only runtime flags on non-CUDA backends (SYCL, Metal).
#pragma once

#include <cstdio>
#include <cstring>

namespace strata::core {

/// True when an environment variable value is explicitly set and non-zero (not null, not empty, not "0").
inline bool flag_env_enabled(const char* val) {
    return val != nullptr && val[0] != '\0' && std::strcmp(val, "0") != 0;
}

/// Emit a clear startup warning when a CUDA-only flag is enabled on an unsupported backend.
/// Returns true if a warning was emitted.
inline bool warn_unsupported_backend_flag(const char* backend,
                                          const char* flag_name,
                                          const char* val,
                                          const char* reason,
                                          std::FILE* out = stderr) {
    if (!flag_env_enabled(val)) return false;
    if (out != nullptr) {
        std::fprintf(out, "strata %s: warning: %s=%s is CUDA-only and has no effect on %s (%s)\n",
                     backend, flag_name, val, backend, reason);
    }
    return true;
}

}  // namespace strata::core
