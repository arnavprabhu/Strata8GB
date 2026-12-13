# Upstream Diff Tracker (`engine/` vs `7f7dda380`)

This tracker audits every upstream-tracked file under `engine/` modified or deleted in `arnavprabhu/Strata8GB` relative to upstream base `7f7dda380ce302f21439c5ad7f94d854f6048afd` (`Niko1221/Strata`), records standalone upstream PR branches, and links to the ratcheting CI budget gate (`tools/check_upstream_diff.py` + `tools/upstream_diff_baseline.json`).

## Summary Metrics

| Metric (`engine/` vs `7f7dda380`) | Pre-Isolation | Post-Isolation | Delta |
|---|---:|---:|---:|
| Modified / deleted upstream-tracked files | 97 | 93 | -4 |
| Deleted upstream-tracked files | 4 | 0 | -4 |
| Total diff lines (`+` + `-`) | 13357 (+8955/-4402) | 10801 (+8354/-2447) | -2556 |
| Total `-U0` hunks | 1339 | 1286 | -53 |

### Classification Breakdown (97 audited files)
- `upstream-candidate`: **30** files
- `fork-only`: **62** files
- `removable-drift`: **5** files (4 deleted `hy4flash_gguf/cpu/pool*` files restored + CMake option gate)

## Standalone Upstream PR Branches (rooted at `7f7dda380`)

Two fork-neutral refactors have been packaged onto clean local branches rooted directly at `7f7dda380ce302f21439c5ad7f94d854f6048afd` with zero fork-only dependencies, built with `cmake --preset cpu-check`, and verified with CTest:

1. **`upstream/pr45-raii-gpu-handles`** (PR #45 — RAII GPU/USM handle wrappers)
   - Scope: `engine/include/strata/core/gpu_handles.hpp`, CUDA/SYCL backend handle migrations, and unit tests (`gpu_handles_test`, `gpu_handles_cuda_header_test`, `gpu_handles_sycl_header_test`).
   - Fork-only exclusion: `df2_mapped_ring_on()` omitted from `engine/src/core/dflash2.cpp` so the patch applies cleanly to upstream `7f7dda380`.
   - Verification: `ctest --preset cpu-check -R "gpu_handles"` -> 3/3 passed.

2. **`upstream/pr36-host-memory-raii-kv`** (PR #36 — host-memory service & RAII pinned KV ownership)
   - Scope: `engine/include/strata/core/batch_ram_budget.hpp`, `engine/include/strata/core/conversation_memory.hpp`, `engine/include/strata/core/memory_guard.hpp`, `engine/include/strata/core/pinned_kv.hpp`, `engine/include/strata/core/session.hpp`, and unit tests (`batch_ram_and_raii_kv_test`, `memory_guard_test`, `pinned_session_policy_staging`, `pinned_session_policy_kv`, `pinned_session_policy_copy`).
   - Verification: `ctest --preset cpu-check -R "batch_ram_and_raii_kv|memory_guard|pinned_session_policy"` -> 5/5 passed.

## Fork-Owned Isolation Modules (`engine/include/strata/fork/`)

Fork-only 8GB, low-VRAM, DFlash2, and Qwen3.6 K8V4/KV-resident glue has been moved into inline/header-only modules under `engine/include/strata/fork/` (zero hot-loop overhead; new files are not penalized by the upstream-diff budget):

- `engine/include/strata/fork/pool_8gb_adapter.hpp` -> isolates hybrid affinity & pool sizing glue from `engine/src/kernels/cpu/pool.cpp` (54 -> 40 hunks, +150 -> +73 lines).
- `engine/include/strata/fork/prefill_share_adapter.hpp` -> isolates prefill CPU-share pre-pinning & runtime buffer adapters from `engine/src/prefill/prefill.cpp` (50 -> 29 hunks, +164 -> +56 lines).
- `engine/include/strata/fork/generate_8gb_adapter.hpp` -> isolates batch slot RAM planning, unified startup adaptive cache policy, CPU-share host-memory gate, and DFlash2 PLE prefetch / draft-limit includes from `engine/src/program/generate.cpp` (90 -> 81 hunks, +354 -> +203 lines).
- `engine/include/strata/fork/q36_k8v4_kernels.cuh` -> isolates ring-buffer modulo helpers and the 6 fork-only Q36 CUDA kernels (`k_attn_prep_k8v4`, `k_attn_part_k8v4`, `k_kv_h_f16`, `k_kv_k8v4_f16`, `k_attn_tile_softmax16`, `k_attn_tile_norm_gate`), included inside `q36_engine.cu`'s anonymous namespace so `{anonymous}::k_attn_prep_k8v4` retains its exact symbol and object file for `tools/cuda_spill_baseline.json`.
- `engine/include/strata/fork/q36_kv_adapter.cuh` -> isolates Q36 guarded host alloc, GDN checkpoint planning, `--memory-limit-mib` setup, and exact spec-sampling repick closures from `engine/src/qwen35/q36_engine.cu` (164 -> 158 hunks, +1,188 -> +919 lines).

## Ratcheting CI Diff-Budget Gate

- Checker: `tools/check_upstream_diff.py` (stdlib + git only; exit 0 pass, 1 budget exceeded, 2 config/git error)
- Baseline: `tools/upstream_diff_baseline.json` (`max_deleted_files: 0`, `max_modified_files: 93`, `max_total_hunks: 1286`, `max_total_diff_lines: 10801`)
- Unit tests: `tools/test_check_upstream_diff.py`
- Wired into `tools/check` (`--only upstream-diff`) and `.github/workflows/check.yml` (`upstream-diff budget` job with `fetch-depth: 0`), pinned by `terminal/tests/terminal/test_fork_ci_contract.py`.

## Full File Audit (97 Upstream-Tracked Files)

| File | Classification | Pre-Isolation (hunks / lines) | Post-Isolation (hunks / lines) | Target Disposition |
|---|---|---:|---:|---|
| `engine/CMakeLists.txt` | `upstream-candidate` | 23 / 119 (+109/-10) | 23 / 119 (+109/-10) | Packaged in `upstream/pr45-raii-gpu-handles` + `upstream/pr36-host-memory-raii-kv` |
| `engine/CMakePresets.json` | `fork-only` | 9 / 136 (+131/-5) | 9 / 136 (+131/-5) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/cmake/backends/cpu.cmake` | `fork-only` | 9 / 63 (+59/-4) | 9 / 63 (+59/-4) | Fork-scoped engine extension |
| `engine/cmake/backends/cuda.cmake` | `fork-only` | 38 / 99 (+66/-33) | 38 / 99 (+66/-33) | Fork-scoped engine extension |
| `engine/cmake/backends/hip.cmake` | `fork-only` | 14 / 28 (+14/-14) | 14 / 28 (+14/-14) | Fork-scoped engine extension |
| `engine/cmake/backends/quant.cmake` | `fork-only` | 2 / 7 (+6/-1) | 2 / 7 (+6/-1) | Fork-scoped engine extension |
| `engine/cmake/hy4_flash_gguf.cmake` | `removable-drift` | 1 / 2 (+1/-1) | 2 / 6 (+5/-1) | Legacy pool build gated via `STRATA_HY4_LEGACY_POOL=OFF` (no upstream file deletions) |
| `engine/cmake/strata_gpu_engine.cmake` | `upstream-candidate` | 4 / 29 (+17/-12) | 4 / 29 (+17/-12) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/include/strata/core/auto_cache.hpp` | `fork-only` | 1 / 127 (+127/-0) | 1 / 127 (+127/-0) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/include/strata/core/conversation_memory.hpp` | `upstream-candidate` | 5 / 18 (+16/-2) | 5 / 18 (+16/-2) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/include/strata/core/dflash2.hpp` | `upstream-candidate` | 7 / 30 (+29/-1) | 7 / 30 (+29/-1) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/include/strata/core/layer.hpp` | `upstream-candidate` | 6 / 28 (+27/-1) | 6 / 28 (+27/-1) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/include/strata/core/low_vram_rules.hpp` | `fork-only` | 1 / 24 (+24/-0) | 1 / 24 (+24/-0) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/include/strata/core/mtp.hpp` | `upstream-candidate` | 3 / 55 (+54/-1) | 3 / 55 (+54/-1) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/include/strata/core/on_device.hpp` | `upstream-candidate` | 2 / 4 (+2/-2) | 2 / 4 (+2/-2) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/include/strata/core/pin_budget.hpp` | `upstream-candidate` | 1 / 19 (+19/-0) | 1 / 19 (+19/-0) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/include/strata/core/session.hpp` | `upstream-candidate` | 3 / 13 (+10/-3) | 3 / 13 (+10/-3) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/include/strata/core/verify.hpp` | `upstream-candidate` | 3 / 79 (+79/-0) | 3 / 79 (+79/-0) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/include/strata/hip_compat/cuda_runtime.h` | `fork-only` | 1 / 1 (+1/-0) | 1 / 1 (+1/-0) | Fork-scoped engine extension |
| `engine/include/strata/hy4flash_gguf/cpu/pool.hpp` | `removable-drift` | 1 / 434 (+0/-434) | 0 / 0 (restored) | Restored from 7f7dda380; gated behind `STRATA_HY4_LEGACY_POOL=OFF` |
| `engine/include/strata/kernels/cpu/pool.hpp` | `fork-only` | 12 / 45 (+27/-18) | 12 / 45 (+27/-18) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/include/strata/kernels/cpu/pool_plan.hpp` | `fork-only` | 9 / 148 (+143/-5) | 9 / 148 (+143/-5) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/include/strata/ngram/ple_reader.hpp` | `fork-only` | 3 / 17 (+15/-2) | 3 / 17 (+15/-2) | Fork-scoped engine extension |
| `engine/include/strata/prefill/prefill.hpp` | `fork-only` | 2 / 10 (+8/-2) | 2 / 10 (+8/-2) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/include/strata/prefill/share_rules.hpp` | `fork-only` | 7 / 117 (+116/-1) | 7 / 117 (+116/-1) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/include/strata/program/gpu_report.hpp` | `fork-only` | 14 / 79 (+57/-22) | 14 / 79 (+57/-22) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/include/strata/quant/dot.hpp` | `fork-only` | 1 / 3 (+3/-0) | 1 / 3 (+3/-0) | Fork-scoped engine extension |
| `engine/include/strata/quant/selfcheck.hpp` | `fork-only` | 2 / 3 (+3/-0) | 2 / 3 (+3/-0) | Fork-scoped engine extension |
| `engine/include/strata/qwen35/sampling.hpp` | `fork-only` | 7 / 198 (+189/-9) | 7 / 198 (+189/-9) | Fork Qwen3.6 K8V4 / KV-resident / MTP sampling & memory-policy extension |
| `engine/metal/src/engine/dflash2.inc` | `fork-only` | 1 / 4 (+4/-0) | 1 / 4 (+4/-0) | Fork-scoped engine extension |
| `engine/metal/src/gpu/runtime.cpp` | `fork-only` | 27 / 103 (+78/-25) | 27 / 103 (+78/-25) | Fork-scoped engine extension |
| `engine/metal/tests/runtime_hello.cpp` | `fork-only` | 3 / 100 (+100/-0) | 3 / 100 (+100/-0) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/src/core/auto_cache_test.cpp` | `fork-only` | 6 / 312 (+287/-25) | 6 / 312 (+287/-25) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/core/conversation_file.cpp` | `fork-only` | 1 / 1 (+1/-0) | 1 / 1 (+1/-0) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/core/conversation_file_test.cpp` | `fork-only` | 1 / 7 (+6/-1) | 1 / 7 (+6/-1) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/core/conversation_heap_test.cpp` | `fork-only` | 1 / 7 (+6/-1) | 1 / 7 (+6/-1) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/core/conversation_memory.cpp` | `upstream-candidate` | 22 / 310 (+275/-35) | 22 / 310 (+275/-35) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/src/core/dflash2.cpp` | `upstream-candidate` | 66 / 347 (+222/-125) | 66 / 347 (+222/-125) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/src/core/expert_source.cpp` | `upstream-candidate` | 8 / 215 (+27/-188) | 8 / 215 (+27/-188) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/src/core/layer.cpp` | `upstream-candidate` | 18 / 104 (+86/-18) | 18 / 104 (+86/-18) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/src/core/low_vram_rules_test.cpp` | `fork-only` | 2 / 71 (+71/-0) | 2 / 71 (+71/-0) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/core/mtp.cpp` | `upstream-candidate` | 49 / 240 (+140/-100) | 49 / 240 (+140/-100) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/src/core/pin_budget_test.cpp` | `fork-only` | 2 / 15 (+15/-0) | 2 / 15 (+15/-0) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/core/session.cpp` | `upstream-candidate` | 9 / 37 (+28/-9) | 9 / 37 (+28/-9) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/src/core/verify.cpp` | `upstream-candidate` | 56 / 324 (+181/-143) | 56 / 324 (+181/-143) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/src/hy4flash/run/hy4_graph.hip.h` | `fork-only` | 13 / 43 (+30/-13) | 13 / 43 (+30/-13) | Fork-scoped engine extension |
| `engine/src/hy4flash_gguf/cpu/pool.cpp` | `removable-drift` | 1 / 1466 (+0/-1466) | 0 / 0 (restored) | Restored from 7f7dda380; gated behind `STRATA_HY4_LEGACY_POOL=OFF` |
| `engine/src/hy4flash_gguf/cpu/pool_affinity_linux.hpp` | `removable-drift` | 1 / 87 (+0/-87) | 0 / 0 (restored) | Restored from 7f7dda380; gated behind `STRATA_HY4_LEGACY_POOL=OFF` |
| `engine/src/hy4flash_gguf/cpu/pool_affinity_win.hpp` | `removable-drift` | 1 / 64 (+0/-64) | 0 / 0 (restored) | Restored from 7f7dda380; gated behind `STRATA_HY4_LEGACY_POOL=OFF` |
| `engine/src/hy4flash_gguf/cpu_experts.cpp` | `fork-only` | 11 / 111 (+98/-13) | 11 / 111 (+98/-13) | Fork-scoped engine extension |
| `engine/src/inkling2/CMakeLists.txt` | `fork-only` | 1 / 6 (+6/-0) | 1 / 6 (+6/-0) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/src/kernels/cpu/bwg_pool_bench.cpp` | `fork-only` | 2 / 3 (+2/-1) | 2 / 3 (+2/-1) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/kernels/cpu/expert_multi_test.cpp` | `fork-only` | 2 / 7 (+2/-5) | 2 / 7 (+2/-5) | Fork synthetic Q2_0 expert fixture & CPU test registration |
| `engine/src/kernels/cpu/expert_parity.cpp` | `fork-only` | 9 / 49 (+31/-18) | 9 / 49 (+31/-18) | Fork synthetic Q2_0 expert fixture & CPU test registration |
| `engine/src/kernels/cpu/native_hadamard_test.cpp` | `fork-only` | 4 / 11 (+9/-2) | 4 / 11 (+9/-2) | Fork synthetic Q2_0 expert fixture & CPU test registration |
| `engine/src/kernels/cpu/pool.cpp` | `fork-only` | 54 / 265 (+150/-115) | 40 / 224 (+73/-151) | Isolated into `engine/include/strata/fork/`; remaining hooks budgeted in baseline |
| `engine/src/kernels/cpu/pool_cores_test.cpp` | `fork-only` | 1 / 284 (+284/-0) | 1 / 284 (+284/-0) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/kernels/cpu/pool_plan_test.cpp` | `fork-only` | 1 / 276 (+276/-0) | 1 / 276 (+276/-0) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/kernels/cpu/pool_stress.cpp` | `fork-only` | 1 / 2 (+1/-1) | 1 / 2 (+1/-1) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/kernels/cpu/pool_tasks_test.cpp` | `fork-only` | 9 / 348 (+342/-6) | 9 / 348 (+342/-6) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/kernels/cpu/pool_test.cpp` | `fork-only` | 7 / 25 (+17/-8) | 7 / 25 (+17/-8) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/kernels/ngram.cpp` | `fork-only` | 29 / 235 (+148/-87) | 29 / 235 (+148/-87) | Fork 8GB/256K memory-budget, pin-reserve, or low-VRAM policy integration |
| `engine/src/ngram/ple_reader.cpp` | `fork-only` | 28 / 121 (+93/-28) | 28 / 121 (+93/-28) | Fork-scoped engine extension |
| `engine/src/ngram/ple_reader_stress_test.cpp` | `fork-only` | 7 / 25 (+23/-2) | 7 / 25 (+23/-2) | Fork-scoped engine extension |
| `engine/src/ngram/ple_reader_test.cpp` | `fork-only` | 38 / 812 (+781/-31) | 38 / 812 (+781/-31) | Fork-scoped engine extension |
| `engine/src/prefill/copy_events_test.cpp` | `fork-only` | 3 / 107 (+107/-0) | 3 / 107 (+107/-0) | Fork prefill issuer join-order regression test coverage |
| `engine/src/prefill/prefill.cpp` | `fork-only` | 50 / 248 (+164/-84) | 29 / 175 (+56/-119) | Isolated into `engine/include/strata/fork/`; remaining hooks budgeted in baseline |
| `engine/src/program/batch_groups_test.cpp` | `fork-only` | 1 / 6 (+6/-0) | 1 / 6 (+6/-0) | Fork DFlash2 reduced `effective_drafts()` batch-group test coverage |
| `engine/src/program/generate.cpp` | `upstream-candidate` | 90 / 666 (+354/-312) | 81 / 540 (+203/-337) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/src/q4lite/q4_mtp.cu` | `fork-only` | 7 / 19 (+7/-12) | 7 / 19 (+7/-12) | Fork-scoped engine extension |
| `engine/src/q4lite/q4_mtp.hpp` | `fork-only` | 3 / 6 (+4/-2) | 3 / 6 (+4/-2) | Fork-scoped engine extension |
| `engine/src/quant/dispatch.cpp` | `fork-only` | 4 / 31 (+16/-15) | 4 / 31 (+16/-15) | Fork-scoped engine extension |
| `engine/src/quant/selfcheck.cpp` | `fork-only` | 3 / 67 (+67/-0) | 3 / 67 (+67/-0) | Fork-scoped engine extension |
| `engine/src/quant/x86/dot_avx.cpp` | `fork-only` | 2 / 63 (+62/-1) | 2 / 63 (+62/-1) | Fork-scoped engine extension |
| `engine/src/quant/x86/dot_avx2.cpp` | `fork-only` | 19 / 282 (+239/-43) | 19 / 282 (+239/-43) | Fork-scoped engine extension |
| `engine/src/quant/x86/dot_avx512.cpp` | `fork-only` | 3 / 174 (+174/-0) | 3 / 174 (+174/-0) | Fork-scoped engine extension |
| `engine/src/quant/x86/x86_dots.inc` | `fork-only` | 2 / 4 (+2/-2) | 2 / 4 (+2/-2) | Fork-scoped engine extension |
| `engine/src/qwen35/q36_engine.cu` | `fork-only` | 164 / 1493 (+1188/-305) | 158 / 1224 (+919/-305) | Isolated into `engine/include/strata/fork/`; remaining hooks budgeted in baseline |
| `engine/sycl/CMakeLists.txt` | `upstream-candidate` | 1 / 4 (+4/-0) | 1 / 4 (+4/-0) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/include/strata/core/dflash2.hpp` | `upstream-candidate` | 2 / 13 (+13/-0) | 2 / 13 (+13/-0) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/include/strata/core/mtp.hpp` | `upstream-candidate` | 3 / 47 (+45/-2) | 3 / 47 (+45/-2) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/include/strata/core/on_device.hpp` | `upstream-candidate` | 3 / 37 (+18/-19) | 3 / 37 (+18/-19) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/include/strata/core/verify.hpp` | `upstream-candidate` | 5 / 62 (+58/-4) | 5 / 62 (+58/-4) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/src/core/dflash2.cpp` | `upstream-candidate` | 15 / 89 (+49/-40) | 15 / 89 (+49/-40) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/src/core/mtp.cpp` | `upstream-candidate` | 38 / 202 (+119/-83) | 38 / 202 (+119/-83) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/src/core/verify.cpp` | `upstream-candidate` | 43 / 183 (+101/-82) | 43 / 183 (+101/-82) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/sycl/src/ngram/ple_reader.cpp` | `upstream-candidate` | 26 / 121 (+93/-28) | 26 / 121 (+93/-28) | SYCL backend hardening / pin-budget / RAII alignment candidate |
| `engine/sycl/src/program/generate.cpp` | `upstream-candidate` | 109 / 361 (+251/-110) | 109 / 361 (+251/-110) | Packaged in `upstream/pr45-raii-gpu-handles` (RAII GPU/USM handles) |
| `engine/tests/clean_p2/dot_avx2_verify.cpp` | `fork-only` | 11 / 81 (+70/-11) | 11 / 81 (+70/-11) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/tests/core/dot_x4_test.cpp` | `fork-only` | 23 / 155 (+116/-39) | 23 / 155 (+116/-39) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/tests/core/file_expert_source_test.cpp` | `upstream-candidate` | 2 / 6 (+6/-0) | 2 / 6 (+6/-0) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/tests/core/memory_guard_test.cpp` | `upstream-candidate` | 3 / 66 (+66/-0) | 3 / 66 (+66/-0) | Packaged in `upstream/pr36-host-memory-raii-kv` (Host-memory service + RAII pinned KV) |
| `engine/tests/prefill/share_rules_test.cpp` | `fork-only` | 2 / 226 (+226/-0) | 2 / 226 (+226/-0) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/tests/program/gpu_report_test.cpp` | `fork-only` | 2 / 68 (+68/-0) | 2 / 68 (+68/-0) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/tests/quant/ink_gguf_transcode_test.cpp` | `fork-only` | 1 / 2 (+1/-1) | 1 / 2 (+1/-1) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/tests/quant/quant_parity.cpp` | `fork-only` | 13 / 81 (+76/-5) | 13 / 81 (+76/-5) | Fork test registration / preset wiring / sanitizer & CI target coverage |
| `engine/tests/quant/quant_selftest.cpp` | `fork-only` | 3 / 15 (+13/-2) | 3 / 15 (+13/-2) | Fork test registration / preset wiring / sanitizer & CI target coverage |
