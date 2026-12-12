# Strata8GB Fork Patch Manifest

This manifest tracks every file on `Strata8GB` `main` that diverges from upstream [Niko1221/Strata](https://github.com/Niko1221/Strata). It is modeled on `tools/check_vendored.py` and verified by `python3 tools/fork_sync.py check` (wired into `tools/check`).

upstream: https://github.com/Niko1221/Strata.git
pin: 7f7dda380ce302f21439c5ad7f94d854f6048afd

## Sync policies

Each row in the manifest below uses `<policy> <status> <patch-id> <path>`:

- `patch`: Fork-owned or fork-modified file (`A` added or `M` modified relative to `pin`) to replay and preserve when rebasing onto a newer `upstream/main` commit.
- `delete`: Upstream file intentionally stripped in `Strata8GB` (`D` deleted relative to `pin`, currently the 13 `.github/workflows/*.yml` files) that `tools/fork_sync.py sync` automatically re-deletes on upstream syncs.

## Quick start

```bash
# One-time local setup: configure `upstream` remote and local merge drivers
python3 tools/fork_sync.py init-upstream

# Verify every modified/added/deleted file relative to `pin` is accounted for
python3 tools/fork_sync.py check

# Preview or run an upstream sync onto `upstream/main`
python3 tools/fork_sync.py sync --dry-run
python3 tools/fork_sync.py sync
```

## Archived `qwen36-8gb` snapshot

The legacy Qwen3.6-35B-A3B 8 GB branch (`qwen36-8gb` and duplicate `qwen36-speed-int`, both at `f0e53873c7ea78a6851510158661a888ed438d70`, pre-`0.2.16` layout) is frozen under the immutable annotated tag `archive/qwen36-8gb-2026-10-23` rather than kept as a live branch:

```bash
git tag -a archive/qwen36-8gb-2026-10-23 f0e53873c7ea78a6851510158661a888ed438d70 -m "Archive Qwen3.6-35B-A3B 8GB snapshot (frozen pre-0.2.16 layout)"
git push origin refs/tags/archive/qwen36-8gb-2026-10-23
git push origin --delete qwen36-8gb qwen36-speed-int
```

## Patch groups

1. **`qwen4-8gb-engine`** (`abfd74069` and follow-up fixes): AVX2 in-register scale broadcasts (`dot_avx2.cpp`), decoupled shared-L3 prefetch (`pool.cpp`, `generate.cpp`), PLE partial-hit reuse (`ngram.cpp`), serve-loop DFlash2 PLE prefetch overlap (`generate.cpp`), and opt-in DFlash2 draft-head trim (`dflash2.cpp`).
2. **`qwen4-8gb-docs`** (`568e79076` and archive updates): `README.md` Strata8GB highlights and `docs/QWEN4_8GB.md` benchmark/build guide.
3. **`qwen4-8gb-settings`** (`a242c1c72`): `STRATA_DF2_MAX_DRAFTS` registration in `terminal/data/settings-register.json`.
4. **`strip-workflows`** (`e33dfe86e`): Removal of all 13 upstream `.github/workflows/*.yml` workflows in the fork.
5. **`fork-sync-tooling`**: This manifest (`FORK_PATCHES.md`), `tools/fork_sync.py`, `tools/test_fork_sync.py`, `.gitattributes` fork merge drivers, and `tools/check` manifest verification hook.
6. **`engine-optimizations-and-tests`**: Subsequent engine performance, reliability, and test patches merged on `main` (Q2_0 SIMD/x4 kernels and unified DEP scheduling, DFlash2 mapped-ring catch-up and draft-limit masking, PleReader synchronization, CPU pool CTest coverage and shutdown guards).
7. **`serve-security-and-mcp`**: Subsequent server and documentation patches merged on `main` (local image path and `Vision.download` SSRF guards, parallel MCP execution, OutputParser incremental scan tests, and updated `docs/DETAILS.md`, `docs/SAFETY.md`, `docs/SETTINGS.md`).
8. **`host-security-and-performance`**: Subsequent `app/host/` security hardening and UI/host performance patches merged on `main` (visual browser CSP/CDP/URL validation, YAML `!!js` tag scoping, upload ID and workspace/Time-skip realpath confinement, `strata-gate` and `blocked-folders` hardening, worker-thread workspace indexing, slim monitor SSE deltas, and streaming overlay batching).

## Manifest

<!-- fork-patches:begin -->
```
# policy status patch-id path
delete D strip-workflows .github/workflows/backends.yml
delete D strip-workflows .github/workflows/check.yml
delete D strip-workflows .github/workflows/docker-images.yml
delete D strip-workflows .github/workflows/docs.yml
delete D strip-workflows .github/workflows/intake.yml
delete D strip-workflows .github/workflows/intel-runner.yml
delete D strip-workflows .github/workflows/metal-build.yml
delete D strip-workflows .github/workflows/reopen.yml
delete D strip-workflows .github/workflows/scripts-test.yml
delete D strip-workflows .github/workflows/snapshot.yml
delete D strip-workflows .github/workflows/terminal-minimal-server.yml
delete D strip-workflows .github/workflows/terminal-portable-monitor.yml
delete D strip-workflows .github/workflows/title-area.yml
patch M fork-sync-tooling .gitattributes
patch A fork-sync-tooling FORK_PATCHES.md
patch M qwen4-8gb-docs README.md
patch M host-security-and-performance app/host/server/agent/blocked-folders.mjs
patch M host-security-and-performance app/host/server/agent/plugins/strata-gate.mjs
patch M host-security-and-performance app/host/server/agent/profile.mjs
patch M host-security-and-performance app/host/server/chat-uploads.mjs
patch M host-security-and-performance app/host/server/index.mjs
patch M host-security-and-performance app/host/server/monitor-dashboard.mjs
patch M host-security-and-performance app/host/server/monitor.mjs
patch M host-security-and-performance app/host/server/native-gateway.mjs
patch M host-security-and-performance app/host/server/run-config-check.mjs
patch M host-security-and-performance app/host/server/timeskip.mjs
patch M host-security-and-performance app/host/server/visual-browser-snapshot.mjs
patch M host-security-and-performance app/host/server/visual-browser.mjs
patch M host-security-and-performance app/host/server/web-search-ddg.mjs
patch A host-security-and-performance app/host/server/workspace-index-worker.mjs
patch M host-security-and-performance app/host/server/workspace-index.mjs
patch M host-security-and-performance app/host/src/app/Sidebar.tsx
patch M host-security-and-performance app/host/src/components/ChatToolbar.tsx
patch M host-security-and-performance app/host/src/components/TelemetryPopover.tsx
patch M host-security-and-performance app/host/src/lib/chat-metrics.ts
patch M host-security-and-performance app/host/src/lib/session-persist.ts
patch M host-security-and-performance app/host/src/lib/store.ts
patch M host-security-and-performance app/host/src/lib/types.ts
patch M host-security-and-performance app/host/src/screens/Chat.tsx
patch M host-security-and-performance app/host/src/screens/Monitor.tsx
patch M host-security-and-performance app/host/tests/agent-tools-settings.test.mjs
patch M host-security-and-performance app/host/tests/agent-tools.test.mjs
patch M host-security-and-performance app/host/tests/blocked-folders.test.mjs
patch M host-security-and-performance app/host/tests/chat-uploads.test.mjs
patch M host-security-and-performance app/host/tests/energy-engine-power.test.mjs
patch M host-security-and-performance app/host/tests/energy-partial-power.test.mjs
patch M host-security-and-performance app/host/tests/gate-readonly.test.mjs
patch M host-security-and-performance app/host/tests/harness-p0-p1.test.mjs
patch M host-security-and-performance app/host/tests/lightweight-host.test.mjs
patch A host-security-and-performance app/host/tests/monitor-slim-sse.test.mjs
patch M host-security-and-performance app/host/tests/native-gateway.test.mjs
patch A host-security-and-performance app/host/tests/profile-js-tag-scoping.test.mjs
patch M host-security-and-performance app/host/tests/run-config-check.test.mjs
patch M host-security-and-performance app/host/tests/session-persist.test.mjs
patch A host-security-and-performance app/host/tests/streaming-overlay.test.mjs
patch M host-security-and-performance app/host/tests/timeskip-compare-server.test.mjs
patch M host-security-and-performance app/host/tests/visual-browser.test.mjs
patch A host-security-and-performance app/host/tests/workspace-file-symlink.test.mjs
patch A host-security-and-performance app/host/tests/workspace-index-worker.test.mjs
patch M serve-security-and-mcp docs/DETAILS.md
patch A qwen4-8gb-docs docs/QWEN4_8GB.md
patch M serve-security-and-mcp docs/SAFETY.md
patch M serve-security-and-mcp docs/SETTINGS.md
patch M engine-optimizations-and-tests engine/cmake/backends/cpu.cmake
patch M engine-optimizations-and-tests engine/cmake/strata_gpu_engine.cmake
patch M engine-optimizations-and-tests engine/include/strata/core/dflash2.hpp
patch A engine-optimizations-and-tests engine/include/strata/core/dflash2_draft_limit.hpp
patch M engine-optimizations-and-tests engine/include/strata/kernels/cpu/pool.hpp
patch M engine-optimizations-and-tests engine/include/strata/ngram/ple_reader.hpp
patch M qwen4-8gb-engine engine/src/core/dflash2.cpp
patch M engine-optimizations-and-tests engine/src/kernels/cpu/bwg_pool_bench.cpp
patch M qwen4-8gb-engine engine/src/kernels/cpu/pool.cpp
patch M engine-optimizations-and-tests engine/src/kernels/cpu/pool_stress.cpp
patch M engine-optimizations-and-tests engine/src/kernels/cpu/pool_tasks_test.cpp
patch M qwen4-8gb-engine engine/src/kernels/ngram.cpp
patch M engine-optimizations-and-tests engine/src/ngram/ple_reader.cpp
patch M engine-optimizations-and-tests engine/src/ngram/ple_reader_test.cpp
patch M qwen4-8gb-engine engine/src/program/generate.cpp
patch M engine-optimizations-and-tests engine/src/quant/x86/dot_avx.cpp
patch M qwen4-8gb-engine engine/src/quant/x86/dot_avx2.cpp
patch M engine-optimizations-and-tests engine/src/quant/x86/dot_avx512.cpp
patch A engine-optimizations-and-tests engine/tests/core/dflash2_catch_up_test.cpp
patch A engine-optimizations-and-tests engine/tests/core/dflash2_draft_limit_test.cpp
patch M engine-optimizations-and-tests engine/tests/core/dot_x4_test.cpp
patch M qwen4-8gb-settings terminal/data/settings-register.json
patch M serve-security-and-mcp terminal/serve/frontend.py
patch M serve-security-and-mcp terminal/serve/mcp.py
patch M serve-security-and-mcp terminal/serve/server.py
patch M serve-security-and-mcp terminal/serve/test_ling32_images.py
patch M serve-security-and-mcp terminal/serve/test_mcp.py
patch M serve-security-and-mcp terminal/serve/test_parser_call_scan.py
patch M serve-security-and-mcp terminal/serve/test_parser_long_values.py
patch M serve-security-and-mcp terminal/serve/test_responses.py
patch M serve-security-and-mcp terminal/serve/test_security.py
patch M serve-security-and-mcp terminal/serve/test_server.py
patch M fork-sync-tooling tools/check
patch A fork-sync-tooling tools/fork_sync.py
patch A fork-sync-tooling tools/test_fork_sync.py
```
<!-- fork-patches:end -->
