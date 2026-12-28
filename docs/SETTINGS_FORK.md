# Strata8GB fork engine settings

<!-- Generated from terminal/data/settings-register-fork.json and tools/fork_isolation_allowlist.json by tools/settings_register.py --docs. Do not edit by hand; change the fork register or allowlist. -->

This page lists every non-retired engine environment variable added by Strata8GB in `terminal/data/settings-register-fork.json`.
Upstream engine settings live untouched in [SETTINGS.md](SETTINGS.md). See [FORK_CHANGES.md](FORK_CHANGES.md) and
[QWEN4_8GB.md](QWEN4_8GB.md) for narrative details.

## Fork default overrides of upstream switches

Strata8GB has 3 approved engine defaults overridden relative to upstream `Niko1221/Strata` (sourced from `tools/fork_isolation_allowlist.json`; each has a `=0` opt-out):

- **`STRATA_KQ256`** (`engine/src/kernels/cpu/native_expert.cpp`): enabled by default from `STRATA_KQ256_MIN` tokens per expert (default `2`) for register-tiled multi-token AVX2 `Q4_K`/`Q5_K`/`Q6_K`/`Q5_1`/`Q8_0` CPU expert kernels (bit-exact against ggml's per-token dot). Set `STRATA_KQ256=0` to restore the per-token `dot_x4`/`dot` path.
- **`STRATA_SLOT_VRAM_RESERVE_MIB`** (`engine/include/strata/core/batch_vram_budget.hpp`): pre-carve `--batch` VRAM admission clamping is enabled by default for multi-session `--batch` startups (single-session runs unchanged). Set `STRATA_SLOT_VRAM_RESERVE_MIB=0` to disable the pre-carve check.
- **`STRATA_L32_ALLOC_MARGIN_MB`** (`engine/src/ling32/ling32_engine.cu`): when unset, enforces the propagated runtime VRAM reserve (`E.opt.vram_reserve_bytes`) instead of `0`, which `engine/src/ling32/ling32_main.cpp` sets to `1536 MiB` (`STRATA_L32_WDDM_HEADROOM_MB`) on Windows discrete CUDA (Linux/HIP and `--tier vram` remain `0`). Set `STRATA_L32_ALLOC_MARGIN_MB=0` to disable the runtime reserve floor.

## Default-on fork settings (2)

Active by default in Strata8GB without setting an environment variable.

| Setting | Value | Applies to | Described in | Notes |
|---|---|---|---|---|
| `STRATA_KQ256_MIN` | number | CPU | [FORK_CHANGES.md](FORK_CHANGES.md), [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | fewest tokens per expert for the register-tiled multi-token AVX2 Q4_K/Q5_K/Q6_K/Q5_1/Q8_0 expert kernels (default 2; STRATA_KQ256=0 turns them off and goes back to the per-token dot_x4/dot path, same bits) (engine/src/kernels/cpu/native_expert.cpp, engine/src/kernels/cpu/kq_dots_avx2.cpp) |
| `STRATA_SLOT_VRAM_RESERVE_MIB` | text | NVIDIA and AMD | [FORK_CHANGES.md](FORK_CHANGES.md), [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | override for the pre-carve --batch GPU VRAM admission planner: unset/empty enforces the automatic WDDM safety floor / --vram-reserve-mib + late-alloc + downstream drafter/head/prefill reserve; positive MiB sets a custom reserve floor; 0 disables the pre-carve VRAM check (engine/include/strata/core/batch_vram_budget.hpp, engine/src/program/generate.cpp) |

## Opt-in fork switches (16)

Off unless you set them.

| Setting | Value | Applies to | Described in | Notes |
|---|---|---|---|---|
| `NCX_NSTAGE` | number | NVIDIA and AMD | [FORK_INSTALL.md](FORK_INSTALL.md), [NEMOCHONK_8GB.md](NEMOCHONK_8GB.md), [README.md](../README.md) | opt-in: override the pinned host staging ring slot count (tier.nstage, clamped 16..NSTAGE_MAX; default 32 when NCX_SSD_PAR > 0) for SSD expert slab reads in ncx; unverified on server/needle/greedy gates, off by default (engine/src/nemochonk/ncx/ncx_main.cu) |
| `NCX_PP_ALIAS` | number | NVIDIA and AMD | [FORK_INSTALL.md](FORK_INSTALL.md), [NEMOCHONK_8GB.md](NEMOCHONK_8GB.md), [README.md](../README.md) | opt-in: alias mutually exclusive borrowed-arena prefill scratch buffers in ncx and step chunk size down by 256 above 2048; unverified on server/needle/greedy gates, off by default (engine/src/nemochonk/ncx/ncx_main.cu) |
| `NCX_PP_COMPACT` | number | NVIDIA and AMD | [FORK_INSTALL.md](FORK_INSTALL.md), [NEMOCHONK_8GB.md](NEMOCHONK_8GB.md), [README.md](../README.md) | opt-in: in borrowed big-chunk prefill with grouped_i8, skip xs.a and size xs.h/aq/as to the group pair cap (NCX_PP_GRPCAP), indexing compactly by [0, np); unverified on server/needle/greedy gates, off by default (engine/src/nemochonk/ncx/ncx_main.cu) |
| `NCX_PP_GRPCAP` | number | NVIDIA and AMD | [FORK_INSTALL.md](FORK_INSTALL.md), [NEMOCHONK_8GB.md](NEMOCHONK_8GB.md), [README.md](../README.md) | opt-in: group pair cap (min 512, default 2048) for compact grouped_i8 prefill scratch when NCX_PP_COMPACT=1; unverified on server/needle/greedy gates, off by default (engine/src/nemochonk/ncx/ncx_main.cu) |
| `NCX_SSD_NOSORT` | on / off | NVIDIA and AMD | [FORK_INSTALL.md](FORK_INSTALL.md), [NEMOCHONK_8GB.md](NEMOCHONK_8GB.md), [README.md](../README.md) | opt-in: disable file-offset sorting of SSD expert slab reads within each NCX_SSD_PAR wave; unverified on server/needle/greedy gates, off by default (engine/src/nemochonk/ncx/ncx_main.cu) |
| `NCX_SSD_PAR` | number | NVIDIA and AMD | [FORK_INSTALL.md](FORK_INSTALL.md), [NEMOCHONK_8GB.md](NEMOCHONK_8GB.md), [README.md](../README.md) | opt-in: parallel SSD slab pread worker thread count (0..64, default 0) in ncx pool prefill (pf_issue), queueing pinned-RAM H2D copies first and reading SSD slabs into the h_stage ring; unverified on server/needle/greedy gates, off by default (engine/src/nemochonk/ncx/ncx_main.cu) |
| `STRATA_ARENA_CACHE_DROP_HEADROOM` | on / off | NVIDIA and AMD | [FORK_CHANGES.md](FORK_CHANGES.md), [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: on Linux, turn on the expert arena's file-cache give-back (drop-behind during the read and the call after it) when available RAM cannot hold both the arena and the file cache (platform::file_cache_keeps) or is unknown, and let a GGUF expert load drop behind its reads; off by default on every device class, and STRATA_UNBUFFERED_LOAD does not turn it on (engine/include/strata/core/page_cache_drop.hpp, engine/src/core/expert_source.cpp) |
| `STRATA_ASYNC_WEIGHT_LOAD` | on / off | NVIDIA and AMD | [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: double-buffered async H2D pipeline with persistent file handles for weight loading; defaults to the 1-slot synchronous path (engine/src/core/weights.cpp) |
| `STRATA_DF2_MAPPED_RING` | on / off | NVIDIA and AMD | [FORK_CHANGES.md](FORK_CHANGES.md), [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: map the DFlash2 deferred-rows ring and replay it in contiguous batched runs in catch_up(); falls back to the default 8-row replay if mapping fails (engine/src/core/dflash2.cpp) |
| `STRATA_DF2_MAX_DRAFTS` | number | NVIDIA and AMD | [FORK_CHANGES.md](FORK_CHANGES.md), [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: trim unused DFlash2 draft rows from the head/topk/selector pass on non-tree runs (engine/include/strata/core/dflash2_draft_limit.hpp) |
| `STRATA_DIRECT_FILE_AIO` | on / off | NVIDIA and AMD, Intel Arc | [FORK_CHANGES.md](FORK_CHANGES.md), [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: on Linux, use native kernel AIO (io_setup/io_submit/io_getevents/io_destroy + eventfd) instead of the blocking pread thread pool in DirectFile, with automatic fallback to the POSIX thread pool if io_setup fails with EAGAIN or ENOSYS (engine/src/platform/direct_file.cpp, engine/sycl/src/platform/direct_file.cpp) |
| `STRATA_L32_CGROUP_RAM_LIMIT` | on / off | NVIDIA and AMD | [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: clamp Ling-3.2-Air host RAM probe to cgroup v2/v1 available headroom on Linux; off by default (engine/include/strata/ling32/ling32_tier_planner.hpp) |
| `STRATA_L32_SAFE_LOW_VRAM` | on / off | NVIDIA and AMD | [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: keep 600 MiB reserve, full vram_fixed, and 2.5% margin on <= 9 GiB cards in strata-ling32; off by default (engine/include/strata/ling32/ling32_tier_planner.hpp) |
| `STRATA_PARK_BATCH_SYNC` | on / off | NVIDIA and AMD | [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: batch non-fast_host K/V save/restore CUDA copies onto the thread's private copy stream with a single stream sync and use resize_for_overwrite() to skip payload zero-fill; off by default (engine/src/core/conversation_snapshot.cpp) |
| `STRATA_PLE_TOKEN_MADVISE` | number | NVIDIA and AMD | [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: MADV_WILLNEED for a single token's 16 PLE rows (prefetch_rows/issue/gather, mmap/ram table) on POSIX; unmeasured, off by default (engine/src/kernels/ngram.cpp) |
| `STRATA_POOL_HYBRID_WORKERS` | on / off | CPU | [FORK_CHANGES.md](FORK_CHANGES.md), [QWEN4_8GB.md](QWEN4_8GB.md), [README.md](../README.md) | opt-in: with STRATA_POOL_STATIC=0 and STRATA_POOL_DEP on, the default CPU worker count on a hybrid CPU with more E- than P-cores counts every non-LP E-core instead of half (6P+8E: 9 to 13); unmeasured as a default, never written by the 8 GB setup profile (engine/include/strata/kernels/cpu/pool_plan.hpp) |
