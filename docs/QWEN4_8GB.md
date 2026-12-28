# Qwen4-35B-A3B at 256K Context on an 8 GB GPU (`Strata8GB`)

`Strata8GB` tracks upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`main` at `1503ce9f3`, source tree version `0.1.85` in `engine/CMakeLists.txt`; `docs/data/release.json` tracks upstream `v0.2.35` metadata) and adds 8 GB-VRAM / heterogeneous-CPU optimizations measured on an **NVIDIA GeForce RTX 4070 Laptop GPU (8 GB, `sm_89`) + Intel Core i9-13900H (6P + 8E, AVX2) + 30.5 GiB RAM**.

Qwen3.6 `k8v4` KV streaming (`--kv k8v4`, `--kv-resident`) and opt-in `STRATA_Q36_MTP_SAMPLED=1` are merged on `main` (see [docs/QWEN36.md](QWEN36.md)); for the earlier Qwen3.6-35B-A3B 200K benchmark writeup on the same machine, see the [`qwen36-8gb`](https://github.com/arnavprabhu/Strata8GB/blob/qwen36-8gb/docs/QWEN36_8GB.md) branch.

---

## Headline Results (`UD-IQ4_XS`, 256K Context, 100% Lossless `int8` KV)

Measured on `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 4.25 bpw) with `RadixArk/Qwen4-35B-A3B-Dflash2` (Q4_0 selector codebooks, 213 MiB, `block-input` taps) on the custom `q4_lite` `sm_89` build (`STRATA_ADAPT_FETCH=0`, deterministic, 8-prompt 2K decode panel + cold salted prefill probes + 205.6K dual-needle retrieval):

| Metric | 256K Stock Baseline | **Strata8GB (`iq4-256k`)** | Prev Best: Qwen3.6 (`qwen36-speed-int`) | Gain vs. Qwen3.6 |
| --- | ---: | ---: | ---: | ---: |
| **Short-context decode (2K, greedy)** | 66.0 tok/s | **108.1–111.1 tok/s** *(max 137.2)* | 81.4 tok/s | **+35% (1.35×)** |
| **Deep-context decode (~200K)** | — | **93.2 tok/s** *(205.6K; 89.2–98.8)* | 42.4 tok/s *(189K, sampled mean)* | **+120% (2.20×)** |
| **Reasoning decode (`effort=high`, 16 tasks)** | — | **118.4 tok/s** *(88.5–157.5)* | — | — |
| **Cold 4K prefill** | 843 tok/s | **1,970 tok/s** *(TTFT 2.17 s)* | 990 tok/s | **1.99×** |
| **Cold 24K (vs. 16K) prefill** | 1,142 tok/s | **2,354 tok/s** *(TTFT 10.87 s)* | 1,024 tok/s *(16K)* | **2.30×** |
| **Cold 133K (vs. 148K) prefill** | — | **2,251 tok/s** *(TTFT 58.97 s)* | 561 tok/s *(148K)* | **4.01×** |
| **Cold 239K (vs. 192K) prefill** | — | **2,084 tok/s** *(TTFT 114.7 s)* | 481 tok/s *(192K)* | **4.33×** |
| **Max context / KV format** | 262,144 (`int8`) | **262,144 (`int8`, 16K VRAM + RAM)** | 204,800 (`k8v4`, VRAM) | **+28% context** |
| **Resident experts in VRAM** | 1,422 (13.9%) | **2,028 slots (19.8%, 3.22 GiB)** | 680 slots (6.6%) | **3.0×** |
| **Long-context needle retrieval** | — | **PASS / PASS** *(50% & 94% @ 205.6K)* | PASS 6/6 *(64K & 190K)* | Exact |
| **Warm prefix reuse (205.6K turn 2)** | — | **196,608 cached tok** *(TTFT 6.09 s)* | — | — |
| **Peak VRAM / Peak RSS** | 7,256 MiB | **7,642 MiB / 23.13 GiB** | ~7.6 GiB / ~22 GiB | — |

> **Note on engine baseline:** The qualified `iq4-256k` measurements above were produced on the custom `0.1.75.0` (`v0.2.28` + patch) `sm_89` binary. At `82d5a57bb`, `main` carried the fork's non-upstreamed engine optimizations on top of upstream `7f7dda380` (source tree version `0.1.75.2`, `v0.2.28` metadata), which already merged Qwen4 CUDA DFlash2 + prefill `block-input` taps (`61c21fece`) and IQ2/IQ3 down experts (`54b6ae4be`). See the `0.1.75.2` hardware measurements on `main` (`82d5a57bb`) below.

### Rebased `main` (`0.1.75.2`, `82d5a57bb`) Hardware Check (`tools/exp_runner.py`)

Measured on the same machine (`RTX 4070 Laptop 8 GB`, NVIDIA driver `595.112.07`, `i9-13900H`, `30 GiB RAM`) with the `q4lite-sm89-check` binary built from `main` `82d5a57bb` using CUDA `13.1.115` and GCC `13.4.0` (`q4_8gb_budget_parity_test` and `cuda_spill_guard` both passed), running `tools/exp_runner.py --mode screen` and `--mode gate-256k` against `UD-IQ4_XS` + DFlash2 (`q4sel`, `iq4-256k` profile, 262,144 `int8` KV):

| Metric | `IQ4_NL` PLE (`screen`) | `IQ4_NL` PLE (`gate-256k`) | `Q8_0` PLE (`screen`) | `Q8_0` PLE (`gate-256k`) |
| --- | ---: | ---: | ---: | ---: |
| **Short decode median (64-tok probes)** | **114.4 tok/s** *(max 122.0)* | **116.9 tok/s** *(max 120.4)* | **112.8 tok/s** *(max 127.8)* | **99.6 tok/s** *(max 115.0)* |
| **Cold 4K prefill (4,100 tok)** | **2,096.1 tok/s** *(2.13 s)* | **2,094.0 tok/s** *(2.16 s)* | **2,005.2 tok/s** *(2.22 s)* | **1,924.7 tok/s** *(2.32 s)* |
| **Cold 24K prefill (24,732 tok)** | **2,624.3 tok/s** *(9.63 s)* | **2,623.8 tok/s** *(9.69 s)* | **2,623.1 tok/s** *(9.65 s)* | **2,612.0 tok/s** *(9.70 s)* |
| **Cold 207K prefill (206,905 tok, 50% / 94%)** | — | **2,332.6 / 2,322.7 tok/s** *(88.9 / 89.3 s)* | — | **2,339.5 / 2,327.2 tok/s** *(88.7 / 89.2 s)* |
| **Deep-context decode (206,905 tok, 50% / 94%)** | — | **86.2 / 76.8 tok/s** | — | **86.1 / 73.5 tok/s** |
| **Long-context needle retrieval (207K)** | — | **PASS / PASS** *(2 / 2 at 50% & 94%)* | — | **PASS / PASS** *(2 / 2 at 50% & 94%)* |
| **Resident experts in VRAM** | **2,035 slots** *(19.9%)* | **2,035 slots** *(19.9%)* | **2,035 slots** *(19.9%)* | **2,035 slots** *(19.9%)* |
| **Peak engine RSS (`VmHWM`)** | **21.84 GiB** | **22.17 GiB** | **22.06 GiB** | **22.06 GiB** |
| **Peak VRAM (`nvidia-smi` on driver `595.112.07`)** | 8,021.5 MiB | 8,021.5 MiB | 8,021.5 MiB | 8,021.5 MiB |

*Note on `nvidia-smi` peak VRAM:* On driver `595.112.07`, `nvidia-smi` reports `8,021.5 MiB` peak memory across `screen` and `gate-256k` (above the `<= 7,743 MiB` `exp_runner` ceiling calibrated on driver `595.99.02`), while the engine allocates 2,035 expert slots and completes all probes and 207K needles cleanly without OOM.

### Upstream `0.1.85` merge check (2026-12-19)

`main` merged upstream `1503ce9f3` (`v0.2.35`, source version `0.1.85`) on 2026-12-19. To check that Qwen4 did not get slower, the `q4lite-sm89-check` build of the last `main` before the merge (`89763e3b3`) and of the merged `main` ran in turn (before, after, after, before) on the same machine, with the `iq4-256k` profile, `UD-IQ4_XS` and DFlash2:

| Metric | Before the merge | After the merge |
| --- | ---: | ---: |
| 8-prompt × 512-token greedy decode panel | 120.5 / 117.6 tok/s | 118.3 / 119.2 tok/s |
| Short decode median (64-token probes) | 112.6 / 112.2 tok/s | 109.8 / 109.1 tok/s |
| Cold 4K prefill | about 2,000 tok/s | about 2,000 tok/s |
| Cold 24K prefill | 2,611–2,623 tok/s | 2,623–2,655 tok/s |
| Cold 207K prefill | 2,331–2,345 tok/s | 2,345–2,354 tok/s |
| 207K needles (50% and 94%) | 2 / 2 | 2 / 2 |
| Expert slots in VRAM | 2,035 | 2,028 |

The long decode panel and every prefill length are the same within run-to-run noise. The 64-token probes read about 2.5% lower after the merge because the greedy text differs a little, which changes how many drafted tokens are accepted; the 512-token panel is the better measure. The merge changed one 8 GB behaviour: the fork's own DFlash2 VRAM planner for `q4_lite` was replaced by upstream's planner, which sizes itself from the pack.

---

## Hardware & Measured Ceilings

- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (`sm_89`, 36 SMs, 8,188 MiB total, 128-bit, 32 MiB L2, 80 W).
  - Measured bandwidth (`hwprobe`): **249.8 GB/s** read, **226.4 GB/s** D2D; **43.8 TFLOPS** FP16.
  - Real CUDA allocatable VRAM on NVIDIA Open Kernel Module `595.99.02` (`EnableGpuFirmware: 18`): **`7,807 MiB`** (`381 MiB` is `FB Memory Usage -> Reserved` for GSP firmware, GPU page tables, VBIOS, and RM heap; display runs on Intel `i915`/`xe`, idle GPU `Used` = `2 MiB`).
- **CPU:** Intel Core i9-13900H (6 P-cores + 8 E-cores = 14 physical cores / 20 threads, AVX2 / AVX-VNNI).
  - Measured streaming read (2 GiB buffer): **59.3 GB/s** (8T).
- **Host RAM:** 30.5 GiB DDR5 (16.25 GiB pinned experts + 2.58 GiB pinned 256K `int8` KV + ~3.5 GiB runtime).

---

## What `Strata8GB` Changes on Top of Upstream `main`

Most fork switches are opt-in behind environment variables (see [docs/SETTINGS_FORK.md](SETTINGS_FORK.md) and [docs/FORK_CHANGES.md](FORK_CHANGES.md)), with **four default-on engine behaviors** relative to upstream `1503ce9f3` — each has a `=0` opt-out:

- **`STRATA_KQ256`** (`engine/src/kernels/cpu/native_expert.cpp`): multi-token AVX2 kernels for `Q4_K`/`Q5_K`/`Q6_K`/`Q5_1`/`Q8_0` CPU experts are enabled by default from `STRATA_KQ256_MIN` tokens per expert (default `2`, bit-exact with ggml's per-token dot); set **`STRATA_KQ256=0`** to restore the per-token `dot_x4`/`dot` path.
- **`STRATA_SLOT_VRAM_RESERVE_MIB`** (`engine/include/strata/core/batch_vram_budget.hpp`): pre-carve `--batch` VRAM admission clamping is enabled by default for multi-session `--batch` startups (single-session runs with `o.batch == 0` are unchanged); set **`STRATA_SLOT_VRAM_RESERVE_MIB=0`** to disable the pre-carve check.
- **`STRATA_L32_SAFE_LOW_VRAM`** (`engine/include/strata/ling32/ling32_tier_planner.hpp`, `engine/src/ling32/ling32_main.cpp`): enabled by default in `strata-ling32` to keep a 600 MiB reserve, full `vram_fixed`, and 2.5% margin on `<= 9 GiB` cards and propagate `plan.vram_reserve` on Linux (`> 9 GiB` cards retain tight-pool mode); set **`STRATA_L32_SAFE_LOW_VRAM=0`** to restore tight-pool mode and a 0 MiB default Linux reserve.
- **`STRATA_L32_CGROUP_RAM_LIMIT`** (`engine/include/strata/ling32/ling32_tier_planner.hpp`, `engine/src/ling32/ling32_main.cpp`): enabled by default on Linux in `strata-ling32` to clamp host `MemAvailable` probes to cgroup v2/v1 available headroom; set **`STRATA_L32_CGROUP_RAM_LIMIT=0`** to ignore container memory limits.

1. **AVX2 in-register scale broadcasts & register-tiled multi-token expert kernels (`engine/src/quant/x86/dot_avx2.cpp`, `engine/src/kernels/cpu/kq_dots_avx2.cpp`, `engine/src/kernels/cpu/kq_avx2.cpp`, `engine/src/kernels/cpu/native_expert.cpp`)**
   - Replaces stack vector-store → scalar-load forwarding stalls in `IQ4_XS`, `Q4_K`, and `Q5_K` single-token CPU expert dot kernels with in-register `_mm256_broadcastw_epi16` (100% bit-exact).
   - Replaces `kq_dots_avx2.cpp` with register-tiled `NT=1..4` multi-token AVX2 kernels for all five formats (`Q4_K`, `Q5_K`, `Q6_K`, `Q5_1`, `Q8_0`), bit-exact against the per-token dot. They are on by default from 2 tokens per expert (`STRATA_KQ256_MIN`, default `2`); `STRATA_KQ256=0` goes back to the per-token `dot_x4`/`dot` path. This changes which kernel runs, not the result.
   - Measured with `kq_cpu_bench` (512 MB of expert blobs, best of 5 alternating runs) on an i9-13900H: one thread, 2 tokens per expert, 1.11-1.38x the weight throughput of `STRATA_KQ256=0`; 4 tokens, 1.13-1.75x; four threads, 1.19-1.55x at 2 tokens and 1.28-1.76x at 4. One token per expert (most of decode) does not use them. No end-to-end model run was measured.
2. **Decoupled shared-L3 prefetch (`engine/src/kernels/cpu/pool.cpp`, `engine/src/program/generate.cpp`)**
   - Allows `STRATA_POOL_STATIC=0` with `STRATA_L3_PF=1` so all 14 physical cores (including host P-core 0) run dynamic `STRATA_POOL_DEP` without fast P-cores stalling behind E-cores on static slices.
3. **PLE partial-hit reuse (`engine/src/kernels/ngram.cpp`)**
   - Reuses already-prefetched PLE rows inside `PleTable::gather_batch` when the chosen verify window is shorter than the prefetched set.
4. **Serve-loop DFlash2 PLE prefetch fix & anchor overlap (`engine/src/program/generate.cpp`)**
   - Matches `choose_window()` (`o.draft_conf` cumulative product instead of `req_spec_min_p`) and overlaps anchor-token PLE NVMe prefetch with the 1.8 ms DFlash2 GPU pass (cutting PLE stage time `1.95 → 0.47 ms/window`).
5. **DFlash2 draft-head trim (`engine/src/core/dflash2.cpp`, `engine/include/strata/core/dflash2_draft_limit.hpp`)**
   - Opt-in `STRATA_DF2_MAX_DRAFTS` trims unused draft rows from the head/topk/selector pass for non-tree runs when set below `spec - 1` (for example, `STRATA_DF2_MAX_DRAFTS=5` with `--spec 8`).
6. **Hybrid CPU worker opt-in (`engine/src/kernels/cpu/pool.cpp`, `engine/include/strata/kernels/cpu/pool_plan.hpp`)**
   - Opt-in `STRATA_POOL_HYBRID_WORKERS=1` (with `STRATA_POOL_STATIC=0` and `STRATA_POOL_DEP` on) counts every non-LP E-core on hybrid CPUs with more E- than P-cores (for example, `6P+8E`: `9 → 13` workers). Unmeasured as a default and never written by the 8 GB setup profile (`--pool-workers` and `--pool-cores` always take precedence).
7. **Mapped DFlash2 deferred-rows ring (`engine/src/core/dflash2.cpp`)**
   - Opt-in `STRATA_DF2_MAPPED_RING=1` maps the DFlash2 deferred-rows ring in pinned host memory and replays it in contiguous batched runs in `catch_up()`, falling back to the default 8-row replay if mapping fails.
8. **Per-token PLE `madvise` opt-in (`engine/src/kernels/ngram.cpp`)**
   - Opt-in `STRATA_PLE_TOKEN_MADVISE=1` issues POSIX `madvise(..., MADV_WILLNEED)` for a single token's 16 PLE rows in `prefetch_rows`/`issue`/`gather` (mmap/ram tables). Unmeasured and off by default.
9. **Low-RAM arena & GGUF file-cache drop-behind (`engine/include/strata/core/page_cache_drop.hpp`, `engine/src/core/expert_source.cpp`)**
   - Linux opt-in `STRATA_ARENA_CACHE_DROP_HEADROOM=1` drops model file-cache pages behind reads during expert arena and GGUF expert loads when available RAM cannot hold both the arena and the file cache (or is unknown), and releases each file's cache afterward (`STRATA_NO_ARENA_CACHE_DROP=1` still wins). Unmeasured and off by default (see [docs/FORK_CHANGES.md](FORK_CHANGES.md)).
10. **Qwen3.6 `k8v4` KV streaming & sampled MTP (`engine/src/qwen35/q36_engine.cu`)**
   - Adds Qwen3.6 host pin-budget accounting, multi-slot GDN accounting, `--kv k8v4` KV format, and `--kv-resident` streaming on `main`, plus opt-in `STRATA_Q36_MTP_SAMPLED=1` for exact host-verified MTP drafts on sampled (`temperature > 0`) and penalized requests (solo `--mtp` and `--batch-mtp`; see [docs/FORK_CHANGES.md](FORK_CHANGES.md)).

11. **Linux kernel AIO for unbuffered reads (`engine/src/platform/direct_file.cpp`)**
   - Opt-in `STRATA_DIRECT_FILE_AIO=1` sends `DirectFile` reads (PLE table, SSD expert tiers) through Linux kernel AIO instead of the `pread` thread pool, and falls back to the pool when `io_setup` fails. A read benchmark only (random 4 KiB reads at queue depth 32 on this laptop's Samsung 990 EVO Plus): 1.8-2.0x the reads per second at about a quarter of the CPU time. Closing a file takes about 24 ms with it on. Not measured in a model run and off by default (see [docs/FORK_CHANGES.md](FORK_CHANGES.md)).
12. **Pre-carve `--batch` VRAM admission planner (`engine/include/strata/core/batch_vram_budget.hpp`, `engine/src/program/generate.cpp`)**
   - Clamps `--batch` slot counts before `cudaMalloc` using per-stage free VRAM, the Windows WDDM safety floor, late allocations, and downstream drafter/output-head/prefill estimates (leaving `o.batch == 0` unchanged). `STRATA_SLOT_VRAM_RESERVE_MIB=<MiB>` sets a custom reserve floor in MiB, and `STRATA_SLOT_VRAM_RESERVE_MIB=0` disables the pre-carve check.
13. **Double-buffered async H2D weight loading (`engine/src/core/weights.cpp`)**
   - Opt-in `STRATA_ASYNC_WEIGHT_LOAD=1` uses a two-slot pinned staging ring (48 MiB total) and persistent file handles to overlap weight file reads with async H2D copies. Off by default (uses the 1-slot synchronous path).
14. **Batched KV park/restore CUDA syncs (`engine/src/core/conversation_snapshot.cpp`)**
   - Opt-in `STRATA_PARK_BATCH_SYNC=1` batches non-`fast_host` K/V save/restore CUDA copies onto the thread's private copy stream with a single stream sync and uses `resize_for_overwrite()` to skip payload zero-fill. Off by default.
15. **`strata-ling32` VRAM headroom, atomic KV rollback & cgroup RAM limits (`engine/include/strata/ling32/ling32_tier_planner.hpp`, `engine/src/ling32/ling32_main.cpp`)**
   - Enabled **by default** with `=0` opt-out: `STRATA_L32_SAFE_LOW_VRAM` keeps a 600 MiB reserve, full `vram_fixed`, and 2.5% margin on `<= 9 GiB` cards and propagates `plan.vram_reserve` to runtime `make_room()`/`kv_grow_staged()` on Linux (`STRATA_L32_SAFE_LOW_VRAM=0` restores tight-pool mode and a 0 MiB default Linux reserve; `STRATA_L32_ALLOC_MARGIN_MB` remains the highest-precedence runtime override), and `STRATA_L32_CGROUP_RAM_LIMIT` clamps Ling-3.2-Air host RAM probes to cgroup v2/v1 available headroom on Linux (`STRATA_L32_CGROUP_RAM_LIMIT=0` disables cgroup clamping).

---

## Dec 7 Official Qwen4 MTP Head Update vs. DFlash2 (A/B Study)

On 2026-12-07, Qwen & Unsloth published an updated Qwen4-35B-A3B MTP layer (`MTP/graft_mtp.py` + standalone `MTP/mtp-Qwen4-35B-A3B-{Q8_0,Q4_K}.gguf`) with sharply higher acceptance on draft tokens 2–3. We tested it head-to-head against our `iq4-256k` DFlash2 default on the same laptop (`python tools/exp_runner.py --mode screen`):

| Run | Drafter & Knobs | 2K Decode Med (Max) | Acc | 4K / 24K PP | Slots | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Control A / B | **DFlash2 (`iq4-256k`, KEPT)** | 103.4 / 104.5 *(129.1)* | 54.5% | **1,908 / 2,336** | 2,028 | 7,642 MiB |
| Dec 4 MTP | Q8_0 MTP (`spec=3, p=0.50`) | 77.4 *(92.5)* | 76.3% | — | 1,698 | — |
| Dec 7 MTP Q8_0 | Q8_0 MTP (`spec=3, p=0.50`) | 100.0 *(113.9)* | 72.0% | 1,593 / 212* | 1,698 | 7,724 MiB |
| Dec 7 MTP Q4_K | Q4_K MTP (`spec=4, STRATA_SPEC_COST=1, r=0`) | **112.8** *(124.8)* | 65.7% | 1,270 / 2,011 | 1,974 | **7,800 MiB** |
| Dec 7 MTP Q4_K | Q4_K MTP (`spec=4, hnorm=stream, p=0.50, r=0`) | 111.8 *(121.8)* | 65.6% | 1,272 / 1,992 | 1,974 | **7,800 MiB** |

- **Takeaway:** The Dec 7 MTP update jumped **+29%** over Dec 4 MTP (`77.4 → 100.0 tok/s` Q8_0), and with compact `Q4_K` experts + `--vram-reserve-mib 0` (`7,800 / 7,807 MiB`, 99.9% of allocatable VRAM) + `STRATA_SPEC_COST=1`, MTP beat DFlash2 by **+8.5% on 2K decode** (`112.8` vs `103.4–104.5 tok/s`).
- **Why DFlash2 stays the default:** Prefill dropped **−33% at 4K** (`STRATA_PREFILL_CPU_SHARE=0` was required under low free host RAM) and **−14% at 24K** (`1,974` slots downsized prefill chunks `8192 → 4096`). Compact `Q3_K` MTP (`395 MiB`) restored `2,036` slots + `8,192` prefill chunks, making `Q3_K` MTP + `--kv k8v4` (saves ~600 MiB host RAM) an attractive future option when decode matters most.

---

## Build & Run

### What setup does for you

`./setup.sh --family qwen4-35b-a3b --model UD-IQ4_XS` (or `START-HERE.bat`) on an 8 GB NVIDIA card (see also **[docs/FORK_INSTALL.md](FORK_INSTALL.md)** for full Linux/Windows and Qwen3.6 `UD-Q4_K_XL` instructions):

- **The engine.** Setup compiles the `q4_lite` engine into `engine-q4_lite/` when CMake, a C++ compiler and the CUDA toolkit are already installed. It does not install them by itself: without them, or when that automatic compile fails, setup warns that continuing uses an unoptimized upstream binary and prompts in interactive mode to install tools (`--build`), exit, or continue with `--use-upstream-prebuilt` (in non-interactive mode, it stops unless `--use-upstream-prebuilt` is passed). Setup records `engine_origin` (`fork_local` or `upstream_prebuilt`) in the generated run config. `--build` compiles it for any GGUF build and installs the tools if needed; a `--build` failure stops setup. `--use-upstream-prebuilt` always uses the ready-made engine. The two flags cannot be used together.
- **The .strata builds** (Compact, Balanced, Ultra) always use the signed `strata-q4-lite` engine. This source does not build it.
- **The settings** above (flags and environment variables) are written only for the engine the Terminal's setup compiled here. The app's Control and `strata launch` start the signed engine package by default and get none of these settings. To run your locally compiled fork engine under `strata launch`, register the build folder with `strata components add-build <folder>` (for example `strata components add-build terminal/engine` or `strata components add-build terminal/engine-q4_lite`; `strata components use newest` switches back to signed upstream builds). `--context`, `--kv`, `--mtp`, `--drafting` and `--vram-reserve-mib` are kept as you give them. Without `--context`, the default is 256K when the PC has at least 24 GiB of RAM. Otherwise it is setup's usual 128K.
- **Running setup again** updates or drops only values recorded as setup's own in the run config (for example `STRATA_PREFILL_CPU_SHARE` becomes `0` when free RAM drops below 24 GiB). A value you set yourself is kept, including every value in a config with no such record.
- **`--pool-cores`** is generated only from a readable CPU topology (Linux `sysfs` or `/proc/cpuinfo`). On Windows, or anywhere the topology cannot be read, setup writes none rather than guessing from core counts, and an existing `--pool-cores` is kept.
- **DFlash2** is used in place of MTP only when a whole Qwen4-35B-A3B pack is found. Setup looks for `qwen4-35b-a3b-dflash2-q4_0.df2p` in `Strata-data/dflash2/` and next to the model, and checks that the pack is complete and has Qwen4's taps. Setup does not download it. Without it, MTP stays on.
- **`--update`** compiles `engine-q4_lite/` (and local Qwen3.6 `engine/` builds) again when the engine source changed (or with `--build`). If that cannot happen, it says so and does not report the update as done.

### 1. Build the `q4_lite` `sm_89` CUDA engine & run its build checks

Run these from `engine/`: `cmake --build --preset` and `ctest --preset` read `CMakePresets.json` from the working directory.

```bash
cd engine
cmake --preset q4lite-sm89-check
cmake --build --preset q4lite-sm89-check
ctest --preset q4lite-sm89-check
```

The preset builds the `q4_lite` `sm_89` CUDA `strata` target with `STRATA_BUILD_TESTS=OFF` (no full GPU test suite) into
`engine/build/q4lite-sm89-check/`. `ctest` then runs three checks, none of which needs a GPU:

- `cuda_spill_guard`: the kernel libraries against `tools/cuda_spill_baseline.json` (`sm_89`). The host-only FP4 stub
  library of a build without `sm_120` has no kernels and is left out, so it cannot turn a spill into a skipped test.
  CUDA 13.1.115 builds 15 `sm_89` kernels with more stack than the allowed table permits. Unchanged `main` has the same
  15 at the same bytes, so they are listed as known, under `"toolkits": {"13.1.115": ...}` of the `sm_89` block. The
  15th, `k_attn_prep_k8v4` (32 bytes of stack), came to `main` with #30; it was measured on `main` `90d8b1760` and `34ffbf956`. That
  list counts only for kernels whose own toolkit note (`.note.nv.tkinfo`) says ptxas `V13.1.115` built them. Any other
  CUDA release, or a library whose note cannot be read, gets no allowance from it. The note is read for each SASS image.
  If one object name holds several images (two archive members with the same name, or the images of one linked
  program), every image with code there must name the same single ptxas release. One image with no note (CUDA 12.x
  writes none) or with two releases takes the allowance away from all of them. A new spill, or one of the 15 with more
  bytes, still fails.
- The 15 were measured only with this preset, on the `q4_lite` geometry. Other presets and geometries (`flash_next` among
  them) build other kernel instances and may show more `sm_89` violations with the same CUDA. Those are real findings:
  fix them or measure them on their own. Do not loosen the guard to hide them.
- `check_cuda_spills_unit`: the checker's own tests.
- `q4_8gb_budget_parity_test`: the 256K KV sizing that the offline gate uses, compared with the engine's own
  `qsa_state_bytes` and `kv_block_bytes`.

### 2. Prepare `UD-IQ4_XS` trunk & pack

```bash
python terminal/tools/qwen4_split_gguf.py \
  --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out prepared/trunk40-UD-IQ4_XS.gguf

python terminal/tools/iq_pack.py \
  --gguf prepared/trunk40-UD-IQ4_XS.gguf \
  --out packs/qwen4-35b-a3b-ud-iq4_xs \
  --compat-bf16
```

#### Optional: Higher-Precision `Q8_0` PLE Table (Drop-in Swap)

Unsloth's `UD-IQ4_XS` shard 2 ships the 160M-row per-layer embedding (PLE) table in `IQ4_NL` (`10.73 GiB`, 72 B/row). If you want higher PLE precision (`Q8_0` reduces mean per-row error vs. BF16 from `7.60%` to `0.53%`; see [docs/DETAILS.md](DETAILS.md)), you can swap `--ple-gguf` to the public `Q8_0` PLE table (`20.27 GiB`, 136 B/row) without re-packing `trunk40-UD-IQ4_XS.gguf`:

```bash
# Download the Q8_0 PLE table (20.27 GiB) from Hugging Face
hf download strata-engine/Qwen4-35B-A3B-Strata Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --local-dir prepared/
# (or with curl: curl -fSL -C - -o prepared/Qwen4-35B-A3B-PLE-Q8_0.gguf \
#   https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q8_0.gguf)
```

Then replace the `--ple-gguf` path in your launch command or generated config (`~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.json`) with `prepared/Qwen4-35B-A3B-PLE-Q8_0.gguf`. `PleTable` auto-detects `Q8_0` on startup.

- **Measured trade-offs (`82d5a57bb`, `iq4-256k`, see table above):** **0 MiB extra VRAM** (`2,035` expert slots unchanged), **+9.5 GiB disk**, **~+256 MiB row-cache RAM** at `--ple-row-cache 4194304` (peak RSS `22.06 GiB`; set `--ple-row-cache 2097152` to stay RAM-neutral), **nearly flat 24K/207K prefill and decode** (`112.8 tok/s` `screen` median, `2,623 tok/s` 24K, `2,339 / 2,327 tok/s` 207K, 2/2 needles PASS), and a **~4–8% slower 4K prefill** (`1,925–2,005` vs. `2,095 tok/s`) because `STRATA_PLE_COMPACT`'s raw-bytes H2D path is `IQ4_NL`-only.
- **Note:** `FP16` PLE tables are not supported (`PleTable` supports `IQ4_NL`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `F8_E4M3`, `BF16`, and `NVFP4`).

### 3. Production Launch Settings (`iq4-256k`, 8 GB VRAM + 30 GB RAM)

Key engine flags:
```text
--expert-cache auto --vram-reserve-mib 64 --kv int8 --max-context 262144 --kv-resident 16384
--prefill 8192 --pool-cores 2,4,6,8,10,12,13,14,15,16,17,18,19 --pcie-frac 0.0
--ple-inflight 512 --ple-row-cache 4194304 --draft dflash2 --draft-tap block-input
--spec 6 --draft-conf 0.25
```

Key environment variables:
```bash
STRATA_ADAPT_FETCH=0
STRATA_L3_PF=1
STRATA_POOL_STATIC=0
STRATA_L3_PF_TOP=8
STRATA_DF2_GEMM_TC=1
STRATA_L2_PF=1
STRATA_L2_PF_MIB=24
STRATA_PREFILL_CPU_SHARE=auto
STRATA_PREFILL_CPU_SHARE_MAX=16384
STRATA_PREFILL_CPU_SHARE_NT=256
```

*(Adjust `--pool-cores` to match one logical CPU per physical core on your machine; keep `STRATA_PREFILL_CPU_SHARE=0` if host `MemAvailable` is below ~24 GiB. Note: `--spec 6` already caps `ndraft_` at `5`; `STRATA_DF2_MAX_DRAFTS` only trims draft rows when set below `spec - 1`.)*

### 4. Two-Tier Regression Gate (`tools/check` & `tools/exp_runner.py`)

- **Tier 1 (offline, no GPU, no weights):** checks the 256K `int8` KV sizing (`262,144` cells, `--kv-resident 16384`:
  10 pinned host allocations of 276,825,088 bytes, 51,203,728 bytes of QSA state per layer), the 8 GB VRAM reserve
  math (`7,807 MiB` allocatable, `7,743 MiB` ceiling) and the `0.1.85` version metadata (the source version, the
  Control packages of the release and the cited upstream commit must agree):
  ```bash
  python tools/check --only cmake-cpu,docs
  ```
- **Tier 2 (8 GB `sm_89` hardware gate):** starts the real server (`terminal/serve/server.py --engine strata --config`,
  as `strata launch` does; the server starts the engine) from your setup-written config with the `iq4-256k` flags
  and environment laid over it. It checks that the engine process got them, runs 3 short greedy decode probes, cold
  salted 4K and 24K prefill probes (sized with the server's own token count) and, in `gate-256k`, needles at 50% and
  94% depth in prompts of 205,000+ tokens. It enforces `<= 7,743 MiB` peak VRAM (`nvidia-smi` every 250 ms through
  every request, plus the server's own samples), `<= 24.0 GiB` peak RSS (the engine process's `VmHWM`, not the
  system's RAM) and `>= 2,000` resident expert slots. A missing metric or probe fails. At the end it stops the server
  and checks that the engine and the ready file are gone. It writes a JSON report and exits non-zero on any failure:
  ```bash
  # Full 256K gate: launch with the iq4-256k profile (no download; your config's model files are used)
  python tools/exp_runner.py --mode gate-256k \
    --config ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.json \
    --exe engine/build/q4lite-sm89-check/strata \
    --draft-model <path to the RadixArk/Qwen4-35B-A3B-Dflash2 pack>

  # Screening panel against a server that is already running (its PID lets the runner find the engine for VmHWM)
  python tools/exp_runner.py --mode screen --url http://127.0.0.1:8080 --server-pid <server.py PID>
  ```

---

## Limits & Not Tested

- Measured on one Linux laptop (`RTX 4070 Laptop 8 GB` + `i9-13900H` + `30.5 GiB RAM`); HIP, SYCL, Metal, Windows, and multi-GPU were not tested for these patches.
- Concurrent multi-slot serving (`--parallel > 1`) and multimodal/vision throughput were not benchmarked.
- The source version is `0.1.85`, the version of upstream `1503ce9f3` and of the `v0.2.35` Control packages (merged into `main` on 2026-12-19; before that `main` tracked upstream `7f7dda380`, version `0.1.75.2`). The top headline table is from the `0.1.75.0` binary (full 8-prompt 2K decode panel + 133K/239K prefill); the `0.1.75.2` `main` (`82d5a57bb`) table directly below it was measured with `python tools/exp_runner.py --mode screen` and `--mode gate-256k` on the same 8 GB `sm_89` machine (note `nvidia-smi` reported `8,021.5 MiB` on driver `595.112.07`, failing the `<= 7,743 MiB` VRAM threshold while all decode, prefill, RSS, slot, and 207K needle checks passed).
- `cuda_spill_guard` was checked with CUDA 13.1.115 only (GCC 13.4, `sm_89`, on the 4070 Laptop machine; no GPU used). The 15 kernels listed for 13.1.115 are inherited from `main`, not fixed: 10 in `libstrata_kernels.a`, 1 in `libstrata_prefill.a`, 4 in `libstrata_qwen35.a` (`k_attn_prep_k8v4` came with #30; all 15 were measured on `main` `90d8b1760` and `34ffbf956`, the other 14 also on `main` `73dd2dc95`). Each still needs a fix or a measured allowance. On builds without `sm_120`/`sm_121`, `engine/cmake/backends/cuda.cmake` skips targets marked `STRATA_NO_SASS`, so the host-only FP4 stub library is excluded from `cuda_spill_guard` and cannot turn the check into a skip. Other CUDA releases (13.2 included) are not tested here and get no allowance from that list. Only the `q4lite-sm89-check` preset (`q4_lite` geometry) was measured; `flash_next` and the other geometries were not, and may fail the guard with further real violations.
- The Tier 2 runner reads engine processes through Linux `/proc` and samples NVIDIA cards with `nvidia-smi`. On other systems the engine RSS is not observed, so the gate fails rather than passing without it.
