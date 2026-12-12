# Qwen4-35B-A3B at 256K Context on an 8 GB GPU (`Strata8GB`)

`Strata8GB` tracks upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`main` at `7f7dda380`, source tree version `0.1.75.2` in `engine/CMakeLists.txt`; `docs/data/release.json` tracks upstream `v0.2.28` metadata) and adds 8 GB-VRAM / heterogeneous-CPU optimizations measured on an **NVIDIA GeForce RTX 4070 Laptop GPU (8 GB, `sm_89`) + Intel Core i9-13900H (6P + 8E, AVX2) + 30.5 GiB RAM**.

For the earlier Qwen3.6-35B-A3B 200K work on the same machine, see the [`qwen36-8gb`](https://github.com/arnavprabhu/Strata8GB/blob/qwen36-8gb/docs/QWEN36_8GB.md) branch.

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

> **Note on engine baseline:** The qualified `iq4-256k` measurements above were produced on the custom `0.1.75.0` (`v0.2.28` + patch) `sm_89` binary. On `main`, the 5 remaining non-upstreamed engine optimizations are cleanly rebased onto upstream `main` (`7f7dda380`, source tree version `0.1.75.2` in `engine/CMakeLists.txt`; `docs/data/release.json` tracks upstream `v0.2.28` metadata), which already merged Qwen4 CUDA DFlash2 + prefill `block-input` taps (`61c21fece`) and IQ2/IQ3 down experts (`54b6ae4be`).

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

All changes are either bit-exact or opt-in behind environment variables, leaving upstream defaults unchanged:

1. **AVX2 in-register scale broadcasts (`engine/src/quant/x86/dot_avx2.cpp`)**
   - Replaces stack vector-store → scalar-load forwarding stalls in `IQ4_XS`, `Q4_K`, and `Q5_K` CPU expert dot kernels with in-register `_mm256_broadcastw_epi16` (100% bit-exact).
2. **Decoupled shared-L3 prefetch (`engine/src/kernels/cpu/pool.cpp`, `engine/src/program/generate.cpp`)**
   - Allows `STRATA_POOL_STATIC=0` with `STRATA_L3_PF=1` so all 14 physical cores (including host P-core 0) run dynamic `STRATA_POOL_DEP` without fast P-cores stalling behind E-cores on static slices.
3. **PLE partial-hit reuse (`engine/src/kernels/ngram.cpp`)**
   - Reuses already-prefetched PLE rows inside `PleTable::gather_batch` when the chosen verify window is shorter than the prefetched set.
4. **Serve-loop DFlash2 PLE prefetch fix & anchor overlap (`engine/src/program/generate.cpp`)**
   - Matches `choose_window()` (`o.draft_conf` cumulative product instead of `req_spec_min_p`) and overlaps anchor-token PLE NVMe prefetch with the 1.8 ms DFlash2 GPU pass (cutting PLE stage time `1.95 → 0.47 ms/window`).
5. **DFlash2 draft-head trim (`engine/src/core/dflash2.cpp`)**
   - Opt-in `STRATA_DF2_MAX_DRAFTS` trims unused draft rows from the head/topk/selector pass for non-tree runs when set below `spec - 1` (for example, `STRATA_DF2_MAX_DRAFTS=5` with `--spec 8`).

---

## Dec 7 Official Qwen4 MTP Head Update vs. DFlash2 (A/B Study)

On 2026-12-07, Qwen & Unsloth published an updated Qwen4-35B-A3B MTP layer (`MTP/graft_mtp.py` + standalone `MTP/mtp-Qwen4-35B-A3B-{Q8_0,Q4_K}.gguf`) with sharply higher acceptance on draft tokens 2–3. We tested it head-to-head against our `iq4-256k` DFlash2 default on the same laptop (`exp_runner.py --mode screen`):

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

`./setup.sh --family qwen4-35b-a3b --model UD-IQ4_XS` (or `START-HERE.bat`) on an 8 GB NVIDIA card:

- **The engine.** Setup compiles the `q4_lite` engine into `engine-q4_lite/` when CMake, a C++ compiler and the CUDA toolkit are already installed. It does not install them by itself: without them, or when that automatic compile fails, it uses the signed ready-made engine and says so. `--build` compiles it for any GGUF build and installs the tools if needed; a `--build` failure stops setup. `--use-upstream-prebuilt` always uses the ready-made engine. The two flags cannot be used together.
- **The .strata builds** (Compact, Balanced, Ultra) always use the signed `strata-q4-lite` engine. This source does not build it.
- **The settings** above (flags and environment variables) are written only for the engine the Terminal's setup compiled here. The app's Control and `strata launch` start the signed engine package and get none of these settings. `--context`, `--kv`, `--mtp`, `--drafting` and `--vram-reserve-mib` are kept as you give them. Without `--context`, the default is 256K when the PC has at least 24 GiB of RAM. Otherwise it is setup's usual 128K.
- **Running setup again** updates or drops only values recorded as setup's own in the run config (for example `STRATA_PREFILL_CPU_SHARE` becomes `0` when free RAM drops below 24 GiB). A value you set yourself is kept, including every value in a config with no such record.
- **`--pool-cores`** is generated only from a readable CPU topology (Linux `sysfs` or `/proc/cpuinfo`). On Windows, or anywhere the topology cannot be read, setup writes none rather than guessing from core counts, and an existing `--pool-cores` is kept.
- **DFlash2** is used in place of MTP only when a whole Qwen4-35B-A3B pack is found. Setup looks for `qwen4-35b-a3b-dflash2-q4_0.df2p` in `Strata-data/dflash2/` and next to the model, and checks that the pack is complete and has Qwen4's taps. Setup does not download it. Without it, MTP stays on.
- **`--update`** compiles `engine-q4_lite/` again when the engine source changed (or with `--build`). If that cannot happen, it says so and does not report the update as done.

### 1. Build the `q4_lite` `sm_89` CUDA engine

```bash
cmake -S engine -B build-q4lite -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_PORTABLE=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build-q4lite --target strata
```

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

---

## Limits & Not Tested

- Measured on one Linux laptop (`RTX 4070 Laptop 8 GB` + `i9-13900H` + `30.5 GiB RAM`); HIP, SYCL, Metal, Windows, and multi-GPU were not tested for these patches.
- Concurrent multi-slot serving (`--parallel > 1`) and multimodal/vision throughput were not benchmarked.
- Re-benchmarking the freshly rebased `0.1.75.2` binary from `main` (which also includes upstream `7f7dda380` changes such as `STRATA_UBTREE` and `sm_86`/`sm_89` kernels) against the measured `0.1.75.0` binary is still pending.

---

## Fork GitHub Actions Policy

`Strata8GB` runs a single fork-scoped Linux CI workflow, [`.github/workflows/check.yml`](../.github/workflows/check.yml), on GitHub-hosted `ubuntu-24.04` runners instead of carrying upstream's triage bots, self-hosted Intel runner, GHCR image publisher, or Windows/macOS/GPU matrices:

- **Enabled fork CI workflow:**
  - `check.yml` — runs `python tools/check --strict` across all Linux-capable default steps (`docs`, `cmake-cpu`, `py-tests`, `py-serve`, `py-tools`, `app-gate`, and `host-typecheck,host-test,host-build,snapshot`) on pushes to `main`, every pull request (no path filters), and manual `workflow_dispatch`.
- **Excluded upstream-only workflows (kept out of `.github/workflows/`):**
  - Triage/bot workflows (`intake.yml`, `reopen.yml`, `title-area.yml`), self-hosted hardware (`intel-runner.yml`), GHCR publishing (`docker-images.yml`), and redundant/non-Linux matrices (`backends.yml`, `docs.yml`, `metal-build.yml`, `scripts-test.yml`, `snapshot.yml`, `terminal-minimal-server.yml`, `terminal-portable-monitor.yml`).
- **Contract enforcement:**
  - `terminal/tests/terminal/test_fork_ci_contract.py` pins this policy in CI (read-only `contents: read` permissions, GitHub-hosted `ubuntu-*` runners only, no secrets or publishing, `persist-credentials: false`, and full `--strict` coverage of default `tools/check` steps except `py-optional`).
