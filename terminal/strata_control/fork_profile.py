"""Strata8GB fork overlay: the fork's source archive, the local `q4_lite` engine build, and the 8 GB `UD-IQ4_XS` run profile.

All Strata8GB-specific choices live in this module so upstream rebases from `Niko1221/Strata` only touch small hook
lines in setup.py.  The rules it keeps:

* Signed engine packages and the signed update feed stay upstream's (setup.py REPO / PREBUILT_URL, update_cmd.DEFAULT_FEED):
  the fork publishes no signed binaries, so nothing here redirects them.
* The local `q4_lite` compile makes the `strata` program only, the engine of the Qwen4 GGUF builds.  The .strata builds
  (Compact / Balanced / Ultra) run on the standalone `strata-q4-lite`, which this source does not build: they keep the
  signed `component:strata-q4-lite/strata-q4-lite`.
* The compile happens by itself (no `--build`) only for FORK_AUTO_BUILDS on an 8 GB NVIDIA card, outside the app's
  Control, without `--use-upstream-prebuilt`, and only when the build tools are already there.
* The 8 GB tuning (env, engine flags, DFlash2) is written only for a run config that starts the locally compiled fork
  engine from the Terminal's setup.  The app's Control and `strata launch` start the signed engine package, so they get
  none of it.  Choices the person made (`--context`, `--kv`, `--mtp`, `--drafting`, `--vram-reserve-mib`, hand edits)
  win.  Every value it writes is recorded under AUTO_KEY, so a later setup run refreshes or drops only what that marker
  records and keeps the person's values, including every value of a config without the marker.

Nothing in this module imports outside the Python standard library at load time.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

# --------------------------------------------------------------------------- repository

FORK_REPO = "arnavprabhu/Strata8GB"
#: Source archive URL printed by `setup.py --update` on non-git checkouts.
ARCHIVE_URL = f"https://github.com/{FORK_REPO}/archive/refs/heads/main.zip"

# --------------------------------------------------------------------------- q4_lite local build

Q4_LITE_SHAPE = "q4_lite"
#: The CMake target: the qwen4exp engine at the q4_lite geometry (qwen4_family.GGUF_PROGRAM), the program of the GGUF builds.
Q4_LITE_TARGET = "strata"
#: The local engine folder setup writes (setup.home() / ENGINE_DIR_NAME).
ENGINE_DIR_NAME = f"engine-{Q4_LITE_SHAPE}"
#: CMake definitions documented in docs/QWEN4_8GB.md ("Build the q4_lite sm_89 CUDA engine") and engine/cmake/strata_geometry.cmake.
Q4_LITE_CMAKE_DEFS: tuple[str, ...] = (
    "-DSTRATA_GEOMETRY=q4_lite",
    "-DSTRATA_NATIVE_EXPERTS=ON",
    "-DSTRATA_Q6K_EXPERTS=ON",
    "-DSTRATA_PORTABLE=OFF",
    "-DSTRATA_BUILD_TESTS=OFF",
)

#: Model quant targeted by the 8 GB NVIDIA tuning profile (docs/QWEN4_8GB.md).
QWEN4_8GB_MODEL = "UD-IQ4_XS"
#: Qwen3.6 family and quant compiled locally into engine/ WITHOUT --build on 8 GB NVIDIA cards.
QWEN36_8GB_FAMILY = "qwen36"
QWEN36_8GB_MODEL = "UD-Q4_K_XL"
#: The Qwen4 GGUF builds compiled locally into engine-q4_lite/ WITHOUT --build.  Any other Qwen4 GGUF build
#: is compiled only with --build; a .strata build never is (its program, strata-q4-lite, is not in this source).
FORK_AUTO_BUILDS: tuple[str, ...] = (QWEN4_8GB_MODEL,)
#: Non-shape families whose engine/ binary is compiled locally WITHOUT --build on 8 GB NVIDIA cards.
FORK_ENGINE_AUTO_BUILDS: dict[str, tuple[str, ...]] = {
    QWEN36_8GB_FAMILY: (QWEN36_8GB_MODEL,),
}
#: NemoChonk standalone local fork build (opt-in --build on CUDA only; default stays signed upstream prebuilt).
NEMOCHONK_SHAPE = "nemochonk"
NEMOCHONK_TARGET = "ncx"
NEMOCHONK_ENGINE_DIR_NAME = f"engine-{NEMOCHONK_SHAPE}"
NEMOCHONK_SOURCES: tuple[str, ...] = (
    "CMakeLists.txt",
    "src/nemochonk",
    "src/quant/sk_codecs_base.cpp",
    "src/quant/x86/sk_codecs_avx2.cpp",
    "src/quant/sk_codecs.cpp",
    "src/spec/suffix_drafter.cpp",
    "include",
    "third_party/zstd-dec",
    "third_party/stb",
)
#: Run config key recording whether the model starts a locally compiled fork engine or an upstream prebuilt binary.
ENGINE_ORIGIN_KEY = "engine_origin"
ENGINE_ORIGIN_FORK_LOCAL = "fork_local"
ENGINE_ORIGIN_UPSTREAM_PREBUILT = "upstream_prebuilt"
#: Upstream repository whose signed release feed and binaries omit Strata8GB's 8 GB engine patches.
UPSTREAM_REPO = "Niko1221/Strata"
#: Discrete VRAM window (GiB) treated as an 8 GB class NVIDIA GPU (real cards report ~7.6-8.5 GiB).
VRAM_8GB_MIN_GIB = 6.0
VRAM_8GB_MAX_GIB = 9.5
#: The oldest CUDA toolkit the automatic compile accepts (setup.install_build_tools' own floor; 13.0 for sm_120).
CUDA_MIN = (12, 0)
CUDA_MIN_SM120 = (13, 0)

# --------------------------------------------------------------------------- 8 GB run profile

#: Host available RAM threshold (GiB) below which STRATA_PREFILL_CPU_SHARE is "0" (docs/QWEN4_8GB.md).
PREFILL_CPU_SHARE_MIN_RAM_GIB = 24.0
#: Host RAM (GiB) the 256K default needs: the measured config pins ~19 GiB (16.25 GiB experts + 2.58 GiB int8 KV) on a 30.5 GiB PC.
QWEN4_8GB_CTX_MIN_RAM_GIB = 24.0
QWEN4_8GB_CONTEXT = 262144

#: The 8 GB environment variables the profile writes (docs/QWEN4_8GB.md, "Key environment variables").
QWEN4_8GB_ENV: dict[str, str] = {
    "STRATA_ADAPT_FETCH": "0",
    "STRATA_L3_PF": "1",
    "STRATA_POOL_STATIC": "0",
    "STRATA_L3_PF_TOP": "8",
    "STRATA_DF2_GEMM_TC": "1",
    "STRATA_L2_PF": "1",
    "STRATA_L2_PF_MIB": "24",
    "STRATA_PREFILL_CPU_SHARE": "auto",
    "STRATA_PREFILL_CPU_SHARE_MAX": "16384",
    "STRATA_PREFILL_CPU_SHARE_NT": "256",
}
QWEN4_8GB_ENV_KEYS: frozenset[str] = frozenset(QWEN4_8GB_ENV)

#: Baseline engine flags shared with the documented `iq4-256k` profile (docs/QWEN4_8GB.md, "Production Launch Settings").
QWEN4_8GB_EXPERT_CACHE = "auto"
QWEN4_8GB_KV = "int8"
QWEN4_8GB_KV_RESIDENT = "16384"

#: Engine flags the profile sets over setup's own (docs/QWEN4_8GB.md "Key engine flags").  --kv, --max-context and --kv-resident are
#: not here: setup's own choice already is int8 / 16384 on the measured PC, and the person's --kv / --context must stand.
QWEN4_8GB_ARGS: tuple[tuple[str, str], ...] = (
    ("--vram-reserve-mib", "64"),
    ("--prefill", "8192"),
    ("--pcie-frac", "0.0"),
    ("--ple-inflight", "512"),
    ("--ple-row-cache", "4194304"),
)

#: The run config key recording what this module wrote (env values, flags, the DFlash2 block): setup's own key (setup.SETUP_KEYS).
AUTO_KEY = "strata8gb_auto"

#: DFlash2 for Qwen4-35B-A3B: RadixArk/Qwen4-35B-A3B-Dflash2 packed by tools/dflash2_pack.py (Q4_0, block-input taps).
DFLASH2_DEFAULT_PACK_NAME = "qwen4-35b-a3b-dflash2-q4_0.df2p"
DFLASH2_TAP = "block-input"
DFLASH2_SPEC = "6"
DFLASH2_CONF = "0.25"
#: What a Qwen4-35B-A3B pack says in its own header (tools/dflash2_pack.py labels exactly these RadixArk/Qwen4-35B-A3B-Dflash2).
DFLASH2_QWEN4_HIDDEN = 2048
DFLASH2_QWEN4_TAPS = (19, 23, 27, 31, 35)
_PACK_SUFFIXES = (".df2p", ".pack")


def iq4_256k_flags(pool_cores: str | None = None, *, include_dflash2: bool = True) -> tuple[str, ...]:
    """Canonical `iq4-256k` engine flags shared by setup docs, tools/exp_runner.py, and metadata checks."""
    arg_map = dict(QWEN4_8GB_ARGS)
    flags: list[str] = [
        "--expert-cache", QWEN4_8GB_EXPERT_CACHE,
        "--vram-reserve-mib", arg_map["--vram-reserve-mib"],
        "--kv", QWEN4_8GB_KV,
        "--max-context", str(QWEN4_8GB_CONTEXT),
        "--kv-resident", QWEN4_8GB_KV_RESIDENT,
        "--prefill", arg_map["--prefill"],
    ]
    if pool_cores is not None:
        flags += ["--pool-cores", pool_cores]
    flags += [
        "--pcie-frac", arg_map["--pcie-frac"],
        "--ple-inflight", arg_map["--ple-inflight"],
        "--ple-row-cache", arg_map["--ple-row-cache"],
    ]
    if include_dflash2:
        flags += [
            "--draft", "dflash2",
            "--draft-tap", DFLASH2_TAP,
            "--spec", DFLASH2_SPEC,
            "--draft-conf", DFLASH2_CONF,
        ]
    return tuple(flags)


# --------------------------------------------------------------------------- hardware / profile detection

def is_8gb_cuda_vram(vram_gib: Any) -> bool:
    """True if `vram_gib` falls within the 8 GB discrete GPU class."""
    if vram_gib is None:
        return False
    try:
        val = float(vram_gib)
    except (TypeError, ValueError):
        return False
    return VRAM_8GB_MIN_GIB <= val <= VRAM_8GB_MAX_GIB


def is_8gb_cuda_profile(model: str | None, *, backend: str | None = None, vram_gib: Any = None, unified: bool = False) -> bool:
    """True only for the 8 GB NVIDIA CUDA Qwen4 `UD-IQ4_XS` combination the profile was measured on."""
    if unified or str(backend or "").strip().lower() != "cuda" or str(model or "").strip() != QWEN4_8GB_MODEL:
        return False
    return is_8gb_cuda_vram(vram_gib)


def is_8gb_cuda_gpu(gpu: dict[str, Any] | None, *, hip: bool = False, platform_name: str | None = None) -> bool:
    """True when `gpu` describes a discrete 8 GB NVIDIA CUDA card (not HIP, SYCL, Metal or a shared-memory chip)."""
    plat = sys.platform if platform_name is None else platform_name
    if hip or plat == "darwin" or not isinstance(gpu, dict) or gpu.get("uma"):
        return False
    vendor = str(gpu.get("vendor") or "").strip().lower()
    if vendor and vendor != "nvidia":
        return False
    return is_8gb_cuda_vram(gpu.get("vram_gb"))


def use_upstream_prebuilt_requested(a: Any = None) -> bool:
    """Did the person ask for the signed ready-made engine instead of a local q4_lite compile (--use-upstream-prebuilt)?"""
    return bool(getattr(a, "use_upstream_prebuilt", False))


def build_conflict(a: Any) -> str | None:
    """The error for a command line that asks for both a local compile and the ready-made engine, else None."""
    if getattr(a, "build", False) and getattr(a, "use_upstream_prebuilt", False):
        return ("--build compiles the engine here and --use-upstream-prebuilt uses the ready-made one: pass one of them, not both")
    return None


def local_build_mode(a: Any, gpu: dict[str, Any] | None, *, build: str | None, program: str | None = None, gguf_builds: Iterable[str] = (),
                     hip: bool = False, control: bool = False, platform_name: str | None = None) -> str | None:
    """How setup gets the q4_lite engine for this model: "explicit" (--build: compile it), "auto" (compile it because this is
    the 8 GB profile's build on an 8 GB NVIDIA card) or None (the signed component, as upstream does).

    Never a local compile in the app's Control, with --use-upstream-prebuilt, for a .strata build (`program` names the
    standalone strata-q4-lite, or `build` is not one of `gguf_builds`), or for an unknown build."""
    if control or use_upstream_prebuilt_requested(a):
        return None
    if program and program != Q4_LITE_TARGET:
        return None
    if not build or build not in set(gguf_builds):
        return None
    if getattr(a, "build", False):
        return "explicit"
    if build in FORK_AUTO_BUILDS and is_8gb_cuda_gpu(gpu, hip=hip, platform_name=platform_name):
        return "auto"
    return None


def engine_local_build_mode(a: Any, gpu: dict[str, Any] | None, *, family: str | None, build: str | None,
                            hip: bool = False, control: bool = False, platform_name: str | None = None) -> str | None:
    """How setup gets the main `engine/` binary for a non-shape model (such as Qwen3.6 `UD-Q4_K_XL`):
    "explicit" (`--build`), "auto" (compile locally because this family/build is in FORK_ENGINE_AUTO_BUILDS on an
    8 GB NVIDIA card), or None (upstream ready-made engine).

    Never compiles locally in the app's Control or with `--use-upstream-prebuilt`."""
    if control or use_upstream_prebuilt_requested(a):
        return None
    if getattr(a, "build", False):
        return "explicit"
    fam = str(family or "").strip().lower()
    if fam in FORK_ENGINE_AUTO_BUILDS and str(build or "").strip() in FORK_ENGINE_AUTO_BUILDS[fam]:
        if is_8gb_cuda_gpu(gpu, hip=hip, platform_name=platform_name):
            return "auto"
    return None


def nemochonk_local_build_mode(a: Any, *, backend: str = "cuda", control: bool = False) -> str | None:
    """How setup gets the NemoChonk engine: "explicit" (`--build` on CUDA outside CONTROL and without `--use-upstream-prebuilt`),
    or None (the signed upstream `strata-nemochonk` component, the default).

    HIP, SYCL, and Metal local fork builds are out of scope; default without `--build` stays upstream prebuilt until full
    validation gates pass for the opt-in `NCX_*` prefill switches."""
    if control or use_upstream_prebuilt_requested(a):
        return None
    if str(backend or "").strip().lower() != "cuda":
        return None
    if getattr(a, "build", False):
        return "explicit"
    return None


def engine_origin_for(exe: str | Path | None, meta: dict[str, Any] | None = None) -> str:
    """Classify a run config's engine as `fork_local` (compiled locally from this checkout) or `upstream_prebuilt`."""
    ref = str(exe or "").strip()
    if ref.startswith("component:"):
        return ENGINE_ORIGIN_UPSTREAM_PREBUILT
    if isinstance(meta, dict):
        src = str(meta.get("source") or "").strip().lower()
        if src == "local":
            return ENGINE_ORIGIN_FORK_LOCAL
        if src == "prebuilt":
            return ENGINE_ORIGIN_UPSTREAM_PREBUILT
    return ENGINE_ORIGIN_UPSTREAM_PREBUILT


def _setup_cmd(*, is_windows: bool | None = None) -> str:
    win = (sys.platform == "win32") if is_windows is None else bool(is_windows)
    return "START-HERE.bat" if win else "./setup.sh"


def _update_cmd(*, is_windows: bool | None = None) -> str:
    win = (sys.platform == "win32") if is_windows is None else bool(is_windows)
    return "UPDATE.bat" if win else "./setup.sh --update"


def missing_tools_fallback_prompt(missing: Iterable[str], *, engine_label: str = "Strata8GB engine",
                                  is_windows: bool | None = None) -> tuple[str, list[str], str]:
    """Warning, numbered choices, and prompt text when automatic local compilation lacks build tools."""
    tools = ", ".join(str(m) for m in missing)
    cmd = _setup_cmd(is_windows=is_windows)
    header = (
        f"the {engine_label} is compiled locally on an 8 GB NVIDIA card, but this PC lacks: {tools}. "
        f"Continuing without compiling uses an unoptimized upstream {UPSTREAM_REPO} prebuilt binary without Strata8GB's 8 GB engine patches."
    )
    options = [
        f"1) Install missing build tools and compile the {engine_label} now ({cmd} --build)",
        "2) Exit now so you can install the missing tools manually",
        "3) Continue with the unoptimized upstream prebuilt binary (--use-upstream-prebuilt)",
    ]
    return header, options, "Choose 1, 2, or 3"


def missing_tools_noninteractive_error(missing: Iterable[str], *, engine_label: str = "Strata8GB engine",
                                       is_windows: bool | None = None) -> tuple[str, str]:
    """Error message and hint when automatic local compilation lacks build tools in non-interactive mode."""
    tools = ", ".join(str(m) for m in missing)
    cmd = _setup_cmd(is_windows=is_windows)
    return (
        f"cannot compile the {engine_label} locally because this PC lacks: {tools}",
        f"Install the missing tools and run {cmd} again, pass --build to have setup install them and compile locally, "
        f"or pass --use-upstream-prebuilt to explicitly continue with the unoptimized upstream {UPSTREAM_REPO} binary",
    )


def compile_failed_fallback_prompt(why: str, *, engine_label: str = "Strata8GB engine",
                                   is_windows: bool | None = None) -> tuple[str, list[str], str]:
    """Warning, numbered choices, and prompt text when an automatic local compile fails."""
    cmd = _setup_cmd(is_windows=is_windows)
    header = (
        f"the {engine_label} could not be compiled automatically ({why}). "
        f"Continuing uses an unoptimized upstream {UPSTREAM_REPO} prebuilt binary without Strata8GB's 8 GB engine patches."
    )
    options = [
        f"1) Exit now to fix the compile error (run {cmd} --build to see full compiler output)",
        "2) Continue with the unoptimized upstream prebuilt binary (--use-upstream-prebuilt)",
    ]
    return header, options, "Choose 1 or 2"


def compile_failed_noninteractive_error(why: str, *, engine_label: str = "Strata8GB engine",
                                        is_windows: bool | None = None) -> tuple[str, str]:
    """Error message and hint when an automatic local compile fails in non-interactive mode."""
    cmd = _setup_cmd(is_windows=is_windows)
    return (
        f"the {engine_label} could not be compiled automatically ({why})",
        f"Fix the build error and run {cmd} again (or pass --build to see full compiler output), "
        f"or pass --use-upstream-prebuilt to explicitly continue with the unoptimized upstream {UPSTREAM_REPO} binary",
    )


def is_fork_checkout(checkout: str | Path | None = None) -> bool:
    """True when running from a Strata8GB source checkout (as opposed to an installed upstream Control package)."""
    root = Path(checkout) if checkout is not None else Path(__file__).resolve().parents[2]
    try:
        return (root / "docs" / "QWEN4_8GB.md").is_file()
    except OSError:
        return False


def upstream_feed_notice(source: str | None, *, checkout: str | Path | None = None,
                         is_windows: bool | None = None) -> str | None:
    """Notice when `strata update` / `strata update --check` reads upstream Niko1221/Strata's feed from a Strata8GB checkout."""
    src = str(source or "").strip()
    if UPSTREAM_REPO.lower() not in src.lower():
        return None
    if not is_fork_checkout(checkout):
        return None
    upd = _update_cmd(is_windows=is_windows)
    return (
        f"note: DEFAULT_FEED ({src}) serves upstream {UPSTREAM_REPO} binaries and omits Strata8GB's 8 GB engine patches. "
        f"To update this Strata8GB checkout, run `{upd}`, or register a local build for `strata launch` with `strata components add-build <folder>`."
    )


def fork_source_build_note(*, is_windows: bool | None = None) -> str:
    """Short note appended to wrong-make / missing-engine notices pointing to the Strata8GB source build path."""
    cmd = _setup_cmd(is_windows=is_windows)
    return (
        f"For Strata8GB's 8 GB engine patches, build from source with `{cmd} --build` "
        f"or register a local build with `strata components add-build <folder>` (see docs/FORK_INSTALL.md)."
    )


def missing_cuda_build_prereqs(*, which: Callable[[str], str | None] = shutil.which,
                               find_nvcc: Callable[[], tuple[Any, Any]] | None = None,
                               has_cxx: Callable[[], bool] | None = None,
                               archs: Iterable[int] = (), old_toolkit: bool = False) -> list[str]:
    """What an automatic (no --build) CUDA compile of q4_lite lacks; [] when it can run without installing anything.
    `old_toolkit`: setup's CUDA 12 build (a Pascal / Volta card in the PC, or --cuda 12), which needs 12.8 when an RTX 50
    card is compiled too.  The automatic path never installs the 8-10 GB of build tools setup.install_build_tools would
    offer: --build does."""
    missing: list[str] = []
    if not which("cmake"):
        missing.append("cmake")
    if has_cxx is not None and not has_cxx():
        missing.append("a C++ compiler")
    nvcc, ver = None, None
    if find_nvcc is not None:
        try:
            nvcc, ver = find_nvcc()
        except Exception:  # noqa: BLE001
            nvcc, ver = None, None
    sm120 = any(int(x) >= 120 for x in archs or ())
    need = ((12, 8) if sm120 else CUDA_MIN) if old_toolkit else (CUDA_MIN_SM120 if sm120 else CUDA_MIN)
    if nvcc is None:
        missing.append("nvcc (NVIDIA CUDA toolkit)")
    elif isinstance(ver, tuple) and ver and tuple(ver) < need:
        missing.append(f"CUDA toolkit {need[0]}.{need[1]} or newer (found {ver[0]}.{ver[1] if len(ver) > 1 else 0})")
    return missing


# --------------------------------------------------------------------------- available host RAM & env

def available_ram_gib(fallback_ram_gib: float | None = None, *, meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    """Available host RAM in GiB (Linux `MemAvailable`, else `psutil`, else `fallback_ram_gib`)."""
    try:
        p = Path(meminfo_path)
        if p.is_file():
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError):
        pass
    try:
        import psutil  # type: ignore[import-not-found]
        return float(psutil.virtual_memory().available) / float(1024 ** 3)
    except Exception:  # noqa: BLE001
        pass
    if fallback_ram_gib is not None:
        try:
            return float(fallback_ram_gib)
        except (TypeError, ValueError):
            return None
    return None


def qwen4_8gb_env(*, avail_ram_gib: float | None = None, ram_gib: float | None = None) -> dict[str, str]:
    """A fresh copy of the 8 GB env vars; STRATA_PREFILL_CPU_SHARE is "0" below 24 GiB of available RAM."""
    env = dict(QWEN4_8GB_ENV)
    avail = avail_ram_gib if avail_ram_gib is not None else available_ram_gib(fallback_ram_gib=ram_gib)
    if avail is not None and float(avail) < PREFILL_CPU_SHARE_MIN_RAM_GIB:
        env["STRATA_PREFILL_CPU_SHARE"] = "0"
    return env


def default_context(model: str | None, *, backend: str | None, vram_gib: Any, ram_gib: Any, unified: bool, local_engine: bool) -> int | None:
    """The context setup offers by default for the 8 GB profile (256K), or None for setup's own default.  Only where the profile
    applies, the fork engine will run it, and the RAM holds the measured config's pinned experts and K/V."""
    if not local_engine or not is_8gb_cuda_profile(model, backend=backend, vram_gib=vram_gib, unified=unified):
        return None
    try:
        if ram_gib is None or float(ram_gib) < QWEN4_8GB_CTX_MIN_RAM_GIB:
            return None
    except (TypeError, ValueError):
        return None
    return QWEN4_8GB_CONTEXT


# --------------------------------------------------------------------------- dynamic --pool-cores

def _parse_cpu_list(text: str) -> list[int]:
    """Parse a Linux cpulist string such as '0-1', '0,1', or '2,4-5' into sorted ints."""
    out: list[int] = []
    for part in str(text or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi >= lo:
                out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def physical_core_cpus(*, sysfs_root: str | Path = "/sys/devices/system/cpu", cpuinfo_path: str | Path = "/proc/cpuinfo",
                       cpu_count_logical: int | None = None, cpu_count_physical: int | None = None) -> list[int]:
    """One logical CPU index per physical core, in ascending order, from this machine's own topology; [] when it is not available.

    The counts are accepted for callers that still pass them but are never used: they do not say which logical CPUs share a physical
    core (a 14-core/20-thread Intel laptop, 6 P-cores with SMT + 8 E-cores, cannot be laid out from the two numbers), so no list is guessed."""
    # 1. Linux sysfs topology (accurate for heterogeneous Intel P+E CPUs and AMD SMT alike).
    try:
        root = Path(sysfs_root)
        if root.is_dir():
            seen_groups: set[tuple[int, ...]] = set()
            reps: list[int] = []
            cpu_dirs = sorted((d for d in root.iterdir() if re.fullmatch(r"cpu\d+", d.name)), key=lambda d: int(d.name[3:]))
            for cdir in cpu_dirs:
                online = cdir / "online"
                if online.is_file() and online.read_text(encoding="utf-8", errors="replace").strip() == "0":
                    continue
                sib_file = cdir / "topology" / "thread_siblings_list"
                if not sib_file.is_file():
                    continue
                sibs = tuple(_parse_cpu_list(sib_file.read_text(encoding="utf-8", errors="replace")))
                if sibs and sibs not in seen_groups:
                    seen_groups.add(sibs)
                    reps.append(sibs[0])
            if reps:
                return sorted(reps)
    except (OSError, ValueError):
        pass

    # 2. Linux /proc/cpuinfo fallback.
    try:
        p = Path(cpuinfo_path)
        if p.is_file():
            seen_cores: set[tuple[str, str]] = set()
            reps = []
            proc: int | None = None
            phys_id = "0"
            core_id: str | None = None
            for raw in p.read_text(encoding="utf-8", errors="replace").splitlines() + [""]:
                line = raw.strip()
                if not line:
                    if proc is not None and core_id is not None:
                        key = (phys_id, core_id)
                        if key not in seen_cores:
                            seen_cores.add(key)
                            reps.append(proc)
                    proc, phys_id, core_id = None, "0", None
                    continue
                if ":" not in line:
                    continue
                k, v = (s.strip() for s in line.split(":", 1))
                if k == "processor" and v.isdigit():
                    proc = int(v)
                elif k == "physical id":
                    phys_id = v
                elif k == "core id":
                    core_id = v
            if reps:
                return sorted(reps)
    except (OSError, ValueError):
        pass

    # No topology here (Windows, macOS, a container without /sys or /proc/cpuinfo): say so rather than guess a list.
    return []


def compute_pool_cores(*, exclude_host_core: bool = True, sysfs_root: str | Path = "/sys/devices/system/cpu", cpuinfo_path: str | Path = "/proc/cpuinfo",
                       cpu_count_logical: int | None = None, cpu_count_physical: int | None = None) -> str:
    """A comma-separated `--pool-cores` list with one logical CPU per physical core; logical CPU 0 (the host thread) is left
    out when more than one physical core is present, as in docs/QWEN4_8GB.md.  Empty when this machine's topology is not
    readable: setup then writes no `--pool-cores` (the engine decides) instead of guessing from core counts."""
    cores = physical_core_cpus(sysfs_root=sysfs_root, cpuinfo_path=cpuinfo_path, cpu_count_logical=cpu_count_logical, cpu_count_physical=cpu_count_physical)
    if exclude_host_core and len(cores) > 1 and cores[0] == 0:
        cores = cores[1:]
    return ",".join(str(c) for c in cores)


# --------------------------------------------------------------------------- DFlash2 pack

def dflash2_wanted(a: Any) -> bool:
    """DFlash2 replaces the MTP only while the person named no drafter: `--mtp on|off` and `--drafting mtp|on|off` are their word."""
    if str(getattr(a, "mtp", None) or "").strip().lower() in ("on", "off"):
        return False
    return str(getattr(a, "drafting", None) or "").strip().lower() not in ("mtp", "on", "off")


def dflash2_search_dirs(data_dir: str | Path | None = None, *, folder: str | Path | None = None, prep: str | Path | None = None) -> list[Path]:
    """Where a Qwen4 DFlash2 pack is looked for, in order: the data folder's dflash2/, then the prepared and model folders and their dflash2/."""
    dirs: list[Path] = []
    if data_dir is not None:
        dirs.append(Path(data_dir) / "dflash2")
    for d in (prep, folder):
        if d is not None:
            dirs += [Path(d), Path(d) / "dflash2"]
    out: list[Path] = []
    for d in dirs:
        if d not in out:
            out.append(d)
    return out


def is_qwen4_dflash2_pack(path: str | Path) -> bool:
    """Is this a whole DF2P pack made for Qwen4-35B-A3B: complete (drafting.custom_pack_ok) and its header says hidden 2048 with
    the taps 19,23,27,31,35 (what tools/dflash2_pack.py labels RadixArk/Qwen4-35B-A3B-Dflash2).  A Qwen3.8-Flash-Next pack is not."""
    from strata_control import drafting
    p = Path(path)
    try:
        if not p.is_file():
            return False
    except OSError:
        return False
    target = drafting._pack_target(p)
    if not target or target.get("hidden") != DFLASH2_QWEN4_HIDDEN or tuple(target.get("taps") or ()) != DFLASH2_QWEN4_TAPS:
        return False
    return drafting.custom_pack_ok(p)


def find_qwen4_dflash2_pack(dirs: Iterable[str | Path], *, check: Callable[[Path], bool] = is_qwen4_dflash2_pack) -> Path | None:
    """The Qwen4 DFlash2 pack to use, or None.  The exact file name is looked for in EVERY folder first; only then any other
    pack file, and each candidate must pass `check` (a Qwen4 pack, whole), so a Flash-Next pack in an earlier folder is never taken."""
    folders = [Path(d) for d in dirs]
    for d in folders:
        cand = d / DFLASH2_DEFAULT_PACK_NAME
        if cand.is_file() and check(cand):
            return cand
    for d in folders:
        try:
            if not d.is_dir():
                continue
            names = sorted(p for p in d.iterdir() if p.suffix.lower() in _PACK_SUFFIXES and p.name != DFLASH2_DEFAULT_PACK_NAME)
        except OSError:
            continue
        for p in names:
            if p.is_file() and check(p):
                return p
    return None


# --------------------------------------------------------------------------- the run config overlay

def _set_flag(args: list[str], flag: str, value: str) -> list[str]:
    """Replace `flag <old>` in `args` or append `[flag, value]` if absent."""
    out = list(args)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = value
        else:
            out.append(value)
        return out
    return out + [flag, value]


def _drop_flags_with_values(args: list[str], flags: Iterable[str]) -> list[str]:
    """Remove each `--flag <value>` pair in `flags` from `args`."""
    drop = set(flags)
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in drop:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def apply_qwen4_setup_config(cfg: dict[str, Any], *, model: str | None, backend: str | None, vram_gib: Any, local_engine: bool,
                             ram_gib: float | None = None, avail_ram_gib: float | None = None, unified: bool = False,
                             dflash2_pack: str | Path | None = None, pool_cores: str | None = None,
                             mtp_keys: Iterable[str] = ()) -> dict[str, Any]:
    """Apply the 8 GB `UD-IQ4_XS` overlay to a Qwen4 GGUF run config in place, and record what it wrote under AUTO_KEY.

    A no-op unless the profile applies AND `local_engine` (the run config starts the locally compiled fork engine): never for
    the signed component, the app's Control, other cards, backends, shared memory or quants.  `dflash2_pack`: a checked Qwen4 pack
    (find_qwen4_dflash2_pack) to draft with in place of the MTP; None keeps setup's drafter.  `mtp_keys`: the run config's MTP keys,
    dropped when DFlash2 is written."""
    if not local_engine or not is_8gb_cuda_profile(model, backend=backend, vram_gib=vram_gib, unified=unified):
        return cfg
    env_8gb = qwen4_8gb_env(avail_ram_gib=avail_ram_gib, ram_gib=ram_gib)
    cfg["env"] = {**(cfg.get("env") or {}), **env_8gb}
    args = [str(x) for x in (cfg.get("args") or [])]
    written: dict[str, str] = {}
    for flag, value in QWEN4_8GB_ARGS:
        args = _set_flag(args, flag, value)
        written[flag] = value
    cores = pool_cores if pool_cores is not None else compute_pool_cores()
    if cores and (pool_cores is not None or "--pool-cores" not in args):     # an explicit caller value wins; an existing list is the person's
        args = _set_flag(args, "--pool-cores", cores)
        written["--pool-cores"] = cores
    block = None
    dropped: list[str] = []
    if dflash2_pack is not None:
        pack = str(dflash2_pack)
        dropped = [str(k) for k in mtp_keys]                   # carry_over would bring them back: the marker says what this run replaced
        for key in dropped:
            cfg.pop(key, None)
        block = {"pack": pack, "tap": DFLASH2_TAP, "family": "qwen4"}
        cfg["drafting"] = "dflash2"
        cfg["dflash2"] = dict(block)
        args = _drop_flags_with_values(args, ("--mtp", "--spec", "--spec-min-p", "--draft", "--draft-model", "--draft-tap", "--draft-conf"))
        args += ["--draft", "dflash2", "--draft-model", pack, "--draft-tap", DFLASH2_TAP, "--spec", DFLASH2_SPEC, "--draft-conf", DFLASH2_CONF]
    cfg["args"] = args
    cfg[AUTO_KEY] = {"env": dict(env_8gb), "args": written, "dflash2": block, **({"dropped": dropped} if dropped else {})}
    return cfg


def _was_automatic(key: str, value: Any, marker: dict[str, Any] | None) -> bool:
    """Was this old env value one this module wrote (not the person's)?  Only a marker from an earlier run says so: the value is
    automatic when it equals what that marker recorded.  A config without a marker is the person's, value by value."""
    if not isinstance(marker, dict):
        return False
    recorded = marker.get("env") or {}
    return key in recorded and str(recorded[key]) == str(value)


def reconcile_env(old: dict[str, Any] | None, cfg: dict[str, Any], kept: list[str]) -> list[str]:
    """setup.carry_over's step for this module's env entries and DFlash2 block, after the generic carry.  For each 8 GB env key
    in the earlier config: a value the person set is kept over the generated one (and over none); a value an earlier run's
    AUTO_KEY recorded and this run no longer generates is dropped, and one it still generates is refreshed (a lower available
    RAM turns STRATA_PREFILL_CPU_SHARE auto into 0).  A config with no AUTO_KEY (written by hand, or by an earlier setup that
    did not record) has only the person's values and none are guessed away.  The earlier automatic DFlash2 block is dropped when
    this run writes none; the MTP keys an earlier run wrote are dropped again when this run writes DFlash2 (the marker records
    them, carry_over restored them).  Returns `kept`, updated."""
    if not isinstance(old, dict):
        return kept
    marker = old.get(AUTO_KEY) if isinstance(old.get(AUTO_KEY), dict) else None
    oenv = old.get("env") if isinstance(old.get("env"), dict) else {}
    new_marker = cfg.get(AUTO_KEY) if isinstance(cfg.get(AUTO_KEY), dict) else None
    generated = dict((new_marker or {}).get("env") or {})     # a copy: a person's value is removed from the new marker below
    env = dict(cfg.get("env") or {})
    out = list(kept)
    if (new_marker or {}).get("dflash2"):                    # this run wrote DFlash2: carry_over put the earlier MTP keys back, drop them again
        for key in (new_marker or {}).get("dropped") or ():
            if isinstance(key, str) and key in cfg:
                cfg.pop(key, None)
            out = [x for x in out if x != key]
    for k in sorted(QWEN4_8GB_ENV_KEYS):
        if k not in oenv:
            continue
        label = f"env {k}"
        auto = _was_automatic(k, oenv[k], marker)
        if k in generated:
            if auto:
                env[k] = generated[k]
                out = [x for x in out if x != label]
            else:
                if new_marker is not None:                    # the person's value wins: this run's marker must not claim it as automatic
                    recorded = new_marker.get("env")
                    if isinstance(recorded, dict):
                        recorded.pop(k, None)
                if str(oenv[k]) != str(generated[k]):
                    env[k] = oenv[k]
                    if label not in out:
                        out.append(label)
        elif auto:
            env.pop(k, None)
            out = [x for x in out if x != label]
    if env or "env" in cfg:
        cfg["env"] = env
    old_block = (marker or {}).get("dflash2") if marker is not None else None
    if old_block and not (new_marker or {}).get("dflash2") and cfg.get("dflash2") == old_block == old.get("dflash2"):
        cfg.pop("dflash2", None)
        out = [x for x in out if x != "dflash2"]
    return out
