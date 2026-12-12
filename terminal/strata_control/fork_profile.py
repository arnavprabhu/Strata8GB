"""Strata8GB fork overlay: repository URLs, local `q4_lite` CMake flags, and 8 GB `UD-IQ4_XS` defaults.

All Strata8GB-specific configuration and tuning logic lives in this module so upstream rebases
from `Niko1221/Strata` only touch small, isolated hook lines in core installer files.

Nothing in this module imports outside the Python standard library at load time.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

# --------------------------------------------------------------------------- repository & release URLs

UPSTREAM_REPO = "Niko1221/Strata"
FORK_REPO = "arnavprabhu/Strata8GB"

#: Source archive URL printed by `setup.py --update` on non-git checkouts.
ARCHIVE_URL = f"https://github.com/{FORK_REPO}/archive/refs/heads/main.zip"
#: Releases page for the Strata8GB fork itself.
FORK_RELEASES_URL = f"https://github.com/{FORK_REPO}/releases"

#: Repository serving signed prebuilt binaries and the signed update feed.
#: Publishing signed Strata8GB binaries is out of scope for the local-build overlay, so prebuilt
#: downloads default to upstream unless overridden via STRATA_FORK_PREBUILT_REPO.
PREBUILT_REPO = os.environ.get("STRATA_FORK_PREBUILT_REPO") or UPSTREAM_REPO
REPO = PREBUILT_REPO
PREBUILT_URL = f"https://github.com/{PREBUILT_REPO}/releases/latest/download/"
PREBUILT_TAG_URL = f"https://github.com/{PREBUILT_REPO}/releases/download/v{{version}}/"
DEFAULT_FEED = f"https://github.com/{PREBUILT_REPO}/releases/latest/download/strata-feed.json"
RELEASES_URL = f"https://github.com/{PREBUILT_REPO}/releases"

# --------------------------------------------------------------------------- q4_lite local build config

Q4_LITE_SHAPE = "q4_lite"
Q4_LITE_TARGET = "strata"
#: CMake definitions documented in docs/QWEN4_8GB.md (lines 79-92) and engine/cmake/strata_geometry.cmake.
Q4_LITE_CMAKE_DEFS: tuple[str, ...] = (
    "-DSTRATA_GEOMETRY=q4_lite",
    "-DSTRATA_NATIVE_EXPERTS=ON",
    "-DSTRATA_Q6K_EXPERTS=ON",
    "-DSTRATA_PORTABLE=OFF",
    "-DSTRATA_BUILD_TESTS=OFF",
)

#: Model quant targeted by the 8 GB NVIDIA tuning profile (docs/QWEN4_8GB.md).
QWEN4_8GB_MODEL = "UD-IQ4_XS"
#: Discrete VRAM window (GiB) treated as an 8 GB class NVIDIA GPU (real cards report ~7.6-8.5 GiB).
VRAM_8GB_MIN_GIB = 6.0
VRAM_8GB_MAX_GIB = 9.5

#: Host available RAM threshold (GiB) below which STRATA_PREFILL_CPU_SHARE is forced to "0".
PREFILL_CPU_SHARE_MIN_RAM_GIB = 24.0

#: All 11 documented 8 GB environment variables (docs/QWEN4_8GB.md:L119-L130).
QWEN4_8GB_ENV: dict[str, str] = {
    "STRATA_ADAPT_FETCH": "0",
    "STRATA_L3_PF": "1",
    "STRATA_POOL_STATIC": "0",
    "STRATA_L3_PF_TOP": "8",
    "STRATA_DF2_GEMM_TC": "1",
    "STRATA_DF2_MAX_DRAFTS": "5",
    "STRATA_L2_PF": "1",
    "STRATA_L2_PF_MIB": "24",
    "STRATA_PREFILL_CPU_SHARE": "auto",
    "STRATA_PREFILL_CPU_SHARE_MAX": "16384",
    "STRATA_PREFILL_CPU_SHARE_NT": "256",
}
QWEN4_8GB_ENV_KEYS: frozenset[str] = frozenset(QWEN4_8GB_ENV)

#: Default DFlash2 pack filename and tap style for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2).
DFLASH2_DEFAULT_PACK_NAME = "qwen4-35b-a3b-dflash2-q4_0.df2p"
DFLASH2_TAP = "block-input"
DFLASH2_SPEC = "6"
DFLASH2_CONF = "0.25"
QWEN4_8GB_MAX_CONTEXT = 262144
QWEN4_8GB_KV_RESIDENT = 16384
QWEN4_8GB_VRAM_RESERVE_MIB = 64
QWEN4_8GB_PREFILL = 8192
QWEN4_8GB_PCIE_FRAC = "0.0"
QWEN4_8GB_PLE_INFLIGHT = 512
QWEN4_8GB_PLE_ROW_CACHE = 4194304


# --------------------------------------------------------------------------- hardware / profile detection

def is_8gb_cuda_vram(vram_gib: Any) -> bool:
    """Return True if `vram_gib` falls within the 8 GB discrete GPU class."""
    if vram_gib is None:
        return False
    try:
        val = float(vram_gib)
    except (TypeError, ValueError):
        return False
    return VRAM_8GB_MIN_GIB <= val <= VRAM_8GB_MAX_GIB


def is_8gb_cuda_profile(
    model: str | None,
    *,
    backend: str | None = None,
    vram_gib: Any = None,
    unified: bool = False,
) -> bool:
    """Return True only when the 8 GB NVIDIA CUDA Qwen4 `UD-IQ4_XS` fork profile applies."""
    if unified:
        return False
    if str(backend or "").strip().lower() != "cuda":
        return False
    if str(model or "").strip() != QWEN4_8GB_MODEL:
        return False
    return is_8gb_cuda_vram(vram_gib)


def use_upstream_prebuilt_requested(a: Any = None, *, env: dict[str, str] | None = None) -> bool:
    """Return True if the user explicitly requested upstream prebuilt binaries instead of a local build."""
    if getattr(a, "use_upstream_prebuilt", False):
        return True
    e = os.environ if env is None else env
    return str(e.get("STRATA_USE_UPSTREAM_PREBUILT", "")).strip() == "1"


def is_8gb_cuda_gpu(gpu: dict[str, Any] | None, *, hip: bool = False, platform_name: str | None = None) -> bool:
    """Return True when `gpu` describes a discrete 8 GB NVIDIA CUDA card (not HIP, SYCL, or Metal)."""
    plat = sys.platform if platform_name is None else platform_name
    if hip or plat == "darwin" or not isinstance(gpu, dict):
        return False
    if gpu.get("uma"):
        return False
    vendor = str(gpu.get("vendor") or "").strip().lower()
    if vendor and vendor != "nvidia":
        return False
    return is_8gb_cuda_vram(gpu.get("vram_gb"))


def should_local_build_q4_lite(
    a: Any,
    gpu: dict[str, Any] | None,
    *,
    hip: bool = False,
    control: bool = False,
    platform_name: str | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    """Return True when `shape_engine_step` should compile `q4_lite` locally from `engine/`."""
    if control:
        return False
    if use_upstream_prebuilt_requested(a, env=env):
        return False
    if getattr(a, "build", False):
        return True
    return is_8gb_cuda_gpu(gpu, hip=hip, platform_name=platform_name)


def missing_cuda_build_prereqs(
    *,
    which: Callable[[str], str | None] = shutil.which,
    find_nvcc: Callable[[], tuple[Any, Any]] | None = None,
) -> list[str]:
    """Return a list of missing prerequisites needed to compile `q4_lite` locally for CUDA."""
    missing: list[str] = []
    if not which("cmake"):
        missing.append("cmake")
    has_nvcc = False
    if find_nvcc is not None:
        try:
            nvcc, _ver = find_nvcc()
            has_nvcc = nvcc is not None
        except Exception:  # noqa: BLE001
            has_nvcc = False
    if not has_nvcc and which("nvcc"):
        has_nvcc = True
    if not has_nvcc:
        missing.append("nvcc (CUDA toolkit)")
    return missing


# --------------------------------------------------------------------------- available host RAM & env

def available_ram_gib(
    fallback_ram_gib: float | None = None,
    *,
    meminfo_path: str | Path = "/proc/meminfo",
) -> float | None:
    """Return available host RAM in GiB (Linux `MemAvailable`, else `psutil`, else `fallback_ram_gib`)."""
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
    """Return a fresh copy of all 11 documented 8 GB env vars, clamping prefill CPU share below 24 GiB RAM."""
    env = dict(QWEN4_8GB_ENV)
    avail = avail_ram_gib if avail_ram_gib is not None else available_ram_gib(fallback_ram_gib=ram_gib)
    if avail is not None and float(avail) < PREFILL_CPU_SHARE_MIN_RAM_GIB:
        env["STRATA_PREFILL_CPU_SHARE"] = "0"
    return env


def apply_qwen4_run_env(
    base_env: dict[str, str],
    build: str | None = None,
    *,
    backend: str | None = None,
    vram_gib: Any = None,
    ram_gib: float | None = None,
    avail_ram_gib: float | None = None,
    unified: bool = False,
) -> dict[str, str]:
    """Overlay the 11 documented 8 GB env vars onto `base_env` when the 8 GB CUDA `UD-IQ4_XS` profile is active."""
    out = dict(base_env)
    if not is_8gb_cuda_profile(build, backend=backend, vram_gib=vram_gib, unified=unified):
        return out
    out.update(qwen4_8gb_env(avail_ram_gib=avail_ram_gib, ram_gib=ram_gib))
    return out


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


def physical_core_cpus(
    *,
    sysfs_root: str | Path = "/sys/devices/system/cpu",
    cpuinfo_path: str | Path = "/proc/cpuinfo",
    cpu_count_logical: int | None = None,
    cpu_count_physical: int | None = None,
) -> list[int]:
    """Return one logical CPU index per physical core, in ascending order."""
    # 1. Linux sysfs topology (accurate for heterogeneous Intel P+E CPUs and AMD SMT alike).
    try:
        root = Path(sysfs_root)
        if root.is_dir():
            seen_groups: set[tuple[int, ...]] = set()
            reps: list[int] = []
            cpu_dirs = sorted(
                (d for d in root.iterdir() if re.fullmatch(r"cpu\d+", d.name)),
                key=lambda d: int(d.name[3:]),
            )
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

    # 3. Portable fallback (Windows / macOS / containers without sysfs topology).
    phys = cpu_count_physical
    logi = cpu_count_logical
    if phys is None or logi is None:
        try:
            import psutil  # type: ignore[import-not-found]
            if phys is None:
                phys = psutil.cpu_count(logical=False)
            if logi is None:
                logi = psutil.cpu_count(logical=True)
        except Exception:  # noqa: BLE001
            pass
    if logi is None:
        logi = os.cpu_count() or 1
    if phys and logi and logi == 2 * phys:
        return list(range(0, logi, 2))
    if phys and phys > 0:
        return list(range(phys))
    return list(range(max(1, int(logi))))


def compute_pool_cores(
    *,
    exclude_host_core: bool = True,
    sysfs_root: str | Path = "/sys/devices/system/cpu",
    cpuinfo_path: str | Path = "/proc/cpuinfo",
    cpu_count_logical: int | None = None,
    cpu_count_physical: int | None = None,
) -> str:
    """Compute a comma-separated `--pool-cores` list with one logical CPU per physical core.

    When `exclude_host_core` is True and more than one physical core is present, logical CPU 0
    (the host thread) is left out, matching `engine/src/kernels/cpu/pool_cores_test.cpp` and
    `docs/QWEN4_8GB.md`.
    """
    cores = physical_core_cpus(
        sysfs_root=sysfs_root,
        cpuinfo_path=cpuinfo_path,
        cpu_count_logical=cpu_count_logical,
        cpu_count_physical=cpu_count_physical,
    )
    if exclude_host_core and len(cores) > 1 and cores[0] == 0:
        cores = cores[1:]
    return ",".join(str(c) for c in cores)


# --------------------------------------------------------------------------- DFlash2 & 8 GB run config hook

def uses_dflash2_8gb(
    model: str | None,
    *,
    backend: str | None = None,
    vram_gib: Any = None,
    unified: bool = False,
    mtp_mode: str = "auto",
) -> bool:
    """Return True when the 8 GB CUDA Qwen4 `UD-IQ4_XS` config should use DFlash2 instead of MTP."""
    if str(mtp_mode or "auto").strip().lower() == "on":
        return False
    return is_8gb_cuda_profile(model, backend=backend, vram_gib=vram_gib, unified=unified)


def default_dflash2_pack_path(
    data_dir: str | Path | None = None,
    *,
    folder: str | Path | None = None,
    prep: str | Path | None = None,
) -> Path:
    """Locate an existing Qwen4 DFlash2 `.df2p` pack if present, else return the standard data_dir path."""
    search_dirs: list[Path] = []
    if data_dir is not None:
        search_dirs.append(Path(data_dir) / "dflash2")
    for d in (prep, folder):
        if d is not None:
            search_dirs.append(Path(d))
            search_dirs.append(Path(d) / "dflash2")
    for d in search_dirs:
        cand = d / DFLASH2_DEFAULT_PACK_NAME
        if cand.is_file():
            return cand
        if d.is_dir():
            for p in sorted(d.glob("*dflash2*.df2p")):
                if p.is_file():
                    return p
    base = Path(data_dir) / "dflash2" if data_dir is not None else Path("dflash2")
    return base / DFLASH2_DEFAULT_PACK_NAME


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


def apply_qwen4_setup_config(
    cfg: dict[str, Any],
    *,
    model: str | None,
    backend: str | None,
    vram_gib: Any,
    ram_gib: float | None = None,
    avail_ram_gib: float | None = None,
    unified: bool = False,
    data_dir: str | Path | None = None,
    folder: str | Path | None = None,
    prep: str | Path | None = None,
    mtp_mode: str = "auto",
    explicit_ctx: bool = False,
    dflash2_pack: str | Path | None = None,
    pool_cores: str | None = None,
) -> dict[str, Any]:
    """Apply the Strata8GB 8 GB `UD-IQ4_XS` overlay to a Qwen4 GGUF run config in place.

    No-op for non-8 GB GPUs, non-CUDA backends (HIP/SYCL/Metal), unified memory, or other quants.
    """
    if not is_8gb_cuda_profile(model, backend=backend, vram_gib=vram_gib, unified=unified):
        return cfg

    # 1. All 11 documented 8 GB environment variables (with STRATA_PREFILL_CPU_SHARE=0 below 24 GiB RAM).
    env_8gb = qwen4_8gb_env(avail_ram_gib=avail_ram_gib, ram_gib=ram_gib)
    cfg["env"] = {**(cfg.get("env") or {}), **env_8gb}

    # 2. Core 8 GB engine tuning flags (docs/QWEN4_8GB.md:L110-L115).
    args = [str(x) for x in (cfg.get("args") or [])]
    args = _set_flag(args, "--expert-cache", "auto")
    args = _set_flag(args, "--vram-reserve-mib", str(QWEN4_8GB_VRAM_RESERVE_MIB))
    args = _set_flag(args, "--kv", "int8")
    if not explicit_ctx:
        args = _set_flag(args, "--max-context", str(QWEN4_8GB_MAX_CONTEXT))
    args = _set_flag(args, "--kv-resident", str(QWEN4_8GB_KV_RESIDENT))
    args = _set_flag(args, "--prefill", str(QWEN4_8GB_PREFILL))
    cores = pool_cores if pool_cores is not None else compute_pool_cores()
    if cores:
        args = _set_flag(args, "--pool-cores", cores)
    args = _set_flag(args, "--pcie-frac", QWEN4_8GB_PCIE_FRAC)
    args = _set_flag(args, "--ple-inflight", str(QWEN4_8GB_PLE_INFLIGHT))
    args = _set_flag(args, "--ple-row-cache", str(QWEN4_8GB_PLE_ROW_CACHE))

    # 3. Custom DFlash2 block with tap="block-input" instead of MTP (unless user forced `--mtp on`).
    if uses_dflash2_8gb(model, backend=backend, vram_gib=vram_gib, unified=unified, mtp_mode=mtp_mode):
        pack = Path(dflash2_pack) if dflash2_pack is not None else default_dflash2_pack_path(data_dir, folder=folder, prep=prep)
        for mtp_key in ("qwen4_mtp", "qwen4_mtp_rt", "qwen4_mtp_mode", "qwen4_mtp_spec"):
            cfg.pop(mtp_key, None)
        cfg["drafting"] = "dflash2"
        cfg["dflash2"] = {"pack": str(pack), "tap": DFLASH2_TAP}
        args = _drop_flags_with_values(args, ("--mtp", "--spec", "--spec-min-p", "--draft", "--draft-model", "--draft-tap", "--draft-conf"))
        args += [
            "--draft", "dflash2",
            "--draft-model", str(pack),
            "--draft-tap", DFLASH2_TAP,
            "--spec", DFLASH2_SPEC,
            "--draft-conf", DFLASH2_CONF,
        ]

    cfg["args"] = args
    return cfg
