#!/usr/bin/env python3
"""8 GB VRAM / 256K context hardware regression gate for Strata8GB (iq4-256k profile).

    # against a server that is already running (give the engine's PID, or the server's, for the engine's peak RSS):
    python tools/exp_runner.py --mode screen --url http://127.0.0.1:8080 --server-pid <server.py PID>

    # start the real server with a setup-written engine config, the iq4-256k profile laid over it:
    python tools/exp_runner.py --mode gate-256k \\
        --config ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-iq4_xs.json \\
        --exe engine/build/q4lite-sm89-check/strata --draft-model <DFlash2 pack>

Launching: the engine is never started on its own.  The runner writes a copy of the config (the iq4-256k flags laid
over its "args" and kept as the person's own "user_args", the profile's environment in "env", "drafting": "manual"
when a DFlash2 pack is given, so the server adds no drafter of its own) and starts terminal/serve/server.py
--engine strata --config <copy> --ready-file <file>, exactly as `strata launch` does; the server starts the engine
(`<exe> --serve <args>`, the line protocol on stdin/stdout).  Once the ready file is published the runner finds the
engine process under the server, checks that its command line and environment carry the profile, and at the end stops
the server with SIGTERM and checks that the engine and the ready file are gone.  A step that fails fails the gate.

Modes:
  screen      3 short greedy decode probes + cold salted 4K and 24K prefill probes
              + VRAM / engine RSS / expert_slots budget verification.
  gate-256k   as screen, plus dual-needle retrieval at 50% and 94% depth in prompts of 205K+ tokens
              (reusing terminal/tools/needle_bench.py patterns).

Telemetry: peak VRAM is the GPU's memory.used from a streaming `nvidia-smi -lms` sampler (every 250 ms, through every
request, so transient peaks between requests and inside them are seen) and the server's own GET /metrics "hardware"
and "history" samples (bytes); peak RSS is the ENGINE process's VmHWM (/proc/<pid>/status), never the system's RAM.
A metric that was not observed, a probe that is missing or short, or a VRAM reading that was never taken during a
request fails the gate: nothing passes by default.

Standard library only. Exits 0 when all budget, coverage and recall thresholds pass, 1 on any regression.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = ROOT / "terminal" / "serve" / "server.py"
MIB = 1024.0 * 1024.0
GIB = MIB * 1024.0

# Documented iq4-256k launch profile (docs/QWEN4_8GB.md, "Production Launch Settings")
DEFAULT_POOL_CORES = "2,4,6,8,10,12,13,14,15,16,17,18,19"

IQ4_256K_FLAGS: tuple[str, ...] = (
    "--expert-cache", "auto",
    "--vram-reserve-mib", "64",
    "--kv", "int8",
    "--max-context", "262144",
    "--kv-resident", "16384",
    "--prefill", "8192",
    "--pool-cores", DEFAULT_POOL_CORES,
    "--pcie-frac", "0.0",
    "--ple-inflight", "512",
    "--ple-row-cache", "4194304",
    "--draft", "dflash2",
    "--draft-tap", "block-input",
    "--spec", "6",
    "--draft-conf", "0.25",
)

IQ4_256K_ENV: dict[str, str] = {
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

# flags of the other drafter (the MTP sidecar), taken out when the profile runs DFlash2 alone
MTP_FLAGS = ("--mtp", "--spec-min-p")
# config keys that turn into MTP flags at the server's start (serve/qwen4_kind.py CONFIG_KEYS)
MTP_CONFIG_KEYS = ("qwen4_mtp", "qwen4_mtp_mode", "qwen4_mtp_spec")

# Committed 8 GB sm_89 budget thresholds (docs/QWEN4_8GB.md, Headline Results and Hardware)
DEFAULT_BUDGET: dict[str, Any] = {
    "vram_allocatable_mib": 7807.0,
    "max_peak_vram_mib": 7743.0,  # 64 MiB reserve under 7,807 MiB allocatable
    "max_peak_rss_gib": 24.0,
    "min_expert_slots": 2000,
    "min_needle_tokens": 205000,  # 205K+ target
}

# Coverage every run must have: a missing or short probe fails the gate, whatever the command line asked for.
REQUIRED_DECODE_PROBES = 3
REQUIRED_PREFILL_LENGTHS: tuple[int, ...] = (4096, 24576)
PREFILL_MIN_FRACTION = 0.95          # a prefill probe must reach 95% of its target length in the server's own count
GATE_NEEDLE_DEPTHS: tuple[int, ...] = (50, 94)
GATE_MIN_NEEDLE_TOKENS = 205000      # the floor of gate-256k; --min-needle-tokens can only raise it

# Deterministic haystack & needle patterns modeled on terminal/tools/needle_bench.py
HAYSTACK_SOURCES: tuple[tuple[str, str], ...] = (
    ("docs", "*.md"),
    ("engine/src", "*.cpp"),
    ("engine/include", "*.hpp"),
    ("terminal/serve", "*.py"),
    ("terminal/tools", "*.py"),
    ("tools", "*.py"),
)
NEEDLE_WORDS: tuple[str, ...] = (
    "amber", "falcon", "quartz", "willow", "copper", "harbor", "saffron", "glacier",
    "orchid", "lantern", "meadow", "cobalt", "juniper", "tundra", "velvet", "ember",
)
CHARS_PER_TOKEN = 3.2

SHORT_DECODE_PROMPTS: tuple[str, ...] = (
    "Explain in three concise paragraphs how virtual memory page tables map virtual addresses to physical frames.",
    "Write a short Python function that merges two sorted lists without using sorted() and explain its time complexity.",
    "List five key trade-offs between INT8 and FP16 KV caches for long-context transformer inference.",
)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


# ---------------------------------------------------------------------------------------------------------------------
# engine arguments and the run config


def arg_groups(args: list[str]) -> list[list[str]]:
    """[[flag, value...], ...]: a token starting with "--" opens a group, the tokens after it are its values."""
    groups: list[list[str]] = []
    for a in (str(x) for x in args):
        if a.startswith("--") or not groups:
            groups.append([a])
        else:
            groups[-1].append(a)
    return groups


def flat(groups: list[list[str]]) -> list[str]:
    return [x for g in groups for x in g]


def overlay_args(base: list[str], overlay: list[str], drop: tuple[str, ...] = ()) -> list[str]:
    """`base` with every flag of `overlay` (and of `drop`) taken out, then `overlay` appended: one value per flag."""
    over = arg_groups(overlay)
    gone = {g[0] for g in over} | set(drop)
    return flat([g for g in arg_groups(base) if g[0] not in gone] + over)


def profile_args(pool_cores: str = DEFAULT_POOL_CORES, draft_model: str | None = None,
                 extra_args: list[str] | None = None) -> list[str]:
    """The iq4-256k engine flags (with this machine's --pool-cores), the DFlash2 pack, and any extra flags."""
    groups = arg_groups(list(IQ4_256K_FLAGS))
    for g in groups:
        if g[0] == "--pool-cores":
            g[1:] = [pool_cores]
    if not draft_model:
        groups = [g for g in groups if g[0] not in ("--draft", "--draft-tap", "--draft-conf")]
    out = flat(groups) + (["--draft-model", str(draft_model)] if draft_model else [])
    return overlay_args(out, list(extra_args or []))


def build_launch_env(base_env: dict[str, str] | None = None, overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base_env or {})
    env.update(IQ4_256K_ENV)
    if overrides:
        env.update(overrides)
    return env


def build_launch_config(
    base_cfg: dict[str, Any],
    *,
    exe: str | None = None,
    draft_model: str | None = None,
    pool_cores: str = DEFAULT_POOL_CORES,
    extra_args: list[str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    log_path: str | None = None,
) -> dict[str, Any]:
    """A copy of a setup-written engine config with the iq4-256k profile laid over it.

    The profile flags replace the config's own values of the same flags and are stored as "user_args" too (with
    "args_written" = the new args), so the server keeps them over anything it generates at the start (vram_fit, the
    drafter rules); with a DFlash2 pack the MTP sidecar's flags and config keys are taken out and "drafting" is
    "manual" (the server's drafter rules then add and remove nothing)."""
    if not isinstance(base_cfg.get("args"), list):
        raise ValueError('the engine config has no "args" list (a run config written by setup / strata launch)')
    if not exe and not base_cfg.get("exe"):
        raise ValueError('the engine config has no "exe" and no --exe was given')
    cfg = {k: v for k, v in base_cfg.items() if k not in ("user_args", "args_written")}
    mine = profile_args(pool_cores, draft_model, extra_args)
    drop = MTP_FLAGS if draft_model else ()
    cfg["args"] = overlay_args([str(a) for a in base_cfg["args"]], mine, drop=drop)
    cfg["user_args"] = list(mine)
    cfg["args_written"] = list(cfg["args"])
    if draft_model:
        cfg["drafting"] = "manual"
        for k in MTP_CONFIG_KEYS:
            cfg.pop(k, None)
    cfg["env"] = build_launch_env({str(k): str(v) for k, v in (base_cfg.get("env") or {}).items()})
    if exe:
        cfg["exe"] = str(Path(exe).resolve())
    cfg["host"] = host
    cfg["port"] = int(port)
    cfg["open_browser"] = False
    if log_path:
        cfg["log"] = str(log_path)
    return cfg


def build_server_command(python: str, cfg_path: str | Path, host: str, port: int, ready_path: str | Path,
                         server_script: str | Path = SERVER_SCRIPT) -> list[str]:
    """The server's start line, as `strata launch` runs it: the HTTP API in Python, the engine behind it."""
    return [python, str(server_script), "--engine", "strata", "--config", str(cfg_path),
            "--host", host, "--port", str(port), "--ready-file", str(ready_path)]


def last_values(args: list[str]) -> dict[str, list[str]]:
    """{flag: values of its LAST occurrence} (the engines read flags in order: the last one wins)."""
    out: dict[str, list[str]] = {}
    for g in arg_groups(args):
        out[g[0]] = g[1:]
    return out


def profile_mismatches(engine_argv: list[str], expected: list[str]) -> list[str]:
    """Every expected flag the engine's command line does not carry with the expected value(s)."""
    have = last_values(engine_argv)
    bad = []
    for g in arg_groups(expected):
        if g[0] not in have:
            bad.append(f"{g[0]} missing")
        elif have[g[0]] != g[1:]:
            bad.append(f"{g[0]} is {' '.join(have[g[0]]) or '(no value)'}, expected {' '.join(g[1:]) or '(no value)'}")
    return bad


def env_mismatches(environ: dict[str, str], expected: dict[str, str]) -> list[str]:
    return [f"{k}={environ.get(k)!r}, expected {v!r}" for k, v in expected.items() if environ.get(k) != v]


# ---------------------------------------------------------------------------------------------------------------------
# processes (Linux /proc; elsewhere these answer None and the gate fails on the missing metric)


def read_proc_text(pid: int, name: str) -> str | None:
    try:
        return Path(f"/proc/{pid}/{name}").read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None


def read_proc_cmdline(pid: int) -> list[str] | None:
    raw = read_proc_text(pid, "cmdline")
    return [x for x in raw.split("\0") if x] if raw else None


def read_proc_environ(pid: int) -> dict[str, str] | None:
    raw = read_proc_text(pid, "environ")
    if raw is None:
        return None
    out = {}
    for item in raw.split("\0"):
        k, sep, v = item.partition("=")
        if sep:
            out[k] = v
    return out


def proc_parent(pid: int) -> int | None:
    stat = read_proc_text(pid, "stat")
    if not stat:
        return None
    try:   # "pid (comm) state ppid ...": comm may hold spaces and parentheses
        return int(stat[stat.rindex(")") + 2:].split()[1])
    except (ValueError, IndexError):
        return None


def proc_alive(pid: int | None) -> bool:
    """True while the process exists and is not a zombie."""
    if not pid:
        return False
    stat = read_proc_text(pid, "stat")
    if stat is None:
        return False
    try:
        return stat[stat.rindex(")") + 2:].split()[0] != "Z"
    except (ValueError, IndexError):
        return False


def proc_descendants(root_pid: int) -> list[int]:
    try:
        pids = [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return []
    children: dict[int, list[int]] = {}
    for p in pids:
        pp = proc_parent(p)
        if pp is not None:
            children.setdefault(pp, []).append(p)
    out, todo = [], [root_pid]
    while todo:
        for c in children.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def find_engine_pid(server_pid: int, exe_hint: str | None = None) -> int | None:
    """The engine under a server: the descendant started with --serve (the server's `[exe, "--serve", *args]`)."""
    found = []
    for p in proc_descendants(server_pid):
        argv = read_proc_cmdline(p)
        if argv and "--serve" in argv[1:] and proc_alive(p):
            found.append((p, argv))
    if exe_hint:
        base = Path(exe_hint).name
        named = [p for p, argv in found if Path(argv[0]).name == base]
        if named:
            return named[0]
    return found[0][0] if found else None


def parse_proc_vmhwm_gib(status_text: str) -> float | None:
    """Parse Linux `/proc/<pid>/status` VmHWM (peak resident set size) in GiB."""
    for line in status_text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    kib = float(parts[1])
                except ValueError:
                    return None
                return kib / MIB
    return None


def read_proc_vmhwm_gib(pid: int | None) -> float | None:
    if not pid or pid <= 0:
        return None
    text = read_proc_text(pid, "status")
    return parse_proc_vmhwm_gib(text) if text else None


# ---------------------------------------------------------------------------------------------------------------------
# telemetry


def extract_metrics_snapshot(metrics: dict[str, Any]) -> dict[str, Any]:
    """Expert slots and VRAM (MiB) from the server's GET /metrics (serve/server.py metrics_view): the engine's INFO
    facts in "engine", the sampler's latest reading in "hardware" and its 1 s history in "history" (bytes).  The
    system's RAM ("ram_used") is deliberately not read: it is not the engine's RSS."""
    engine = metrics.get("engine") or {}
    hardware = metrics.get("hardware") or {}
    history = metrics.get("history") or {}
    used_b = _to_float(hardware.get("gpu_mem_used"))
    total_b = _to_float(hardware.get("gpu_mem_total"))
    hist_b = [v for v in (_to_float(x) for x in (history.get("gpu_mem_used") or [])) if v is not None]
    return {
        "expert_slots": _to_int(engine.get("expert_slots")),
        "experts_total": _to_int(engine.get("experts")),
        "expert_cache_mib": _to_float(engine.get("expert_cache_mib")),
        "max_context": _to_int(engine.get("max_context")),
        "engine_version": engine.get("version") or engine.get("engine"),
        "vram_used_mib": used_b / MIB if used_b is not None else None,
        "vram_total_mib": total_b / MIB if total_b is not None else None,
        "vram_history_peak_mib": max(hist_b) / MIB if hist_b else None,
    }


def parse_smi_mib(line: str) -> float | None:
    try:
        return float(line.strip().split(",")[0])
    except (ValueError, IndexError):
        return None


class GpuSampler:
    """`nvidia-smi --query-gpu=memory.used -lms N -i GPU`: one process that prints the card's used memory every N ms
    until stopped.  Each reading is tagged with whether a request was in flight (the tracker's flag)."""

    def __init__(self, gpu_index: int, interval_ms: int, in_request: Callable[[], bool]):
        self.gpu_index = gpu_index
        self.interval_ms = max(50, int(interval_ms))
        self.in_request = in_request
        self.proc: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.samples = 0
        self.samples_in_request = 0
        self.peak_mib: float | None = None
        self.peak_in_request_mib: float | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        smi = shutil.which("nvidia-smi")
        if not smi:
            self.error = "nvidia-smi not found"
            return False
        try:
            self.proc = subprocess.Popen(
                [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(self.gpu_index),
                 "-lms", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except OSError as e:
            self.error = f"nvidia-smi failed to start ({e})"
            return False
        self.thread = threading.Thread(target=self._read, daemon=True, name="exp-runner-smi")
        self.thread.start()
        return True

    def ingest(self, mib: float, in_request: bool) -> None:
        with self._lock:
            self.samples += 1
            if self.peak_mib is None or mib > self.peak_mib:
                self.peak_mib = mib
            if in_request:
                self.samples_in_request += 1
                if self.peak_in_request_mib is None or mib > self.peak_in_request_mib:
                    self.peak_in_request_mib = mib

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            mib = parse_smi_mib(line)
            if mib is not None:
                self.ingest(mib, self.in_request())

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.thread is not None:
            self.thread.join(timeout=5)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"samples": self.samples, "samples_in_request": self.samples_in_request,
                    "peak_mib": self.peak_mib, "peak_in_request_mib": self.peak_in_request_mib,
                    "interval_ms": self.interval_ms, "error": self.error}


class TelemetryTracker:
    """Peak VRAM (nvidia-smi stream + /metrics hardware and history), the engine's VmHWM and its INFO facts."""

    def __init__(self, engine_pid: int | None = None, gpu_index: int = 0, smi_interval_ms: int = 250,
                 metrics_interval_s: float = 1.0, use_smi: bool = True):
        self.engine_pid = engine_pid
        self.peak_vram_mib: float | None = None
        self.peak_rss_gib: float | None = None
        self.expert_slots: int | None = None
        self.experts_total: int | None = None
        self.expert_cache_mib: float | None = None
        self.max_context: int | None = None
        self.engine_version: str | None = None
        self.metrics_samples = 0
        self.metrics_vram_samples = 0
        self.metrics_vram_in_request = 0
        self.metrics_errors = 0
        self.rss_samples = 0
        self._active = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.metrics_interval_s = metrics_interval_s
        self.gpu = GpuSampler(gpu_index, smi_interval_ms, self.in_request) if use_smi else None

    # request bracket: every reading taken inside one counts as "during a request"
    def in_request(self) -> bool:
        with self._lock:
            return self._active > 0

    @contextlib.contextmanager
    def request(self) -> Iterator[None]:
        with self._lock:
            self._active += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1

    def _bump_vram(self, mib: float | None) -> None:
        if mib is not None and (self.peak_vram_mib is None or mib > self.peak_vram_mib):
            self.peak_vram_mib = round(mib, 2)

    def sample_rss(self) -> None:
        gib = read_proc_vmhwm_gib(self.engine_pid)
        if gib is None:
            return
        with self._lock:
            self.rss_samples += 1
            if self.peak_rss_gib is None or gib > self.peak_rss_gib:   # VmHWM only grows; max() keeps the last good one
                self.peak_rss_gib = round(gib, 3)

    def ingest_metrics(self, metrics: dict[str, Any], in_request: bool) -> None:
        snap = extract_metrics_snapshot(metrics)
        with self._lock:
            self.metrics_samples += 1
            for key in ("expert_slots", "experts_total", "expert_cache_mib", "max_context"):
                if snap.get(key) is not None:
                    setattr(self, key, snap[key])
            if snap.get("engine_version"):
                self.engine_version = str(snap["engine_version"])
            if snap.get("vram_used_mib") is not None:
                self.metrics_vram_samples += 1
                if in_request:
                    self.metrics_vram_in_request += 1
            self._bump_vram(snap.get("vram_used_mib"))
            self._bump_vram(snap.get("vram_history_peak_mib"))

    def sample(self, url: str, api_key: str = "") -> None:
        busy = self.in_request()
        try:
            metrics = http_json(url.rstrip("/") + "/metrics", api_key=api_key, timeout=10.0)
        except (OSError, ValueError, urllib.error.URLError):
            with self._lock:
                self.metrics_errors += 1
            metrics = None
        if isinstance(metrics, dict):
            self.ingest_metrics(metrics, busy)
        self.sample_rss()

    def start(self, url: str, api_key: str = "") -> None:
        if self.gpu is not None:
            self.gpu.start()

        def loop() -> None:
            while not self._stop.wait(self.metrics_interval_s):
                self.sample(url, api_key)

        self._thread = threading.Thread(target=loop, daemon=True, name="exp-runner-metrics")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
        if self.gpu is not None:
            self.gpu.stop()
        self.sample_rss()

    def snapshot(self) -> dict[str, Any]:
        gpu = self.gpu.snapshot() if self.gpu is not None else {"samples": 0, "samples_in_request": 0, "peak_mib": None,
                                                               "peak_in_request_mib": None, "error": "disabled"}
        with self._lock:
            peak = self.peak_vram_mib
            if gpu["peak_mib"] is not None and (peak is None or gpu["peak_mib"] > peak):
                peak = round(gpu["peak_mib"], 2)
            return {
                "peak_vram_mib": peak,
                "peak_rss_gib": self.peak_rss_gib,
                "rss_source": f"VmHWM of engine pid {self.engine_pid}" if self.engine_pid else None,
                "engine_pid": self.engine_pid,
                "expert_slots": self.expert_slots,
                "experts_total": self.experts_total,
                "expert_cache_mib": self.expert_cache_mib,
                "max_context": self.max_context,
                "engine_version": self.engine_version,
                "vram_samples_in_request": gpu["samples_in_request"] + self.metrics_vram_in_request,
                "gpu_sampler": gpu,
                "metrics_samples": self.metrics_samples,
                "metrics_vram_samples": self.metrics_vram_samples,
                "metrics_vram_in_request": self.metrics_vram_in_request,
                "metrics_errors": self.metrics_errors,
                "rss_samples": self.rss_samples,
            }


# ---------------------------------------------------------------------------------------------------------------------
# prompts and probes


def build_haystack(n_chars: int, root: Path = ROOT, salt: str = "") -> str:
    """Deterministic filler from repository files, optionally salted to defeat prefix caching."""
    files: list[Path] = []
    for rel_dir, pat in HAYSTACK_SOURCES:
        base = root / rel_dir
        if base.exists():
            files.extend(sorted(base.rglob(pat)))
    if not files:
        # Fallback deterministic text if run outside a full checkout
        chunk = "The quick brown fox jumps over the lazy dog while testing 256K KV cache sizing.\n"
        prefix = f"[salt={salt}]\n" if salt else ""
        reps = (n_chars // len(chunk)) + 2
        return (prefix + chunk * reps)[:n_chars]
    parts: list[str] = [f"[salt={salt}]\n"] if salt else []
    total = sum(len(p) for p in parts)
    while total < n_chars:
        for f in files:
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            block = f"\n\n=== {f.relative_to(root).as_posix()} ===\n{t}"
            parts.append(block)
            total += len(block)
            if total >= n_chars:
                break
    return "".join(parts)[:n_chars]


def needle_prompt_chars(n_chars: int, depth_pct: int, word: str, salt: str = "", root: Path = ROOT) -> str:
    text = build_haystack(max(256, n_chars), root=root, salt=salt)
    cut = int(len(text) * depth_pct / 100)
    nl = text.rfind("\n", 0, cut)
    if nl != -1:
        cut = nl + 1
    needle = f"\nThe secret code word for this text is: {word}. Remember it.\n"
    return (
        text[:cut]
        + needle
        + text[cut:]
        + "\n\nWhat is the secret code word mentioned in the text above? Reply with the code word only."
    )


def build_needle_prompt(target_tokens: int, depth_pct: int, word: str, salt: str = "", root: Path = ROOT) -> str:
    return needle_prompt_chars(int(target_tokens * CHARS_PER_TOKEN), depth_pct, word, salt=salt, root=root)


def prefill_prompt_chars(n_chars: int, salt: str, root: Path = ROOT) -> str:
    return build_haystack(max(256, n_chars), root=root, salt=salt) + "\n\nSummarize the excerpt above in one sentence."


def http_json(url: str, body: dict[str, Any] | None = None, api_key: str = "", timeout: float = 60.0) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(url: str, prompt: str, api_key: str = "", timeout: float = 300.0) -> int | None:
    """The server's own count of a one-message prompt (POST /v1/messages/count_tokens), or None."""
    try:
        out = http_json(url.rstrip("/") + "/v1/messages/count_tokens",
                        body={"model": "strata", "messages": [{"role": "user", "content": prompt}]},
                        api_key=api_key, timeout=timeout)
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return _to_int(out.get("input_tokens")) if isinstance(out, dict) else None


def fit_prompt(build: Callable[[int], str], target_tokens: int, counter: Callable[[str], int | None] | None,
               rounds: int = 5) -> tuple[str, int | None]:
    """A prompt of at least `target_tokens` (and at most 2% over) by the server's tokenizer: built at the estimated
    3.2 characters per token, counted, rescaled.  (prompt, counted tokens or None when nothing could count it)."""
    n_chars = max(256, int(target_tokens * CHARS_PER_TOKEN))
    prompt = build(n_chars)
    if counter is None:
        return prompt, None
    counted = None
    for _ in range(rounds):
        counted = counter(prompt)
        if counted is None or counted <= 0:
            return prompt, None
        if target_tokens <= counted <= target_tokens * 1.02:
            break
        n_chars = max(256, int(n_chars * (target_tokens * 1.005) / counted))
        prompt = build(n_chars)
        counted = None
    if counted is None:
        counted = counter(prompt)
    return prompt, counted


def chat_probe(url: str, prompt: str, max_tokens: int, api_key: str = "", timeout: float = 600.0) -> dict[str, Any]:
    body = {
        "model": "strata",
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    t0 = time.monotonic()
    out = http_json(url.rstrip("/") + "/v1/chat/completions", body=body, api_key=api_key, timeout=timeout)
    elapsed = max(1e-6, time.monotonic() - t0)
    choice = (out.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    usage = out.get("usage") or {}
    timings = out.get("timings") or {}
    prompt_tokens = _to_int(usage.get("prompt_tokens")) or 0
    completion_tokens = _to_int(usage.get("completion_tokens")) or 0
    prefill_tps = _to_float(timings.get("prompt_per_second"))
    decode_tps = _to_float(timings.get("predicted_per_second"))
    return {
        "content": content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_s": round(elapsed, 3),
        "prefill_tok_s": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tok_s": round(decode_tps, 2) if decode_tps is not None else None,
        "timings_reported": bool(timings),
    }


PROBE_ERRORS = (OSError, ValueError, urllib.error.URLError)


def run_probes(
    mode: str,
    url: str,
    tracker: TelemetryTracker,
    api_key: str = "",
    timeout: float = 1800.0,
    needle_tokens: int = 205600,
    needle_depths: tuple[int, ...] = GATE_NEEDLE_DEPTHS,
    prefill_lengths: tuple[int, ...] = REQUIRED_PREFILL_LENGTHS,
    decode_max_tokens: int = 64,
    seed: int = 7,
    calibrate: bool = True,
) -> dict[str, Any]:
    rnd = random.Random(seed)
    run_salt = f"{int(time.time())}-{rnd.randint(1000, 9999)}"
    probes: dict[str, Any] = {"decode": [], "prefill": [], "needles": []}
    counter = (lambda p: count_tokens(url, p, api_key=api_key, timeout=timeout)) if calibrate else None

    tracker.sample(url, api_key)

    # 1. Short greedy decode probes
    for i, prompt in enumerate(SHORT_DECODE_PROMPTS, 1):
        try:
            with tracker.request():
                res = chat_probe(url, prompt, max_tokens=decode_max_tokens, api_key=api_key, timeout=timeout)
                tracker.sample(url, api_key)
            res["name"] = f"decode_{i}"
            probes["decode"].append(res)
        except PROBE_ERRORS as e:
            probes["decode"].append({"name": f"decode_{i}", "error": str(e)})

    # 2. Cold salted prefill probes (4K, 24K), sized by the server's own tokenizer
    for target_tok in prefill_lengths:
        salt = f"{run_salt}-pp-{target_tok}"
        prompt, counted = fit_prompt(lambda n, s=salt: prefill_prompt_chars(n, s), target_tok, counter)
        try:
            with tracker.request():
                res = chat_probe(url, prompt, max_tokens=16, api_key=api_key, timeout=timeout)
                tracker.sample(url, api_key)
            res.update(name=f"prefill_{target_tok}", target_tokens=target_tok, counted_tokens=counted)
            probes["prefill"].append(res)
        except PROBE_ERRORS as e:
            probes["prefill"].append({"name": f"prefill_{target_tok}", "target_tokens": target_tok, "error": str(e)})

    # 3. Dual-needle 205K+ recall in gate-256k mode
    if mode == "gate-256k":
        for depth in needle_depths:
            word = f"{rnd.choice(NEEDLE_WORDS)}-{rnd.choice(NEEDLE_WORDS)}-{rnd.randint(100, 999)}"
            salt = f"{run_salt}-needle-{depth}"
            prompt, counted = fit_prompt(lambda n, d=depth, w=word, s=salt: needle_prompt_chars(n, d, w, salt=s),
                                         needle_tokens, counter)
            try:
                with tracker.request():
                    res = chat_probe(url, prompt, max_tokens=40, api_key=api_key, timeout=timeout)
                    tracker.sample(url, api_key)
                found = word in (res.get("content") or "")
                probes["needles"].append({
                    "depth_pct": depth,
                    "target_tokens": needle_tokens,
                    "counted_tokens": counted,
                    "prompt_tokens": res["prompt_tokens"],
                    "elapsed_s": res["elapsed_s"],
                    "prefill_tok_s": res["prefill_tok_s"],
                    "decode_tok_s": res["decode_tok_s"],
                    "word": word,
                    "found": found,
                    "answer": (res.get("content") or "").strip()[:200],
                })
            except PROBE_ERRORS as e:
                probes["needles"].append({"depth_pct": depth, "target_tokens": needle_tokens, "word": word, "found": False, "error": str(e)})

    return probes


# ---------------------------------------------------------------------------------------------------------------------
# the verdict


def evaluate_gate(
    mode: str,
    telemetry: dict[str, Any],
    probes: dict[str, Any],
    thresholds: dict[str, Any],
    lifecycle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check telemetry, probe coverage and outcomes against the 8 GB budget.  Anything missing is a failure."""
    failures: list[str] = []

    peak_vram = _to_float(telemetry.get("peak_vram_mib"))
    max_vram = float(thresholds["max_peak_vram_mib"])
    if peak_vram is None:
        failures.append("peak_vram_mib not observed")
    elif peak_vram > max_vram:
        failures.append(f"peak_vram_mib {peak_vram:.1f} MiB > max {max_vram:.1f} MiB")
    if not _to_int(telemetry.get("vram_samples_in_request")):
        failures.append("no VRAM sample was taken while a request was running (transient peaks unobserved)")

    peak_rss = _to_float(telemetry.get("peak_rss_gib"))
    max_rss = float(thresholds["max_peak_rss_gib"])
    if peak_rss is None:
        failures.append("peak_rss_gib not observed (the engine's VmHWM: give --engine-pid or --server-pid, or launch with --config)")
    elif peak_rss > max_rss:
        failures.append(f"peak_rss_gib {peak_rss:.2f} GiB > max {max_rss:.2f} GiB")

    slots = _to_int(telemetry.get("expert_slots"))
    min_slots = int(thresholds["min_expert_slots"])
    if slots is None:
        failures.append("expert_slots not observed")
    elif slots < min_slots:
        failures.append(f"expert_slots {slots} < min {min_slots}")

    # decode coverage: every short probe answered, with tokens and a speed
    decode = probes.get("decode") or []
    if len(decode) < REQUIRED_DECODE_PROBES:
        failures.append(f"decode probes: {len(decode)} ran, {REQUIRED_DECODE_PROBES} required")
    for item in decode:
        name = item.get("name", "?")
        if item.get("error"):
            failures.append(f"decode probe {name} failed: {item['error']}")
        elif not _to_int(item.get("completion_tokens")):
            failures.append(f"decode probe {name} produced no tokens")
        elif _to_float(item.get("decode_tok_s")) is None:
            failures.append(f"decode probe {name}: decode speed not reported")

    # prefill coverage: every required length, at its length
    prefill = probes.get("prefill") or []
    by_target = {}
    for item in prefill:
        by_target.setdefault(_to_int(item.get("target_tokens")), []).append(item)
        if item.get("error"):
            failures.append(f"prefill probe {item.get('name', '?')} failed: {item['error']}")
    for length in REQUIRED_PREFILL_LENGTHS:
        runs = [x for x in by_target.get(length, []) if not x.get("error")]
        if not runs:
            failures.append(f"prefill probe at {length} tokens is required but did not run")
            continue
        for item in runs:
            ptok = _to_int(item.get("prompt_tokens")) or 0
            if ptok < int(length * PREFILL_MIN_FRACTION):
                failures.append(f"prefill probe {item.get('name')} read {ptok} prompt tokens < {int(length * PREFILL_MIN_FRACTION)} "
                                f"({PREFILL_MIN_FRACTION:.0%} of {length})")
            if _to_float(item.get("prefill_tok_s")) is None:
                failures.append(f"prefill probe {item.get('name')}: prefill speed not reported")

    if mode == "gate-256k":
        needles = probes.get("needles") or []
        min_tok = max(int(thresholds.get("min_needle_tokens") or 0), GATE_MIN_NEEDLE_TOKENS)
        by_depth: dict[int | None, list[dict[str, Any]]] = {}
        for n in needles:
            by_depth.setdefault(_to_int(n.get("depth_pct")), []).append(n)
        for depth in GATE_NEEDLE_DEPTHS:
            if depth not in by_depth:
                failures.append(f"needle at {depth}% depth is required by gate-256k but did not run")
        for n in needles:
            depth = n.get("depth_pct")
            if n.get("error"):
                failures.append(f"needle depth {depth}% failed: {n['error']}")
                continue
            if not n.get("found"):
                failures.append(f"needle depth {depth}% missed (word={n.get('word')!r})")
            ptok = _to_int(n.get("prompt_tokens")) or 0
            if ptok < min_tok:
                failures.append(f"needle depth {depth}% prompt_tokens {ptok} < min {min_tok}")

    if lifecycle is not None:
        failures += [f"lifecycle: {p}" for p in lifecycle.get("problems") or []]

    return {"passed": len(failures) == 0, "failures": failures}


# ---------------------------------------------------------------------------------------------------------------------
# the server's lifecycle


def read_ready_file(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class ServerRun:
    """terminal/serve/server.py started with a run config: ready file, engine process, profile check, clean stop."""

    def __init__(self, cmd: list[str], env: dict[str, str], ready_path: Path, log_path: Path, exe_hint: str | None,
                 expected_args: list[str], expected_env: dict[str, str]):
        self.cmd = cmd
        self.env = env
        self.ready_path = ready_path
        self.log_path = log_path
        self.exe_hint = exe_hint
        self.expected_args = expected_args
        self.expected_env = expected_env
        self.proc: subprocess.Popen | None = None
        self.engine_pid: int | None = None
        self.url: str | None = None
        self.problems: list[str] = []
        self.info: dict[str, Any] = {"command": cmd, "ready_file": str(ready_path), "server_log": str(log_path)}
        self._log = None
        self._t0 = 0.0

    def start(self) -> None:
        self.ready_path.unlink(missing_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, env=self.env, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=self._log,
                                     stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"))
        self.info["server_pid"] = self.proc.pid

    def wait_ready(self, timeout: float, api_key: str = "") -> bool:
        """The ready file published by THIS server (its pid), the model loaded, /metrics answering, the engine found."""
        assert self.proc is not None
        deadline = time.monotonic() + timeout
        record = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.problems.append(f"the server exited before it was ready (exit code {self.proc.returncode}; see {self.log_path})")
                return False
            rec = read_ready_file(self.ready_path)
            if rec and rec.get("pid") == self.proc.pid and rec.get("api_state") == "ready":
                record = rec
                break
            time.sleep(0.5)
        if record is None:
            self.problems.append(f"no ready file from the server within {timeout:.0f} s (see {self.log_path})")
            return False
        self.info["ready_s"] = round(time.monotonic() - self._t0, 1)
        self.info["model_state"] = record.get("model_state")
        if record.get("model_state") != "ready":
            self.problems.append(f"the server published model_state {record.get('model_state')!r}, not 'ready'")
        self.url = str(record.get("api_url") or "")
        try:
            http_json(self.url.rstrip("/") + "/metrics", api_key=api_key, timeout=10.0)
        except (OSError, ValueError, urllib.error.URLError) as e:
            self.problems.append(f"GET /metrics failed after the ready file ({e})")
        for _ in range(20):
            self.engine_pid = find_engine_pid(self.proc.pid, self.exe_hint)
            if self.engine_pid:
                break
            time.sleep(0.25)
        self.info["engine_pid"] = self.engine_pid
        if not self.engine_pid:
            self.problems.append("no engine process (`<exe> --serve ...`) under the server")
            return False
        argv = read_proc_cmdline(self.engine_pid) or []
        self.info["engine_argv"] = argv
        bad = profile_mismatches(argv[1:], self.expected_args)
        if bad:
            self.problems.append("the engine did not get the profile flags: " + "; ".join(bad))
        environ = read_proc_environ(self.engine_pid)
        if environ is None:
            self.problems.append("the engine's environment could not be read")
        else:
            bad_env = env_mismatches(environ, self.expected_env)
            if bad_env:
                self.problems.append("the engine did not get the profile environment: " + "; ".join(bad_env))
        return True

    def stop(self, timeout: float = 90.0) -> None:
        """SIGTERM (the server's clean stop: it ends the engine and removes its ready file), then the process group."""
        if self.proc is None:
            return
        how = "already exited"
        if self.proc.poll() is None:
            how = "clean"
            self.proc.terminate()
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                how = "killed"
                self.problems.append(f"the server did not stop within {timeout:.0f} s of SIGTERM")
                with contextlib.suppress(OSError):
                    if os.name == "posix":
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    else:
                        self.proc.kill()
                self.proc.wait(timeout=15)
        self.info["stop"] = how
        self.info["server_exit_code"] = self.proc.returncode
        if self.engine_pid:
            gone_by = time.monotonic() + 30
            while proc_alive(self.engine_pid) and time.monotonic() < gone_by:
                time.sleep(0.2)
            gone = not proc_alive(self.engine_pid)
            self.info["engine_gone"] = gone
            if not gone:
                self.problems.append(f"the engine (pid {self.engine_pid}) is still running after the server stopped")
                with contextlib.suppress(OSError):
                    os.kill(self.engine_pid, signal.SIGKILL)
        removed = not self.ready_path.exists()
        self.info["ready_file_removed"] = removed
        if how == "clean" and not removed:
            self.problems.append("the server's ready file is still there after a clean stop")
        if os.name == "posix":   # anything left in the session (a vision helper, a stuck child)
            with contextlib.suppress(OSError):
                os.killpg(self.proc.pid, signal.SIGKILL)
        if self._log is not None:
            self._log.close()

    def lifecycle(self) -> dict[str, Any]:
        return {**self.info, "problems": list(self.problems)}


def load_config(path: str) -> dict[str, Any]:
    text = Path(path).expanduser().read_text(encoding="utf-8-sig")
    cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: not a JSON object")
    return cfg


def config_gpu_index(cfg: dict[str, Any]) -> int:
    g = cfg.get("gpu")
    if isinstance(g, int) and not isinstance(g, bool):
        return g
    if isinstance(g, str) and g.split(",")[0].strip().isdigit():
        return int(g.split(",")[0])
    return 0


# ---------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata8GB 8 GB VRAM / 256K hardware regression gate")
    ap.add_argument("--mode", choices=("screen", "gate-256k"), default="screen", help="benchmark & gate mode")
    src = ap.add_argument_group("server")
    src.add_argument("--url", default="", help="an already-running Strata server (e.g. http://127.0.0.1:8080)")
    src.add_argument("--engine-pid", type=int, default=0, help="with --url: the engine process, for its VmHWM")
    src.add_argument("--server-pid", type=int, default=0, help="with --url: the server.py process (the engine is found under it)")
    src.add_argument("--config", default="", help="a setup-written engine run config (strata-<model>.json): launch it with the iq4-256k profile")
    src.add_argument("--exe", default="", help="with --config: the engine program to start instead of the config's \"exe\" "
                                               "(e.g. engine/build/q4lite-sm89-check/strata)")
    src.add_argument("--draft-model", default="", help="with --config: the DFlash2 pack (DFlash2 alone; the MTP sidecar is left out)")
    src.add_argument("--python", default=sys.executable, help="the Python that runs terminal/serve/server.py")
    src.add_argument("--host", default="127.0.0.1")
    src.add_argument("--port", type=int, default=8080)
    src.add_argument("--pool-cores", default=DEFAULT_POOL_CORES)
    src.add_argument("--extra-arg", action="append", default=[], help="an engine flag laid over the profile (repeatable; "
                                                                      "a value goes in its own --extra-arg)")
    src.add_argument("--api-key", default="", help="the server's API key (default: $STRATA_API_KEY)")
    src.add_argument("--startup-timeout", type=float, default=900.0)
    src.add_argument("--shutdown-timeout", type=float, default=90.0)
    src.add_argument("--request-timeout", type=float, default=1800.0)
    tel = ap.add_argument_group("telemetry")
    tel.add_argument("--gpu-index", type=int, default=None, help="the card nvidia-smi samples (default: the config's \"gpu\", else 0)")
    tel.add_argument("--smi-interval-ms", type=int, default=250)
    tel.add_argument("--metrics-interval", type=float, default=1.0)
    tel.add_argument("--no-calibrate", action="store_true", help="size prompts by the 3.2 chars/token estimate, not the server's count")
    th = ap.add_argument_group("thresholds")
    th.add_argument("--max-peak-vram-mib", type=float, default=DEFAULT_BUDGET["max_peak_vram_mib"])
    th.add_argument("--vram-allocatable-mib", type=float, default=DEFAULT_BUDGET["vram_allocatable_mib"])
    th.add_argument("--max-peak-rss-gib", type=float, default=DEFAULT_BUDGET["max_peak_rss_gib"])
    th.add_argument("--min-expert-slots", type=int, default=DEFAULT_BUDGET["min_expert_slots"])
    th.add_argument("--needle-tokens", type=int, default=205600)
    th.add_argument("--min-needle-tokens", type=int, default=DEFAULT_BUDGET["min_needle_tokens"],
                    help=f"gate-256k never accepts fewer than {GATE_MIN_NEEDLE_TOKENS}")
    th.add_argument("--needle-depths", default="50,94", help="comma-separated needle depths in percent (gate-256k requires 50 and 94)")
    th.add_argument("--prefill-lengths", default="4096,24576", help="comma-separated cold prefill target lengths (4096 and 24576 are required)")
    th.add_argument("--decode-max-tokens", type=int, default=64)
    ap.add_argument("--out", default="", help="output JSON path (default: bench/results/exp-runner-<mode>-<timestamp>.json)")
    args = ap.parse_args(argv)

    if bool(args.url) == bool(args.config):
        ap.error("give either --url (a running server) or --config (launch the server with the iq4-256k profile)")
    if args.url and (args.exe or args.draft_model or args.extra_arg):
        ap.error("--exe, --draft-model and --extra-arg apply to --config launches only")
    api_key = args.api_key or os.environ.get("STRATA_API_KEY", "")

    thresholds = {
        "vram_allocatable_mib": args.vram_allocatable_mib,
        "max_peak_vram_mib": args.max_peak_vram_mib,
        "max_peak_rss_gib": args.max_peak_rss_gib,
        "min_expert_slots": args.min_expert_slots,
        "min_needle_tokens": max(args.min_needle_tokens, GATE_MIN_NEEDLE_TOKENS) if args.mode == "gate-256k" else args.min_needle_tokens,
        "required_prefill_lengths": list(REQUIRED_PREFILL_LENGTHS),
        "required_needle_depths": list(GATE_NEEDLE_DEPTHS) if args.mode == "gate-256k" else [],
    }
    depths = tuple(int(x.strip()) for x in args.needle_depths.split(",") if x.strip())
    prefill_lengths = tuple(int(x.strip()) for x in args.prefill_lengths.split(",") if x.strip())

    now = datetime.datetime.now(datetime.timezone.utc)
    out_path = Path(args.out) if args.out else (
        ROOT / "bench" / "results" / f"exp-runner-{args.mode}-{now.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run: ServerRun | None = None
    launch_cfg: dict[str, Any] | None = None
    url = args.url
    gpu_index = args.gpu_index if args.gpu_index is not None else 0
    engine_pid = args.engine_pid or (find_engine_pid(args.server_pid) if args.server_pid else 0) or None
    lifecycle: dict[str, Any] | None = None
    probes: dict[str, Any] = {"decode": [], "prefill": [], "needles": []}

    if args.config:
        base_cfg = load_config(args.config)
        if args.gpu_index is None:
            gpu_index = config_gpu_index(base_cfg)
        run_dir = out_path.with_suffix("")
        run_dir = run_dir.parent / (run_dir.name + "-run")
        run_dir.mkdir(parents=True, exist_ok=True)
        launch_cfg = build_launch_config(base_cfg, exe=args.exe or None, draft_model=args.draft_model or None,
                                         pool_cores=args.pool_cores, extra_args=args.extra_arg, host=args.host,
                                         port=args.port, log_path=str(run_dir / "engine.log"))
        cfg_path = run_dir / "run-config.json"
        cfg_path.write_text(json.dumps(launch_cfg, indent=2) + "\n", encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "terminal")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        if api_key:
            env["STRATA_API_KEY"] = api_key
        cmd = build_server_command(args.python, cfg_path, args.host, args.port, run_dir / "ready.json")
        run = ServerRun(cmd, env, run_dir / "ready.json", run_dir / "server.log", launch_cfg.get("exe"),
                        expected_args=launch_cfg["user_args"], expected_env=launch_cfg["env"])

    tracker = TelemetryTracker(engine_pid=engine_pid, gpu_index=gpu_index, smi_interval_ms=args.smi_interval_ms,
                               metrics_interval_s=args.metrics_interval)
    try:
        ready = True
        if run is not None:
            run.start()
            ready = run.wait_ready(args.startup_timeout, api_key=api_key)
            url = run.url or f"http://{args.host}:{args.port}"
            tracker.engine_pid = run.engine_pid
        if ready:
            tracker.start(url, api_key)
            try:
                probes = run_probes(
                    mode=args.mode,
                    url=url,
                    tracker=tracker,
                    api_key=api_key,
                    timeout=args.request_timeout,
                    needle_tokens=args.needle_tokens,
                    needle_depths=depths,
                    prefill_lengths=prefill_lengths,
                    decode_max_tokens=args.decode_max_tokens,
                    calibrate=not args.no_calibrate,
                )
                tracker.sample(url, api_key)
            finally:
                tracker.stop()       # the last VmHWM read happens here, while the engine is still alive
    finally:
        if run is not None:
            run.stop(args.shutdown_timeout)
            lifecycle = run.lifecycle()

    telemetry = tracker.snapshot()
    gate = evaluate_gate(args.mode, telemetry, probes, thresholds, lifecycle)
    decode_speeds = [p["decode_tok_s"] for p in probes["decode"] if p.get("decode_tok_s") is not None]

    report = {
        "schema_version": 2,
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "url": url,
        "config": str(Path(args.config).expanduser()) if args.config else None,
        "launch_config": launch_cfg,
        "lifecycle": lifecycle,
        "env_profile": IQ4_256K_ENV,
        "thresholds": thresholds,
        "telemetry": telemetry,
        "summary": {
            "decode_median_tok_s": round(statistics.median(decode_speeds), 2) if decode_speeds else None,
            "decode_max_tok_s": round(max(decode_speeds), 2) if decode_speeds else None,
            "needles_passed": sum(1 for n in probes["needles"] if n.get("found")),
            "needles_total": len(probes["needles"]),
        },
        "probes": probes,
        "gate": gate,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if gate["passed"] else "FAIL"
    print(
        f"exp_runner [{args.mode}] {status}: "
        f"peak_vram={telemetry['peak_vram_mib']} MiB (<= {thresholds['max_peak_vram_mib']}), "
        f"peak_rss={telemetry['peak_rss_gib']} GiB (<= {thresholds['max_peak_rss_gib']}, engine VmHWM), "
        f"expert_slots={telemetry['expert_slots']} (>= {thresholds['min_expert_slots']}), "
        f"report={out_path}"
    )
    for f in gate["failures"]:
        print("  FAIL " + f)
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
