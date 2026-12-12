#!/usr/bin/env python3
"""8 GB VRAM / 256K context hardware regression gate for Strata8GB (iq4-256k profile).

    python tools/exp_runner.py --mode screen --url http://127.0.0.1:8080
    python tools/exp_runner.py --mode gate-256k --binary engine/build/q4lite-sm89-check/strata \\
        --model packs/qwen4-35b-a3b-ud-iq4_xs --draft-model RadixArk/Qwen4-35B-A3B-Dflash2

Modes:
  screen      Fast screening panel: short greedy decode probes + cold salted 4K & 24K prefill probes
              + VRAM / RSS / expert_slots budget verification.
  gate-256k   Full 8 GB 256K regression gate: short decode + cold 4K & 24K prefill + 205K+ dual-needle
              retrieval (50% and 94% depths, reusing terminal/tools/needle_bench.py patterns)
              + VRAM / RSS / expert_slots / needle-recall budget verification.

Standard library only. Exits 0 when all budget and recall thresholds pass, 1 on any regression.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Documented iq4-256k launch profile (docs/QWEN4_8GB.md:L107-L130)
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

# Committed 8 GB sm_89 budget thresholds (docs/QWEN4_8GB.md:L26-L36)
DEFAULT_BUDGET: dict[str, Any] = {
    "vram_allocatable_mib": 7807.0,
    "max_peak_vram_mib": 7743.0,  # 64 MiB reserve under 7,807 MiB allocatable
    "max_peak_rss_gib": 24.0,
    "min_expert_slots": 2000,
    "min_needle_tokens": 200000,  # 205K+ target
}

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

_KV_TOKEN_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def parse_kv_line(line: str, prefix: str) -> dict[str, str] | None:
    """Parse an engine `INFO ...` or `VRAM ...` telemetry line (engine/src/program/generate.cpp)."""
    s = line.strip()
    if not s.startswith(prefix + " "):
        return None
    fields: dict[str, str] = {}
    for m in _KV_TOKEN_RE.finditer(s[len(prefix) + 1:]):
        fields[m.group(1)] = m.group(2)
    return fields or None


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
                return kib / (1024.0 * 1024.0)
    return None


def read_proc_vmhwm_gib(pid: int | None) -> float | None:
    if not pid or pid <= 0:
        return None
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return parse_proc_vmhwm_gib(text)


def query_nvidia_smi_vram_mib() -> float | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None
        vals = [float(x.strip()) for x in out.stdout.splitlines() if x.strip()]
        return max(vals) if vals else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def extract_metrics_snapshot(metrics: dict[str, Any]) -> dict[str, Any]:
    """Extract expert_slots, VRAM (MiB), and RAM (GiB) from `/metrics` (terminal/strata_cli/overview.py)."""
    engine = metrics.get("engine") or {}
    hw = metrics.get("hw") or {}
    # hw.gpu_mem_used and hw.ram_used are reported in bytes by the Strata server
    gpu_used_b = _to_float(hw.get("gpu_mem_used"))
    gpu_total_b = _to_float(hw.get("gpu_mem_total"))
    ram_used_b = _to_float(hw.get("ram_used"))
    return {
        "expert_slots": _to_int(engine.get("expert_slots")),
        "experts_total": _to_int(engine.get("experts")),
        "expert_cache_mib": _to_float(engine.get("expert_cache_mib")),
        "max_context": _to_int(engine.get("max_context")),
        "engine_version": engine.get("engine_version") or engine.get("engine"),
        "vram_used_mib": (gpu_used_b / (1024.0 * 1024.0)) if gpu_used_b is not None else None,
        "vram_total_mib": (gpu_total_b / (1024.0 * 1024.0)) if gpu_total_b is not None else None,
        "ram_used_gib": (ram_used_b / (1024.0 * 1024.0 * 1024.0)) if ram_used_b is not None else None,
    }


def build_launch_command(
    binary: str,
    model: str,
    draft_model: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    pool_cores: str = DEFAULT_POOL_CORES,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the documented iq4-256k launch command for the Strata engine."""
    cmd = [binary, "serve", "--model", model, "--host", host, "--port", str(port)]
    flags = list(IQ4_256K_FLAGS)
    if pool_cores != DEFAULT_POOL_CORES:
        idx = flags.index("--pool-cores")
        flags[idx + 1] = pool_cores
    cmd.extend(flags)
    if draft_model:
        cmd.extend(["--draft-model", draft_model])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_launch_env(base_env: dict[str, str] | None = None, overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.update(IQ4_256K_ENV)
    if overrides:
        env.update(overrides)
    return env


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


def build_needle_prompt(
    target_tokens: int,
    depth_pct: int,
    word: str,
    salt: str = "",
    root: Path = ROOT,
) -> str:
    n_chars = max(256, int(target_tokens * CHARS_PER_TOKEN))
    text = build_haystack(n_chars, root=root, salt=salt)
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


def chat_probe(
    url: str,
    prompt: str,
    max_tokens: int,
    api_key: str = "",
    timeout: float = 600.0,
) -> dict[str, Any]:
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
    if decode_tps is None and completion_tokens > 0:
        decode_tps = completion_tokens / elapsed
    return {
        "content": content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_s": round(elapsed, 3),
        "prefill_tok_s": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tok_s": round(decode_tps, 2) if decode_tps is not None else None,
    }


class TelemetryTracker:
    """Aggregates telemetry from /metrics, engine INFO/VRAM stdout lines, /proc/<pid>/status, and nvidia-smi."""

    def __init__(self, pid: int | None = None):
        self.pid = pid
        self.peak_vram_mib: float | None = None
        self.peak_rss_gib: float | None = None
        self.expert_slots: int | None = None
        self.experts_total: int | None = None
        self.expert_cache_mib: float | None = None
        self.max_context: int | None = None
        self.engine_version: str | None = None
        self.info_fields: dict[str, str] = {}
        self.vram_fields: dict[str, str] = {}
        self._lock = threading.Lock()

    def _bump_vram(self, mib: float | None) -> None:
        if mib is not None and (self.peak_vram_mib is None or mib > self.peak_vram_mib):
            self.peak_vram_mib = round(mib, 2)

    def _bump_rss(self, gib: float | None) -> None:
        if gib is not None and (self.peak_rss_gib is None or gib > self.peak_rss_gib):
            self.peak_rss_gib = round(gib, 3)

    def ingest_log_line(self, line: str) -> None:
        info = parse_kv_line(line, "INFO")
        if info:
            with self._lock:
                self.info_fields = info
                slots = _to_int(info.get("expert_slots"))
                if slots is not None:
                    self.expert_slots = slots
                experts = _to_int(info.get("experts"))
                if experts is not None:
                    self.experts_total = experts
                cache_mib = _to_float(info.get("expert_cache_mib"))
                if cache_mib is not None:
                    self.expert_cache_mib = cache_mib
                ctx = _to_int(info.get("context"))
                if ctx is not None:
                    self.max_context = ctx
                if info.get("engine"):
                    self.engine_version = info["engine"]
            return
        vram = parse_kv_line(line, "VRAM")
        if vram:
            with self._lock:
                self.vram_fields = vram
                slots = _to_int(vram.get("expert_slots"))
                if slots is not None:
                    self.expert_slots = slots
                cache_mib = _to_float(vram.get("expert_cache_mib"))
                if cache_mib is not None:
                    self.expert_cache_mib = cache_mib

    def sample(self, url: str, api_key: str = "") -> None:
        try:
            metrics = http_json(url.rstrip("/") + "/metrics", api_key=api_key, timeout=10.0)
            snap = extract_metrics_snapshot(metrics)
        except (OSError, ValueError, urllib.error.URLError):
            snap = {}
        smi_vram = query_nvidia_smi_vram_mib()
        proc_rss = read_proc_vmhwm_gib(self.pid)
        with self._lock:
            if snap.get("expert_slots") is not None:
                self.expert_slots = snap["expert_slots"]
            if snap.get("experts_total") is not None:
                self.experts_total = snap["experts_total"]
            if snap.get("expert_cache_mib") is not None:
                self.expert_cache_mib = snap["expert_cache_mib"]
            if snap.get("max_context") is not None:
                self.max_context = snap["max_context"]
            if snap.get("engine_version") and not self.engine_version:
                self.engine_version = str(snap["engine_version"])
            self._bump_vram(snap.get("vram_used_mib"))
            self._bump_vram(smi_vram)
            self._bump_rss(proc_rss)
            if proc_rss is None:
                self._bump_rss(snap.get("ram_used_gib"))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "peak_vram_mib": self.peak_vram_mib,
                "peak_rss_gib": self.peak_rss_gib,
                "expert_slots": self.expert_slots,
                "experts_total": self.experts_total,
                "expert_cache_mib": self.expert_cache_mib,
                "max_context": self.max_context,
                "engine_version": self.engine_version,
                "info_fields": dict(self.info_fields),
                "vram_fields": dict(self.vram_fields),
            }


def evaluate_gate(
    mode: str,
    telemetry: dict[str, Any],
    probes: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Check collected telemetry and probe outcomes against the 8 GB budget thresholds."""
    failures: list[str] = []

    peak_vram = _to_float(telemetry.get("peak_vram_mib"))
    max_vram = float(thresholds["max_peak_vram_mib"])
    if peak_vram is None:
        failures.append("peak_vram_mib not observed")
    elif peak_vram > max_vram:
        failures.append(f"peak_vram_mib {peak_vram:.1f} MiB > max {max_vram:.1f} MiB")

    peak_rss = _to_float(telemetry.get("peak_rss_gib"))
    max_rss = float(thresholds["max_peak_rss_gib"])
    if peak_rss is None:
        failures.append("peak_rss_gib not observed")
    elif peak_rss > max_rss:
        failures.append(f"peak_rss_gib {peak_rss:.2f} GiB > max {max_rss:.2f} GiB")

    slots = _to_int(telemetry.get("expert_slots"))
    min_slots = int(thresholds["min_expert_slots"])
    if slots is None:
        failures.append("expert_slots not observed")
    elif slots < min_slots:
        failures.append(f"expert_slots {slots} < min {min_slots}")

    for group in ("decode", "prefill"):
        for item in probes.get(group, []):
            if item.get("error"):
                failures.append(f"{group} probe {item.get('name', '?')} failed: {item['error']}")

    if mode == "gate-256k":
        needles = probes.get("needles") or []
        if not needles:
            failures.append("gate-256k requires dual-needle probes, but none ran")
        min_tok = int(thresholds.get("min_needle_tokens", DEFAULT_BUDGET["min_needle_tokens"]))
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

    return {"passed": len(failures) == 0, "failures": failures}


def wait_for_server(url: str, timeout: float, api_key: str = "", proc: subprocess.Popen | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            http_json(url.rstrip("/") + "/metrics", api_key=api_key, timeout=5.0)
            return True
        except (OSError, ValueError, urllib.error.URLError):
            time.sleep(0.5)
    return False


def run_probes(
    mode: str,
    url: str,
    tracker: TelemetryTracker,
    api_key: str = "",
    timeout: float = 1800.0,
    needle_tokens: int = 205600,
    needle_depths: tuple[int, ...] = (50, 94),
    prefill_lengths: tuple[int, ...] = (4096, 24576),
    decode_max_tokens: int = 64,
    seed: int = 7,
) -> dict[str, Any]:
    rnd = random.Random(seed)
    run_salt = f"{int(time.time())}-{rnd.randint(1000, 9999)}"
    probes: dict[str, Any] = {"decode": [], "prefill": [], "needles": []}

    tracker.sample(url, api_key)

    # 1. Short greedy decode probes
    for i, prompt in enumerate(SHORT_DECODE_PROMPTS, 1):
        try:
            res = chat_probe(url, prompt, max_tokens=decode_max_tokens, api_key=api_key, timeout=timeout)
            res["name"] = f"decode_{i}"
            probes["decode"].append(res)
        except (OSError, ValueError, urllib.error.URLError) as e:
            probes["decode"].append({"name": f"decode_{i}", "error": str(e)})
        tracker.sample(url, api_key)

    # 2. Cold salted prefill probes (4K, 24K)
    for target_tok in prefill_lengths:
        salt = f"{run_salt}-pp-{target_tok}"
        text = build_haystack(int(target_tok * CHARS_PER_TOKEN), salt=salt)
        prompt = text + "\n\nSummarize the excerpt above in one sentence."
        try:
            res = chat_probe(url, prompt, max_tokens=16, api_key=api_key, timeout=timeout)
            res["name"] = f"prefill_{target_tok}"
            res["target_tokens"] = target_tok
            probes["prefill"].append(res)
        except (OSError, ValueError, urllib.error.URLError) as e:
            probes["prefill"].append({"name": f"prefill_{target_tok}", "target_tokens": target_tok, "error": str(e)})
        tracker.sample(url, api_key)

    # 3. Dual-needle 205K+ recall in gate-256k mode
    if mode == "gate-256k":
        for depth in needle_depths:
            word = f"{rnd.choice(NEEDLE_WORDS)}-{rnd.choice(NEEDLE_WORDS)}-{rnd.randint(100, 999)}"
            salt = f"{run_salt}-needle-{depth}"
            prompt = build_needle_prompt(needle_tokens, depth, word, salt=salt)
            try:
                res = chat_probe(url, prompt, max_tokens=40, api_key=api_key, timeout=timeout)
                found = word in (res.get("content") or "")
                probes["needles"].append({
                    "depth_pct": depth,
                    "target_tokens": needle_tokens,
                    "prompt_tokens": res["prompt_tokens"],
                    "elapsed_s": res["elapsed_s"],
                    "prefill_tok_s": res["prefill_tok_s"],
                    "decode_tok_s": res["decode_tok_s"],
                    "word": word,
                    "found": found,
                    "answer": (res.get("content") or "").strip()[:200],
                })
            except (OSError, ValueError, urllib.error.URLError) as e:
                probes["needles"].append({"depth_pct": depth, "target_tokens": needle_tokens, "word": word, "found": False, "error": str(e)})
            tracker.sample(url, api_key)

    return probes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strata8GB 8 GB VRAM / 256K hardware regression gate")
    ap.add_argument("--mode", choices=("screen", "gate-256k"), default="screen", help="benchmark & gate mode")
    ap.add_argument("--url", default="", help="connect to an already-running Strata server (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--pid", type=int, default=0, help="PID of an already-running Strata server for /proc/<pid>/status VmHWM")
    ap.add_argument("--binary", default="", help="path to strata engine binary to launch with iq4-256k settings")
    ap.add_argument("--model", default="", help="path to Qwen4 pack/model when launching --binary")
    ap.add_argument("--draft-model", default="", help="path to DFlash2 draft model when launching --binary")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--pool-cores", default=DEFAULT_POOL_CORES)
    ap.add_argument("--extra-arg", action="append", default=[], help="additional flag passed to strata serve (repeatable)")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--startup-timeout", type=float, default=300.0)
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--max-peak-vram-mib", type=float, default=DEFAULT_BUDGET["max_peak_vram_mib"])
    ap.add_argument("--vram-allocatable-mib", type=float, default=DEFAULT_BUDGET["vram_allocatable_mib"])
    ap.add_argument("--max-peak-rss-gib", type=float, default=DEFAULT_BUDGET["max_peak_rss_gib"])
    ap.add_argument("--min-expert-slots", type=int, default=DEFAULT_BUDGET["min_expert_slots"])
    ap.add_argument("--needle-tokens", type=int, default=205600)
    ap.add_argument("--min-needle-tokens", type=int, default=DEFAULT_BUDGET["min_needle_tokens"])
    ap.add_argument("--needle-depths", default="50,94", help="comma-separated needle depths in percent")
    ap.add_argument("--prefill-lengths", default="4096,24576", help="comma-separated cold prefill target lengths")
    ap.add_argument("--decode-max-tokens", type=int, default=64)
    ap.add_argument("--out", default="", help="output JSON path (default: bench/results/exp-runner-<mode>-<timestamp>.json)")
    args = ap.parse_args(argv)

    if not args.url and not (args.binary and args.model):
        ap.error("provide either --url (existing server) or both --binary and --model (launch iq4-256k)")

    thresholds = {
        "vram_allocatable_mib": args.vram_allocatable_mib,
        "max_peak_vram_mib": args.max_peak_vram_mib,
        "max_peak_rss_gib": args.max_peak_rss_gib,
        "min_expert_slots": args.min_expert_slots,
        "min_needle_tokens": args.min_needle_tokens,
    }
    depths = tuple(int(x.strip()) for x in args.needle_depths.split(",") if x.strip())
    prefill_lengths = tuple(int(x.strip()) for x in args.prefill_lengths.split(",") if x.strip())

    proc: subprocess.Popen | None = None
    launch_cmd: list[str] | None = None
    launch_env: dict[str, str] | None = None
    tracker = TelemetryTracker(pid=args.pid or None)
    url = args.url or f"http://{args.host}:{args.port}"

    try:
        if not args.url:
            launch_cmd = build_launch_command(
                binary=args.binary,
                model=args.model,
                draft_model=args.draft_model or None,
                host=args.host,
                port=args.port,
                pool_cores=args.pool_cores,
                extra_args=args.extra_arg,
            )
            launch_env = build_launch_env()
            proc = subprocess.Popen(
                launch_cmd,
                env=launch_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            tracker.pid = proc.pid

            def _drain() -> None:
                assert proc is not None and proc.stdout is not None
                for line in proc.stdout:
                    tracker.ingest_log_line(line)

            threading.Thread(target=_drain, daemon=True).start()
            if not wait_for_server(url, args.startup_timeout, api_key=args.api_key, proc=proc):
                print(f"exp_runner: server at {url} did not become ready within {args.startup_timeout:.0f}s", file=sys.stderr)
                return 1

        probes = run_probes(
            mode=args.mode,
            url=url,
            tracker=tracker,
            api_key=args.api_key,
            timeout=args.request_timeout,
            needle_tokens=args.needle_tokens,
            needle_depths=depths,
            prefill_lengths=prefill_lengths,
            decode_max_tokens=args.decode_max_tokens,
        )
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    telemetry = tracker.snapshot()
    gate = evaluate_gate(args.mode, telemetry, probes, thresholds)
    decode_speeds = [p["decode_tok_s"] for p in probes["decode"] if p.get("decode_tok_s") is not None]

    now = datetime.datetime.now(datetime.timezone.utc)
    report = {
        "schema_version": 1,
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "url": url,
        "command": launch_cmd,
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

    out_path = Path(args.out) if args.out else (
        ROOT / "bench" / "results" / f"exp-runner-{args.mode}-{now.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if gate["passed"] else "FAIL"
    print(
        f"exp_runner [{args.mode}] {status}: "
        f"peak_vram={telemetry['peak_vram_mib']} MiB (<= {thresholds['max_peak_vram_mib']}), "
        f"peak_rss={telemetry['peak_rss_gib']} GiB (<= {thresholds['max_peak_rss_gib']}), "
        f"expert_slots={telemetry['expert_slots']} (>= {thresholds['min_expert_slots']}), "
        f"report={out_path}"
    )
    for f in gate["failures"]:
        print("  FAIL " + f)
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
