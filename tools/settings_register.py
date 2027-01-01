#!/usr/bin/env python3
"""The settings register: every STRATA_* environment setting the engine reads, in one file (terminal/data/settings-register.json).

    python tools/settings_register.py             # regenerate terminal/data/settings-register-fork.json when the fork overlay exists (else settings-register.json)
    python tools/settings_register.py --fork      # regenerate only terminal/data/settings-register-fork.json (explicit fork-only mode)
    python tools/settings_register.py --upstream  # regenerate terminal/data/settings-register.json (use only during an upstream sync)
    python tools/settings_register.py --check     # scan only; print what is missing from / extra in the register; exit 1 on a difference
    python tools/settings_register.py --names     # print the names the engine reads, one per line
    python tools/settings_register.py --no-git    # regenerate without the git history fields (fast)
    python tools/settings_register.py --docs      # write docs/SETTINGS_FORK.md (and docs/SETTINGS.md when not in fork overlay mode or with --upstream-docs)

What counts as "the engine reads it": the name is the string literal argument of a ``getenv`` call or of one of the engine's env
helpers (``env_on``, ``env_int``, ``pipe_dbg_env``, the architecture switches ``q4_arch_flag`` / ``q4_arch_int`` / ``sub_on`` / ``sub_exact`` ...) in engine/src/, engine/include/, engine/metal/src/ or sycl/src/. Calls that write or remove a
variable (``_putenv_s``, ``put_env``, ``set_env``, ``unset_env``) are not reads; they are listed as ``engine_sets``.

Automatic fields (rebuilt on every run): backends, reads, parse, code_default, default_state, engine_sets, launch_sets, launch_reads,
doc_mentions, first/last commit and the first release that has the name.

Hand-kept fields (copied over from the old file on every run, never written by the scan): status, owner, note, retire_after, retired_in.

Beside ``settings`` the register has ``launch_settings``: the options of a model family that are NOT an engine environment variable (command-line flags of
`strata launch` / setup.py, the engine flags the launcher passes, and the environment variables only Python reads), kept by hand.  Each entry names where it is defined
(``where``: file -> the text that must be in it) and ``launch_setting_problems()`` checks that, so an entry cannot outlive its code.  Today: Ling-3.2-Air.
``status`` is one of STATUSES below. A new name comes in with status "" and the test refuses an empty status until somebody sets it.

Only the standard library is used.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTER = ROOT / "terminal" / "data" / "settings-register.json"
FORK_REGISTER = ROOT / "terminal" / "data" / "settings-register-fork.json"
SETTINGS_PAGE = "docs/SETTINGS.md"
FORK_SETTINGS_PAGE = "docs/SETTINGS_FORK.md"

ENGINE_DIRS = ("engine/src", "engine/include", "engine/metal/src", "engine/sycl/src")
LAUNCH_PATHS = ("strata_control", "strata_cli", "terminal/setup.py", "app/host/server", "serve")
DOC_PATHS = ("docs", "README.md", "AGENTS.md")
LAUNCH_EXT = (".py", ".mjs", ".js", ".cjs", ".ts")
SKIP_PARTS = ("node_modules", "/tests/", "/test/", "__pycache__")

STATUSES = ("default", "rollback", "opt-in", "research", "retire-candidate", "unsure", "retired")
HAND_FIELDS = ("status", "owner", "note", "retire_after", "retired_in")
LAUNCH_KEY = "launch_settings"
LAUNCH_KINDS = ("launcher-flag", "setup-flag", "engine-flag", "env")
REGISTER_KEYS = frozenset({"version", "scanned", "launch", "statuses", "settings", LAUNCH_KEY})
FORK_REGISTER_KEYS = frozenset({"version", "settings", LAUNCH_KEY})

NAME_RE = re.compile(r"STRATA_[A-Z0-9_]+")
# a call whose first argument is the name literal: getenv, env_on, env_int, pipe_dbg_env, il_env_on, kva_env_flag ...
CALL_RE = re.compile(r'(\w*(?:getenv|env\w*|\w*_env\w*|q4_arch_flag|q4_arch_int|sub_on|sub_exact)\s*\(\s*)"(STRATA_[A-Z0-9_]+)"')
# q4lite's sub_on(name, exact_name) (q4_arch_switches.hpp) reads both names
SECOND_RE = re.compile(r'(\bsub_on\s*\(\s*)"STRATA_[A-Z0-9_]+"\s*,\s*"(STRATA_[A-Z0-9_]+)"')
# Strata8GB fork overlay: scan fork-owned NCX_* reads under engine/src/nemochonk/ while leaving upstream NCX_* out of settings-register.json
FORK_NCX_DIR = "engine/src/nemochonk"
NCX_NAME_RE = re.compile(r"NCX_[A-Z0-9_]+")
NCX_CALL_RE = re.compile(r'(\w*(?:getenv|env\w*|\w*_env\w*)\s*\(\s*)"(NCX_[A-Z0-9_]+)"')
# Upstream NCX_* env reads present at upstream 1503ce9f3 (never added to upstream settings-register.json or fork overlay).
UPSTREAM_NCX_NAMES = frozenset({
    "NCX_ARCH_CLASS", "NCX_BENCH_DEEP", "NCX_BW", "NCX_BW_BIG", "NCX_BW_X2",
    "NCX_CPU_ADMIT", "NCX_CPU_CALIB", "NCX_CPU_CALIB_RATIO", "NCX_CPU_E8P_GATHER",
    "NCX_CPU_EXPERTS", "NCX_CPU_GROUP", "NCX_CPU_INT8", "NCX_CPU_ISA", "NCX_CPU_ITEMS",
    "NCX_CPU_LINK_GBS", "NCX_CPU_MAPPED", "NCX_CPU_SPIN_US", "NCX_DBG_SKIP", "NCX_DCUT",
    "NCX_DM_SMEM", "NCX_DOWN_PAR", "NCX_DRAFT", "NCX_EARLY", "NCX_EKV_CHUNK",
    "NCX_EKV_LOG", "NCX_EKV_MEMSET", "NCX_ELASTIC_KV", "NCX_ERR_TRACE",
    "NCX_EXPERT_INT8", "NCX_EXP_I8", "NCX_F16_TRUNK", "NCX_FUSE2", "NCX_FWD_TIME",
    "NCX_GB_MB", "NCX_GDP_FUSE", "NCX_GEMV_RW", "NCX_GRAPH_MAX_T", "NCX_GROUPED",
    "NCX_GROUPED_F16", "NCX_GROUPED_I8", "NCX_HEAD_SPLIT", "NCX_HT", "NCX_I8_NT",
    "NCX_KBENCH_BW", "NCX_KV_FILL", "NCX_MISS_STC", "NCX_MTP_TOPK", "NCX_NO_FUSED",
    "NCX_NO_GRAPH", "NCX_NO_GROUPED", "NCX_NO_UMA_AVAIL", "NCX_NO_WY", "NCX_OVERLAP",
    "NCX_OVERLAP_GRAPH", "NCX_PDL", "NCX_PEER_DIRECT", "NCX_PEER_STAGED",
    "NCX_PEER_TIME", "NCX_PF", "NCX_PF_BLOCKS", "NCX_PF_MIN_MB", "NCX_PF_MODE",
    "NCX_PF_PTX", "NCX_POOL_FUSE", "NCX_POOL_HEAT", "NCX_POOL_OVERLAP", "NCX_PP_CHUNK",
    "NCX_PP_DEFER", "NCX_PP_FRAC", "NCX_PP_NOCOPY", "NCX_PP_STAGE", "NCX_PP_TRUNK",
    "NCX_PP_X16", "NCX_PROF", "NCX_RAM_KEEP_GIB", "NCX_RESERVE_GIB", "NCX_SCHED",
    "NCX_SCRATCH_DIV", "NCX_SCRATCH_MAX", "NCX_SH_EARLY", "NCX_SPEC_DEBUG",
    "NCX_SPEC_MARGIN", "NCX_SPEC_MAXT", "NCX_SPEC_MTP", "NCX_SPEC_MTPGATE",
    "NCX_SPEC_MTPMARGIN", "NCX_SPEC_PROBE", "NCX_SPEC_RHO", "NCX_SPEC_TAIL", "NCX_SPIN",
    "NCX_STALE_ERR_TRACE", "NCX_TL", "NCX_TMAX", "NCX_TOPK_WARP", "NCX_TRUNK_DP",
    "NCX_UMA_CAP", "NCX_UMA_RAM_TIER", "NCX_W1R", "NCX_W2P", "NCX_WMMA_GEMM", "NCX_WY",
    "NCX_WY_CHECK", "NCX_WY_JW", "NCX_WY_NW", "NCX_WY_PROF", "NCX_WY_SEQ",
    "NCX_WY_SUB", "NCX_WY_V2", "NCX_X_SKIP",
})
# the architecture switches (strata/core/q4_arch_switch.hpp, q4lite/q4_arch_switches.hpp): unset follows STRATA_Q4_ARCH (=1 turns them on)
ARCH_FNS = {"q4_arch_flag", "q4_arch_int", "sub_on", "sub_exact"}
WRITE_FN_RE = re.compile(r"put|set_env|unset|setenv")

FLAG_FNS = {"env_on", "env_flag", "il_env_on", "kva_env_flag", "env_tri"}
INT_FNS = {"env_int", "env_int_or", "kva_env_i64", "a_env", "env_count", "lanes_env"}
FLOAT_FNS = {"env_num", "env_f"}

HIP_MACROS = {"STRATA_USE_HIP", "__HIPCC__", "STRATA_HIP_GFX906", "FNX_HIP", "__HIP_PLATFORM_AMD__", "STRATA_HIPBLASLT_AVAILABLE",
              "STRATA_ROCBLAS_AVAILABLE", "__HIP_DEVICE_COMPILE__", "STRATA_PREFILL_MMQ_HIP"}
CUDA_ONLY_MACROS = {"__CUDA_ARCH__", "CUDART_VERSION", "__NVPTX__", "STRATA_EXPERIMENTAL_SM60"}
METAL_MACROS = {"STRATA_METAL", "STRATA_GPU_METAL", "__APPLE__"}


# ---------------------------------------------------------------- file walking

def _files(rel_paths, exts=None):
    for rel in rel_paths:
        base = ROOT / rel
        if base.is_file():
            yield base
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in ("node_modules", "__pycache__", ".git"))
            for fn in sorted(filenames):
                if exts and not fn.endswith(exts):
                    continue
                yield Path(dirpath) / fn


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _read_lines(p: Path):
    try:
        return p.read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError:
        return []


# ---------------------------------------------------------------- preprocessor reachability (CUDA / HIP / Metal)

_TOKEN = re.compile(r"!|&&|\|\||\(|\)|defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)|[A-Za-z_]\w*|\d+")


def _eval(expr: str, cfg: str):
    """Three-valued evaluation of a preprocessor condition for one build flavour; None is unknown (treated as possibly true)."""
    toks = []
    for m in _TOKEN.finditer(expr):
        toks.append(m)
    pos = 0

    def val(sym: str):
        if sym in HIP_MACROS:
            return cfg == "hip"
        if sym in CUDA_ONLY_MACROS:
            return cfg == "cuda"
        if sym in METAL_MACROS:
            return cfg == "metal"
        return None

    def primary():
        nonlocal pos
        if pos >= len(toks):
            return None
        m = toks[pos]
        t = m.group(0)
        if t == "!":
            pos += 1
            v = primary()
            return None if v is None else (not v)
        if t == "(":
            pos += 1
            v = orx()
            if pos < len(toks) and toks[pos].group(0) == ")":
                pos += 1
            return v
        pos += 1
        if t.startswith("defined"):
            return val(m.group(1) or m.group(2))
        if t.isdigit():
            return None if t not in ("0", "1") else (t == "1")
        return val(t)

    def andx():
        nonlocal pos
        v = primary()
        while pos < len(toks) and toks[pos].group(0) == "&&":
            pos += 1
            w = primary()
            v = False if (v is False or w is False) else (None if (v is None or w is None) else True)
        return v

    def orx():
        nonlocal pos
        v = andx()
        while pos < len(toks) and toks[pos].group(0) == "||":
            pos += 1
            w = andx()
            v = True if (v is True or w is True) else (None if (v is None or w is None) else False)
        return v

    # comparisons (">=", "<") make the whole condition unknown; the tokenizer skips them, so give up on such a line
    if re.search(r"[<>=]=?|[+\-*/]", re.sub(r"&&|\|\||!defined|!\s*\(|!\s*\w", "", expr)):
        return None
    return orx()


def _pp_states(lines):
    """For every line, the set of build flavours in which it can be compiled: a subset of {"cuda", "hip", "metal"}."""
    flavours = ("cuda", "hip", "metal")
    stack = []   # each: (cond_values {cfg: bool|None}, parent_alive set) for the current branch
    out = []
    alive = set(flavours)
    for line in lines:
        s = line.lstrip()
        if s.startswith("#"):
            d = re.sub(r"^#\s*", "", s)
            m = re.match(r"(ifdef|ifndef|if|elif|else|endif)\b(.*)", d)
            if m:
                kw, rest = m.group(1), re.sub(r"(//.*|/\*.*)$", "", m.group(2)).strip()
                if kw in ("if", "ifdef", "ifndef"):
                    if kw == "ifdef":
                        cond = {c: _eval(f"defined({rest.split()[0]})" if rest.split() else "", c) for c in flavours}
                    elif kw == "ifndef":
                        cond = {c: _eval(f"!defined({rest.split()[0]})" if rest.split() else "", c) for c in flavours}
                    else:
                        cond = {c: _eval(rest, c) for c in flavours}
                    stack.append({"parent": set(alive), "cond": cond, "taken": {c: (cond[c] is True) for c in flavours}})
                    alive = {c for c in stack[-1]["parent"] if cond[c] is not False}
                elif kw == "elif" and stack:
                    top = stack[-1]
                    cond = {c: _eval(rest, c) for c in flavours}
                    alive = {c for c in top["parent"] if cond[c] is not False and not top["taken"][c]}
                    for c in flavours:
                        top["taken"][c] = top["taken"][c] or cond[c] is True
                elif kw == "else" and stack:
                    top = stack[-1]
                    alive = {c for c in top["parent"] if not top["taken"][c]}
                elif kw == "endif" and stack:
                    top = stack.pop()
                    alive = set(top["parent"])
        out.append(alive)
    return out


# ---------------------------------------------------------------- engine scan

def _backend_of(path: str, flavours: set[str]) -> list[str]:
    p = path
    if p.startswith("engine/sycl/src") or "/sycl/" in p:   # the Inkling 2 Mini and Hy4-Flash SYCL engines live under engine/src/<model>/sycl/
        return ["sycl"]
    if p.startswith("engine/metal/src") or "/metal/" in p:
        return ["metal"]
    if "/cpu/" in p or p.endswith(("_cpu.cpp", "_cpu.hpp")):
        return ["cpu"]
    fl = flavours
    if fl >= {"cuda", "hip"}:
        res = ["cuda-hip"]
    elif fl == {"cuda"}:
        res = ["cuda"]
    elif fl == {"hip"}:
        res = ["hip"]
    elif fl == {"metal"}:
        res = ["metal"]
    elif not fl:
        res = ["cuda-hip"]
    else:
        res = ["cuda-hip"] if "cuda" in fl or "hip" in fl else sorted(fl)
    base = os.path.basename(p).lower()
    if res == ["cuda-hip"]:
        if "hipblaslt" in base or "rocblas" in base or "/hip" in p or "hip_" in base:
            res = ["hip"]
        elif re.search(r"sm\d\d|nv_defaults|nvfp4|cublas|/nvidia", p.lower()) and "hip" not in base:
            res = ["cuda"]
    return res


_INT_RE = re.compile(r"\b(atoi|stoi|strtol|strtoll|strtoul|strtoull|atol|atoll|stoll|stoul|stoull)\b")
_FLOAT_RE = re.compile(r"\b(atof|strtod|strtof|stof|stod)\b")
_NUM = r"-?(?:0x[0-9a-fA-F]+|\d[\d.']*(?:e[+-]?\d+)?)[fFuUlL]*"


def _num_clean(s: str) -> str:
    return re.sub(r"[fFuUlL]+$", "", s.replace("'", ""))


def _analyze(lines, i, name, fn, col):
    """parse kind and code default for one read. i is the 0-based line index, col the column where the call starts."""
    fn0 = fn.strip().rstrip("(").strip()
    short = fn0.split("::")[-1]
    first = lines[i][col:]
    # arguments of a helper that takes a default: env_int("X", 5)
    argm = re.match(r'[^"]*"' + re.escape(name) + r'"\s*,\s*([^),;]+(?:\([^)]*\))?[^),;]*)\)', first)
    if short in ARCH_FNS:
        if short == "q4_arch_int":   # q4_arch_int("X", default_val, arch_val[, lossy])
            m = re.match(r'[^"]*"' + re.escape(name) + r'"\s*,\s*([^,)]+)', first)
            return "int", None, (_num_clean(m.group(1).strip()) + " (STRATA_Q4_ARCH=1: the arch value)") if m else None
        return "flag", "off", "unset follows STRATA_Q4_ARCH"
    if short in FLAG_FNS or short in INT_FNS or short in FLOAT_FNS or short == "pipe_dbg_env":
        arg = argm.group(1).strip() if argm else None
        if short == "il_env_on":
            return "flag", "on", "set to 0 turns it off"
        if short in ("env_on", "env_flag"):
            return "flag", "off", "unset is off"
        if short == "kva_env_flag":
            d = None if arg is None else ("on" if arg in ("true", "1") else "off" if arg in ("false", "0") else None)
            return "flag", d, arg
        if short == "env_tri":
            return "flag", None, "unset / 0 / non-zero"
        if short in INT_FNS:
            return "int", None, (_num_clean(arg) if arg else None)
        if short in FLOAT_FNS:
            return "float", None, (_num_clean(arg) if arg else None)
        if short == "pipe_dbg_env":
            return "debug-gated", None, "read only when STRATA_PIPELINE_DEBUG=1"
    # std::getenv: look at the rest of the statement and the next two lines
    win = [first]
    for k in range(1, 4):
        if i + k < len(lines):
            win.append(lines[i + k])
    text = "\n".join(win)
    cut = re.search(r'getenv\(\s*"(?:STRATA|NCX)_', text[len(first.split(name, 1)[0]) + len(name):])
    if cut:
        text = text[: len(first.split(name, 1)[0]) + len(name) + cut.start()]
    prev = lines[i - 1] if i > 0 else ""
    kind = None
    if _FLOAT_RE.search(text):
        kind = "float"
    elif _INT_RE.search(text):
        kind = "int"
    elif re.search(r"'0'|\"0\"|!=\s*nullptr|==\s*nullptr|!=\s*NULL|==\s*NULL|\[0\]|\*\w+\s*(?:!=|==)|&&|\|\||\bif\s*\(|!\w", text):
        kind = "flag"
    else:
        kind = "string"
    default_state = None
    code_default = None
    if kind == "flag":
        # Only the exact shapes are read; anything else stays None ("not readable from the call").
        t = re.sub(r"\s+", " ", text)
        on = (re.search(r"(?:==\s*(?:nullptr|NULL)|!\s*\w+)\s*\|\|\s*\(?\w+(?:\[0\]|\s*\[\s*0\s*\])\s*!=\s*'0'", t)       # unset or not "0"
              or re.search(r"!\(\s*\w+\s*&&\s*\w+\[0\]\s*==\s*'0'\s*\)", t)                                               # !(e && e[0]=='0')
              or re.search(r"(?:==\s*(?:nullptr|NULL)|!\s*\w+)\s*\|\|\s*std::strcmp\(\s*\w+\s*,\s*\"0\"\s*\)\s*!=\s*0", t)
              or re.search(r"\b\w+\s*&&\s*\w+\[0\]\s*==\s*'0'\s*\)?\s*(?:return|\{)", t))                                # if (e && e[0]=='0') off
        off = (re.search(r"!=\s*(?:nullptr|NULL)\s*&&\s*\(?\w+\[0\]\s*!=\s*'0'", t)
               or re.search(r"!=\s*(?:nullptr|NULL)\s*&&\s*\*?\w+\s*!=\s*'0'", t)
               or re.search(r"\b\w+\s*&&\s*\w+\[0\]\s*(?:!=\s*'0'|==\s*'1')", t)
               or re.search(r"return\s+\w+\s*&&\s*std::atoi\(\s*\w+\s*\)\s*!=\s*0", t)
               or re.search(r"!=\s*(?:nullptr|NULL)\s*&&\s*std::atoi\(", t))
        if on and not off:
            default_state = "on"
        elif off and not on:
            default_state = "off"
        elif not on and not off:
            # presence only: getenv("X") != nullptr (set = on) / == nullptr (set = off)
            pres = re.match(r'getenv\("' + re.escape(name) + r'"\)\s*(!=|==)\s*(?:nullptr|NULL)\b(?!\s*&&)', t)
            if pres:
                default_state = "off" if pres.group(1) == "!=" else "on"
    elif kind in ("int", "float"):
        m = re.search(r"\)\s*:\s*(" + _NUM + r")", text) or re.search(r"\?\s*[^:;]*:\s*(" + _NUM + r")\s*[;,)]", text)
        if m:
            code_default = _num_clean(m.group(1))
        else:
            m = re.search(r"=\s*(" + _NUM + r")\s*;\s*$", prev)
            if m and re.search(r"\bif\s*\(", text):
                code_default = _num_clean(m.group(1))
    return kind, default_state, code_default


def scan_engine():
    reads = collections.defaultdict(list)
    sets = collections.defaultdict(list)
    for p in _files(ENGINE_DIRS):
        rel = _rel(p)
        lines = _read_lines(p)
        is_ncx = rel == FORK_NCX_DIR or rel.startswith(FORK_NCX_DIR + "/")
        has_strata = any("STRATA_" in l for l in lines)
        has_ncx = is_ncx and any("NCX_" in l for l in lines)
        if not has_strata and not has_ncx:
            continue
        states = None
        for i, l in enumerate(lines):
            line_matches = []
            if has_strata and "STRATA_" in l:
                line_matches.extend(CALL_RE.finditer(l))
                line_matches.extend(SECOND_RE.finditer(l))
            if has_ncx and "NCX_" in l:
                for m in NCX_CALL_RE.finditer(l):
                    if m.group(2) not in UPSTREAM_NCX_NAMES:
                        line_matches.append(m)
            if not line_matches:
                continue
            for m in line_matches:
                fn, name = m.group(1), m.group(2)
                if states is None:
                    states = _pp_states(lines)
                if WRITE_FN_RE.search(fn):
                    sets[name].append({"file": rel, "line": i + 1})
                    continue
                kind, dstate, dflt = _analyze(lines, i, name, fn, m.start())
                backend = _backend_of(rel, states[i])[0]
                # Shared generate.cpp wraps these getenv calls in numeric parsers.
                # GreenPartition is a stub outside CUDA (green_ctx.hpp).
                if name in ("STRATA_GREEN_PREFILL_SMS", "STRATA_GREEN_PREFILL_MIN_TOKENS"):
                    backend, kind, dstate = "cuda", "int", None
                    dflt = "0" if name == "STRATA_GREEN_PREFILL_SMS" else "512"
                reads[name].append({
                    "file": rel, "line": i + 1,
                    "backend": backend,
                    "fn": fn.strip().rstrip("(").strip().split("::")[-1],
                    "parse": kind, "default_state": dstate, "code_default": dflt,
                })
    return reads, sets


# ---------------------------------------------------------------- launch code

_SET_PATTERNS = [
    re.compile(r"""["'`]NAME["'`]\s*:\s*(?P<v>[^,}\n]+)"""),                      # {"NAME": "1"}
    re.compile(r"""\(\s*["']NAME["']\s*,\s*(?P<v>[^)\n]+)\)"""),                  # ("NAME", "1")
    re.compile(r"""\[\s*["']NAME["']\s*\]\s*=(?!=)\s*(?P<v>[^\n]+)"""),           # env["NAME"] = x
    re.compile(r"""setdefault\(\s*["']NAME["']\s*,\s*(?P<v>[^)\n]+)\)"""),
    re.compile(r"""\.NAME\s*=(?!=)\s*(?P<v>[^\n;]+)"""),                           # process.env.NAME = x
    re.compile(r"""(?<![A-Z0-9_])NAME=(?P<v>[^\s"'`,;)\]]+)"""),                   # NAME=1 in a string / command
    re.compile(r"""["'`]NAME["'`]\s*,\s*(?P<v>["'`][^"'`\n]*["'`])"""),            # ["NAME", "1"] / env.set("NAME","1")
]


def _is_test(rel: str) -> bool:
    b = os.path.basename(rel)
    return (b.startswith("test_") or b.endswith(("_test.py", ".test.mjs", ".test.js", ".spec.mjs")) or b == "terminal/conftest.py"
            or any(s in "/" + rel for s in SKIP_PARTS))


def scan_launch(names):
    sets = collections.defaultdict(list)
    reads = collections.defaultdict(list)
    named = collections.defaultdict(set)
    has_ncx = any(n.startswith("NCX_") for n in names)
    for p in _files(LAUNCH_PATHS, LAUNCH_EXT):
        rel = _rel(p)
        if _is_test(rel):
            continue
        lines = _read_lines(p)
        in_doc = False
        for i, l in enumerate(lines):
            was_doc = in_doc
            if p.suffix == ".py" and l.count('"""') % 2 == 1:
                in_doc = not in_doc
            if "STRATA_" not in l and not (has_ncx and "NCX_" in l):
                continue
            stripped = l.strip()
            is_comment = stripped.startswith(("#", "//", "*", "/*")) or was_doc or (in_doc and not was_doc and '"""' in l and False)
            for nm in set(re.findall(r"(?:STRATA|NCX)_[A-Z0-9_]+(?![A-Z0-9_])", l)):
                if nm not in names:
                    continue
                named[nm].add(rel)
                got = None
                if not is_comment:
                    for pat in _SET_PATTERNS:
                        m = re.search(pat.pattern.replace("NAME", re.escape(nm)), l)
                        if m:
                            got = m.group("v").strip().rstrip(",;").strip()
                            break
                if got is not None and (got.startswith(("\"STRATA_", "'STRATA_")) or "\\d" in got or got.endswith(":") or got in ('"reason"', '"when"', '"value"')):
                    got = None
                if got is not None and not re.search(r"environ\.get|getenv|\.get\(", l[: l.find(nm)]):
                    sets[nm].append({"file": rel, "line": i + 1, "value": got[:80]})
                elif not is_comment and re.search(r"environ\.get|environ\[|getenv|process\.env|env\.get|env\[", l):
                    reads[nm].append({"file": rel, "line": i + 1})
    return sets, reads, named


# ---------------------------------------------------------------- engine default tables

DEFAULT_TABLE_FILES = ("engine/src/core/arch_defaults.cpp", "engine/src/core/nv_defaults.cpp", "src/core/amd_community.cpp", "src/core/gfx12_extra.cpp",
                       "src/core/defaults_026.cpp")


_ARCH_LABELS = (
    (re.compile(r"gfx_arch_is_gfx12\b|gfx12\b"), "gfx12"),
    (re.compile(r'gfx_arch_is_gfx1151|"gfx1151"'), "gfx1151"),
    (re.compile(r'"gfx1103"|"gfx1150"'), "gfx1103/gfx1150"),
    (re.compile(r"mj\s*==\s*8\s*&&\s*mn\s*==\s*6"), "sm_86"),
    (re.compile(r"mj\s*==\s*6\s*&&\s*mn\s*==\s*0"), "sm_60"),
    (re.compile(r"mj\s*==\s*12\s*&&\s*mn\s*==\s*1"), "sm_121"),
    (re.compile(r"nv_kq_default_env|cc_major_of\(min_major\)"), "NVIDIA cc>=8"),
)


def scan_engine_defaults(names):
    """Entries of the engine's own default tables: {"STRATA_X", "v"} / push_back({"STRATA_X", "v"}). The engine applies them for a GPU
    architecture when the person has not set the name. "arch" is the nearest architecture test above the entry (a label, to be checked
    by eye; "windows" is added when a Windows-only test sits between that test and the entry)."""
    out = collections.defaultdict(list)
    for rel in DEFAULT_TABLE_FILES:
        p = ROOT / rel
        lines = _read_lines(p)
        for i, l in enumerate(lines):
            for m in re.finditer(r'\{\s*"(STRATA_[A-Z0-9_]+)"\s*,\s*"([^"]*)"\s*\}', l):
                if m.group(1) not in names:
                    continue
                label, win = "", False
                for k in range(i, max(-1, i - 80), -1):
                    if re.search(r"\bwin\s*&&|\bwindows\b\s*(?:&&|\))|!windows", lines[k]) and not label:
                        win = True
                    hit = next((lab for rx, lab in _ARCH_LABELS if rx.search(lines[k])), None)
                    if hit:
                        label = hit
                        break
                    if lines[k].startswith(("std::vector", "bool ", "void ")) and k != i:
                        break
                out[m.group(1)].append({"file": rel, "line": i + 1, "value": m.group(2), "arch": (label + (" (Windows)" if win and label else "")) or "?"})
    return out


# ---------------------------------------------------------------- docs

def scan_docs(names):
    out = collections.defaultdict(list)
    has_ncx = any(n.startswith("NCX_") for n in names)
    for p in _files(DOC_PATHS, (".md",)):
        rel = _rel(p)
        if rel in (SETTINGS_PAGE, FORK_SETTINGS_PAGE):   # the generated pages list the names themselves; they are not sources of documentation
            continue
        for i, l in enumerate(_read_lines(p)):
            if "STRATA_" not in l and not (has_ncx and "NCX_" in l):
                continue
            for nm in set(re.findall(r"(?:STRATA|NCX)_[A-Z0-9_]+(?![A-Z0-9_])", l)):
                if nm in names:
                    out[nm].append(f"{rel}:{i + 1}")
    return out


# ---------------------------------------------------------------- git history

def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def _tag_of_commits():
    """{commit: first release tag that contains it}, from the release tags in date order."""
    tags = [t for t in _git("tag", "--sort=creatordate").split() if re.fullmatch(r"v\d+\.\d+\.\d+(\.\d+)?", t)]
    seen = set()
    first = {}
    for t in tags:
        revs = _git("rev-list", t).split()
        for c in revs:
            if c not in seen:
                seen.add(c)
                first[c] = t
    return first


def scan_git(names):
    """first and last commit that adds or removes a line holding the name, in the engine directories."""
    tagmap = _tag_of_commits()
    first, last = {}, {}

    def _scan_log(pattern: str, rx, dirs):
        out = _git("log", "--reverse", "--no-color", "-U0", "--format=@@C %H %cs", "-G", pattern, "-p", "--", *dirs)
        cur = None
        for line in out.split("\n"):
            if line.startswith("@@C "):
                _, h, d = line.split(" ", 2)
                cur = (h, d)
                continue
            if cur is None or not line or line[0] not in "+-" or line.startswith(("+++", "---")):
                continue
            for nm in set(rx.findall(line)):
                if nm in names:
                    if line[0] == "+" and nm not in first:
                        first[nm] = cur
                    last[nm] = cur

    if any(n.startswith("STRATA_") for n in names):
        _scan_log("STRATA_[A-Z0-9_]+", NAME_RE, ENGINE_DIRS)
    if any(n.startswith("NCX_") for n in names):
        _scan_log("NCX_[A-Z0-9_]+", NCX_NAME_RE, (FORK_NCX_DIR,))
    res = {}
    for nm in names:
        f, l = first.get(nm), last.get(nm)
        res[nm] = {
            "first_commit": f[0][:10] if f else None, "first_date": f[1] if f else None, "since": tagmap.get(f[0]) if f else None,
            "last_commit": l[0][:10] if l else None, "last_date": l[1] if l else None,
        }
    return res



# ---------------------------------------------------------------- the settings page (docs/SETTINGS.md)

_BACKEND_WORDS = {"cuda-hip": "NVIDIA and AMD", "cuda": "NVIDIA", "hip": "AMD", "sycl": "Intel Arc", "metal": "Mac", "cpu": "CPU"}


def _where(e):
    have = set(e["backends"])
    if "cuda-hip" in have:
        have -= {"cuda", "hip"}
    words = [_BACKEND_WORDS[b] for b in ("cuda-hip", "cuda", "hip", "sycl", "metal", "cpu") if b in have]
    return ", ".join(words)


def _kind(e):
    return {"flag": "on / off", "int": "number", "float": "number", "string": "text", "debug-gated": "on / off"}.get(e["parse"], e["parse"])


def _doc_links(e, limit=3):
    seen, out = set(), []
    for m in e["doc_mentions"]:
        f = m.rsplit(":", 1)[0]
        if f in seen or f.startswith(("docs/work", "docs/paper")):
            continue
        seen.add(f)
        out.append(f"[{os.path.basename(f)}]({os.path.relpath(f, 'docs').replace(os.sep, '/') if f.startswith('docs/') else '../' + f})")
        if len(out) == limit:
            break
    return ", ".join(out) or "-"


def render_page(entries, launch_doc=None):
    optin = [e for e in entries if e.get("status") == "opt-in"]
    roll = [e for e in entries if e.get("status") == "rollback"]
    base_launch = launch_settings(_load_json(REGISTER) if launch_doc is None else launch_doc)
    out = [
        "# Engine settings",
        "",
        "<!-- Generated from terminal/data/settings-register.json by tools/settings_register.py --docs. Do not edit by hand; change the register. -->",
        "",
        "The engine reads its settings from environment variables whose names start with `STRATA_`. The Terminal and the app choose what",
        "your hardware needs, so most people never set one. This page lists the ones meant for people: switches that are off until you",
        "turn them on, and switches that take a newer default back to the earlier behaviour. The other settings are for measuring and",
        "debugging and are kept in `terminal/data/settings-register.json`.",
        "",
        "A number or a word is set like any environment variable, for example `STRATA_KVA=1`. In the Terminal, `strata launch --set NAME=value`",
        "puts it in the model's run configuration.",
        "",
        f"## Switches you can turn on ({len(optin)})",
        "",
        "Off unless you set them. The last column says where each one is described.",
        "",
        "| Setting | Value | Applies to | Described in |",
        "|---|---|---|---|",
    ]
    for e in optin:
        out.append(f"| `{e['name']}` | {_kind(e)} | {_where(e)} | {_doc_links(e)} |")
    out += [
        "",
        f"## Switches that go back to earlier behaviour ({len(roll)})",
        "",
        "These behaviours are on by default. Setting the switch returns the earlier behaviour; the notes in the register say which",
        "version made it the default.",
        "",
        "| Setting | Value | Applies to | Named in the engine since | Described in |",
        "|---|---|---|---|---|",
    ]
    for e in roll:
        out.append(f"| `{e['name']}` | {_kind(e)} | {_where(e)} | {e.get('since') or '-'} | {_doc_links(e)} |")
    out += [
        "",
        "The K-quant parallel switches (`STRATA_KQP_PARALLEL` and `STRATA_KQP_CUDA` on NVIDIA) are on by default from 0.2.34 for the K-quant GGUF tiers of Qwen4 on an engine package built with the wide windows (its BUILD.json says `verify_max_t` 128 or",
        "more) and with the engine fix they wait for (its BUILD.json says `kqp_fix` 1 or more; a package without it gets no default). On NVIDIA they are for single chats and several chats at once (at most 32 requests together on a card under 32 GB, 64 from 32 GB) on an RTX 30, RTX 40 or RTX 50 class card (one setting per class in the Control), for the K-quant GGUF tiers only (turning them on yourself for a Compact / Balanced / Ultra tier can stop the engine when parallel chats start, fix planned), and a single chat also gets `--lookup-max-t 12`. Setting any of their",
        "names yourself, `=0` included, keeps the default out and nothing is added. Switching them off on a wide package is an explicit opt-out: the answers then differ numerically",
        "from 0.2.33 at 12-row windows. `STRATA_LOOKUP_MAX_T=0` leaves out the lookup windows.",
        "`STRATA_KQP_R9700` stays a switch you turn on: off by default in 0.2.34 (the release checks on the R9700 did not pass).",
        "`STRATA_KQP_B70` is on by default on a Windows Intel Arc Pro B70 for the K-quant GGUF tiers, only with an engine package that has the fix (`kqp_fix`).",
    ]
    ling = [e for e in base_launch if e.get("family") == "ling-3.2-air"]
    if ling:
        out += [
            "",
            f"## Ling-3.2-Air options ({len(ling)})",
            "",
            "These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,",
            "except the thinking default (off) and the memory tier (chosen for your computer when you say `auto`).",
            "",
            "| Option | What it does | Kind | Status |",
            "|---|---|---|---|",
        ]
        for e in ling:
            out.append(f"| `{e['name'].replace('|', '/')}` | {e['note'].replace('|', '/')} | {e['kind']} | {e['status']} |")      # (a pipe would end the table cell)
        out.append("")
    q4 = [e for e in base_launch if e.get("family") == "qwen4-35b-a3b"]
    if q4:
        out += [
            "",
            f"## Qwen4-35B-A3B options ({len(q4)})",
            "",
            "These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,",
            "except the build and the PLE table (chosen for your computer), pictures and the MTP sidecar (on by default; `--mtp off` and `--vision off` leave them out).",
            "The engine flags named here are provisional until the engine's own list is final.",
            "",
            "| Option | What it does | Kind | Status |",
            "|---|---|---|---|",
        ]
        for e in q4:
            out.append(f"| `{e['name'].replace('|', '/')}` | {e['note'].replace('|', '/')} | {e['kind']} | {e['status']} |")
        out.append("")
    out.append("")
    return "\n".join(out)


def render_fork_page(entries):
    """Render docs/SETTINGS_FORK.md from terminal/data/settings-register-fork.json (all non-retired fork settings)."""
    active = [e for e in entries if e.get("status") != "retired"]
    defaults = [e for e in active if e.get("status") == "default"]
    optin = [e for e in active if e.get("status") == "opt-in"]
    roll = [e for e in active if e.get("status") == "rollback"]
    other = [e for e in active if e.get("status") not in ("default", "opt-in", "rollback")]
    out = [
        "# Strata8GB fork engine settings",
        "",
        "<!-- Generated from terminal/data/settings-register-fork.json by tools/settings_register.py --docs. Do not edit by hand; change the fork register. -->",
        "",
        "This page lists every non-retired engine environment variable added by Strata8GB in `terminal/data/settings-register-fork.json`.",
        "Upstream engine settings live untouched in [SETTINGS.md](SETTINGS.md). See [FORK_CHANGES.md](FORK_CHANGES.md) and",
        "[QWEN4_8GB.md](QWEN4_8GB.md) for narrative details.",
        "",
        "## Fork default overrides of upstream switches",
        "",
        "Strata8GB changes two engine defaults relative to upstream `Niko1221/Strata` (each has a `=0` opt-out):",
        "",
        "- **`STRATA_KQ256`** (`engine/src/kernels/cpu/native_expert.cpp`): enabled by default from `STRATA_KQ256_MIN` tokens per expert (default `2`) for register-tiled multi-token AVX2 `Q4_K`/`Q5_K`/`Q6_K`/`Q5_1`/`Q8_0` CPU expert kernels (bit-exact against ggml's per-token dot). Set `STRATA_KQ256=0` to restore the per-token `dot_x4`/`dot` path.",
        "- **`STRATA_SLOT_VRAM_RESERVE_MIB`** (`engine/include/strata/core/batch_vram_budget.hpp`): pre-carve `--batch` VRAM admission clamping is enabled by default for multi-session `--batch` startups (single-session runs unchanged). Set `STRATA_SLOT_VRAM_RESERVE_MIB=0` to disable the pre-carve check.",
    ]

    def _add_table(heading: str, intro: str, rows: list[dict]):
        out.extend([
            "",
            f"## {heading} ({len(rows)})",
            "",
            intro,
            "",
            "| Setting | Value | Applies to | Described in | Notes |",
            "|---|---|---|---|---|",
        ])
        for e in rows:
            note = str(e.get("note") or "").replace("|", "/").replace("\n", " ").strip() or "-"
            out.append(f"| `{e['name']}` | {_kind(e)} | {_where(e)} | {_doc_links(e)} | {note} |")

    if defaults:
        _add_table(
            "Default-on fork settings",
            "Active by default in Strata8GB without setting an environment variable.",
            defaults,
        )
    if optin:
        _add_table(
            "Opt-in fork switches",
            "Off unless you set them.",
            optin,
        )
    if roll:
        _add_table(
            "Rollback fork switches",
            "On by default; setting the switch restores earlier behaviour.",
            roll,
        )
    if other:
        _add_table(
            "Other fork settings",
            "Additional non-retired fork settings.",
            other,
        )
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------- build

def engine_names() -> set[str]:
    reads, _ = scan_engine()
    return set(reads)


def _merge_parse(sites):
    kinds = [s["parse"] for s in sites]
    kind = next((k for k in ("int", "float", "flag", "string", "debug-gated") if k in kinds), "string")
    if len(set(kinds)) > 1:
        kind = collections.Counter(kinds).most_common(1)[0][0]
    states = [s["default_state"] for s in sites if s["default_state"]]
    dstate = collections.Counter(states).most_common(1)[0][0] if states else None
    dflts = [s["code_default"] for s in sites if s["code_default"] and s["parse"] in ("int", "float")]
    dflt = collections.Counter(dflts).most_common(1)[0][0] if dflts else None
    return kind, dstate, dflt


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_base_register_entries(register_path: Path | None = None) -> list[dict]:
    """Load settings exclusively from the upstream base register."""
    reg_path = REGISTER if register_path is None else register_path
    if not reg_path.exists():
        return []
    entries = _load_json(reg_path).get("settings", [])
    return sorted(entries, key=lambda e: e["name"])


def load_fork_register_entries(fork_path: Path | None = None) -> list[dict]:
    """Load settings exclusively from the fork overlay register."""
    ov_path = FORK_REGISTER if fork_path is None else fork_path
    if not ov_path.exists():
        return []
    entries = _load_json(ov_path).get("settings", [])
    return sorted(entries, key=lambda e: e["name"])


def _apply_retired_q4lite_filter(entry: dict) -> dict:
    """When legacy engine/src/q4lite/ files are retired ahead of an upstream sync of
    terminal/data/settings-register.json, prune deleted q4lite read paths in memory and
    mark entries whose reads were exclusively in retired q4lite files as retired."""
    reads = entry.get("reads") or []
    if not reads:
        return entry
    has_deleted_q4lite = any(
        isinstance(r, dict)
        and str(r.get("file", "")).startswith("engine/src/q4lite/")
        and not (ROOT / str(r.get("file", ""))).exists()
        for r in reads
    )
    if not has_deleted_q4lite:
        return entry
    kept_reads = [
        r for r in reads
        if not (
            isinstance(r, dict)
            and str(r.get("file", "")).startswith("engine/src/q4lite/")
            and not (ROOT / str(r.get("file", ""))).exists()
        )
    ]
    out = dict(entry)
    out["reads"] = kept_reads
    if not kept_reads and not (out.get("status") == "retired" and out.get("retired_in")):
        out["status"] = "retired"
        out["retired_in"] = "153ab922e"
    return out


def load_register_entries(register_path: Path | None = None, fork_path: Path | None = None) -> list[dict]:
    """Load settings from the base register and merge any fork overlay entries by name."""
    reg_path = REGISTER if register_path is None else register_path
    ov_path = FORK_REGISTER if fork_path is None else fork_path
    filter_retired_q4lite = register_path is None
    merged = {}
    for path in (reg_path, ov_path):
        if not path.exists():
            continue
        for e in _load_json(path).get("settings", []):
            if filter_retired_q4lite and path == reg_path:
                e = _apply_retired_q4lite_filter(e)
            merged[e["name"]] = e
    return [merged[k] for k in sorted(merged)]


def register_key_problems(register_path: Path | None = None, fork_path: Path | None = None) -> list[str]:
    """Reject unexpected top-level keys in the base register or fork overlay."""
    reg_path = REGISTER if register_path is None else register_path
    ov_path = FORK_REGISTER if fork_path is None else fork_path
    problems = []
    for path, allowed in ((reg_path, REGISTER_KEYS), (ov_path, FORK_REGISTER_KEYS)):
        if not path.exists():
            continue
        doc = _load_json(path)
        label = _rel(path) if path.is_relative_to(ROOT) else str(path)
        for key in sorted(set(doc) - allowed):
            problems.append(f"{label}: unexpected top-level key {key!r}")
    return problems


def settings_page_problems(entries=None, page_path: Path | None = None, *,
                           fork_entries=None, fork_page_path: Path | None = None,
                           check_upstream_exact: bool | None = None) -> list[str]:
    """Verify docs/SETTINGS.md and docs/SETTINGS_FORK.md.

    - docs/SETTINGS_FORK.md (when fork entries exist) must exist and match render_fork_page(fork_entries).
    - docs/SETTINGS.md must exist, must not contain any fork-only setting names, and when check_upstream_exact
      is True (default when page_path is passed explicitly or no fork register exists) must match render_page(base_entries).
      In fork overlay mode, upstream docs/SETTINGS.md is kept untouched at the upstream base commit to avoid merge conflicts.
    """
    problems: list[str] = []
    base_entries = load_base_register_entries() if entries is None else entries
    f_entries = load_fork_register_entries() if fork_entries is None else fork_entries
    base_path = (ROOT / SETTINGS_PAGE) if page_path is None else page_path
    fork_path = (ROOT / FORK_SETTINGS_PAGE) if fork_page_path is None else fork_page_path
    strict_base = (page_path is not None or not f_entries) if check_upstream_exact is None else check_upstream_exact

    try:
        actual = base_path.read_text(encoding="utf-8")
    except OSError:
        problems.append(f"{SETTINGS_PAGE} is missing (run: python tools/settings_register.py --docs --upstream-docs)")
    else:
        base_names = {e["name"] for e in base_entries}
        fork_only_names = sorted({e["name"] for e in f_entries if e["name"] not in base_names})
        leaked = [nm for nm in fork_only_names if f"`{nm}`" in actual]
        if leaked:
            problems.append(
                f"{SETTINGS_PAGE} contains fork-only setting(s) ({', '.join(leaked[:5])}); "
                f"fork settings belong in {FORK_SETTINGS_PAGE}"
            )
        if strict_base:
            expected = render_page(base_entries)
            if actual != expected:
                problems.append(f"{SETTINGS_PAGE} is out of date (run: python tools/settings_register.py --docs --upstream-docs)")

    if f_entries or fork_page_path is not None:
        expected_fork = render_fork_page(f_entries)
        try:
            actual_fork = fork_path.read_text(encoding="utf-8")
        except OSError:
            problems.append(f"{FORK_SETTINGS_PAGE} is missing (run: python tools/settings_register.py --docs)")
        else:
            if actual_fork != expected_fork:
                problems.append(f"{FORK_SETTINGS_PAGE} is out of date (run: python tools/settings_register.py --docs)")

    return problems


def read_path_problems(entries=None, root: Path | None = None) -> list[str]:
    """Verify that every non-retired setting's reads[].file path exists on disk."""
    base = ROOT if root is None else root
    problems = []
    seen = set()
    for e in (load_register_entries() if entries is None else entries):
        if e.get("status") == "retired" and e.get("retired_in"):
            continue
        name = e.get("name", "?")
        for r in e.get("reads") or []:
            rel = r.get("file")
            if not rel:
                continue
            key = (name, rel)
            if key in seen:
                continue
            seen.add(key)
            if not (base / rel).exists():
                problems.append(f"{name}: missing reads[].file {rel}")
    return problems


def fork_register_problems(fork_path: Path | None = None, *, engine_reads=None, doc_mentions=None) -> list[str]:
    """Verify terminal/data/settings-register-fork.json reads and doc_mentions name the same files as a fresh --no-git scan,
    and fail if any non-retired fork setting has empty doc_mentions. Upstream settings-register.json is untouched.

    Line numbers are compared by file only: an edit that moves a line in README.md or dflash2.cpp must not fail the docs
    check. A read or a mention that moves to another file (or disappears) still does."""
    ov_path = FORK_REGISTER if fork_path is None else fork_path
    if not ov_path.exists():
        return []
    entries = _load_json(ov_path).get("settings", [])
    if not entries:
        return []
    label = _rel(ov_path) if ov_path.is_relative_to(ROOT) else str(ov_path)
    reads_map = engine_reads if engine_reads is not None else scan_engine()[0]
    names = {e["name"] for e in entries}
    docs_map = doc_mentions if doc_mentions is not None else scan_docs(names)
    problems = []
    for e in entries:
        name = e["name"]
        if e.get("status") == "retired":
            continue
        expected_reads = sorted({(s["file"], s["backend"], s["fn"]) for s in reads_map.get(name, [])})
        actual_reads = sorted({(s.get("file"), s.get("backend"), s.get("fn")) for s in (e.get("reads") or [])})
        if actual_reads != expected_reads:
            problems.append(f"{name}: stale reads in {label} (run: python tools/settings_register.py --fork --no-git)")
        expected_docs = sorted({m.rsplit(":", 1)[0] for m in docs_map.get(name, [])})
        actual_docs = sorted({m.rsplit(":", 1)[0] for m in (e.get("doc_mentions") or [])})
        if not actual_docs:
            problems.append(f"{name}: non-retired fork setting has empty doc_mentions in {label}")
        if actual_docs != expected_docs:
            problems.append(f"{name}: stale doc_mentions in {label} (run: python tools/settings_register.py --fork --no-git)")
        missing_prov = [k for k in ("first_commit", "first_date", "last_commit", "last_date") if not e.get(k)]
        if missing_prov:
            problems.append(
                f"{name}: missing provenance ({', '.join(missing_prov)}) in {label} "
                f"(commit the change first, then run: python tools/settings_register.py --fork)"
            )
    return problems


def build(with_git=True):
    reads, esets = scan_engine()
    names = set(reads)
    lsets, lreads, lnamed = scan_launch(names)
    edefs = scan_engine_defaults(names)
    docs = scan_docs(names)
    git = scan_git(names) if with_git else {}
    try:
        old = {e["name"]: e for e in load_register_entries()}
    except (OSError, ValueError, KeyError):
        old = {}
    entries = []
    for nm in sorted(names):
        sites = reads[nm]
        kind, dstate, dflt = _merge_parse(sites)
        backends = sorted({s["backend"] for s in sites})
        e = {
            "name": nm,
            "backends": backends,
            "reads": [{"file": s["file"], "line": s["line"], "backend": s["backend"], "fn": s["fn"]} for s in sites],
            "parse": kind,
            "default_state": dstate,
            "code_default": dflt,
            "engine_sets": esets.get(nm, []),
            "engine_defaults": edefs.get(nm, []),
            "launch_files": sorted(lnamed.get(nm, [])),
            "launch_sets": lsets.get(nm, []),
            "launch_reads": lreads.get(nm, []),
            "doc_mentions": docs.get(nm, []),
        }
        if with_git:
            ginfo = dict(git.get(nm, {}))
            if ginfo.get("since") is None and nm in old and old[nm].get("since"):
                ginfo["since"] = old[nm]["since"]
            e.update(ginfo)
        elif nm in old:
            for k in ("first_commit", "first_date", "since", "last_commit", "last_date"):
                if k in old[nm]:
                    e[k] = old[nm][k]
        for k in HAND_FIELDS:
            e[k] = old.get(nm, {}).get(k, "")
        entries.append(e)
    # entries that the engine no longer reads but were retired on purpose stay (status "retired" with retired_in)
    for nm, o in sorted(old.items()):
        if nm not in names and o.get("status") == "retired" and o.get("retired_in"):
            entries.append(o)
    entries.sort(key=lambda e: e["name"])
    doc = {"version": 1, "scanned": list(ENGINE_DIRS), "launch": list(LAUNCH_PATHS), "statuses": list(STATUSES), "settings": entries}
    kept = launch_settings()                                      # hand-kept: never written by the scan
    if kept:
        doc[LAUNCH_KEY] = kept
    return doc


def launch_settings(doc=None) -> list[dict]:
    """The hand-kept `launch_settings` entries of the register (flags and Python-side variables of a model family)."""
    if doc is not None:
        return list(doc.get(LAUNCH_KEY) or [])
    out = list(_load_json(REGISTER).get(LAUNCH_KEY) or [])
    if FORK_REGISTER.exists():
        out.extend(_load_json(FORK_REGISTER).get(LAUNCH_KEY) or [])
    return out


def launch_setting_problems(entries=None) -> list[str]:
    """What is wrong with the `launch_settings` entries: a missing field, an unknown kind or status, a retire-candidate / unsure entry with no note, or a `where` whose file does not
    contain its text (the flag or variable is not defined there any more)."""
    problems = []
    seen = set()
    for e in launch_settings() if entries is None else entries:
        name = e.get("name", "?")
        key = (name, e.get("kind"), e.get("family"))
        if key in seen:
            problems.append(f"{name}: listed twice")
        seen.add(key)
        for f in ("name", "kind", "family", "status", "note", "where"):
            if not e.get(f):
                problems.append(f"{name}: no {f}")
        if e.get("kind") not in LAUNCH_KINDS:
            problems.append(f"{name}: kind {e.get('kind')!r} is not one of {', '.join(LAUNCH_KINDS)}")
        if e.get("status") not in STATUSES:
            problems.append(f"{name}: status {e.get('status')!r} is not one of {', '.join(STATUSES)}")
        for rel, text in (e.get("where") or {}).items():
            path = ROOT / rel
            try:
                found = text in path.read_text(encoding="utf-8")
            except OSError:
                found = False
            if not found:
                problems.append(f"{name}: {rel} does not contain {text!r}")
    return problems


def write(doc, path: Path | None = None):
    target = REGISTER if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def build_fork_doc(full_doc: dict) -> dict:
    """Extract fork-only settings (entries not in REGISTER, already in FORK_REGISTER, or NCX_*) into a fork overlay doc."""
    base_names = {e["name"] for e in _load_json(REGISTER).get("settings", [])}
    fork_doc_old = _load_json(FORK_REGISTER)
    fork_names = {e["name"] for e in fork_doc_old.get("settings", [])}
    entries = [e for e in full_doc["settings"] if e["name"] in fork_names or e["name"] not in base_names or e["name"].startswith("NCX_")]
    doc = {"version": 1, "settings": entries}
    fork_launch = list(fork_doc_old.get(LAUNCH_KEY) or [])
    if fork_launch:
        doc[LAUNCH_KEY] = fork_launch
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--names", action="store_true")
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--fork", action="store_true", help="regenerate only terminal/data/settings-register-fork.json for fork-only entries (default when the fork overlay exists)")
    ap.add_argument("--upstream", action="store_true", help="allow rewriting terminal/data/settings-register.json (use only during an upstream sync)")
    ap.add_argument("--docs", action="store_true", help="write docs/SETTINGS_FORK.md from the fork register (and docs/SETTINGS.md from the base register when not in fork overlay mode or with --upstream-docs)")
    ap.add_argument("--upstream-docs", action="store_true", help="with --docs, also overwrite upstream docs/SETTINGS.md from terminal/data/settings-register.json")
    a = ap.parse_args(argv)
    if a.fork and a.upstream:
        ap.error("--fork and --upstream cannot be used together")
    if a.names:
        print("\n".join(sorted(engine_names())))
        return 0
    if a.check:
        have = engine_names()
        entries = load_register_entries()
        base_entries = load_base_register_entries()
        fork_entries = load_fork_register_entries()
        reg = {e["name"] for e in entries}
        retired = {e["name"] for e in entries if e.get("status") == "retired" and e.get("retired_in")}   # kept on purpose: not read any more
        missing, extra = sorted(have - reg), sorted(reg - have - retired)
        for n in missing:
            print("not in the register:", n)
        for n in extra:
            print("in the register, not read by the engine:", n)
        bad = launch_setting_problems()
        for line in bad:
            print("launch_settings:", line)
        bad_keys = register_key_problems()
        for line in bad_keys:
            print("register:", line)
        bad_fork = fork_register_problems()
        for line in bad_fork:
            print("fork register:", line)
        bad_page = settings_page_problems(base_entries, fork_entries=fork_entries)
        for line in bad_page:
            print("docs:", line)
        bad_reads = read_path_problems(entries)
        for line in bad_reads:
            print("reads:", line)
        return 1 if (missing or extra or bad or bad_keys or bad_fork or bad_page or bad_reads) else 0
    if a.docs:
        base_page = ROOT / SETTINGS_PAGE
        if FORK_REGISTER.exists():
            fork_entries = load_fork_register_entries()
            (ROOT / FORK_SETTINGS_PAGE).write_text(render_fork_page(fork_entries), encoding="utf-8", newline="\n")
            print(f"wrote {ROOT / FORK_SETTINGS_PAGE}")
            if a.upstream_docs or not base_page.exists():
                base_entries = load_base_register_entries()
                base_page.write_text(render_page(base_entries), encoding="utf-8", newline="\n")
                print(f"wrote {base_page}")
        else:
            base_entries = load_base_register_entries()
            base_page.write_text(render_page(base_entries), encoding="utf-8", newline="\n")
            print(f"wrote {base_page}")
        return 0
    if a.fork or (not a.upstream and FORK_REGISTER.exists()):
        doc = build(with_git=not a.no_git)
        fdoc = build_fork_doc(doc)
        write(fdoc, FORK_REGISTER)
        print(f"wrote {FORK_REGISTER} with {len(fdoc['settings'])} fork settings")
        return 0
    doc = build(with_git=not a.no_git)
    if FORK_REGISTER.exists():
        fdoc = build_fork_doc(doc)
        fork_names = {e["name"] for e in fdoc["settings"]}
        base_doc = dict(doc)
        base_doc["settings"] = [e for e in doc["settings"] if e["name"] not in fork_names]
        base_launch = list(_load_json(REGISTER).get(LAUNCH_KEY) or [])
        if base_launch:
            base_doc[LAUNCH_KEY] = base_launch
        elif LAUNCH_KEY in base_doc:
            del base_doc[LAUNCH_KEY]
        write(base_doc, REGISTER)
        write(fdoc, FORK_REGISTER)
        print(f"wrote {REGISTER} with {len(base_doc['settings'])} settings and {FORK_REGISTER} with {len(fdoc['settings'])} fork settings")
        return 0
    write(doc)
    print(f"wrote {REGISTER} with {len(doc['settings'])} settings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
