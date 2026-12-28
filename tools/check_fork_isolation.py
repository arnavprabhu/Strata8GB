#!/usr/bin/env python3
"""Pull-request fork-isolation gate for Strata8GB.

    python3 tools/check_fork_isolation.py --base origin/main --head HEAD

Compares a pull request diff (`merge_base..head`) against the tracked upstream
Niko1221/Strata commit (parsed from docs/QWEN4_8GB.md, docs/NEMOCHONK_8GB.md,
and README.md, or passed via --upstream-commit).

Fails (exit 1) unless an approved upstream-sync bypass is active when the PR:
  1. Edits `terminal/data/settings-register.json` directly (fork settings belong
     in `terminal/data/settings-register-fork.json` via `python tools/settings_register.py`).
  2. Touches a previously unmodified upstream file (a path present in the tracked
     upstream commit that was NOT already modified on the merge base) without an
     allowlist entry in `tools/fork_isolation_allowlist.json`.
  3. Flips an upstream runtime default (env-var default state/value, engine
     default-table entry, boolean option default, or removal of a runtime
     feature gate) in any upstream file without an allowlist entry.

Existing upstream modifications already on the merge base are grandfathered for
the file-touch check so unrelated PRs do not break immediately, while still
being reported in the summary and checked for runtime default flips.

Standard library only; no GPU, no model weights, no network calls.
Exit codes: 0 = pass (or approved upstream-sync bypass), 1 = policy violation,
2 = usage / git error.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_8gb_metadata as meta  # noqa: E402
import settings_register as sr  # noqa: E402

UPSTREAM_SETTINGS_REGISTER = "terminal/data/settings-register.json"
DEFAULT_ALLOWLIST = HERE / "fork_isolation_allowlist.json"
ENGINE_CODE_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hh", ".inl", ".metal", ".mm")
NON_ENGINE_DIRS = ("terminal", "app")
NON_ENGINE_CODE_EXTS = (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".rs", ".sh", ".ps1", ".bat", ".cmd")

_DEFAULT_TABLE_RE = re.compile(r'\{\s*"(STRATA_[A-Z0-9_]+)"\s*,\s*"([^"]*)"\s*\}')
_SET_DFLT_RE = re.compile(r'\bset_\w*dflt\s*\(\s*"(STRATA_[A-Z0-9_]+)"\s*,\s*"([^"]*)"\s*\)')
_BOOL_DEFAULT_RE = re.compile(r'^\s*(?:(?:static|inline|constexpr|const)\s+)*bool\s+([A-Za-z_]\w*)\s*=\s*(true|false)\s*;')
_ASSIGN_RE = re.compile(r'^\s*(?:(?:const|static)\s+bool\s+)?([A-Za-z_]\w*)\s*=\s*(.+?)\s*;')
_GATE_GUARD_RE = re.compile(r'^\s*(?:if|else\s+if|return)\b(.+)')
_RUNTIME_GATE_RE = re.compile(r'\b(?:\w+::)?(\w*(?:_on|_enabled|env_on|env_flag|getenv))\s*\(')
_CALL_NAME_RE = re.compile(r'(?:\b[A-Za-z_]\w*::)*([A-Za-z_]\w*)\s*\(')
_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_CPP_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "return", "sizeof", "alignof", "decltype",
    "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast", "catch", "noexcept",
})
_CMAKE_OPTION_RE = re.compile(
    r'\boption\s*\(\s*(STRATA_[A-Z0-9_]+)\s+"[^"]*"\s+([^\s)]+)\s*\)',
    re.IGNORECASE | re.DOTALL,
)
_CMAKE_CACHE_SET_RE = re.compile(
    r'\bset\s*\(\s*(STRATA_[A-Z0-9_]+)\s+([^\s)]+)\s+CACHE\s+(BOOL|STRING|FILEPATH|PATH)\b',
    re.IGNORECASE | re.DOTALL,
)
_PY_ENV_READ_RE = re.compile(
    r'(?:\bos\.environ|\bos\.getenv|\benviron|\benv)(?:\.get)?\s*\(\s*["\'](STRATA_[A-Z0-9_]+)["\'](?:\s*,\s*([^)\n]+))?\s*\)'
)
_JS_ENV_READ_RE = re.compile(
    r'(?:\bprocess\.)?\benv(?:\.(STRATA_[A-Z0-9_]+)|\[\s*["\'](STRATA_[A-Z0-9_]+)["\']\s*\])'
)
_RUST_ENV_READ_RE = re.compile(r'\benv::var(?:_os)?\s*\(\s*"(STRATA_[A-Z0-9_]+)"\s*\)')
_SHELL_ENV_DEFAULT_RE = re.compile(r'\$\{(STRATA_[A-Z0-9_]+):-([^}]*)\}')


def _git(root: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return proc


def discover_upstream_commit(root: Path) -> str | None:
    """Parse the tracked upstream commit from Strata8GB docs (same patterns as check_8gb_metadata.py)."""
    found: list[str] = []
    for rel in ("docs/QWEN4_8GB.md", "docs/NEMOCHONK_8GB.md", "README.md"):
        p = root / rel
        if p.exists():
            found.extend(meta.parse_doc_commits(p.read_text(encoding="utf-8", errors="replace")))
    if not found:
        return None
    return max(set(found), key=len)


def load_allowlist(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "sync_labels": ["upstream-sync"], "allowed_upstream_files": [], "allowed_default_flips": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "version": data.get("version", 1),
        "sync_labels": [str(x).strip().lower() for x in (data.get("sync_labels") or ["upstream-sync"]) if str(x).strip()],
        "allowed_upstream_files": list(data.get("allowed_upstream_files") or []),
        "allowed_default_flips": list(data.get("allowed_default_flips") or []),
    }


def _allowlisted_paths(allowlist: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for entry in allowlist.get("allowed_upstream_files") or []:
        if isinstance(entry, str):
            out[entry] = {"path": entry, "reason": ""}
        elif isinstance(entry, dict) and entry.get("path"):
            out[str(entry["path"])] = entry
    return out


def _allowlisted_flips(allowlist: dict) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for entry in allowlist.get("allowed_default_flips") or []:
        if isinstance(entry, dict) and entry.get("path") and entry.get("symbol"):
            out.add((str(entry["path"]), str(entry["symbol"])))
    return out


def _is_engine_file(path: str) -> bool:
    return any(path == d or path.startswith(d + "/") for d in sr.ENGINE_DIRS)


def _is_engine_code_file(path: str) -> bool:
    return _is_engine_file(path) and path.endswith(ENGINE_CODE_EXTS)


def _is_cmake_file(path: str) -> bool:
    return path == "CMakeLists.txt" or path.endswith("/CMakeLists.txt") or path.endswith(".cmake")


def _is_test_path(path: str) -> bool:
    parts = path.split("/")
    if any(p in ("tests", "test", "node_modules", "__pycache__") for p in parts[:-1]):
        return True
    base = parts[-1]
    if base == "conftest.py" or base.startswith("test_") or base.endswith("_test.py"):
        return True
    if ".test." in base or ".spec." in base:
        return True
    return False


def _is_non_engine_runtime_file(path: str) -> bool:
    if not any(path == d or path.startswith(d + "/") for d in NON_ENGINE_DIRS):
        return False
    if _is_test_path(path):
        return False
    return path.endswith(NON_ENGINE_CODE_EXTS)


def _is_scannable_default_file(path: str) -> bool:
    return _is_engine_code_file(path) or _is_cmake_file(path) or _is_non_engine_runtime_file(path)


def _analyze_cpp_flag_expr(text: str) -> str | None:
    t = re.sub(r"\s+", " ", text)
    on = bool(
        re.search(r"(?:==\s*(?:nullptr|NULL)|!\s*\w+)\s*\|\|\s*\w+\[0\]\s*==\s*'\\0'\s*\|\|\s*\w+\[0\]\s*!=\s*'0'", t)
        or re.search(r"(?:==\s*(?:nullptr|NULL)|!\s*\w+)\s*\|\|\s*\(?\w+(?:\[0\]|\s*\[\s*0\s*\])\s*!=\s*'0'", t)
        or re.search(r"!\(\s*\w+\s*&&\s*\w+\[0\]\s*==\s*'0'\s*\)", t)
        or re.search(r"(?:==\s*(?:nullptr|NULL)|!\s*\w+)\s*\|\|\s*std::strcmp\(\s*\w+\s*,\s*\"0\"\s*\)\s*!=\s*0", t)
    )
    off = bool(
        re.search(r"!=\s*(?:nullptr|NULL)\s*&&\s*\w+\[0\]\s*!=\s*'\\0'\s*&&\s*\w+\[0\]\s*!=\s*'0'", t)
        or re.search(r"\b\w+\s*&&\s*\w+\[0\]\s*!=\s*'\\0'\s*&&\s*\w+\[0\]\s*!=\s*'0'", t)
        or re.search(r"!=\s*(?:nullptr|NULL)\s*&&\s*\(?\w+\[0\]\s*!=\s*'0'", t)
        or re.search(r"\b\w+\s*&&\s*\w+\[0\]\s*(?:!=\s*'0'|==\s*'1')", t)
    )
    if on and not off:
        return "on"
    if off and not on:
        return "off"
    return None


def _find_cpp_function_bodies(text: str, func_name: str, *, max_body_chars: int = 8192) -> list[str]:
    """Extract brace-balanced bodies of C/C++ function definitions named `func_name`."""
    bodies: list[str] = []
    if not text or not func_name or len(func_name) <= 2 or func_name in _CPP_KEYWORDS:
        return bodies
    n = len(text)
    flen = len(func_name)
    search_pos = 0
    while search_pos < n:
        hit = text.find(func_name, search_pos)
        if hit < 0:
            break
        search_pos = hit + flen
        # Whole-identifier check before func_name
        if hit > 0 and (text[hit - 1].isalnum() or text[hit - 1] == "_"):
            continue
        # Must be followed by optional horizontal whitespace then '('
        p = search_pos
        while p < n and text[p] in (" ", "\t"):
            p += 1
        if p >= n or text[p] != "(":
            continue
        # Check line prefix looks like a function definition (has return type/qualifiers, not a call/comment/keyword)
        line_start = text.rfind("\n", 0, hit) + 1
        prefix = text[line_start:hit].strip()
        if not prefix or prefix.startswith(("//", "/*", "*")):
            continue
        if prefix.endswith(("return", "=", "(", ",", ".", "->", "!", "&&", "||", "?", ":")):
            continue
        first_tok = prefix.split(None, 1)[0]
        if first_tok in _CPP_KEYWORDS:
            continue
        # Balance parameter list (...) within a bounded window
        idx = p  # at '('
        paren_limit = min(n, idx + 1024)
        depth = 0
        while idx < paren_limit:
            ch = text[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    idx += 1
                    break
            idx += 1
        else:
            continue
        # Scan past trailing qualifiers (const, noexcept, -> type, etc.) until '{' or ';'
        body_start = -1
        qual_limit = min(n, idx + 256)
        while idx < qual_limit:
            ch = text[idx]
            if ch == "{":
                body_start = idx
                break
            if ch == ";":
                break
            if ch == "/" and idx + 1 < n and text[idx + 1] == "/":
                nl = text.find("\n", idx)
                idx = n if nl < 0 else nl + 1
                continue
            if ch == "/" and idx + 1 < n and text[idx + 1] == "*":
                end = text.find("*/", idx + 2)
                idx = n if end < 0 else end + 2
                continue
            idx += 1
        if body_start < 0:
            continue
        # Extract brace-balanced body within max_body_chars
        brace_depth = 0
        pos = body_start
        body_limit = min(n, body_start + max_body_chars)
        in_str: str | None = None
        while pos < body_limit:
            ch = text[pos]
            if in_str is not None:
                if ch == "\\" and pos + 1 < body_limit:
                    pos += 2
                    continue
                if ch == in_str:
                    in_str = None
                pos += 1
                continue
            if ch in ('"', "'"):
                in_str = ch
                pos += 1
                continue
            if ch == "/" and pos + 1 < body_limit and text[pos + 1] == "/":
                nl = text.find("\n", pos, body_limit)
                pos = body_limit if nl < 0 else nl + 1
                continue
            if ch == "/" and pos + 1 < body_limit and text[pos + 1] == "*":
                end = text.find("*/", pos + 2, body_limit)
                pos = body_limit if end < 0 else end + 2
                continue
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    bodies.append(text[body_start:pos + 1])
                    break
            pos += 1
    return bodies


def _resolve_local_includes(
    path: str,
    text: str,
    read_file: Callable[[str], str] | None,
) -> list[tuple[str, str]]:
    """Resolve `#include "..."` directives to (repo_path, file_text) pairs."""
    if not read_file or not text:
        return []
    resolved: list[tuple[str, str]] = []
    seen: set[str] = set()
    parent_dir = posixpath.dirname(path)
    for m in _LOCAL_INCLUDE_RE.finditer(text):
        inc = m.group(1).strip()
        if not inc:
            continue
        candidates = []
        if parent_dir:
            candidates.append(posixpath.normpath(posixpath.join(parent_dir, inc)))
        else:
            candidates.append(posixpath.normpath(inc))
        for base_dir in sr.ENGINE_DIRS:
            candidates.append(posixpath.normpath(posixpath.join(base_dir, inc)))
        for cand in candidates:
            if cand in seen or cand.startswith(".."):
                continue
            content = read_file(cand)
            if content:
                seen.add(cand)
                resolved.append((cand, content))
                break
    return resolved


def _extract_called_functions(expr: str) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for m in _CALL_NAME_RE.finditer(expr):
        fn = m.group(1)
        if fn in _CPP_KEYWORDS or fn in seen:
            continue
        seen.add(fn)
        names.append(fn)
    return names


def _analyze_env_default(
    lines: list[str],
    idx: int,
    name: str,
    fn: str,
    col: int,
    *,
    full_text: str | None = None,
    body_cache: dict[str, list[str]] | None = None,
) -> tuple[str | None, str | None]:
    """Return (default_state, code_default) for one env-read call site."""
    kind, dstate, dflt = sr._analyze(lines, idx, name, fn, col)
    if kind == "flag" and dstate is None:
        win = [lines[idx][col:]]
        for k in range(1, 4):
            if idx + k < len(lines):
                win.append(lines[idx + k])
        dstate = _analyze_cpp_flag_expr(" ".join(win))
    if dstate is None and dflt is None and full_text:
        # Handle single-hop resolver wrappers like `slot_copy_direct_resolve(std::getenv("STRATA_..."))`
        prefix = re.sub(r'(?:\b[A-Za-z_]\w*::)+$', '', lines[idx][:col])
        wm = re.search(r'(?:\b[A-Za-z_]\w*::)*([A-Za-z_]\w*)\s*\(\s*$', prefix)
        helper_name = wm.group(1) if wm and len(wm.group(1)) > 2 and wm.group(1) not in _CPP_KEYWORDS else None
        if helper_name is None:
            # Also check `const char* v = std::getenv(...); return resolve(v);`
            vm = re.search(r'\b([A-Za-z_]\w*)\s*=\s*$', prefix)
            if vm:
                var = vm.group(1)
                win_next = "\n".join(lines[idx + 1:min(len(lines), idx + 3)])
                cm = re.search(
                    rf'(?:return\s+|=\s*)(?:\b[A-Za-z_]\w*::)*([A-Za-z_]\w*)\s*\(\s*{re.escape(var)}\s*\)',
                    win_next,
                )
                if cm and len(cm.group(1)) > 2 and cm.group(1) not in _CPP_KEYWORDS:
                    helper_name = cm.group(1)
        if helper_name:
            if body_cache is not None:
                if helper_name not in body_cache:
                    body_cache[helper_name] = _find_cpp_function_bodies(full_text, helper_name)
                bodies = body_cache[helper_name]
            else:
                bodies = _find_cpp_function_bodies(full_text, helper_name)
            for body in bodies:
                inferred = _analyze_cpp_flag_expr(body)
                if inferred is not None:
                    dstate = inferred
                    break
    return dstate, dflt


def _extract_env_defaults(text: str) -> dict[str, tuple[str | None, str | None]]:
    """Map setting name -> (default_state, code_default) for all STRATA_* / upstream NCX_* reads in C/C++ text."""
    lines = text.split("\n")
    per_name: dict[str, list[tuple[str | None, str | None]]] = collections.defaultdict(list)
    body_cache: dict[str, list[str]] = {}
    for i, line in enumerate(lines):
        matches = []
        if "STRATA_" in line:
            matches.extend(sr.CALL_RE.finditer(line))
            matches.extend(sr.SECOND_RE.finditer(line))
        if "NCX_" in line:
            for m in sr.NCX_CALL_RE.finditer(line):
                if m.group(2) in sr.UPSTREAM_NCX_NAMES:
                    matches.append(m)
        for m in matches:
            fn, name = m.group(1), m.group(2)
            if sr.WRITE_FN_RE.search(fn):
                continue
            per_name[name].append(
                _analyze_env_default(lines, i, name, fn, m.start(), full_text=text, body_cache=body_cache)
            )
    return _merge_default_pairs(per_name)


def _merge_default_pairs(
    per_name: dict[str, list[tuple[str | None, str | None]]],
) -> dict[str, tuple[str | None, str | None]]:
    merged: dict[str, tuple[str | None, str | None]] = {}
    for name, pairs in per_name.items():
        states = [s for s, _ in pairs if s is not None]
        dflts = [d for _, d in pairs if d is not None]
        dstate = collections.Counter(states).most_common(1)[0][0] if states else None
        dflt = collections.Counter(dflts).most_common(1)[0][0] if dflts else None
        merged[name] = (dstate, dflt)
    return merged


def _strip_cmake_comments(text: str) -> str:
    out_lines: list[str] = []
    for line in text.splitlines():
        in_quote = False
        cut = len(line)
        for idx, ch in enumerate(line):
            if ch == '"' and (idx == 0 or line[idx - 1] != "\\"):
                in_quote = not in_quote
            elif ch == "#" and not in_quote:
                cut = idx
                break
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _normalize_cmake_val(raw: str, *, is_bool: bool = True) -> tuple[str | None, str | None]:
    val = raw.strip().strip('"').strip("'")
    up = val.upper()
    if is_bool:
        if up in ("ON", "TRUE", "YES", "1"):
            return "on", "ON"
        if up in ("OFF", "FALSE", "NO", "0"):
            return "off", "OFF"
    return None, val


def _extract_cmake_defaults(text: str) -> dict[str, tuple[str | None, str | None]]:
    cleaned = _strip_cmake_comments(text)
    per_name: dict[str, list[tuple[str | None, str | None]]] = collections.defaultdict(list)
    for m in _CMAKE_OPTION_RE.finditer(cleaned):
        per_name[m.group(1)].append(_normalize_cmake_val(m.group(2), is_bool=True))
    for m in _CMAKE_CACHE_SET_RE.finditer(cleaned):
        per_name[m.group(1)].append(_normalize_cmake_val(m.group(2), is_bool=(m.group(3).upper() == "BOOL")))
    return _merge_default_pairs(per_name)


def _classify_literal_default(raw: str) -> tuple[str | None, str | None]:
    val = raw.strip()
    if not val:
        return None, None
    if val in ("True", "true"):
        return "on", "true"
    if val in ("False", "false"):
        return "off", "false"
    if val in ("None", "null", "undefined"):
        return None, None
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        inner = val[1:-1]
        low = inner.strip().lower()
        if low in ("1", "true", "on", "yes"):
            return "on", inner
        if low in ("0", "false", "off", "no", ""):
            return "off", inner
        return None, inner
    if re.fullmatch(r"-?\d+(?:\.\d+)?", val):
        if val == "1":
            return "on", val
        if val == "0":
            return "off", val
        return None, val
    return None, None


def _extract_python_defaults(text: str) -> dict[str, tuple[str | None, str | None]]:
    lines = text.splitlines()
    per_name: dict[str, list[tuple[str | None, str | None]]] = collections.defaultdict(list)
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("#") or "STRATA_" not in line:
            continue
        for m in _PY_ENV_READ_RE.finditer(line):
            name = m.group(1)
            default_arg = m.group(2)
            tail = line[m.end():]
            if i + 1 < len(lines) and (line.rstrip().endswith("\\") or tail.count("(") > tail.count(")")):
                tail = tail + " " + lines[i + 1]
            dstate, dflt = (None, None)
            if default_arg is not None:
                dstate, dflt = _classify_literal_default(default_arg)
            # Check trailing `or "1"` / `or "0"` before comparison
            or_m = re.match(r'\s*\)\s*or\s+([^)\s,;]+)|\s*or\s+([^)\s,;]+)', tail)
            if or_m:
                or_lit = or_m.group(1) or or_m.group(2)
                or_state, or_dflt = _classify_literal_default(or_lit)
                if or_state is not None or or_dflt is not None:
                    dstate, dflt = or_state, or_dflt
            # Comparison operators on the read expression
            if re.search(r'(?:\.(?:strip|lower)\(\))*\s*!=\s*["\'](?:0|false|off|no)["\']', tail, re.IGNORECASE) or re.search(
                r'(?:\.(?:strip|lower)\(\))*\s*not\s+in\s*\([^)]*["\']0["\']', tail, re.IGNORECASE
            ):
                if dstate != "off":
                    dstate = "on"
            elif re.search(r'(?:\.(?:strip|lower)\(\))*\s*==\s*["\'](?:1|true|on|yes)["\']', tail, re.IGNORECASE) or re.search(
                r'(?:\.(?:strip|lower)\(\))*\s*in\s*\([^)]*["\']1["\']', tail, re.IGNORECASE
            ):
                if dstate != "on":
                    dstate = "off"
            per_name[name].append((dstate, dflt))
    return _merge_default_pairs(per_name)


def _extract_js_defaults(text: str) -> dict[str, tuple[str | None, str | None]]:
    lines = text.splitlines()
    per_name: dict[str, list[tuple[str | None, str | None]]] = collections.defaultdict(list)
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("//") or "STRATA_" not in line:
            continue
        for m in _JS_ENV_READ_RE.finditer(line):
            name = m.group(1) or m.group(2)
            tail = line[m.end():]
            # Ignore assignments like `process.env.STRATA_X = '1'`
            if re.match(r'\s*=(?!=)', tail):
                continue
            dstate, dflt = (None, None)
            fb_m = re.match(r'\s*(?:\?\?|\|\|)\s*([^,;)\]}]+)', tail)
            if fb_m:
                dstate, dflt = _classify_literal_default(fb_m.group(1).strip())
            if re.search(r'\s*!==?\s*["\'](?:0|false|off|no)["\']', tail, re.IGNORECASE):
                if dstate != "off":
                    dstate = "on"
            elif re.search(r'\s*===?\s*["\'](?:1|true|on|yes)["\']', tail, re.IGNORECASE):
                if dstate != "on":
                    dstate = "off"
            per_name[name].append((dstate, dflt))
    return _merge_default_pairs(per_name)


def _extract_rust_defaults(text: str) -> dict[str, tuple[str | None, str | None]]:
    lines = text.splitlines()
    per_name: dict[str, list[tuple[str | None, str | None]]] = collections.defaultdict(list)
    for i, line in enumerate(lines):
        if line.lstrip().startswith("//") or "STRATA_" not in line:
            continue
        for m in _RUST_ENV_READ_RE.finditer(line):
            name = m.group(1)
            win = " ".join(lines[i:min(len(lines), i + 3)])
            dstate, dflt = (None, None)
            if re.search(r'\.unwrap_or\(\s*true\s*\)|\.unwrap_or_else\([^)]*(?:true|"1")', win):
                dstate = "on"
            elif re.search(r'\.unwrap_or\(\s*false\s*\)|\.unwrap_or_else\([^)]*(?:false|"0")', win):
                dstate = "off"
            per_name[name].append((dstate, dflt))
    return _merge_default_pairs(per_name)


def _extract_shell_defaults(text: str) -> dict[str, tuple[str | None, str | None]]:
    per_name: dict[str, list[tuple[str | None, str | None]]] = collections.defaultdict(list)
    for line in text.splitlines():
        if line.lstrip().startswith("#") or "STRATA_" not in line:
            continue
        for m in _SHELL_ENV_DEFAULT_RE.finditer(line):
            name, raw = m.group(1), m.group(2).strip()
            low = raw.lower()
            if low in ("1", "true", "on", "yes"):
                per_name[name].append(("on", raw))
            elif low in ("0", "false", "off", "no", ""):
                per_name[name].append(("off", raw))
            else:
                per_name[name].append((None, raw))
    return _merge_default_pairs(per_name)


def _extract_file_defaults(path: str, text: str) -> dict[str, tuple[str | None, str | None]]:
    if not text:
        return {}
    if _is_engine_code_file(path):
        return _extract_env_defaults(text)
    if _is_cmake_file(path):
        return _extract_cmake_defaults(text)
    if path.endswith(".py"):
        return _extract_python_defaults(text)
    if path.endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx")):
        return _extract_js_defaults(text)
    if path.endswith(".rs"):
        return _extract_rust_defaults(text)
    if path.endswith((".sh", ".ps1", ".bat", ".cmd")):
        return _extract_shell_defaults(text)
    return {}


def _parse_hunks(diff_text: str) -> list[tuple[list[str], list[str]]]:
    """Return list of (removed_lines, added_lines) for each hunk in a unified -U0 diff."""
    hunks: list[tuple[list[str], list[str]]] = []
    rem: list[str] = []
    add: list[str] = []
    in_hunk = False
    for line in diff_text.splitlines():
        if line.startswith("@@ "):
            if in_hunk:
                hunks.append((rem, add))
            rem, add = [], []
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("-") and not line.startswith("---"):
            rem.append(line[1:])
        elif line.startswith("+") and not line.startswith("+++"):
            add.append(line[1:])
    if in_hunk:
        hunks.append((rem, add))
    return hunks


def detect_default_flips_in_file(
    path: str,
    base_text: str,
    head_text: str,
    diff_text: str,
    *,
    read_head_file: Callable[[str], str] | None = None,
    check_env: bool = True,
) -> list[dict]:
    """Detect runtime default flips in one file (engine or non-engine)."""
    if not _is_scannable_default_file(path):
        return []

    flips: list[dict] = []
    seen: set[tuple[str, str]] = set()

    # 1. Same-file env/option default changes & new default-on switches (when called standalone)
    if check_env:
        base_env = _extract_file_defaults(path, base_text)
        head_env = _extract_file_defaults(path, head_text)
        for name in sorted(set(base_env) & set(head_env)):
            b_state, b_dflt = base_env[name]
            h_state, h_dflt = head_env[name]
            if (b_state, b_dflt) != (h_state, h_dflt):
                key = (path, name)
                if key not in seen:
                    seen.add(key)
                    flips.append({
                        "path": path,
                        "symbol": name,
                        "kind": "env-default",
                        "detail": f"{name}: default changed from (state={b_state}, value={b_dflt}) to (state={h_state}, value={h_dflt})",
                    })
        for name in sorted(set(head_env) - set(base_env)):
            h_state, h_dflt = head_env[name]
            if h_state == "on":
                key = (path, name)
                if key not in seen:
                    seen.add(key)
                    flips.append({
                        "path": path,
                        "symbol": name,
                        "kind": "new-default-on",
                        "detail": f"{name}: newly introduced switch defaults to enabled (state={h_state}, value={h_dflt})",
                    })

    if not _is_engine_code_file(path):
        return flips

    # Lazily resolve local #include headers for single-hop helper gate resolution
    included_headers: list[tuple[str, str]] | None = None

    def _expr_has_runtime_gate(expr: str) -> bool:
        nonlocal included_headers
        if _RUNTIME_GATE_RE.search(expr):
            return True
        helpers = _extract_called_functions(expr)
        if not helpers:
            return False
        for helper in helpers:
            for body in _find_cpp_function_bodies(head_text, helper):
                if _RUNTIME_GATE_RE.search(body):
                    return True
        if read_head_file is not None:
            if included_headers is None:
                included_headers = _resolve_local_includes(path, head_text, read_head_file)
            for helper in helpers:
                for _, hdr_text in included_headers:
                    for body in _find_cpp_function_bodies(hdr_text, helper):
                        if _RUNTIME_GATE_RE.search(body):
                            return True
        return False

    # 2. Diff-hunk checks: default tables, set_*_dflt, boolean defaults, runtime gate removal
    for rem_lines, add_lines in _parse_hunks(diff_text):
        rem_dflts: set[tuple[str, str]] = set()
        for ln in rem_lines:
            for rx in (_DEFAULT_TABLE_RE, _SET_DFLT_RE):
                for m in rx.finditer(ln):
                    rem_dflts.add((m.group(1), m.group(2)))
        for ln in add_lines:
            for rx in (_DEFAULT_TABLE_RE, _SET_DFLT_RE):
                for m in rx.finditer(ln):
                    pair = (m.group(1), m.group(2))
                    if pair not in rem_dflts:
                        key = (path, pair[0])
                        if key not in seen:
                            seen.add(key)
                            flips.append({
                                "path": path,
                                "symbol": pair[0],
                                "kind": "default-table",
                                "detail": f"{pair[0]}: added/changed default-table entry to {pair[1]!r}",
                            })

        rem_bools: dict[str, str] = {}
        for ln in rem_lines:
            m = _BOOL_DEFAULT_RE.match(ln)
            if m:
                rem_bools[m.group(1)] = m.group(2)
        for ln in add_lines:
            m = _BOOL_DEFAULT_RE.match(ln)
            if m and m.group(1) in rem_bools and rem_bools[m.group(1)] != m.group(2):
                var = m.group(1)
                key = (path, var)
                if key not in seen:
                    seen.add(key)
                    flips.append({
                        "path": path,
                        "symbol": var,
                        "kind": "bool-default",
                        "detail": f"{var}: boolean default flipped {rem_bools[var]} -> {m.group(2)}",
                    })

        rem_gated: dict[str, str] = {}
        for ln in rem_lines:
            m = _ASSIGN_RE.match(ln)
            if m and _RUNTIME_GATE_RE.search(m.group(2)):
                rem_gated[m.group(1)] = m.group(2)
        for ln in add_lines:
            m = _ASSIGN_RE.match(ln)
            if m and m.group(1) in rem_gated and not _expr_has_runtime_gate(m.group(2)):
                var = m.group(1)
                key = (path, var)
                if key not in seen:
                    seen.add(key)
                    flips.append({
                        "path": path,
                        "symbol": var,
                        "kind": "gate-removed",
                        "detail": f"{var}: removed runtime opt-in gate ({rem_gated[var].strip()} -> {m.group(2).strip()})",
                    })

        # Also catch removal of runtime gate guards inside `if (...)` / `return ...` statements
        rem_guard_gates: list[tuple[str, str]] = []
        for ln in rem_lines:
            gm = _GATE_GUARD_RE.match(ln)
            if gm:
                rm = _RUNTIME_GATE_RE.search(gm.group(1))
                if rm:
                    rem_guard_gates.append((rm.group(1), ln.strip()))
        if rem_guard_gates and not any(_expr_has_runtime_gate(aln) for aln in add_lines):
            for gate_fn, raw_ln in rem_guard_gates:
                key = (path, gate_fn)
                if key not in seen:
                    seen.add(key)
                    flips.append({
                        "path": path,
                        "symbol": gate_fn,
                        "kind": "gate-removed",
                        "detail": f"{gate_fn}: removed runtime opt-in gate guard ({raw_ln})",
                    })

    return flips


def _git_show_text(root: Path, rev: str, path: str) -> str:
    proc = _git(root, "show", f"{rev}:{path}")
    return proc.stdout if proc.returncode == 0 else ""


def analyze_pr(
    root: Path,
    base: str,
    head: str,
    upstream_commit: str,
    allowlist: dict,
    *,
    pr_labels: list[str] | None = None,
    allow_upstream_sync: bool = False,
) -> dict:
    """Analyze the PR diff between merge_base(base, head) and head against upstream_commit."""
    # Verify commits exist in the local object store
    for label, ref in (("base", base), ("head", head), ("upstream", upstream_commit)):
        chk = _git(root, "rev-parse", "--verify", f"{ref}^{{commit}}")
        if chk.returncode != 0:
            raise RuntimeError(
                f"Cannot resolve {label} commit {ref!r} in local git history. "
                f"Ensure full history is fetched (e.g., actions/checkout with fetch-depth: 0)."
            )

    mb_proc = _git(root, "merge-base", base, head)
    merge_base = mb_proc.stdout.strip() if mb_proc.returncode == 0 and mb_proc.stdout.strip() else _git(root, "rev-parse", base, check=True).stdout.strip()
    head_sha = _git(root, "rev-parse", head, check=True).stdout.strip()
    upstream_sha = _git(root, "rev-parse", upstream_commit, check=True).stdout.strip()

    upstream_files = set(_git(root, "ls-tree", "-r", "--name-only", upstream_sha, check=True).stdout.splitlines())
    grandfathered_files = set(_git(root, "diff", "--name-only", f"{upstream_sha}..{merge_base}", check=True).stdout.splitlines())

    pr_diff_out = _git(root, "diff", "--name-status", "--no-renames", f"{merge_base}..{head_sha}", check=True).stdout
    pr_changes: list[tuple[str, str]] = []
    for line in pr_diff_out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2:
            pr_changes.append((parts[0].strip(), parts[1].strip()))

    labels_norm = {x.strip().lower() for x in (pr_labels or []) if x.strip()}
    sync_labels = set(allowlist.get("sync_labels") or ["upstream-sync"])
    matched_sync_labels = sorted(labels_norm & sync_labels)
    sync_bypass = bool(allow_upstream_sync or matched_sync_labels)

    allow_paths = _allowlisted_paths(allowlist)
    allow_flips = _allowlisted_flips(allowlist)

    fork_owned: list[str] = []
    grandfathered_touched: list[str] = []
    allowlisted_new_upstream: list[str] = []
    blocked_new_upstream: list[str] = []
    settings_register_touched = False
    default_flips: list[dict] = []
    allowlisted_default_flips: list[dict] = []

    head_file_cache: dict[str, str] = {}

    def _read_head_cached(rel_path: str) -> str:
        if rel_path not in head_file_cache:
            head_file_cache[rel_path] = _git_show_text(root, head_sha, rel_path)
        return head_file_cache[rel_path]

    # Collect PR-wide env/option defaults across all modified and added scannable files (upstream + fork-owned)
    base_pr_env: dict[str, list[tuple[str, str | None, str | None]]] = collections.defaultdict(list)
    head_pr_env: dict[str, list[tuple[str, str | None, str | None]]] = collections.defaultdict(list)
    seen_flip_keys: set[tuple[str, str]] = set()

    def _record_flip(flip: dict, *, candidate_paths: list[str] | None = None) -> None:
        key = (flip["path"], flip["symbol"])
        if key in seen_flip_keys:
            return
        seen_flip_keys.add(key)
        paths_to_check = [flip["path"]] + list(candidate_paths or [])
        if any((p, flip["symbol"]) in allow_flips for p in paths_to_check):
            allowlisted_default_flips.append(flip)
        else:
            default_flips.append(flip)

    for status, path in pr_changes:
        is_upstream = path in upstream_files
        if not is_upstream:
            fork_owned.append(path)
        elif path == UPSTREAM_SETTINGS_REGISTER:
            settings_register_touched = True
        elif path in grandfathered_files:
            grandfathered_touched.append(path)
        elif path in allow_paths:
            allowlisted_new_upstream.append(path)
        else:
            blocked_new_upstream.append(path)

        if not _is_scannable_default_file(path):
            continue

        base_text = "" if status == "A" else _git_show_text(root, merge_base, path)
        head_text = "" if status == "D" else _read_head_cached(path)

        if base_text:
            for name, (dstate, dflt) in _extract_file_defaults(path, base_text).items():
                base_pr_env[name].append((path, dstate, dflt))
        if head_text:
            for name, (dstate, dflt) in _extract_file_defaults(path, head_text).items():
                head_pr_env[name].append((path, dstate, dflt))

        # Hunk-level checks (default tables, boolean defaults, runtime gate removal) on modified engine files
        if status not in ("A", "D") and _is_engine_code_file(path):
            diff_text = _git(root, "diff", "-U0", f"{merge_base}..{head_sha}", "--", path).stdout
            for flip in detect_default_flips_in_file(
                path,
                base_text,
                head_text,
                diff_text,
                read_head_file=_read_head_cached,
                check_env=False,
            ):
                _record_flip(flip)

    # Compare PR-wide effective defaults across all modified and added files (including fork-owned headers/sources)
    def _agg_pr_default(entries: list[tuple[str, str | None, str | None]]) -> tuple[str | None, str | None]:
        states = [s for _, s, _ in entries if s is not None]
        dflts = [d for _, _, d in entries if d is not None]
        dstate = collections.Counter(states).most_common(1)[0][0] if states else None
        dflt = collections.Counter(dflts).most_common(1)[0][0] if dflts else None
        return dstate, dflt

    for name in sorted(set(base_pr_env) & set(head_pr_env)):
        b_state, b_dflt = _agg_pr_default(base_pr_env[name])
        h_state, h_dflt = _agg_pr_default(head_pr_env[name])
        if (b_state, b_dflt) != (h_state, h_dflt):
            head_paths = sorted({p for p, _, _ in head_pr_env[name]})
            base_paths = sorted({p for p, _, _ in base_pr_env[name]})
            primary_path = next(
                (p for p, s, d in sorted(head_pr_env[name]) if (s, d) != (b_state, b_dflt)),
                head_paths[0],
            )
            moved_note = ""
            if set(base_paths) != set(head_paths):
                moved_note = f" (moved from {', '.join(base_paths)})"
            _record_flip(
                {
                    "path": primary_path,
                    "symbol": name,
                    "kind": "env-default",
                    "detail": f"{name}: default changed from (state={b_state}, value={b_dflt}) to (state={h_state}, value={h_dflt}){moved_note}",
                },
                candidate_paths=head_paths + base_paths,
            )

    for name in sorted(set(head_pr_env) - set(base_pr_env)):
        h_state, h_dflt = _agg_pr_default(head_pr_env[name])
        if h_state == "on":
            head_paths = sorted({p for p, _, _ in head_pr_env[name]})
            primary_path = next(
                (p for p, s, _ in sorted(head_pr_env[name]) if s == "on"),
                head_paths[0],
            )
            _record_flip(
                {
                    "path": primary_path,
                    "symbol": name,
                    "kind": "new-default-on",
                    "detail": f"{name}: newly introduced switch defaults to enabled (state={h_state}, value={h_dflt})",
                },
                candidate_paths=head_paths,
            )

    violations: list[str] = []
    if not sync_bypass:
        if settings_register_touched:
            violations.append(
                f"Direct edit to {UPSTREAM_SETTINGS_REGISTER} is blocked on fork PRs. "
                "Run `python tools/settings_register.py` (fork-only default) to update "
                "terminal/data/settings-register-fork.json instead, or apply the "
                "`upstream-sync` PR label for an approved upstream sync."
            )
        for path in sorted(blocked_new_upstream):
            violations.append(
                f"Newly touched upstream file outside allowlist: {path}. "
                "Isolate the change into a fork-owned file or add a reviewed entry to "
                "tools/fork_isolation_allowlist.json."
            )
        for flip in default_flips:
            violations.append(
                f"Unapproved upstream runtime default flip in {flip['path']} ({flip['detail']}). "
                "Keep upstream defaults opt-in behind a fork flag, or add a reviewed entry to "
                "allowed_default_flips in tools/fork_isolation_allowlist.json."
            )

    return {
        "status": "bypassed" if sync_bypass else ("failed" if violations else "passed"),
        "sync_bypass": sync_bypass,
        "matched_sync_labels": matched_sync_labels,
        "base": base,
        "head": head,
        "merge_base": merge_base[:12],
        "head_sha": head_sha[:12],
        "upstream_commit": upstream_sha[:12],
        "fork_owned": sorted(fork_owned),
        "grandfathered_upstream": sorted(grandfathered_touched),
        "allowlisted_upstream": sorted(allowlisted_new_upstream),
        "blocked_upstream": sorted(blocked_new_upstream),
        "settings_register_touched": settings_register_touched,
        "default_flips": default_flips,
        "allowlisted_default_flips": allowlisted_default_flips,
        "violations": violations,
    }


def render_markdown_summary(report: dict) -> str:
    """Render a concise GitHub Actions job summary in Markdown."""
    status = report["status"].upper()
    badge = {"PASSED": "PASS", "FAILED": "FAIL", "BYPASSED": "BYPASSED (upstream-sync)"}.get(status, status)
    lines = [
        f"## Fork Isolation Gate: {badge}",
        "",
        f"- **Merge base**: `{report['merge_base']}` | **Head**: `{report['head_sha']}` | **Tracked upstream**: `{report['upstream_commit']}`",
        f"- **Fork-owned files**: {len(report['fork_owned'])}",
        f"- **Grandfathered upstream files**: {len(report['grandfathered_upstream'])}",
        f"- **Allowlisted new upstream files**: {len(report['allowlisted_upstream'])}",
        f"- **Blocked new upstream files**: {len(report['blocked_upstream'])}",
        f"- **Unapproved upstream default flips**: {len(report['default_flips'])}",
    ]
    if report["settings_register_touched"]:
        lines.append(f"- **Upstream settings register (`{UPSTREAM_SETTINGS_REGISTER}`)**: TOUCHED")
    if report["sync_bypass"]:
        why = ", ".join(report["matched_sync_labels"]) or "--allow-upstream-sync"
        lines.append(f"- **Upstream-sync bypass**: active ({why})")

    if report["violations"]:
        lines += ["", "### Violations", ""]
        for v in report["violations"]:
            lines.append(f"- {v}")

    touched_upstream = (
        ([(UPSTREAM_SETTINGS_REGISTER, "settings-register (blocked)")] if report["settings_register_touched"] else [])
        + [(p, "new upstream (blocked)") for p in report["blocked_upstream"]]
        + [(p, "new upstream (allowlisted)") for p in report["allowlisted_upstream"]]
        + [(p, "grandfathered upstream") for p in report["grandfathered_upstream"]]
    )
    if touched_upstream:
        lines += ["", "### Touched Upstream Files", "", "| Path | Classification |", "|---|---|"]
        for path, cls in touched_upstream[:50]:
            lines.append(f"| `{path}` | {cls} |")
        if len(touched_upstream) > 50:
            lines.append(f"| ... | +{len(touched_upstream) - 50} more |")

    if report["default_flips"]:
        lines += ["", "### Detected Upstream Default Flips", ""]
        for flip in report["default_flips"]:
            lines.append(f"- `{flip['path']}`: {flip['detail']}")

    lines.append("")
    return "\n".join(lines)


def _default_base(root: Path) -> str:
    for cand in ("origin/main", "main", "HEAD~1"):
        if _git(root, "rev-parse", "--verify", f"{cand}^{{commit}}").returncode == 0:
            return cand
    return "HEAD"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Enforce Strata8GB PR fork-isolation policy.")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repository root (default: repo containing this script)")
    ap.add_argument("--base", default=None, help="Base ref/SHA for the PR (default: origin/main, main, or HEAD~1)")
    ap.add_argument("--head", default="HEAD", help="Head ref/SHA for the PR (default: HEAD)")
    ap.add_argument("--upstream-commit", default=None, help="Tracked upstream commit SHA (default: parsed from Strata8GB docs)")
    ap.add_argument("--allowlist", type=Path, default=None, help="Path to allowlist JSON (default: tools/fork_isolation_allowlist.json)")
    ap.add_argument("--pr-labels", default="", help="Comma-separated PR labels (e.g. from GitHub Actions)")
    ap.add_argument("--allow-upstream-sync", action="store_true", help="Permit upstream file updates and base settings-register edits")
    ap.add_argument("--summary-file", type=Path, default=None, help="Write Markdown summary to this file (defaults to $GITHUB_STEP_SUMMARY if set)")
    ap.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional path to write JSON report")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    base = args.base or _default_base(root)
    upstream = args.upstream_commit or discover_upstream_commit(root)
    if not upstream:
        print("check_fork_isolation: could not determine tracked upstream commit (pass --upstream-commit)", file=sys.stderr)
        return 2

    allowlist_path = args.allowlist if args.allowlist is not None else (root / "tools" / "fork_isolation_allowlist.json")
    try:
        allowlist = load_allowlist(allowlist_path)
    except (OSError, json.JSONDecodeError) as e:
        print(f"check_fork_isolation: failed to load allowlist {allowlist_path}: {e}", file=sys.stderr)
        return 2

    labels = [s.strip() for s in args.pr_labels.split(",") if s.strip()]
    try:
        report = analyze_pr(
            root,
            base,
            args.head,
            upstream,
            allowlist,
            pr_labels=labels,
            allow_upstream_sync=args.allow_upstream_sync,
        )
    except RuntimeError as e:
        print(f"check_fork_isolation: {e}", file=sys.stderr)
        return 2

    summary = render_markdown_summary(report)
    print(summary)

    summary_target = args.summary_file
    if summary_target is None and os.environ.get("GITHUB_STEP_SUMMARY"):
        summary_target = Path(os.environ["GITHUB_STEP_SUMMARY"])
    if summary_target is not None:
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        with summary_target.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(summary)
            if not summary.endswith("\n"):
                fh.write("\n")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
