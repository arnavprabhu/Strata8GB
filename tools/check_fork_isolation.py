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
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_8gb_metadata as meta  # noqa: E402
import settings_register as sr  # noqa: E402

UPSTREAM_SETTINGS_REGISTER = "terminal/data/settings-register.json"
DEFAULT_ALLOWLIST = HERE / "fork_isolation_allowlist.json"
ENGINE_CODE_EXTS = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hh", ".inl", ".metal", ".mm")

_DEFAULT_TABLE_RE = re.compile(r'\{\s*"(STRATA_[A-Z0-9_]+)"\s*,\s*"([^"]*)"\s*\}')
_SET_DFLT_RE = re.compile(r'\bset_\w*dflt\s*\(\s*"(STRATA_[A-Z0-9_]+)"\s*,\s*"([^"]*)"\s*\)')
_BOOL_DEFAULT_RE = re.compile(r'^\s*(?:(?:static|inline|constexpr|const)\s+)*bool\s+([A-Za-z_]\w*)\s*=\s*(true|false)\s*;')
_ASSIGN_RE = re.compile(r'^\s*(?:(?:const|static)\s+bool\s+)?([A-Za-z_]\w*)\s*=\s*(.+?)\s*;')
_RUNTIME_GATE_RE = re.compile(r'\b(?:\w+::)?\w*(?:_on|_enabled|env_on|env_flag|getenv)\s*\(')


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
        return {
            "version": 1,
            "baseline_commit": None,
            "sync_labels": ["upstream-sync"],
            "allowed_upstream_files": [],
            "allowed_default_flips": [],
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_baseline = data.get("baseline_commit")
    baseline = str(raw_baseline).strip() if raw_baseline is not None else ""
    return {
        "version": data.get("version", 1),
        "baseline_commit": baseline or None,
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


def _analyze_env_default(lines: list[str], idx: int, name: str, fn: str, col: int) -> tuple[str | None, str | None]:
    """Return (default_state, code_default) for one env-read call site."""
    kind, dstate, dflt = sr._analyze(lines, idx, name, fn, col)
    if kind == "flag" and dstate is None:
        win = [lines[idx][col:]]
        for k in range(1, 4):
            if idx + k < len(lines):
                win.append(lines[idx + k])
        t = re.sub(r"\s+", " ", " ".join(win))
        on = bool(
            re.search(r"(?:==\s*(?:nullptr|NULL)|!\s*\w+)\s*\|\|\s*\w+\[0\]\s*==\s*'\\0'\s*\|\|\s*\w+\[0\]\s*!=\s*'0'", t)
            or re.search(r"(?:==\s*(?:nullptr|NULL)|!\s*\w+)\s*\|\|\s*\w+\[0\]\s*!=\s*'0'", t)
        )
        off = bool(
            re.search(r"!=\s*(?:nullptr|NULL)\s*&&\s*\w+\[0\]\s*!=\s*'\\0'\s*&&\s*\w+\[0\]\s*!=\s*'0'", t)
            or re.search(r"\b\w+\s*&&\s*\w+\[0\]\s*!=\s*'\\0'\s*&&\s*\w+\[0\]\s*!=\s*'0'", t)
        )
        if on and not off:
            dstate = "on"
        elif off and not on:
            dstate = "off"
    return dstate, dflt


def _extract_env_defaults(text: str) -> dict[str, tuple[str | None, str | None]]:
    """Map setting name -> (default_state, code_default) for all STRATA_* / upstream NCX_* reads in text."""
    lines = text.split("\n")
    per_name: dict[str, list[tuple[str | None, str | None]]] = collections.defaultdict(list)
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
            per_name[name].append(_analyze_env_default(lines, i, name, fn, m.start()))
    merged: dict[str, tuple[str | None, str | None]] = {}
    for name, pairs in per_name.items():
        states = [s for s, _ in pairs if s is not None]
        dflts = [d for _, d in pairs if d is not None]
        dstate = collections.Counter(states).most_common(1)[0][0] if states else None
        dflt = collections.Counter(dflts).most_common(1)[0][0] if dflts else None
        merged[name] = (dstate, dflt)
    return merged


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


def detect_default_flips_in_file(path: str, base_text: str, head_text: str, diff_text: str) -> list[dict]:
    """Detect upstream runtime default flips in one modified upstream file."""
    if not _is_engine_code_file(path):
        return []

    flips: list[dict] = []
    seen: set[tuple[str, str]] = set()

    # 1. Env-var default_state / code_default changes
    base_env = _extract_env_defaults(base_text)
    head_env = _extract_env_defaults(head_text)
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
            if m and m.group(1) in rem_gated and not _RUNTIME_GATE_RE.search(m.group(2)):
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

    return flips


def _git_show_text(root: Path, rev: str, path: str) -> str:
    proc = _git(root, "show", f"{rev}:{path}")
    return proc.stdout if proc.returncode == 0 else ""


def _resolve_commit(root: Path, label: str, ref: str) -> str:
    chk = _git(root, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if chk.returncode != 0:
        raise RuntimeError(
            f"Cannot resolve {label} commit {ref!r} in local git history. "
            f"Ensure full history is fetched (e.g., 'git fetch --unshallow' or actions/checkout with fetch-depth: 0)."
        )
    return chk.stdout.strip()


def _classify_changes(
    root: Path,
    *,
    mode: str,
    base_label: str,
    head_label: str,
    diff_base_sha: str,
    head_sha: str,
    upstream_sha: str,
    baseline_sha: str,
    allowlist: dict,
    pr_labels: list[str] | None = None,
    allow_upstream_sync: bool = False,
    include_worktree: bool = False,
) -> dict:
    upstream_files = set(_git(root, "ls-tree", "-r", "--name-only", upstream_sha, check=True).stdout.splitlines())
    grandfathered_files = set(_git(root, "diff", "--name-only", f"{upstream_sha}..{baseline_sha}", check=True).stdout.splitlines())

    if include_worktree:
        diff_out = _git(root, "diff", "--name-status", "--no-renames", diff_base_sha, check=True).stdout
    else:
        diff_out = _git(root, "diff", "--name-status", "--no-renames", f"{diff_base_sha}..{head_sha}", check=True).stdout

    changes: list[tuple[str, str]] = []
    for line in diff_out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2:
            changes.append((parts[0].strip(), parts[1].strip()))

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

    for status, path in changes:
        if path not in upstream_files:
            fork_owned.append(path)
            continue

        if path == UPSTREAM_SETTINGS_REGISTER:
            settings_register_touched = True
        elif path in grandfathered_files:
            grandfathered_touched.append(path)
        elif path in allow_paths:
            allowlisted_new_upstream.append(path)
        else:
            blocked_new_upstream.append(path)

        # Scan modified upstream engine files for runtime default flips
        if status != "D" and _is_engine_code_file(path):
            base_text = _git_show_text(root, diff_base_sha, path)
            if include_worktree:
                p = root / path
                head_text = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
                diff_text = _git(root, "diff", "-U0", diff_base_sha, "--", path).stdout
            else:
                head_text = _git_show_text(root, head_sha, path)
                diff_text = _git(root, "diff", "-U0", f"{diff_base_sha}..{head_sha}", "--", path).stdout
            for flip in detect_default_flips_in_file(path, base_text, head_text, diff_text):
                if (flip["path"], flip["symbol"]) in allow_flips:
                    allowlisted_default_flips.append(flip)
                else:
                    default_flips.append(flip)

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
        "mode": mode,
        "status": "bypassed" if sync_bypass else ("failed" if violations else "passed"),
        "sync_bypass": sync_bypass,
        "matched_sync_labels": matched_sync_labels,
        "base": base_label,
        "head": head_label,
        "merge_base": diff_base_sha[:12],
        "baseline_commit": baseline_sha[:12],
        "head_sha": head_sha[:12],
        "upstream_commit": upstream_sha[:12],
        "include_worktree": include_worktree,
        "fork_owned": sorted(fork_owned),
        "grandfathered_upstream": sorted(grandfathered_touched),
        "allowlisted_upstream": sorted(allowlisted_new_upstream),
        "blocked_upstream": sorted(blocked_new_upstream),
        "settings_register_touched": settings_register_touched,
        "default_flips": default_flips,
        "allowlisted_default_flips": allowlisted_default_flips,
        "violations": violations,
    }


def analyze_pr(
    root: Path,
    base: str,
    head: str,
    upstream_commit: str,
    allowlist: dict,
    *,
    pr_labels: list[str] | None = None,
    allow_upstream_sync: bool = False,
    baseline_commit: str | None = None,
    include_worktree: bool = False,
) -> dict:
    """Analyze the PR diff between merge_base(base, head) and head against upstream_commit."""
    base_sha = _resolve_commit(root, "base", base)
    head_sha = _resolve_commit(root, "head", head)
    upstream_sha = _resolve_commit(root, "upstream", upstream_commit)

    mb_proc = _git(root, "merge-base", base_sha, head_sha)
    merge_base = mb_proc.stdout.strip() if mb_proc.returncode == 0 and mb_proc.stdout.strip() else base_sha

    baseline_ref = baseline_commit or allowlist.get("baseline_commit")
    baseline_sha = _resolve_commit(root, "baseline", baseline_ref) if baseline_ref else merge_base

    return _classify_changes(
        root,
        mode="pr",
        base_label=base,
        head_label=head,
        diff_base_sha=merge_base,
        head_sha=head_sha,
        upstream_sha=upstream_sha,
        baseline_sha=baseline_sha,
        allowlist=allowlist,
        pr_labels=pr_labels,
        allow_upstream_sync=allow_upstream_sync,
        include_worktree=include_worktree,
    )


def analyze_drift(
    root: Path,
    head: str,
    upstream_commit: str,
    allowlist: dict,
    *,
    baseline_commit: str | None = None,
    allow_upstream_sync: bool = False,
    include_worktree: bool = False,
) -> dict:
    """Verify HEAD (e.g. on push to main) against the pinned baseline_commit and allowlist."""
    baseline_ref = baseline_commit or allowlist.get("baseline_commit")
    if not baseline_ref:
        raise RuntimeError(
            "Drift check requires a pinned baseline_commit in tools/fork_isolation_allowlist.json or --baseline-commit."
        )
    baseline_sha = _resolve_commit(root, "baseline", baseline_ref)
    head_sha = _resolve_commit(root, "head", head)
    upstream_sha = _resolve_commit(root, "upstream", upstream_commit)

    return _classify_changes(
        root,
        mode="drift",
        base_label=baseline_ref,
        head_label=head,
        diff_base_sha=baseline_sha,
        head_sha=head_sha,
        upstream_sha=upstream_sha,
        baseline_sha=baseline_sha,
        allowlist=allowlist,
        pr_labels=None,
        allow_upstream_sync=allow_upstream_sync,
        include_worktree=include_worktree,
    )


def render_markdown_summary(report: dict) -> str:
    """Render a concise GitHub Actions job summary in Markdown."""
    status = report["status"].upper()
    badge = {"PASSED": "PASS", "FAILED": "FAIL", "BYPASSED": "BYPASSED (upstream-sync)"}.get(status, status)
    baseline_sha = report.get("baseline_commit", report["merge_base"])
    if report.get("mode") == "drift":
        ref_line = f"- **Mode**: `drift` | **Baseline**: `{baseline_sha}` | **Head**: `{report['head_sha']}` | **Tracked upstream**: `{report['upstream_commit']}`"
    else:
        ref_line = f"- **Merge base**: `{report['merge_base']}` | **Baseline**: `{baseline_sha}` | **Head**: `{report['head_sha']}` | **Tracked upstream**: `{report['upstream_commit']}`"
    lines = [
        f"## Fork Isolation Gate: {badge}",
        "",
        ref_line,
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
    ap.add_argument("--baseline-commit", default=None, help="Pinned grandfather baseline commit SHA (default: baseline_commit in allowlist JSON)")
    ap.add_argument("--allowlist", type=Path, default=None, help="Path to allowlist JSON (default: tools/fork_isolation_allowlist.json)")
    ap.add_argument("--check-drift", action="store_true", help="Check HEAD against pinned baseline_commit and allowlist (for push events on main)")
    ap.add_argument("--include-worktree", action="store_true", help="Include staged and unstaged local working-tree modifications against base")
    ap.add_argument("--pr-labels", default="", help="Comma-separated PR labels (e.g. from GitHub Actions)")
    ap.add_argument("--allow-upstream-sync", action="store_true", help="Permit upstream file updates and base settings-register edits")
    ap.add_argument("--summary-file", type=Path, default=None, help="Write Markdown summary to this file (defaults to $GITHUB_STEP_SUMMARY if set)")
    ap.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional path to write JSON report")
    args = ap.parse_args(argv)

    root = args.root.resolve()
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
        if args.check_drift:
            report = analyze_drift(
                root,
                args.head,
                upstream,
                allowlist,
                baseline_commit=args.baseline_commit,
                allow_upstream_sync=args.allow_upstream_sync,
                include_worktree=args.include_worktree,
            )
        else:
            base = args.base or _default_base(root)
            report = analyze_pr(
                root,
                base,
                args.head,
                upstream,
                allowlist,
                pr_labels=labels,
                allow_upstream_sync=args.allow_upstream_sync,
                baseline_commit=args.baseline_commit,
                include_worktree=args.include_worktree,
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
