#!/usr/bin/env python3
"""Ratcheting upstream-diff budget gate for fork-tracked changes in engine/.

Measures modified and deleted upstream-tracked files under ``engine/`` relative
to the pinned upstream base commit (default: ``7f7dda380ce302f21439c5ad7f94d854f6048afd``)
and compares them against ``tools/upstream_diff_baseline.json``.

New fork-owned files (``git diff --diff-filter=A``, such as headers under
``engine/include/strata/fork/``) are NOT penalized; only modifications and
deletions of upstream-tracked files are budgeted.

Ratcheting rules (patterned after ``tools/check_cuda_spills.py``):
  - Deleting an upstream-tracked file past ``max_deleted_files`` (0) fails.
  - Modifying an upstream-tracked file not listed in ``files`` fails.
  - Growing ``hunks`` (``git diff -U0``) or ``lines`` (added + deleted) on any
    listed file, or exceeding the global ceilings, fails.
  - Shrinking counts always passes and prints a hint to ratchet the baseline down.

Exit codes:
  0 = within budget
  1 = budget exceeded (new/deleted upstream file or grown hunks/lines)
  2 = invalid baseline file, missing git, or upstream base commit unavailable
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_UPSTREAM_BASE = "7f7dda380ce302f21439c5ad7f94d854f6048afd"
DEFAULT_PATH_PREFIX = "engine/"
DEFAULT_BASELINE = Path(__file__).resolve().parent / "upstream_diff_baseline.json"
DEFAULT_REPO = Path(__file__).resolve().parent.parent


class CheckError(Exception):
    """Configuration or git environment error (exits 2)."""


def _run_git(repo: Path, args: list[str]) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise CheckError("git is not installed on PATH") from exc
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or f"git exited {proc.returncode}"
        raise CheckError(f"git {' '.join(args[:3])} failed: {msg}")
    return proc.stdout


def verify_commit(repo: Path, rev: str) -> str:
    try:
        return _run_git(repo, ["rev-parse", "--verify", f"{rev}^{{commit}}"]).strip()
    except CheckError as exc:
        raise CheckError(
            f"upstream base commit {rev!r} is not reachable in {repo} "
            "(ensure full git history is fetched, e.g. fetch-depth: 0)"
        ) from exc


def measure_upstream_diff(
    repo: Path,
    base: str,
    path_prefix: str = DEFAULT_PATH_PREFIX,
    ref: str | None = None,
) -> dict[str, Any]:
    """Return measured modified/deleted file stats under ``path_prefix``."""
    base_sha = verify_commit(repo, base)
    diff_range = [f"{base_sha}..{ref}"] if ref else [base_sha]
    common = ["--no-renames", "--diff-filter=MD", *diff_range, "--", path_prefix]

    name_status_out = _run_git(repo, ["diff", "--name-status", *common])
    statuses: dict[str, str] = {}
    for line in name_status_out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        st, path = parts[0].strip(), parts[1].strip()
        statuses[path] = st

    numstat_out = _run_git(repo, ["diff", "--numstat", *common])
    files: dict[str, dict[str, Any]] = {}
    for line in numstat_out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        add_s, del_s, path = parts
        added = 0 if add_s == "-" else int(add_s)
        deleted = 0 if del_s == "-" else int(del_s)
        files[path] = {
            "status": statuses.get(path, "M"),
            "added": added,
            "deleted": deleted,
            "lines": added + deleted,
            "hunks": 0,
        }

    u0_out = _run_git(repo, ["diff", "-U0", *common])
    cur_path: str | None = None
    for line in u0_out.splitlines():
        if line.startswith("diff --git "):
            cur_path = None
        elif line.startswith("--- a/"):
            cand = line[len("--- a/"):]
            if cand in files:
                cur_path = cand
        elif line.startswith("+++ b/"):
            cand = line[len("+++ b/"):]
            if cand in files:
                cur_path = cand
        elif line.startswith("@@ ") and cur_path is not None:
            files[cur_path]["hunks"] += 1

    sorted_files = dict(sorted(files.items()))
    deleted_files = [p for p, info in sorted_files.items() if info["status"] == "D"]
    total_added = sum(info["added"] for info in sorted_files.values())
    total_deleted = sum(info["deleted"] for info in sorted_files.values())
    total_lines = total_added + total_deleted
    total_hunks = sum(info["hunks"] for info in sorted_files.values())

    return {
        "upstream_base": base_sha,
        "path_prefix": path_prefix,
        "modified_files": len(sorted_files),
        "deleted_files": len(deleted_files),
        "deleted_file_list": deleted_files,
        "total_added": total_added,
        "total_deleted": total_deleted,
        "total_diff_lines": total_lines,
        "total_hunks": total_hunks,
        "files": sorted_files,
    }


def make_baseline_dict(measured: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": 1,
        "upstream_base": measured["upstream_base"],
        "path_prefix": measured["path_prefix"],
        "max_modified_files": measured["modified_files"],
        "max_deleted_files": measured["deleted_files"],
        "max_total_diff_lines": measured["total_diff_lines"],
        "max_total_hunks": measured["total_hunks"],
        "files": {
            path: {
                "hunks": info["hunks"],
                "lines": info["lines"],
                "added": info["added"],
                "deleted": info["deleted"],
            }
            for path, info in measured["files"].items()
        },
    }


def load_baseline(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckError(f"cannot read baseline {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckError(f"baseline {path} must be a JSON object")
    required = (
        "version",
        "upstream_base",
        "path_prefix",
        "max_modified_files",
        "max_deleted_files",
        "max_total_diff_lines",
        "max_total_hunks",
        "files",
    )
    for key in required:
        if key not in data:
            raise CheckError(f"baseline {path} missing required key {key!r}")
    if data["version"] != 1:
        raise CheckError(f"unsupported baseline version {data['version']!r}")
    if not isinstance(data["files"], dict):
        raise CheckError(f"baseline {path}: 'files' must be an object")
    return data


def evaluate_budget(measured: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    violations: list[str] = []

    if measured["deleted_files"] > baseline["max_deleted_files"]:
        violations.append(
            f"deleted upstream-tracked files {measured['deleted_files']} > budget {baseline['max_deleted_files']}: "
            + ", ".join(measured["deleted_file_list"])
        )
    if measured["modified_files"] > baseline["max_modified_files"]:
        violations.append(
            f"modified/deleted upstream-tracked files {measured['modified_files']} > budget {baseline['max_modified_files']}"
        )
    if measured["total_diff_lines"] > baseline["max_total_diff_lines"]:
        violations.append(
            f"total diff lines {measured['total_diff_lines']} > budget {baseline['max_total_diff_lines']}"
        )
    if measured["total_hunks"] > baseline["max_total_hunks"]:
        violations.append(
            f"total -U0 hunks {measured['total_hunks']} > budget {baseline['max_total_hunks']}"
        )

    base_files: dict[str, dict[str, Any]] = baseline["files"]
    for path, info in measured["files"].items():
        if path not in base_files:
            violations.append(
                f"unlisted upstream-tracked file modified: {path} "
                f"({info['hunks']} hunks, {info['lines']} lines)"
            )
            continue
        allowed = base_files[path]
        if info["hunks"] > int(allowed["hunks"]):
            violations.append(
                f"{path}: -U0 hunks grew ({info['hunks']} > budget {allowed['hunks']})"
            )
        if info["lines"] > int(allowed["lines"]):
            violations.append(
                f"{path}: diff lines grew ({info['lines']} > budget {allowed['lines']})"
            )

    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="path to JSON baseline")
    ap.add_argument("--base", default=None, help="override upstream base commit SHA")
    ap.add_argument("--ref", default=None, help="git ref to compare against base (default: working tree)")
    ap.add_argument("--path", default=None, help="path prefix to measure (default: from baseline or engine/)")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="repository root directory")
    ap.add_argument("--print-baseline", action="store_true", help="print fresh baseline JSON for current state")
    ap.add_argument("--json", dest="json_out", type=Path, default=None, help="write JSON report to file")
    args = ap.parse_args(argv)

    try:
        if args.print_baseline:
            base = args.base or DEFAULT_UPSTREAM_BASE
            prefix = args.path or DEFAULT_PATH_PREFIX
            measured = measure_upstream_diff(args.repo, base, prefix, args.ref)
            print(json.dumps(make_baseline_dict(measured), indent=2, sort_keys=False))
            return 0

        baseline = load_baseline(args.baseline)
        base = args.base or str(baseline["upstream_base"])
        prefix = args.path or str(baseline["path_prefix"])
        measured = measure_upstream_diff(args.repo, base, prefix, args.ref)
        violations = evaluate_budget(measured, baseline)
    except CheckError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json_out is not None:
        report = {
            "status": "passed" if not violations else "failed",
            "measured": measured,
            "baseline_summary": {
                "upstream_base": baseline["upstream_base"],
                "path_prefix": baseline["path_prefix"],
                "max_modified_files": baseline["max_modified_files"],
                "max_deleted_files": baseline["max_deleted_files"],
                "max_total_diff_lines": baseline["max_total_diff_lines"],
                "max_total_hunks": baseline["max_total_hunks"],
            },
            "violations": violations,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = (
        f"upstream-diff ({prefix} vs {measured['upstream_base'][:9]}): "
        f"files={measured['modified_files']}/{baseline['max_modified_files']} "
        f"deleted={measured['deleted_files']}/{baseline['max_deleted_files']} "
        f"hunks={measured['total_hunks']}/{baseline['max_total_hunks']} "
        f"lines={measured['total_diff_lines']}/{baseline['max_total_diff_lines']}"
    )
    if violations:
        print(f"FAIL {summary}", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        print(
            "Isolate new fork logic under engine/include/strata/fork/ or update "
            "tools/upstream_diff_baseline.json with an explicit justification.",
            file=sys.stderr,
        )
        return 1

    print(f"PASS {summary}")
    if (
        measured["modified_files"] < baseline["max_modified_files"]
        or measured["total_hunks"] < baseline["max_total_hunks"]
        or measured["total_diff_lines"] < baseline["max_total_diff_lines"]
    ):
        print(
            "HINT: diff shrunk below baseline; consider ratcheting down "
            "tools/upstream_diff_baseline.json via `python3 tools/check_upstream_diff.py --print-baseline`."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
