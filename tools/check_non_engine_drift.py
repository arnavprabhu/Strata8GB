#!/usr/bin/env python3
"""Check non-engine (`app/` and `terminal/`) upstream diff budget against Niko1221/Strata.

    python3 tools/check_non_engine_drift.py

Verifies (standard library only, no GPU, no network):
  1. `tools/non_engine_diff_budget.json` is valid JSON with the required schema:
     - `upstream_base_commit`, `tracked_prefixes`, `owner_categories`, `upstream_pr_batches`,
       `ratchet_procedure`, and per-file `files` entries.
     - Every file entry declares a valid `owner` (`fork_overlay`, `upstream_pending`, or
       `retained_security`), a non-negative integer `max_hunks`, an explicit `batch` or overlay
       ownership, and a non-empty `rationale`.
  2. When the cited upstream base commit is present in the local git object store, computes
     modified upstream file counts and `-U0` hunk counts across `app/` and `terminal/` and fails if:
     - Any modified upstream file under `app/` or `terminal/` is missing from the budget file.
     - Any budgeted file exceeds its `max_hunks` `-U0` hunk ceiling.
     - Total modified files or total hunks exceed the sum of budgeted entries.
  3. On shallow clones (or environments without `git` or the upstream base commit object), reports
     a note and exits 0 (matching `tools/check_8gb_metadata.py`), unless `--require-upstream` is set.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUDGET = ROOT / "tools" / "non_engine_diff_budget.json"
VALID_OWNERS = frozenset({"fork_overlay", "upstream_pending", "retained_security"})
DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def validate_budget_data(data: Any) -> list[str]:
    """Validate the schema and invariants of `tools/non_engine_diff_budget.json`."""
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["budget JSON root must be an object"]

    base_commit = data.get("upstream_base_commit")
    if not isinstance(base_commit, str) or not re.fullmatch(r"[0-9a-f]{7,40}", base_commit):
        problems.append("upstream_base_commit must be a 7-40 char hex commit SHA")

    prefixes = data.get("tracked_prefixes")
    if not isinstance(prefixes, list) or not prefixes or not all(isinstance(p, str) and p.endswith("/") for p in prefixes):
        problems.append("tracked_prefixes must be a non-empty list of directory prefixes ending with '/'")
        prefixes = []

    categories = data.get("owner_categories")
    if not isinstance(categories, dict) or set(categories) != VALID_OWNERS:
        problems.append(f"owner_categories must define exactly {sorted(VALID_OWNERS)}")

    batches = data.get("upstream_pr_batches")
    if not isinstance(batches, dict) or not batches:
        problems.append("upstream_pr_batches must be a non-empty object")
        valid_batches: set[str] = set()
    else:
        valid_batches = set(batches)
        for bid, binfo in sorted(batches.items()):
            if not isinstance(binfo, dict) or not isinstance(binfo.get("title"), str) or not binfo["title"].strip():
                problems.append(f"upstream_pr_batches.{bid}: missing non-empty 'title'")
            if not isinstance(binfo, dict) or not isinstance(binfo.get("scope"), str) or not binfo["scope"].strip():
                problems.append(f"upstream_pr_batches.{bid}: missing non-empty 'scope'")

    ratchet = data.get("ratchet_procedure")
    if not isinstance(ratchet, list) or not ratchet or not all(isinstance(step, str) and step.strip() for step in ratchet):
        problems.append("ratchet_procedure must be a non-empty list of step strings")

    files = data.get("files")
    if not isinstance(files, dict):
        problems.append("files must be an object mapping repo-relative paths to budget entries")
        return problems

    for rel, entry in sorted(files.items()):
        if not isinstance(rel, str) or (prefixes and not any(rel.startswith(p) for p in prefixes)):
            problems.append(f"files[{rel!r}]: path must start with one of {prefixes}")
        if not isinstance(entry, dict):
            problems.append(f"files[{rel!r}]: entry must be an object")
            continue
        max_hunks = entry.get("max_hunks")
        if isinstance(max_hunks, bool) or not isinstance(max_hunks, int) or max_hunks < 0:
            problems.append(f"files[{rel!r}]: max_hunks must be a non-negative integer")
        owner = entry.get("owner")
        if owner not in VALID_OWNERS:
            problems.append(f"files[{rel!r}]: owner {owner!r} must be one of {sorted(VALID_OWNERS)}")
        batch = entry.get("batch")
        if owner == "upstream_pending":
            if batch not in valid_batches:
                problems.append(f"files[{rel!r}]: upstream_pending entry must reference a batch in {sorted(valid_batches)} (got {batch!r})")
        elif owner in ("fork_overlay", "retained_security"):
            if not isinstance(batch, str) or not batch.strip():
                problems.append(f"files[{rel!r}]: {owner} entry must declare an explicit non-empty 'batch' / overlay label")
        rationale = entry.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            problems.append(f"files[{rel!r}]: missing non-empty 'rationale'")

    return problems


def parse_u0_hunk_counts(diff_text: str) -> dict[str, int]:
    """Parse `git diff -U0 --no-renames` output into `{repo_relative_path: hunk_count}`."""
    counts: dict[str, int] = {}
    current: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            m = DIFF_HEADER_RE.match(line)
            current = m.group(2) if m else None
            if current is not None:
                counts.setdefault(current, 0)
        elif line.startswith("@@ ") and current is not None:
            counts[current] += 1
    return counts


def compute_modified_hunks(
    root: Path,
    base_commit: str,
    prefixes: list[str],
    *,
    target_ref: str | None = None,
) -> tuple[dict[str, int] | None, str]:
    """Compute `{path: u0_hunk_count}` for modified upstream files under `prefixes` against `base_commit`.

    Returns `(counts, "")` when the base commit is available locally, or `(None, reason)` when `git`
    is unavailable or the clone is shallow and lacks `base_commit`.
    """
    git = shutil.which("git")
    if not git:
        return None, "git is not installed"

    try:
        probe = subprocess.run(
            [git, "-C", str(root), "cat-file", "-e", f"{base_commit}^{{commit}}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"git failed ({exc})"
    if probe.returncode != 0:
        return None, f"commit {base_commit} is not in this clone"

    diff_spec = f"{base_commit}..{target_ref}" if target_ref else base_commit
    cmd = [
        git,
        "-c",
        "core.quotePath=false",
        "-C",
        str(root),
        "diff",
        "-U0",
        "--no-renames",
        "--diff-filter=M",
        diff_spec,
        "--",
        *prefixes,
    ]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"git diff failed ({exc})"
    if run.returncode != 0:
        err = (run.stderr or run.stdout or "").strip()
        return None, f"git diff exited {run.returncode}: {err}"

    return parse_u0_hunk_counts(run.stdout), ""


def _remediation_for(path: str, entry: dict[str, Any] | None, upstream_repo: str) -> str:
    if entry is None:
        return (
            f"move fork-specific logic into a fork-owned overlay module (for example `terminal/strata_control/` or a sibling fork module) "
            f"or submit general changes upstream to {upstream_repo} instead of editing `{path}` inline"
        )
    owner = entry.get("owner")
    batch = entry.get("batch")
    if owner == "fork_overlay":
        return (
            f"extract new fork logic out of `{path}` into a fork-owned overlay module (such as `terminal/strata_control/fork_profile.py` "
            f"or `terminal/strata_control/fork_setup_overlay.py`) and keep only minimal dispatch hooks inline"
        )
    if owner == "retained_security":
        return (
            f"move retained security guard logic into a sibling fork module rather than expanding inline edits in `{path}`, "
            f"or record an explicit rationale update in `tools/non_engine_diff_budget.json`"
        )
    return (
        f"submit this general change upstream to {upstream_repo} (tracked under `{batch}`) or isolate fork-only code into an overlay module "
        f"instead of expanding inline hunks in `{path}`"
    )


def check_repo(
    root: Path = ROOT,
    budget_path: Path | None = None,
    *,
    require_upstream: bool = False,
    target_ref: str | None = None,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Run schema + git diff-budget validation. Returns `(problems, notes, stats)`."""
    problems: list[str] = []
    notes: list[str] = []
    stats: dict[str, Any] = {}

    bpath = budget_path or (root / "tools" / "non_engine_diff_budget.json")
    if not bpath.is_file():
        return [f"{bpath}: missing non-engine diff budget manifest"], notes, stats

    try:
        data = json.loads(bpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{bpath}: invalid JSON ({exc})"], notes, stats

    schema_problems = validate_budget_data(data)
    if schema_problems:
        return [f"{bpath}: {p}" for p in schema_problems], notes, stats

    base_commit: str = data["upstream_base_commit"]
    prefixes: list[str] = list(data["tracked_prefixes"])
    upstream_repo: str = str(data.get("upstream_repo") or "Niko1221/Strata")
    budget_files: dict[str, dict[str, Any]] = data["files"]

    budget_total_hunks = sum(int(v["max_hunks"]) for v in budget_files.values())
    stats.update(
        base_commit=base_commit,
        budgeted_files=len(budget_files),
        budgeted_hunks=budget_total_hunks,
        actual_files=None,
        actual_hunks=None,
        slack=[],
    )

    actual, why = compute_modified_hunks(root, base_commit, prefixes, target_ref=target_ref)
    if actual is None:
        msg = f"upstream {base_commit}: cannot compute non-engine diff ({why})"
        if require_upstream:
            problems.append(msg)
        else:
            notes.append(msg + "; budget schema validated, diff check skipped")
        return problems, notes, stats

    stats["actual_files"] = len(actual)
    stats["actual_hunks"] = sum(actual.values())

    for path, count in sorted(actual.items()):
        entry = budget_files.get(path)
        if entry is None:
            problems.append(
                f"unbudgeted upstream file `{path}` has {count} -U0 hunk(s) against {base_commit}: "
                + _remediation_for(path, None, upstream_repo)
            )
            continue
        ceiling = int(entry["max_hunks"])
        if count > ceiling:
            problems.append(
                f"over-budget `{path}`: {count} -U0 hunk(s) > budget {ceiling} (owner={entry['owner']}, batch={entry['batch']}): "
                + _remediation_for(path, entry, upstream_repo)
            )

    slack: list[tuple[str, int, int]] = []
    for path, entry in sorted(budget_files.items()):
        ceiling = int(entry["max_hunks"])
        count = actual.get(path, 0)
        if count < ceiling:
            slack.append((path, count, ceiling))
    stats["slack"] = slack

    return problems, notes, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--require-upstream",
        action="store_true",
        help="fail when the upstream base commit is not in the local git object store (default: report note and skip diff)",
    )
    ap.add_argument("--budget", type=Path, default=None, help="path to non_engine_diff_budget.json")
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root directory")
    ap.add_argument("--target", default=None, help="optional git ref to compare against base commit (default: working tree)")
    ap.add_argument(
        "--report-slack",
        action="store_true",
        help="list budgeted files whose current hunk count is below max_hunks so maintainers can ratchet the budget down",
    )
    args = ap.parse_args(argv)

    problems, notes, stats = check_repo(
        root=args.root,
        budget_path=args.budget,
        require_upstream=args.require_upstream,
        target_ref=args.target,
    )
    for note in notes:
        print("note: " + note)
    for prob in problems:
        print("FAIL " + prob)
    if args.report_slack and stats.get("slack"):
        print("ratchet candidates (actual < max_hunks):")
        for path, count, ceiling in stats["slack"]:
            print(f"  {path}: {count} < {ceiling} (can drop by {ceiling - count})")
    if problems:
        print(f"non-engine drift budget: {len(problems)} problem(s)")
        return 1

    if stats.get("actual_files") is None:
        print(
            f"non-engine drift budget: schema ok ({stats.get('budgeted_files', 0)} budgeted files, "
            f"{stats.get('budgeted_hunks', 0)} budgeted hunks; upstream diff skipped)"
        )
    else:
        print(
            f"non-engine drift budget: ok ({stats['actual_files']}/{stats['budgeted_files']} modified upstream files, "
            f"{stats['actual_hunks']}/{stats['budgeted_hunks']} -U0 hunks vs {stats['base_commit']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
