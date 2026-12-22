#!/usr/bin/env python3
"""Offline preflight checker for syncing Strata8GB with upstream Niko1221/Strata.

    python3 tools/upstream_sync_preflight.py --upstream <ref>

Standard-library only; operates entirely on local git objects without network access.
Checks:
  1. Compares fork HEAD (or --head) against an upstream ref (--upstream) via
     `git merge-base` and `git diff --name-status`.
  2. Groups colliding paths (modified/added/deleted on both sides since merge-base)
     by top-level directory (`engine/`, `terminal/`, `app/`, `.github/`, `docs/`,
     `tools/`, or root filename such as `README.md`).
  3. Flags modify-delete conflicts against UPSTREAM_ONLY workflows defined by
     `terminal/tests/terminal/test_fork_ci_contract.py` (e.g. `.github/workflows/intake.yml`),
     as well as any UPSTREAM_ONLY workflow present in HEAD.
  4. Verifies `tools/check_8gb_metadata.py` version parity and compares HEAD's
     `engine/CMakeLists.txt` version against the target upstream ref's version.

Exits non-zero when new modify-delete workflow conflicts or metadata pin mismatches exist.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Must stay in sync with UPSTREAM_ONLY in terminal/tests/terminal/test_fork_ci_contract.py
UPSTREAM_ONLY_WORKFLOWS = (
    "docker-images.yml",
    "intel-runner.yml",
    "intake.yml",
    "reopen.yml",
    "title-area.yml",
)


@dataclass
class PreflightReport:
    repo: str
    head_ref: str
    head_oid: str
    upstream_ref: str
    upstream_oid: str
    merge_base: str
    is_ancestor: bool
    fork_commits: int
    upstream_commits: int
    collisions_by_dir: dict[str, list[str]] = field(default_factory=dict)
    total_collisions: int = 0
    workflow_conflicts: list[str] = field(default_factory=list)
    head_engine_version: str | None = None
    upstream_engine_version: str | None = None
    metadata_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.workflow_conflicts and not self.metadata_errors

    def to_dict(self) -> dict[str, object]:
        return {
            "repo": self.repo,
            "head_ref": self.head_ref,
            "head_oid": self.head_oid,
            "upstream_ref": self.upstream_ref,
            "upstream_oid": self.upstream_oid,
            "merge_base": self.merge_base,
            "is_ancestor": self.is_ancestor,
            "fork_commits": self.fork_commits,
            "upstream_commits": self.upstream_commits,
            "total_collisions": self.total_collisions,
            "collisions_by_dir": self.collisions_by_dir,
            "workflow_conflicts": self.workflow_conflicts,
            "head_engine_version": self.head_engine_version,
            "upstream_engine_version": self.upstream_engine_version,
            "metadata_errors": self.metadata_errors,
            "ok": self.ok,
        }


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _rev_parse(repo: Path, ref: str) -> str:
    res = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if res.returncode != 0:
        raise ValueError(f"cannot resolve git commit ref {ref!r}: {res.stderr.strip()}")
    return res.stdout.strip()


def _parse_cmake_version(text: str) -> str | None:
    m = re.search(r"^project\(strata\s+VERSION\s+([0-9]+(?:\.[0-9]+)*)\b", text, re.M)
    return m.group(1) if m else None


def _engine_version_at(repo: Path, ref: str) -> str | None:
    res = _git(repo, "show", f"{ref}:engine/CMakeLists.txt")
    if res.returncode != 0:
        return None
    return _parse_cmake_version(res.stdout)


def _diff_name_status(repo: Path, base: str, target: str) -> dict[str, str]:
    """Return {path: status_code} between base and target (renames expand to old=D, new=A)."""
    res = _git(repo, "diff", "--name-status", "--no-renames", base, target)
    if res.returncode != 0:
        raise RuntimeError(f"git diff failed ({base}..{target}): {res.stderr.strip()}")
    changes: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        status, path = parts[0].strip(), parts[1].strip()
        changes[path] = status[:1]
    return changes


def _path_exists_at(repo: Path, ref: str, path: str) -> bool:
    res = _git(repo, "cat-file", "-e", f"{ref}:{path}")
    return res.returncode == 0


def _top_level_group(path: str) -> str:
    if "/" in path:
        return path.split("/", 1)[0] + "/"
    return path


def _count_commits(repo: Path, rev_range: str) -> int:
    res = _git(repo, "rev-list", "--count", rev_range)
    if res.returncode != 0:
        return 0
    return int(res.stdout.strip() or "0")


def _default_upstream_ref(repo: Path) -> str:
    # Prefer local tracking ref upstream/main if present.
    res = _git(repo, "rev-parse", "--verify", "upstream/main^{commit}")
    if res.returncode == 0:
        return "upstream/main"
    # Fall back to cited upstream commit in README.md or docs/QWEN4_8GB.md.
    for rel in ("README.md", "docs/QWEN4_8GB.md"):
        p = repo / rel
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"tracks upstream \[[^\]]+\]\([^)]+\) \(`([0-9a-f]{7,40})`", text)
            if not m:
                m = re.search(r"`main` at `([0-9a-f]{7,40})`", text)
            if m:
                return m.group(1)
    raise ValueError("could not auto-detect --upstream ref (pass --upstream <ref> explicitly)")


def run_preflight(
    repo: Path,
    upstream_ref: str,
    head_ref: str = "HEAD",
    *,
    run_metadata_script: bool = True,
) -> PreflightReport:
    head_oid = _rev_parse(repo, head_ref)
    upstream_oid = _rev_parse(repo, upstream_ref)

    mb_res = _git(repo, "merge-base", head_oid, upstream_oid)
    if mb_res.returncode != 0:
        raise ValueError(f"no common merge-base between {head_ref} and {upstream_ref}: {mb_res.stderr.strip()}")
    merge_base = mb_res.stdout.strip()

    anc_res = _git(repo, "merge-base", "--is-ancestor", upstream_oid, head_oid)
    is_ancestor = anc_res.returncode == 0

    fork_commits = _count_commits(repo, f"{merge_base}..{head_oid}")
    upstream_commits = _count_commits(repo, f"{merge_base}..{upstream_oid}")

    fork_changes = _diff_name_status(repo, merge_base, head_oid)
    upstream_changes = _diff_name_status(repo, merge_base, upstream_oid)

    colliding = sorted(set(fork_changes) & set(upstream_changes))
    grouped: dict[str, list[str]] = defaultdict(list)
    for path in colliding:
        grouped[_top_level_group(path)].append(path)
    collisions_by_dir = dict(
        sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    )

    workflow_conflicts: list[str] = []
    for wf in UPSTREAM_ONLY_WORKFLOWS:
        wf_path = f".github/workflows/{wf}"
        if _path_exists_at(repo, head_oid, wf_path):
            workflow_conflicts.append(
                f"{wf_path}: UPSTREAM_ONLY workflow is present in {head_ref} (violates fork CI contract)"
            )
        f_status = fork_changes.get(wf_path)
        u_status = upstream_changes.get(wf_path)
        if f_status == "D" and u_status in {"M", "A", "T"}:
            workflow_conflicts.append(
                f"{wf_path}: modify-delete conflict (fork deleted UPSTREAM_ONLY workflow; upstream {u_status})"
            )
        elif not _path_exists_at(repo, head_oid, wf_path) and u_status in {"M", "A", "T"}:
            workflow_conflicts.append(
                f"{wf_path}: modify-delete conflict (absent in {head_ref}; upstream {u_status})"
            )

    head_ver = _engine_version_at(repo, head_oid)
    upstream_ver = _engine_version_at(repo, upstream_oid)

    metadata_errors: list[str] = []
    if head_ver and upstream_ver and head_ver != upstream_ver:
        metadata_errors.append(
            f"engine/CMakeLists.txt version mismatch: {head_ref} is {head_ver}, {upstream_ref} is {upstream_ver}"
        )

    if run_metadata_script:
        meta_script = repo / "tools" / "check_8gb_metadata.py"
        if meta_script.is_file():
            m_res = subprocess.run(
                [sys.executable, str(meta_script), "--require-upstream"],
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=60,
            )
            if m_res.returncode != 0:
                lines = [ln.strip() for ln in (m_res.stdout + "\n" + m_res.stderr).splitlines() if ln.strip()]
                for ln in lines:
                    if ln.startswith("FAIL ") or ln.startswith("8gb metadata:"):
                        metadata_errors.append(ln)
                if not metadata_errors:
                    metadata_errors.append(f"check_8gb_metadata.py exited with status {m_res.returncode}")

    return PreflightReport(
        repo=str(repo),
        head_ref=head_ref,
        head_oid=head_oid,
        upstream_ref=upstream_ref,
        upstream_oid=upstream_oid,
        merge_base=merge_base,
        is_ancestor=is_ancestor,
        fork_commits=fork_commits,
        upstream_commits=upstream_commits,
        collisions_by_dir=collisions_by_dir,
        total_collisions=len(colliding),
        workflow_conflicts=workflow_conflicts,
        head_engine_version=head_ver,
        upstream_engine_version=upstream_ver,
        metadata_errors=metadata_errors,
    )


def format_report(report: PreflightReport) -> str:
    lines = [
        f"upstream sync preflight: {report.head_ref} ({report.head_oid[:9]}) vs {report.upstream_ref} ({report.upstream_oid[:9]})",
        f"  merge-base: {report.merge_base[:9]}  ancestor: {'yes' if report.is_ancestor else 'no'}  "
        f"commits: +{report.fork_commits} fork / +{report.upstream_commits} upstream",
        f"  engine version: head={report.head_engine_version or 'unknown'}  upstream={report.upstream_engine_version or 'unknown'}",
        f"  colliding paths: {report.total_collisions}",
    ]
    for group, paths in report.collisions_by_dir.items():
        lines.append(f"    {group}: {len(paths)}")
        for p in paths[:10]:
            lines.append(f"      - {p}")
        if len(paths) > 10:
            lines.append(f"      ... (+{len(paths) - 10} more)")
    if report.workflow_conflicts:
        lines.append(f"  FAIL workflow conflicts ({len(report.workflow_conflicts)}):")
        for msg in report.workflow_conflicts:
            lines.append(f"    - {msg}")
    else:
        lines.append("  workflow contract: ok (0 UPSTREAM_ONLY modify-delete conflicts)")
    if report.metadata_errors:
        lines.append(f"  FAIL metadata parity ({len(report.metadata_errors)}):")
        for msg in report.metadata_errors:
            lines.append(f"    - {msg}")
    else:
        lines.append("  metadata parity: ok")
    lines.append(f"result: {'OK' if report.ok else 'FAIL'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline preflight drift/collision checker for syncing Strata8GB with upstream."
    )
    parser.add_argument(
        "--upstream",
        default=None,
        help="Upstream git ref or commit SHA to compare against (default: upstream/main or cited commit).",
    )
    parser.add_argument("--head", default="HEAD", help="Fork git ref to check (default: HEAD).")
    parser.add_argument("--repo", default=str(ROOT), help="Path to git repository (default: repo root).")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    parser.add_argument(
        "--no-metadata-script",
        action="store_true",
        help="Skip invoking tools/check_8gb_metadata.py (still compares engine/CMakeLists.txt versions).",
    )
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    try:
        upstream_ref = args.upstream or _default_upstream_ref(repo)
        report = run_preflight(
            repo,
            upstream_ref,
            args.head,
            run_metadata_script=not args.no_metadata_script,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"upstream sync preflight: ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
