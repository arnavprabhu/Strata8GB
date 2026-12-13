#!/usr/bin/env python3
"""Check Strata8GB version and two-tier 8 GB regression-gate metadata consistency.

    python tools/check_8gb_metadata.py

Verifies (standard library only, no GPU, no network):
  1. engine/CMakeLists.txt `project(strata VERSION ...)` equals docs/data/release.json control_version, and every
     strata-control-<version>-<platform> asset of the release carries that same version (the packages people install).
  2. Every upstream version claim in docs/QWEN4_8GB.md and README.md ("source version `X`", "rebased onto upstream `X`",
     "engine `X`" after "tracks upstream", "`X` version metadata") equals that version, and both pages cite the same
     upstream commit.  When the cited commit is in the local git object store, its engine/CMakeLists.txt must say the
     same version too (a shallow clone without the object is reported, not failed; --require-upstream fails it).
  3. engine/CMakePresets.json defines the `q4lite-sm89-check` configure, build and test presets with
     STRATA_CUDA_SPILL_GUARD=ON, STRATA_Q4_8GB_PARITY_TEST=ON and STRATA_GEOMETRY=q4_lite, builds the parity test and
     runs it; docs/QWEN4_8GB.md runs those presets from engine/ (cmake --build --preset and ctest --preset read the
     presets of the working directory, so `cmake -S engine --preset` from the root is not enough).
  4. tools/cuda_spill_baseline.json defines an `sm_89` baseline block and tools/exp_runner.py is committed.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRESET = "q4lite-sm89-check"
VERSION = r"([0-9]+(?:\.[0-9]+)+)"
CONTROL_ASSET_RE = re.compile(r"^strata-control-" + VERSION + r"-[A-Za-z0-9_]+-[A-Za-z0-9_]+\.(?:tar\.gz|zip)$")

# version claims about the upstream / source tree on the Strata8GB pages
DOC_VERSION_PATTERNS = (
    r"source version\s+`" + VERSION + "`",
    r"rebased onto upstream\s+`" + VERSION + "`",
    r"tracks upstream[^\n]*?engine\s+`" + VERSION + "`",
    r"`" + VERSION + r"`\s+version metadata",
)
DOC_COMMIT_PATTERNS = (
    r"`main` at `([0-9a-f]{7,40})`",
    r"tracks upstream \[[^\]]+\]\([^)]+\) \(`([0-9a-f]{7,40})`",
)


def parse_cmake_version(text: str) -> str | None:
    m = re.search(r"^project\(strata\s+VERSION\s+([0-9]+(?:\.[0-9]+)*)\b", text, re.M)
    return m.group(1) if m else None


def parse_doc_versions(text: str) -> list[str]:
    found: list[str] = []
    for pat in DOC_VERSION_PATTERNS:
        found += [m.group(1) for m in re.finditer(pat, text)]
    return found


# kept for callers of the first version of this script
parse_qwen4_doc_versions = parse_doc_versions


def parse_doc_commits(text: str) -> list[str]:
    found: list[str] = []
    for pat in DOC_COMMIT_PATTERNS:
        found += [m.group(1) for m in re.finditer(pat, text)]
    return found


def control_asset_versions(assets: list[str]) -> dict[str, str]:
    """{asset name: version} of the Control packages in a release's asset list."""
    out = {}
    for a in assets:
        m = CONTROL_ASSET_RE.match(a)
        if m:
            out[a] = m.group(1)
    return out


def upstream_cmake_version(root: Path, commit: str) -> tuple[str | None, str]:
    """(version, note): engine/CMakeLists.txt's project version at `commit` from the local object store, or (None, why)."""
    git = shutil.which("git")
    if not git:
        return None, "git is not installed"
    try:
        run = subprocess.run([git, "-C", str(root), "show", f"{commit}:engine/CMakeLists.txt"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"git failed ({e})"
    if run.returncode != 0:
        return None, f"commit {commit} is not in this clone"
    v = parse_cmake_version(run.stdout)
    return (v, "") if v else (None, f"{commit}:engine/CMakeLists.txt has no project(strata VERSION ...)")


def load_presets(path: Path) -> dict[str, list[dict]]:
    """Load a CMakePresets.json file and recursively merge any `include` preset files."""
    merged: dict[str, list[dict]] = {"configurePresets": [], "buildPresets": [], "testPresets": []}
    seen: set[Path] = set()

    def _visit(p: Path) -> None:
        rp = p.resolve()
        if rp in seen:
            return
        seen.add(rp)
        doc = json.loads(p.read_text(encoding="utf-8"))
        for inc in doc.get("include", []):
            inc_path = Path(inc)
            if not inc_path.is_absolute():
                inc_path = p.parent / inc_path
            if inc_path.exists():
                _visit(inc_path)
        for key in merged:
            merged[key].extend(doc.get(key, []))

    _visit(path)
    return merged


def documented_preset_commands_ok(doc: str) -> list[str]:
    problems = []
    if re.search(r"cmake\s+-S\s+engine\s+--preset", doc):
        problems.append("docs/QWEN4_8GB.md: `cmake -S engine --preset` from the root does not carry over to `cmake --build --preset` "
                        "and `ctest --preset`, which read engine/CMakePresets.json from the working directory: run them from engine/")
    for cmd in (f"cmake --preset {PRESET}", f"cmake --build --preset {PRESET}", f"ctest --preset {PRESET}"):
        at = doc.find(cmd)
        if at < 0:
            problems.append(f"docs/QWEN4_8GB.md: missing the preset command `{cmd}`")
            continue
        block = doc.rfind("```", 0, at)
        if "cd engine" not in doc[block if block >= 0 else 0:at]:
            problems.append(f"docs/QWEN4_8GB.md: `{cmd}` must run in engine/ (a `cd engine` before it in the same block)")
    return problems


def check_repo(root: Path = ROOT, require_upstream: bool = False) -> list[str]:
    problems: list[str] = []
    notes: list[str] = []

    cmake_path = root / "engine" / "CMakeLists.txt"
    doc_path = root / "docs" / "QWEN4_8GB.md"
    readme_path = root / "README.md"
    release_path = root / "docs" / "data" / "release.json"
    presets_path = root / "engine" / "CMakePresets.json"
    baseline_path = root / "tools" / "cuda_spill_baseline.json"
    runner_path = root / "tools" / "exp_runner.py"

    cmake_ver = parse_cmake_version(cmake_path.read_text(encoding="utf-8"))
    if not cmake_ver:
        problems.append("engine/CMakeLists.txt: could not parse project(strata VERSION ...)")

    # 1. the release's Control version and its packages
    if release_path.exists():
        rel = json.loads(release_path.read_text(encoding="utf-8"))
        ctrl_ver = rel.get("control_version")
        if cmake_ver and ctrl_ver != cmake_ver:
            problems.append(f"version mismatch: engine/CMakeLists.txt says {cmake_ver}, docs/data/release.json control_version is {ctrl_ver}")
        assets = control_asset_versions(list(rel.get("assets") or []))
        if not assets:
            problems.append("docs/data/release.json: the asset list has no strata-control-<version>-<platform> package")
        for name, v in sorted(assets.items()):
            if v != ctrl_ver:
                problems.append(f"docs/data/release.json: asset {name} is Control {v}, control_version is {ctrl_ver}")
    else:
        problems.append("docs/data/release.json: missing")

    # 2. the version and the upstream commit the Strata8GB pages name
    commits: dict[str, list[str]] = {}
    for path, label in ((doc_path, "docs/QWEN4_8GB.md"), (readme_path, "README.md")):
        if not path.exists():
            problems.append(f"{label}: missing")
            continue
        text = path.read_text(encoding="utf-8")
        vers = parse_doc_versions(text)
        if not vers:
            problems.append(f"{label}: could not find the documented upstream / source version")
        elif cmake_ver:
            for v in vers:
                if v != cmake_ver:
                    problems.append(f"version mismatch: engine/CMakeLists.txt says {cmake_ver}, {label} documents {v}")
        found = parse_doc_commits(text)
        if not found:
            problems.append(f"{label}: could not find the upstream commit it tracks")
        commits[label] = found
    cited = sorted({c for cs in commits.values() for c in cs})
    if len(cited) > 1 and not all(a.startswith(b) or b.startswith(a) for a in cited for b in cited):
        problems.append(f"the Strata8GB pages cite different upstream commits: {', '.join(cited)}")
    if cited and cmake_ver:
        commit = max(cited, key=len)
        up, why = upstream_cmake_version(root, commit)
        if up is None:
            msg = f"upstream {commit}: cannot read its engine/CMakeLists.txt ({why})"
            if require_upstream:
                problems.append(msg)
            else:
                notes.append(msg + "; not checked")
        elif up != cmake_ver:
            problems.append(f"version mismatch: the cited upstream {commit} is {up}, engine/CMakeLists.txt says {cmake_ver}")

    # 3. the presets and the documented commands
    presets = load_presets(presets_path)
    cfg = {p["name"]: p for p in presets.get("configurePresets", [])}
    bld = {p["name"]: p for p in presets.get("buildPresets", [])}
    tst = {p["name"]: p for p in presets.get("testPresets", [])}
    if PRESET not in cfg:
        problems.append(f"engine/CMakePresets.json: missing configurePreset '{PRESET}'")
    else:
        cv = cfg[PRESET].get("cacheVariables", {})
        for key, want in (("STRATA_GEOMETRY", "q4_lite"), ("STRATA_CUDA_SPILL_GUARD", "ON"), ("STRATA_Q4_8GB_PARITY_TEST", "ON")):
            if cv.get(key) != want:
                problems.append(f"engine/CMakePresets.json: {PRESET} must set {key}={want}")
    if PRESET not in bld:
        problems.append(f"engine/CMakePresets.json: missing buildPreset '{PRESET}'")
    elif "q4_8gb_budget_parity_test" not in (bld[PRESET].get("targets") or []):
        problems.append(f"engine/CMakePresets.json: buildPreset {PRESET} must build q4_8gb_budget_parity_test")
    if PRESET not in tst:
        problems.append(f"engine/CMakePresets.json: missing testPreset '{PRESET}'")
    else:
        flt = str(((tst[PRESET].get("filter") or {}).get("include") or {}).get("name", ""))
        for name in ("cuda_spill_guard", "q4_8gb_budget_parity_test"):
            if name not in flt.split("|"):
                problems.append(f"engine/CMakePresets.json: testPreset {PRESET} must run {name}")
    if doc_path.exists():
        problems += documented_preset_commands_ok(doc_path.read_text(encoding="utf-8"))

    # 4. the spill baseline and the hardware runner
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if "sm_89" not in baseline or not isinstance(baseline["sm_89"], dict) or not isinstance(baseline["sm_89"].get("instances"), list):
        problems.append("tools/cuda_spill_baseline.json: missing valid 'sm_89' baseline block")
    if not runner_path.exists():
        problems.append("tools/exp_runner.py: missing 8 GB hardware regression runner")

    check_repo.notes = notes  # type: ignore[attr-defined]
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--require-upstream", action="store_true",
                    help="fail when the cited upstream commit is not in the local git objects (default: report it)")
    a = ap.parse_args(argv)
    problems = check_repo(ROOT, require_upstream=a.require_upstream)
    for n in getattr(check_repo, "notes", []):
        print("note: " + n)
    for p in problems:
        print("FAIL " + p)
    if problems:
        print(f"8gb metadata: {len(problems)} problem(s)")
        return 1
    cmake_ver = parse_cmake_version((ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8"))
    print(f"8gb metadata: ok (source / Control {cmake_ver}, release Control packages, upstream commit, {PRESET}, sm_89 baseline, exp_runner.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
