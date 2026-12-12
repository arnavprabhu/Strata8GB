#!/usr/bin/env python3
"""Check Strata8GB engine version and two-tier 8 GB regression-gate metadata consistency.

    python tools/check_8gb_metadata.py

Verifies (standard library only, no GPU, no network):
  1. engine/CMakeLists.txt `project(strata VERSION ...)` matches the documented engine version
     in docs/QWEN4_8GB.md and control_version in docs/data/release.json.
  2. engine/CMakePresets.json defines the `q4lite-sm89-check` configure, build, and test presets
     with STRATA_CUDA_SPILL_GUARD=ON and STRATA_GEOMETRY=q4_lite.
  3. tools/cuda_spill_baseline.json defines an `sm_89` baseline block.
  4. tools/exp_runner.py is committed in the repository.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_cmake_version(text: str) -> str | None:
    m = re.search(r"^project\(strata\s+VERSION\s+([0-9]+(?:\.[0-9]+)*)\b", text, re.M)
    return m.group(1) if m else None


def parse_qwen4_doc_versions(text: str) -> list[str]:
    found: list[str] = []
    for pat in (
        r"engine\s+`([0-9]+(?:\.[0-9]+)*)`",
        r"rebased onto upstream\s+`([0-9]+(?:\.[0-9]+)*)`",
    ):
        for m in re.finditer(pat, text):
            found.append(m.group(1))
    return found


def check_repo(root: Path = ROOT) -> list[str]:
    problems: list[str] = []

    cmake_path = root / "engine" / "CMakeLists.txt"
    doc_path = root / "docs" / "QWEN4_8GB.md"
    release_path = root / "docs" / "data" / "release.json"
    presets_path = root / "engine" / "CMakePresets.json"
    baseline_path = root / "tools" / "cuda_spill_baseline.json"
    runner_path = root / "tools" / "exp_runner.py"

    cmake_ver = parse_cmake_version(cmake_path.read_text(encoding="utf-8"))
    if not cmake_ver:
        problems.append("engine/CMakeLists.txt: could not parse project(strata VERSION ...)")

    doc_vers = parse_qwen4_doc_versions(doc_path.read_text(encoding="utf-8"))
    if not doc_vers:
        problems.append("docs/QWEN4_8GB.md: could not find documented engine version")
    elif cmake_ver:
        for v in doc_vers:
            if v != cmake_ver:
                problems.append(
                    f"version mismatch: engine/CMakeLists.txt says {cmake_ver}, "
                    f"docs/QWEN4_8GB.md documents {v}"
                )

    if release_path.exists():
        rel = json.loads(release_path.read_text(encoding="utf-8"))
        ctrl_ver = rel.get("control_version")
        if cmake_ver and ctrl_ver != cmake_ver:
            problems.append(
                f"version mismatch: engine/CMakeLists.txt says {cmake_ver}, "
                f"docs/data/release.json control_version is {ctrl_ver}"
            )

    presets = json.loads(presets_path.read_text(encoding="utf-8"))
    cfg = {p["name"]: p for p in presets.get("configurePresets", [])}
    bld = {p["name"]: p for p in presets.get("buildPresets", [])}
    tst = {p["name"]: p for p in presets.get("testPresets", [])}
    if "q4lite-sm89-check" not in cfg:
        problems.append("engine/CMakePresets.json: missing configurePreset 'q4lite-sm89-check'")
    else:
        cv = cfg["q4lite-sm89-check"].get("cacheVariables", {})
        if cv.get("STRATA_GEOMETRY") != "q4_lite":
            problems.append("engine/CMakePresets.json: q4lite-sm89-check must set STRATA_GEOMETRY=q4_lite")
        if cv.get("STRATA_CUDA_SPILL_GUARD") != "ON":
            problems.append("engine/CMakePresets.json: q4lite-sm89-check must set STRATA_CUDA_SPILL_GUARD=ON")
    if "q4lite-sm89-check" not in bld:
        problems.append("engine/CMakePresets.json: missing buildPreset 'q4lite-sm89-check'")
    if "q4lite-sm89-check" not in tst:
        problems.append("engine/CMakePresets.json: missing testPreset 'q4lite-sm89-check'")

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if "sm_89" not in baseline or not isinstance(baseline["sm_89"], dict) or not isinstance(baseline["sm_89"].get("instances"), list):
        problems.append("tools/cuda_spill_baseline.json: missing valid 'sm_89' baseline block")

    if not runner_path.exists():
        problems.append("tools/exp_runner.py: missing 8 GB hardware regression runner")

    return problems


def main() -> int:
    problems = check_repo(ROOT)
    for p in problems:
        print("FAIL " + p)
    if problems:
        print(f"8gb metadata: {len(problems)} problem(s)")
        return 1
    cmake_ver = parse_cmake_version((ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8"))
    print(f"8gb metadata: ok (engine {cmake_ver}, q4lite-sm89-check, sm_89 baseline, exp_runner.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
