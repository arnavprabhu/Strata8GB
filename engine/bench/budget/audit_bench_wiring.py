#!/usr/bin/env python3
"""Audit engine/bench wiring and upstream bench/micro/* CMake references.

Read-only diagnostic registered under CTest label `fork-8gb-guard`.
Reports dangling upstream `bench/micro/*` references and standalone GPU probes without
requiring edits to upstream CMake blocks, while asserting that the Strata8GB fork harness
files and optional include hook remain intact.
"""
import argparse
import os
import re
import sys


BENCH_REF_RE = re.compile(r"bench/[A-Za-z0-9_./\-${}]+?\.(?:cpp|cu|c|py)")


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audit engine/bench wiring for Strata8GB")
    ap.add_argument("--engine-dir", required=True, help="Path to engine/ directory")
    args = ap.parse_args(argv)

    engine_dir = os.path.abspath(args.engine_dir)
    failures = []

    # 1. Verify fork isolation contract: strata_fork.cmake, CMakePresets.fork.json, harness, and single hook
    required_files = [
        "cmake/strata_fork.cmake",
        "CMakePresets.fork.json",
        "bench/budget/deep_context_8gb_guard.cpp",
        "bench/budget/audit_bench_wiring.py",
    ]
    for rel in required_files:
        full = os.path.join(engine_dir, rel)
        if not os.path.isfile(full):
            failures.append("missing required fork file: %s" % rel)

    cmake_lists = os.path.join(engine_dir, "CMakeLists.txt")
    cmake_lists_text = read_text(cmake_lists) if os.path.isfile(cmake_lists) else ""
    hook_count = cmake_lists_text.count("include(cmake/strata_fork.cmake OPTIONAL)")
    if hook_count != 1:
        failures.append(
            "expected exactly 1 'include(cmake/strata_fork.cmake OPTIONAL)' hook in engine/CMakeLists.txt, found %d"
            % hook_count
        )

    # 2. Scan upstream CMake files for bench/micro/* references and report dangling ones
    cmake_files = [
        "CMakeLists.txt",
        "cmake/strata_gpu_engine.cmake",
        "cmake/strata_fork.cmake",
    ]
    referenced = set()
    dangling = []
    for rel in cmake_files:
        full = os.path.join(engine_dir, rel)
        if not os.path.isfile(full):
            continue
        text = read_text(full)
        for m in BENCH_REF_RE.finditer(text):
            ref = m.group(0)
            if "${" in ref:
                # Expand known oracle foreach items in strata_gpu_engine.cmake if present
                continue
            referenced.add(ref)
            if not os.path.isfile(os.path.join(engine_dir, ref)):
                dangling.append((rel, ref))

    # 3. Inventory actual files under engine/bench and note unwired standalone GPU probes
    bench_root = os.path.join(engine_dir, "bench")
    actual_files = []
    if os.path.isdir(bench_root):
        for root, _, files in os.walk(bench_root):
            for name in sorted(files):
                if name.endswith((".cpp", ".cu", ".py")):
                    rel = os.path.relpath(os.path.join(root, name), engine_dir).replace("\\", "/")
                    actual_files.append(rel)

    unwired = [f for f in actual_files if f not in referenced]

    unique_dangling = sorted(set(dangling))
    print("fork_bench_wiring_audit: scanned %d bench files across %d CMake files" % (len(actual_files), len(cmake_files)))
    if unique_dangling:
        print("  upstream dangling bench/* references (preserved for clean rebases, %d):" % len(unique_dangling))
        for src, ref in unique_dangling:
            print("    - %s -> %s (missing on disk)" % (src, ref))
    if unwired:
        print("  standalone/unwired bench files (%d):" % len(unwired))
        for f in sorted(unwired):
            print("    - %s" % f)

    if failures:
        for msg in failures:
            print("FAIL: %s" % msg, file=sys.stderr)
        return 1

    print("fork_bench_wiring_audit: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
