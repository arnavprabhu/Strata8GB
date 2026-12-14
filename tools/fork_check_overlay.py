"""Strata8GB fork overlay for tools/check (stdlib-only).

Loaded optionally by tools/check at import time so fork-only steps, timeouts, GPU probes,
sanitizer presets, Rust crate tests, 8GB metadata docs checks, extra py-tools paths, and
--device-tests live outside upstream tools/check.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time


def fresh(path):
    """Remove a file a previous run left at this path (a reused --scratch keeps its logs and result files), so this run
    reads back only what it writes itself.  Returns "" or, when the old file cannot be removed, why."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        return "cannot remove %s left by an earlier run (%s)" % (path, e)
    return ""


# The runtime's own device masks: a card they hide is not there for the tests, whatever nvidia-smi or rocminfo list.
GPU_MASKS = {
    "cuda-test": ("CUDA_VISIBLE_DEVICES",),
    "hip-test": ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"),
}


def gpu_masks(preset, env):
    """The device masks set in env for this preset's runtime, as 'NAME=value' (for the reason of a "not run")."""
    return ["%s=%r" % (k, env[k]) for k in GPU_MASKS.get(preset, ()) if k in env]


def parse_device_list(text):
    """strata-device --list-devices -> (usable, unusable): 'N: name' and 'N: name (why)' per device the runtime enumerates.
    A device the runtime cannot describe or that this build cannot run (its 'cannot run:' line) is not usable."""
    devices = []
    for line in text.splitlines():
        m = re.match(r"^device (\d+): (.*)$", line.rstrip())
        if m:
            name = m.group(2).strip()
            why = "the runtime cannot describe it" if name.startswith("(the runtime cannot describe it") else ""
            devices.append([m.group(1), name, why])
        elif devices and line.strip().startswith("cannot run:"):
            devices[-1][2] = line.strip()[len("cannot run:"):].strip() or "cannot run"
    usable = ["%s: %s" % (o, n) for o, n, why in devices if not why]
    unusable = ["%s: %s (%s)" % (o, n, why) for o, n, why in devices if why]
    return usable, unusable


def apply(ns):
    """Apply Strata8GB fork steps and CLI flags onto the tools/check module namespace."""

    def find_program(build, name):
        exe = name + (".exe" if ns["WIN"] else "")
        for cand in [os.path.join(build, exe)] + sorted(glob.glob(os.path.join(build, "*", exe))):
            if os.path.isfile(cand):
                return cand
        return None

    def probe_gpu_devices(ctx, name, build, env, timeout, cmake, log):
        """Ask the GPU runtime itself, through the strata-device program this build tree made, which devices it can use.
        Returns (usable list, reason when there is none).  Inventory tools (nvidia-smi -L, rocminfo) are not asked: they list
        cards the runtime may not reach (a mask, a container without the device nodes, a driver/runtime mismatch, an arch this
        build has no code for).

        Only this invocation's answer counts.  A reused --scratch still holds the earlier run's device log and build tree, so
        the log is removed before the probe writes it, and strata-device must be a target of the build configured now
        (`cmake --build --target strata-device`): a program or a device list an earlier run left never authorizes the device
        tests."""
        plog = ctx.scratch.path(name + "-devices.log")
        why = ns["fresh"](plog)
        if why:
            return [], why
        t0 = time.time()
        rc, _ = ns["run_cmd"]([cmake, "--build", build, "--target", "strata-device"], ns["ENGINE"], env, timeout, log)
        if rc != 0:
            return [], "this build has no strata-device program to ask the GPU runtime (cmake --build --target strata-device %s)" % (
                "timed out" if rc is None else "exited %s" % rc)
        exe = ns["find_program"](build, "strata-device")
        if not exe:
            return [], "the build has no strata-device program to ask the GPU runtime"
        rc, _ = ns["run_cmd"]([exe, "--list-devices"], build, env, max(10, timeout - (time.time() - t0)), plog)
        text = "\n".join(ns["tail"](plog, 10000))
        if rc is None:
            return [], "strata-device --list-devices timed out after %d s" % timeout
        if rc != 0:
            return [], "strata-device --list-devices exited %s" % rc
        usable, unusable = ns["parse_device_list"](text)
        if usable:
            return usable, ""
        return [], "the GPU runtime has no usable device" + ("; " + "; ".join(unusable) if unusable else "")

    def step_cmake(name="cmake-cpu", preset="cpu-check-native", ctest_timeout=120, extra_env=None, unix_only=False,
                   toolkit=None, host_label=None, build_targets=None, test_label=None, ctest_regex=None):
        """A CMake preset's configure, build and CTest.  For a GPU preset, toolkit=(program, label) must be on PATH and
        host_label names the CTest label that runs without a device: only those tests run unless --device-tests asks for all
        of them, and then only when the GPU runtime itself reports a usable device (probe_gpu_devices).  build_targets limits
        `cmake --build` to specific targets; test_label filters CTest with `-L`; ctest_regex filters CTest with `-R`."""
        def run(ctx):
            r = ns["Result"](name)
            shutil = ns["shutil"]
            if unix_only and ns["WIN"]:
                r.reason = "%s is only supported on Linux/macOS (GCC/Clang)" % name
                return r
            if toolkit and not shutil.which(toolkit[0]):
                r.reason = "%s is not installed (%s toolkit not on PATH)" % toolkit
                return r
            cmake, ninja = shutil.which("cmake"), shutil.which("ninja")
            if not cmake:
                r.reason = "cmake is not installed"
                return r
            if not ninja:
                r.reason = "ninja is not installed (the %s preset uses the Ninja generator)" % preset
                return r
            env = ctx.scratch.env()
            if extra_env:
                for k, v in extra_env.items():
                    env.setdefault(k, v)
            if ns["WIN"]:
                env, why = ns["msvc_env"](env)
                if why:
                    r.reason = why
                    return r
            elif not any(shutil.which(c) for c in ("c++", "g++", "clang++")):
                r.reason = "no C++ compiler (c++, g++ or clang++) on PATH"
                return r
            build = ctx.scratch.path("build-" + preset)
            log = ctx.scratch.path(name + ".log")
            junit = ctx.scratch.path(name + ".xml")
            for old in (log, junit):
                why = ns["fresh"](old)
                if why:
                    r.reason = why
                    r.failures.append(why)
                    r.status = "failed"
                    return r
            t = ctx.timeout(name)
            t0 = time.time()
            build_cmd = [cmake, "--build", build, "--parallel", str(ctx.jobs)]
            if build_targets:
                build_cmd += ["--target", *build_targets]
            for label, cmd in (("configure", [cmake, "--preset", preset, "-B", build]),
                               ("build", build_cmd)):
                rc, _ = ns["run_cmd"](cmd, ns["ENGINE"], env, max(30, t - (time.time() - t0)), log)
                if rc is None or rc != 0:
                    r.seconds = time.time() - t0
                    r.failures.append("cmake " + label + (" (timed out)" if rc is None else ""))
                    r.reason = " | ".join(l.strip() for l in ns["tail"](log, 4))[:300]
                    return ns["finish"](r, rc if rc is not None else 1, rc is None, log)
            mode = ""
            ctest_filter = []
            if host_label:
                if getattr(ctx, "device_tests", False):
                    usable, why = ns["probe_gpu_devices"](ctx, name, build, env, max(30, min(120, t - (time.time() - t0))), cmake, log)
                    if not usable:
                        masks = ns["gpu_masks"](preset, env)
                        r.seconds, r.log = time.time() - t0, log
                        r.reason = "--device-tests asked for the device tests, but %s%s" % (
                            why, " (" + ", ".join(masks) + ")" if masks else "")
                        return r
                    mode = "all tests (--device-tests; runtime devices: %s)" % ", ".join(usable)
                else:
                    ctest_filter = ["-L", host_label]
                    mode = "%s tests only (device tests need --device-tests)" % host_label.strip("^$")
            elif test_label:
                ctest_filter = ["-L", test_label]
                mode = "%s tests only" % test_label.strip("^$")
            if ctest_regex:
                ctest_filter += ["-R", ctest_regex]
            rc, _ = ns["run_cmd"]([shutil.which("ctest"), "--test-dir", build, "--output-on-failure",
                                   "--parallel", str(min(ctx.jobs, 8)), "--timeout", str(ctest_timeout),
                                   "--no-tests=error", "--output-junit", junit] + ctest_filter,
                                  ns["ROOT"], env, max(30, t - (time.time() - t0)), log)
            r.seconds = time.time() - t0
            if rc is None:
                return ns["finish"](r, 1, True, log)
            if not ns["parse_junit"](junit, r):
                r.failures.append("ctest wrote no result file")
                return ns["finish"](r, 1, False, log)
            with open(log, "rb") as f:
                for line in f.read().decode("utf-8", "replace").splitlines():
                    if "strata tests:" in line:
                        r.reason = line.split("-- ", 1)[-1].strip()
                        break
            if mode:
                r.reason = "%s; %s" % (r.reason, mode) if r.reason else mode
            return ns["finish"](r, rc, False, log)
        return run

    base_step_pytest = ns["step_pytest"]
    base_step_npm = ns["step_npm"]

    def step_pytest(name, targets, extra=(), need_node=False, cwd=None):
        inner = base_step_pytest(name, targets, extra=extra, need_node=need_node, cwd=cwd)

        def run(ctx):
            junit = ctx.scratch.path(name + ".xml")
            why = ns["fresh"](junit)
            if why:
                r = ns["Result"](name)
                r.status, r.reason = "failed", why
                r.failures.append(why)
                return r
            return inner(ctx)

        return run

    def step_npm(name, script, args=()):
        inner = base_step_npm(name, script, args=args)

        def run(ctx):
            junit = ctx.scratch.path(name + ".xml")
            why = ns["fresh"](junit)
            if why:
                r = ns["Result"](name)
                r.status, r.reason = "failed", why
                r.failures.append(why)
                return r
            return inner(ctx)

        return run

    def step_docs(ctx):
        """The documentation checks that need no tools but Python: links, release manifest, 8gb metadata, capability table, bench index, settings register, the vendored ggml manifest."""
        r = ns["Result"]("docs")
        log = ctx.scratch.path("docs.log")
        r.log = log
        for label, script, args in (
            ("links", "check_links.py", ()),
            ("release manifest", "release_manifest.py", ("--check",)),
            ("8gb metadata", "check_8gb_metadata.py", ()),
            ("capability table", "capability_table.py", ("--check",)),
            ("bench results index", "bench_results_index.py", ("--check",)),
            ("settings register", "settings_register.py", ("--check",)),
            ("vendored ggml and gguf-py (engine/third_party/strata-ggml, strata-gguf-py)", "check_vendored.py", ()),
            ("no new ggml / llama.cpp provenance without an allowlist entry (tools/no_ggml_allowlist.txt)", "check_no_ggml.py", ("--sources",)),
        ):
            path = os.path.join(ns["ROOT"], "tools", script)
            if not os.path.exists(path):
                r.skipped += 1
                r.skips["%s: terminal/tools/%s is not in this checkout" % (label, script)] = 1
                continue
            rc, secs = ns["run_cmd"]([sys.executable, path, *args], ns["ROOT"], ctx.scratch.env(), ctx.timeout("docs"), log)
            r.seconds += secs
            if rc == 0:
                r.passed += 1
            else:
                r.failed += 1
                r.failures.append("%s (exit %s)" % (label, rc))
        if r.failed:
            r.status = "failed"
            r.reason = " | ".join(l.strip() for l in ns["tail"](log, 4))[:300]
        else:
            r.status = "passed"
        return r

    def step_rust(ctx):
        """Run cargo test in terminal/crates/strata-gguf-preflight and app/desktop/src-tauri."""
        r = ns["Result"]("rust-test")
        cargo = ns["shutil"].which("cargo")
        if not cargo:
            r.reason = "cargo is not installed"
            return r
        crates = (
            ("strata-gguf-preflight", os.path.join(ns["ROOT"], "terminal", "crates", "strata-gguf-preflight"), {}),
            ("strata-desktop", os.path.join(ns["ROOT"], "app", "desktop", "src-tauri"), {"TAURI_CONFIG": '{"bundle":{"resources":[]}}'}),
        )
        log = ctx.scratch.path("rust-test.log")
        r.log = log
        t = ctx.timeout("rust-test")
        t0 = time.time()
        overall_rc = 0
        timed_out = False
        linux_schema = os.path.join(ns["ROOT"], "app", "desktop", "src-tauri", "gen", "schemas", "linux-schema.json")
        had_linux_schema = os.path.exists(linux_schema)
        try:
            for label, crate_dir, extra_env in crates:
                if not os.path.isdir(crate_dir):
                    r.failures.append("%s: directory not found (%s)" % (label, crate_dir))
                    overall_rc = overall_rc or 1
                    continue
                rem = max(30, t - (time.time() - t0))
                offset = os.path.getsize(log) if os.path.exists(log) else 0
                env = ctx.scratch.env()
                for k, v in extra_env.items():
                    env.setdefault(k, v)
                rc, _ = ns["run_cmd"]([cargo, "test", "-j", str(ctx.jobs)], crate_dir, env, rem, log)
                with open(log, "rb") as f:
                    f.seek(offset)
                    out = f.read().decode("utf-8", "replace")
                for m in re.finditer(r"test result:\s+\w+\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;", out):
                    r.passed += int(m.group(1))
                    r.failed += int(m.group(2))
                    r.skipped += int(m.group(3))
                crate_fails = [m.group(1) for m in re.finditer(r"^test\s+(\S+)\s+\.\.\.\s+FAILED$", out, re.M)]
                for name in crate_fails:
                    r.failures.append("%s::%s" % (label, name))
                if rc is None:
                    timed_out = True
                    overall_rc = 1
                    break
                if rc != 0:
                    overall_rc = rc
                    if not crate_fails:
                        r.failures.append("%s (exit %s)" % (label, rc))
        finally:
            if not had_linux_schema and os.path.exists(linux_schema):
                try:
                    os.remove(linux_schema)
                except OSError:
                    pass
        r.seconds = time.time() - t0
        if r.skipped:
            r.skips["ignored in cargo test"] = r.skipped
        return ns["finish"](r, overall_rc, timed_out, log)

    class Ctx(ns["Ctx"]):
        def __init__(self, scratch, scale, jobs, shard=None, device_tests=False):
            super().__init__(scratch, scale, jobs, shard)
            self.device_tests = device_tests

        def timeout(self, name):
            return int(ns["TIMEOUTS"][name] * self.scale)

    def main(argv=None):
        ap = argparse.ArgumentParser(description="Strata fast checks (see the top of this file)")
        ap.add_argument("--only", help="comma list of steps")
        ap.add_argument("--skip", help="comma list of steps to leave out")
        ap.add_argument("--list", action="store_true", help="list the steps and their timeouts")
        ap.add_argument("--scratch", help="scratch folder (default: a new one under the temp folder, removed at the end)")
        ap.add_argument("--keep", action="store_true", help="keep the scratch folder (logs, build tree)")
        ap.add_argument("--json", help="also write the result to this file")
        ap.add_argument("--strict", action="store_true", help="exit 2 when a step could not run")
        ap.add_argument("--device-tests", action="store_true",
                        help="cmake-cuda / cmake-hip: run every test, the GPU ones included, when the GPU runtime reports a usable "
                             "device (default: the host-guard tests only); \"not run\" when it reports none")
        ap.add_argument("--timeout-scale", type=float, default=1.0, help="multiply every step's timeout")
        ap.add_argument("--shard", help="I/N: run every N-th test file of the Python steps (e.g. 1/4), for a machine with short job limits")
        ap.add_argument("--jobs", type=int, default=max(2, min(16, (os.cpu_count() or 4) // 2)), help="build/test parallelism")
        a = ap.parse_args(argv)
        if a.list:
            for s in ns["STEPS"]:
                print("%-16s timeout %ds%s" % (s, ns["TIMEOUTS"][s], " (opt-in: --only)" if s in ns["OPT_IN_STEPS"] else ""))
            return 0
        want = [s.strip() for s in a.only.split(",")] if a.only else list(ns["DEFAULT_STEPS"])
        for s in want + [x.strip() for x in (a.skip or "").split(",") if x.strip()]:
            if s not in ns["STEPS"]:
                ap.error("unknown step %r (try --list)" % s)
        want = [s for s in want if s not in [x.strip() for x in (a.skip or "").split(",")]]
        if a.device_tests and not ns["GPU_STEPS"].intersection(want):
            ap.error("--device-tests needs a GPU step: --only %s" % ",".join(sorted(ns["GPU_STEPS"])))
        scratch = ns["Scratch"](a.scratch, a.keep)
        shard = None
        if a.shard:
            m = re.match(r"^(\d+)/(\d+)$", a.shard)
            if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
                ap.error("--shard wants I/N with 1 <= I <= N, for example 2/4")
            shard = (int(m.group(1)), int(m.group(2)))
        ctx = ns["Ctx"](scratch, a.timeout_scale, a.jobs, shard, device_tests=a.device_tests)
        results = []
        print("tools/check: %s, python %s, scratch %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), sys.version.split()[0], scratch.dir), flush=True)
        try:
            for s in want:
                print("... %s" % s, flush=True)
                try:
                    r = ns["STEP_FUNCS"][s](ctx)
                except Exception as e:  # noqa: BLE001  a bug in this script is a failure, never a pass
                    r = ns["Result"](s)
                    r.status, r.reason = "failed", "tools/check itself failed: %r" % (e,)
                    r.failures.append(r.reason)
                print("    %s %s%s" % (
                    s, r.status, " (%s)" % r.reason if s in (ns["GPU_STEPS"] | ns["GPU_HOST_STEPS"]) and r.reason else ""),
                    flush=True)
                results.append(r)
            print()
            print(ns["table"](results))
            for r in results:
                if r.failures:
                    print("\nFAILED in %s (%d):" % (r.name, len(r.failures)))
                    for f in r.failures[:40]:
                        print("  " + f)
                    if len(r.failures) > 40:
                        print("  ... %d more (see %s)" % (len(r.failures) - 40, r.log))
                    if r.log:
                        print("  log: " + r.log)
            skips = [(r.name, k, v) for r in results for k, v in sorted(r.skips.items(), key=lambda kv: -kv[1])]
            if skips:
                print("\nSKIPPED, with the reason:")
                for name, reason, n in skips:
                    print("  %-14s %5d  %s" % (name, n, reason))
            nrun = [r for r in results if r.status == "not run"]
            failed = [r for r in results if r.status == "failed"]
            print("\ncheck: %d passed, %d failed, %d not run (of %d steps)" % (
                len([r for r in results if r.status == "passed"]), len(failed), len(nrun), len(results)))
            if a.json:
                with open(a.json, "w", encoding="utf-8") as f:
                    json.dump([r.row() for r in results], f, indent=1)
            if a.keep or a.scratch:
                print("scratch kept: " + scratch.dir)
            return 1 if failed else (2 if (a.strict and nrun) else 0)
        finally:
            scratch.cleanup()

    timeouts = {
        "cmake-cpu": 1800,
        "cmake-cuda": 3600,
        "cmake-q4lite-sm89": 3600,
        "cmake-hip": 3600,
        "cmake-tsan": 3600,
        "cmake-asan-ubsan": 3600,
        "cmake-tsan-offload": 3600,
        "cmake-asan-ubsan-offload": 3600,
        "py-tests": 3600,
        "py-serve": 1800,
        "py-tools": 1200,
        "py-optional": 900,
        "rust-test": 1800,
        "host-typecheck": 600,
        "host-test": 1800,
        "host-build": 600,
        "snapshot": 900,
        "docs": 300,
        "app-gate": 900,
    }
    gpu_steps = {"cmake-cuda", "cmake-hip"}
    gpu_host_steps = {"cmake-q4lite-sm89"}
    sanitizer_steps = {"cmake-tsan", "cmake-asan-ubsan", "cmake-tsan-offload", "cmake-asan-ubsan-offload"}
    opt_in_steps = gpu_steps | gpu_host_steps | sanitizer_steps
    steps = list(timeouts)
    default_steps = [s for s in steps if s not in opt_in_steps]

    ns.update({
        "TIMEOUTS": timeouts,
        "GPU_STEPS": gpu_steps,
        "GPU_HOST_STEPS": gpu_host_steps,
        "SANITIZER_STEPS": sanitizer_steps,
        "OPT_IN_STEPS": opt_in_steps,
        "STEPS": steps,
        "DEFAULT_STEPS": default_steps,
        "fresh": fresh,
        "GPU_MASKS": GPU_MASKS,
        "gpu_masks": gpu_masks,
        "parse_device_list": parse_device_list,
        "find_program": find_program,
        "probe_gpu_devices": probe_gpu_devices,
        "step_cmake": step_cmake,
        "step_pytest": step_pytest,
        "step_npm": step_npm,
        "step_docs": step_docs,
        "step_rust": step_rust,
        "Ctx": Ctx,
        "main": main,
    })

    ns["STEP_FUNCS"].update({
        "cmake-cpu": step_cmake("cmake-cpu", "cpu-check-native", ctest_timeout=120),
        "cmake-cuda": step_cmake("cmake-cuda", "cuda-test", ctest_timeout=300, toolkit=("nvcc", "CUDA"), host_label="^host-guard$"),
        "cmake-q4lite-sm89": step_cmake(
            "cmake-q4lite-sm89", "q4lite-sm89-check", ctest_timeout=600, toolkit=("nvcc", "CUDA"),
            build_targets=("strata", "q4_8gb_budget_parity_test"),
            ctest_regex="^(cuda_spill_guard|check_cuda_spills_unit|q4_8gb_budget_parity_test)$",
        ),
        "cmake-hip": step_cmake("cmake-hip", "hip-test", ctest_timeout=300, toolkit=("hipcc", "ROCm HIP"), host_label="^host-guard$"),
        "cmake-tsan": step_cmake(
            "cmake-tsan", "cpu-tsan", ctest_timeout=300,
            extra_env={"TSAN_OPTIONS": "halt_on_error=1:second_deadlock_stack=1"}, unix_only=True,
        ),
        "cmake-asan-ubsan": step_cmake(
            "cmake-asan-ubsan", "cpu-asan-ubsan", ctest_timeout=300,
            extra_env={"ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1:halt_on_error=1",
                       "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}, unix_only=True,
        ),
        "cmake-tsan-offload": step_cmake(
            "cmake-tsan-offload", "cpu-tsan-offload", ctest_timeout=1500,
            extra_env={"TSAN_OPTIONS": "halt_on_error=1:second_deadlock_stack=1"}, unix_only=True,
            build_targets=("pool_tasks_test", "pool_range_test", "ple_reader_test"),
            test_label="^offload-sanitizer$",
        ),
        "cmake-asan-ubsan-offload": step_cmake(
            "cmake-asan-ubsan-offload", "cpu-asan-ubsan-offload", ctest_timeout=1500,
            extra_env={"ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1:halt_on_error=1",
                       "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}, unix_only=True,
            build_targets=("pool_tasks_test", "pool_range_test", "ple_reader_test"),
            test_label="^offload-sanitizer$",
        ),
        "py-tests": step_pytest("py-tests", ["terminal/tests"], ["--ignore=" + os.path.join(ns["ROOT"], "terminal", "tests", "snapshot")], cwd=ns["TERMINAL"]),
        "py-serve": step_pytest("py-serve", ["terminal/serve"], cwd=ns["TERMINAL"]),
        "py-tools": step_pytest("py-tools", [
            "terminal/tools/test_*.py",
            "tools/test_*.py",
            "terminal/strata_control",
            "tools/packaging/release",
            "terminal/tools/image/gate",
            "tools/hy4_flash/test_clean_gate.py",
        ], cwd=ns["TERMINAL"]),
        "rust-test": step_rust,
        "host-typecheck": step_npm("host-typecheck", "typecheck"),
        "host-test": step_npm("host-test", "test"),
        "host-build": step_npm("host-build", "build"),
        "snapshot": step_pytest("snapshot", ["terminal/tests/snapshot"], need_node=True, cwd=ns["TERMINAL"]),
        "docs": step_docs,
    })
