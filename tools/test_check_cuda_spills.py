"""Tests for tools/check_cuda_spills.py, without a CUDA toolkit: synthetic resource rows and stand-in demanglers.

    python -m unittest tools.test_check_cuda_spills
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_cuda_spills as CS  # noqa: E402

MANGLED = "_ZN6strata7kernels10test_spillEv"
DEMANGLED = "void strata::kernels::test_spill()"
ROWS = [("test.cu.o", "sm_86", MANGLED, {"REG": 32, "STACK": 64, "LOCAL": 0})]   # a spilling kernel, not in ALLOWED


def demangler(d, body):
    """An executable stand-in for cu++filt / c++filt: reads names on stdin, runs `body`."""
    p = Path(d, "filt")
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = fn(*args)
    return rc, out.getvalue()


def run_main(d, filt, lib_rows=ROWS, argv=()):
    """main() with tool discovery and cuobjdump's rows stood in: the demangler is the only real process."""
    lib = Path(d, "libstrata_kernels.a")
    lib.write_bytes(b"")
    with mock.patch.object(CS, "find_tools", return_value=("cuobjdump", filt)), \
         mock.patch.object(CS, "resource_usage", return_value=lib_rows), \
         mock.patch.object(sys, "argv", ["check_cuda_spills.py", *argv, str(lib)]):
        return quiet(CS.main)


class Classification(unittest.TestCase):
    def test_a_spilling_strata_kernel_is_a_violation(self):
        rc, out = quiet(CS.check, "x.a", ROWS, {MANGLED: DEMANGLED})
        self.assertEqual(rc, 1)
        self.assertIn("not in ALLOWED", out)

    def test_the_shipped_table_allows_its_own_measurements_and_a_lowered_allowance_fails(self):
        mangled = "_ZN6strata7kernels12_GLOBAL__N_113rope_table_kernelEPKiifPf"
        demangled = "strata::kernels::(anonymous namespace)::rope_table_kernel(int const*, int, float, float*)"
        rows = [("dflash2.cu.o", "sm_86", mangled, {"REG": 16, "STACK": 32, "LOCAL": 0})]
        rc, out = quiet(CS.check, "x.a", rows, {mangled: demangled})
        self.assertEqual(rc, 0, out)                       # the measured frame is the allowance
        key = "strata::kernels::{anonymous}::rope_table_kernel"
        self.assertEqual(CS.ALLOWED[key]["sm_86"], (32, 0))
        with mock.patch.dict(CS.ALLOWED, {key: {"sm_86": (16, 0)}}):
            rc, out = quiet(CS.check, "x.a", rows, {mangled: demangled})
        self.assertEqual(rc, 1)                            # one allowance lowered: the same object now fails
        self.assertIn("over its allowance STACK 16 LOCAL 0", out)

    def test_sm_89_has_the_allowance_of_the_same_kernels_as_sm_86(self):
        # Ada runs the same device code as Ampere: every kernel the table lists for sm_86 that sm_89 also builds has the same stack there
        key = "strata::kernels::{anonymous}::native_mmvq_il_pf_kernel"
        self.assertEqual(CS.ALLOWED[key]["sm_89"], CS.ALLOWED[key]["sm_86"])
        mangled = "_ZN6strata7kernels12_GLOBAL__N_113rope_table_kernelEPKiifPf"
        demangled = "strata::kernels::(anonymous namespace)::rope_table_kernel(int const*, int, float, float*)"
        rows = [("dflash2.cu.o", "sm_89", mangled, {"REG": 16, "STACK": 32, "LOCAL": 0})]
        rc, out = quiet(CS.check, "x.a", rows, {mangled: demangled})
        self.assertEqual(rc, 0, out)
        rows = [("dflash2.cu.o", "sm_89", mangled, {"REG": 16, "STACK": 40, "LOCAL": 0})]
        rc, out = quiet(CS.check, "x.a", rows, {mangled: demangled})
        self.assertEqual(rc, 1)                            # growth on sm_89 still fails

    def test_a_vendored_ggml_kernel_is_skipped_and_counted(self):
        rows = [("mmq.cu.o", "sm_86", "_Z9mul_mat_qILi2ELi8EEvPKvS1_PfRiiiiii", {"REG": 128, "STACK": 64})]
        rc, out = quiet(CS.check, "x.a", rows, {rows[0][2]: "void mul_mat_q<2, 8>(void const*, void const*, float*, int&, int, int, int, int, int)"})
        self.assertEqual(rc, 0)
        self.assertIn("1 vendored ggml entries skipped", out)


KNOWN_NAME = "void strata::prefill::(anonymous namespace)::iq4_w4a8_kernel<12, 4, true>(int const*, int)"
KNOWN_MANGLED = "_ZN6strata7prefill12_GLOBAL__N_116iq4_w4a8_kernelILi12ELi4ELb1EEEvPKii"
KNOWN_KEY = "strata::prefill::{anonymous}::iq4_w4a8_kernel<12, 4, true>"
OTHER_NAME = "void strata::prefill::(anonymous namespace)::iq4_w4a8_kernel<16, 4, true>(int const*, int)"
OTHER_MANGLED = "_ZN6strata7prefill12_GLOBAL__N_116iq4_w4a8_kernelILi16ELi4ELb1EEEvPKii"
NAMES = {KNOWN_MANGLED: KNOWN_NAME, OTHER_MANGLED: OTHER_NAME}
BASE = {"sm_86": {KNOWN_KEY: (48, 0, CS.KNOWN_REASON)}, "sm_120": {KNOWN_KEY: (32, 0, CS.KNOWN_REASON)}}


def row(sm="sm_86", mangled=KNOWN_MANGLED, stack=48, local=0):
    return ("moe_iq4_w4a8.cu.o", sm, mangled, {"REG": 64, "STACK": stack, "LOCAL": local})


class InstanceKey(unittest.TestCase):
    def test_the_exact_instance_without_return_type_and_parameters(self):
        self.assertEqual(CS.instance_key(KNOWN_NAME), KNOWN_KEY)
        self.assertEqual(CS.instance_key(OTHER_NAME), "strata::prefill::{anonymous}::iq4_w4a8_kernel<16, 4, true>")

    def test_both_demanglers_spell_the_anonymous_namespace_alike(self):
        self.assertEqual(CS.instance_key(KNOWN_NAME.replace("(anonymous namespace)", "<unnamed>")), KNOWN_KEY)

    def test_cu_filt_and_c_filt_spell_one_instance_alike(self):
        cu = ("void strata::prefill::mmq::<unnamed>::iq4_w4a8_kernel<(bool)1, strata::prefill::mmq::<unnamed>::Cfg<(int)96, (int)2, "
              "(unsigned int)7, (long)-1>>(strata::prefill::mmq::Args)")
        gnu = ("void strata::prefill::mmq::(anonymous namespace)::iq4_w4a8_kernel<true, strata::prefill::mmq::(anonymous namespace)::Cfg<96, 2, "
               "7u, -1l> >(strata::prefill::mmq::Args)")
        want = "strata::prefill::mmq::{anonymous}::iq4_w4a8_kernel<true, strata::prefill::mmq::{anonymous}::Cfg<96, 2, 7, -1>>"
        self.assertEqual(CS.instance_key(cu), want)
        self.assertEqual(CS.instance_key(gnu), want)
        self.assertEqual(CS.instance_key(cu.replace("(bool)1", "(bool)0")), want.replace("<true,", "<false,"))   # a bool stays a bool

    def test_template_arguments_with_spaces_and_parentheses_stay_whole(self):
        self.assertEqual(CS.instance_key("void ns::k<(ns::E)3, ns::T<1, 2>, true>(float*)"), "ns::k<(ns::E)3, ns::T<1, 2>, true>")   # an enum cast is kept

    def test_a_plain_kernel_and_a_name_without_parameters(self):
        self.assertEqual(CS.instance_key("void strata::kernels::tp_band_kernel(int)"), "strata::kernels::tp_band_kernel")
        self.assertEqual(CS.instance_key("strata::k"), "strata::k")

    def test_instances_of_one_template_have_different_keys_but_one_allowance_key(self):
        self.assertNotEqual(CS.instance_key(KNOWN_NAME), CS.instance_key(OTHER_NAME))
        self.assertEqual(CS.kernel_key(KNOWN_NAME), CS.kernel_key(OTHER_NAME))


class Baseline(unittest.TestCase):
    """A known violation passes at or below its listed bytes; a new instance and a known instance that grew fail; an architecture
    with no baseline says so."""

    def judge(self, rows, baseline=BASE):
        return quiet(CS.check, "x.a", rows, NAMES, baseline)

    def test_the_kernel_of_the_baseline_is_not_in_allowed(self):
        # the instances below are violations because the kernel has no allowance: a baseline entry is not an allowance
        self.assertNotIn(CS.kernel_key(KNOWN_NAME), CS.ALLOWED)

    def test_a_known_instance_at_its_listed_bytes_passes_and_is_counted(self):
        rc, out = self.judge([row()])
        self.assertEqual(rc, 0, out)
        self.assertIn("1 use stack / local memory, 1 of them known from the baseline, 0 not allowed", out)
        self.assertNotIn("VIOLATION", out)

    def test_a_known_instance_below_its_listed_bytes_passes(self):
        rc, out = self.judge([row(stack=32)])
        self.assertEqual(rc, 0, out)

    def test_a_known_instance_that_grew_fails_in_stack_and_in_local(self):
        for stack, local in ((56, 0), (48, 8), (0, 8)):
            rc, out = self.judge([row(stack=stack, local=local)])
            self.assertEqual(rc, 1, (stack, local, out))
            self.assertIn("known instance grew: over its baseline STACK 48 LOCAL 0", out)
            self.assertIn("0 of them known from the baseline, 1 not allowed", out)

    def test_a_new_instance_of_a_known_kernel_fails_beside_the_known_one(self):
        rc, out = self.judge([row(), row(mangled=OTHER_MANGLED, stack=8)])
        self.assertEqual(rc, 1, out)
        self.assertIn("2 use stack / local memory, 1 of them known from the baseline, 1 not allowed", out)
        self.assertIn("VIOLATION %s sm_86: STACK 8 LOCAL 0 (not in ALLOWED)" % OTHER_NAME, out)
        self.assertNotIn("VIOLATION %s" % KNOWN_NAME, out)

    def test_the_baseline_is_per_architecture(self):
        rc, out = self.judge([row(sm="sm_120", stack=32)])
        self.assertEqual(rc, 0, out)
        rc, out = self.judge([row(sm="sm_120", stack=40)])        # sm_120 lists 32, not sm_86's 48
        self.assertEqual(rc, 1, out)
        only_86 = {"sm_86": BASE["sm_86"], "sm_120": {}}
        rc, out = self.judge([row(sm="sm_120", stack=32)], only_86)  # an architecture with an empty baseline knows nothing
        self.assertEqual(rc, 1, out)
        self.assertNotIn("no baseline", out)

    def test_an_architecture_without_a_baseline_says_so_and_still_fails(self):
        rc, out = self.judge([row(sm="sm_60", stack=48)])
        self.assertEqual(rc, 1, out)
        self.assertIn("no baseline for sm_60: its 1 violations cannot be told from new ones (baselines: sm_120, sm_86)", out)
        self.assertIn("VIOLATION", out)

    def test_an_architecture_without_a_baseline_and_without_violations_is_quiet(self):
        rc, out = self.judge([row(sm="sm_60", stack=0)])
        self.assertEqual(rc, 0, out)
        self.assertNotIn("no baseline", out)

    def test_no_baseline_at_all_is_not_a_pass(self):
        rc, out = self.judge([row()], {})
        self.assertEqual(rc, 1, out)
        self.assertIn("no baseline for sm_86", out)
        self.assertIn("baselines: none", out)

    def test_a_violation_that_is_allowed_is_not_counted_as_known(self):
        names = {"_ZN6strata7kernels12_GLOBAL__N_113rope_table_kernelEv": "void strata::kernels::(anonymous namespace)::rope_table_kernel()"}
        rows = [("d.cu.o", "sm_86", next(iter(names)), {"STACK": 32})]
        rc, out = quiet(CS.check, "x.a", rows, names, BASE)
        self.assertEqual(rc, 0, out)
        self.assertIn("1 use stack / local memory, 0 of them known from the baseline, 0 not allowed", out)

    def test_seen_collects_the_known_instances_and_verbose_prints_them(self):
        seen = {}
        rc, out = quiet(CS.check, "x.a", [row()], NAMES, BASE, seen, True)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, {"sm_86": {KNOWN_KEY}})
        self.assertIn("known %s sm_86: STACK 48 LOCAL 0" % KNOWN_NAME, out)


class BaselineFile(unittest.TestCase):
    def write(self, d, obj):
        p = Path(d, "baseline.json")
        p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
        return str(p)

    def entry(self, **kw):
        e = {"name": KNOWN_KEY, "stack": 48, "local": 0, "reason": CS.KNOWN_REASON}
        e.update(kw)
        return e

    def test_a_good_file_loads_and_null_and_underscore_keys_are_not_baselines(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.write(d, {"_about": "x", "sm_86": {"measured_with": "t", "instances": [self.entry()]}, "sm_60": None})
            self.assertEqual(CS.load_baseline(p), {"sm_86": {KNOWN_KEY: (48, 0, CS.KNOWN_REASON)}})

    def test_a_file_that_cannot_be_read_or_is_incomplete_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            bad = [self.write(d, "{not json"), self.write(d, "[]"), os.path.join(d, "missing.json"),
                   self.write(d, {"sm_86": {}}),
                   self.write(d, {"sm_86": {"instances": [self.entry(reason="")]}}),
                   self.write(d, {"sm_86": {"instances": [self.entry(stack="48")]}}),
                   self.write(d, {"sm_86": {"instances": [self.entry(stack=-1)]}}),
                   self.write(d, {"sm_86": {"instances": [{"name": KNOWN_KEY, "stack": 1, "local": 0}]}}),
                   self.write(d, {"sm_86": {"instances": [self.entry(), self.entry(stack=8)]}})]
            for p in bad:
                with self.assertRaises(ValueError, msg=p):
                    CS.load_baseline(p)

    def test_the_default_baseline_is_the_file_beside_the_script_and_a_missing_one_is_empty(self):
        self.assertEqual(Path(CS.BASELINE_FILE), ROOT / "tools" / "cuda_spill_baseline.json")
        with mock.patch.object(CS, "BASELINE_FILE", str(ROOT / "terminal" / "tools" / "no_such_baseline.json")):
            self.assertEqual(CS.default_baseline(), {})

    def test_the_shipped_baseline(self):
        base = CS.load_baseline(CS.BASELINE_FILE)
        self.assertIn("sm_120", base)
        self.assertIn("sm_89", base)
        self.assertIn("sm_86", base)
        self.assertNotIn("sm_60", base)                       # about 400 violations, nothing measured per instance: no baseline
        # A new unbaselined spill on sm_89 fails as a new violation (never "no baseline for sm_89")
        rc, out = quiet(CS.check, "x.a", [("test.cu.o", "sm_89", MANGLED, {"REG": 32, "STACK": 16, "LOCAL": 0})],
                        {MANGLED: DEMANGLED}, base)
        self.assertEqual(rc, 1, out)
        self.assertNotIn("no baseline for sm_89", out)
        self.assertIn("not in ALLOWED", out)
        for sm, per in base.items():
            for name, (stack, local, reason) in per.items():
                self.assertTrue(reason.strip(), (sm, name))
                mangled = "_Z%d" % len(name)                  # one stand-in kernel per entry, at its own bytes
                names = {mangled: "void %s()" % name}
                gated, held, viols = CS.find_violations([("o.cu.o", sm, mangled, {"STACK": stack, "LOCAL": local})], names)
                self.assertEqual(len(viols), 1, "%s %s is not a violation at its own bytes: a dead entry" % (sm, name))
                rc, out = quiet(CS.check, "x.a", [("o.cu.o", sm, mangled, {"STACK": stack, "LOCAL": local})], names, base)
                self.assertEqual(rc, 0, out)
                for grown in ((stack + 8, local), (stack, local + 8)):
                    rc, out = quiet(CS.check, "x.a", [("o.cu.o", sm, mangled, {"STACK": grown[0], "LOCAL": grown[1]})], names, base)
                    self.assertEqual(rc, 1, (sm, name, grown))


def run_main_libs(d, filt, per_lib, argv=()):
    """main() over several libraries: `per_lib` is [(file name, rows or None)], cuobjdump's answer per library in order."""
    paths, answers = [], {}
    for name, rows in per_lib:
        lib = Path(d, name)
        lib.write_bytes(b"")
        paths.append(str(lib))
        answers[str(lib)] = rows
    with mock.patch.object(CS, "find_tools", return_value=("cuobjdump", filt)), \
         mock.patch.object(CS, "resource_usage", side_effect=lambda _tool, path: answers[path]), \
         mock.patch.object(sys, "argv", ["check_cuda_spills.py", *argv, *paths]):
        return quiet(CS.main)


@unittest.skipIf(os.name == "nt", "the stand-in demangler is a #!/bin/sh script")
class SeveralLibraries(unittest.TestCase):
    """A library that cannot be judged (the host-only FP4 stub of a build without sm_120: no SASS) must not turn a violation
    found in another library into a skip (77): ctest reads 77 as SKIPPED, and the spill would pass unseen."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.filt = demangler(self.d.name, "while read -r n; do echo '%s'; done" % DEMANGLED)
        self.spill = [("test.cu.o", "sm_89", MANGLED, {"REG": 32, "STACK": 256, "LOCAL": 0})]   # a 256-byte spill, not in ALLOWED

    def test_a_violation_then_a_stub_without_sass_still_fails(self):
        rc, out = run_main_libs(self.d.name, self.filt, [("libstrata_kernels.a", self.spill), ("libstrata_pf_fp4.a", [])])
        self.assertEqual(rc, 1, out)
        self.assertIn("VIOLATION", out)
        self.assertIn("STACK 256", out)
        self.assertIn("could not be checked", out)

    def test_a_stub_first_then_a_violation_still_fails(self):
        rc, out = run_main_libs(self.d.name, self.filt, [("libstrata_pf_fp4.a", []), ("libstrata_kernels.a", self.spill)])
        self.assertEqual(rc, 1, out)
        self.assertIn("VIOLATION", out)

    def test_a_violation_then_a_cuobjdump_failure_still_fails(self):
        rc, out = run_main_libs(self.d.name, self.filt, [("libstrata_kernels.a", self.spill), ("libstrata_core.a", None)])
        self.assertEqual(rc, 1, out)

    def test_clean_libraries_with_one_not_checked_is_a_skip_not_a_pass(self):
        clean = [("test.cu.o", "sm_89", MANGLED, {"REG": 32, "STACK": 0, "LOCAL": 0})]
        rc, out = run_main_libs(self.d.name, self.filt, [("libstrata_kernels.a", clean), ("libstrata_pf_fp4.a", [])])
        self.assertEqual(rc, 77, out)
        rc, out = run_main_libs(self.d.name, self.filt, [("libstrata_kernels.a", clean), ("libstrata_core.a", clean)])
        self.assertEqual(rc, 0, out)

    def test_list_and_print_baseline_with_a_library_not_read_are_77(self):
        for argv in (["--list"], ["--print-baseline"]):
            rc, _ = run_main_libs(self.d.name, self.filt, [("libstrata_kernels.a", self.spill), ("libstrata_pf_fp4.a", [])], argv)
            self.assertEqual(rc, 77, argv)


class SpillGuardCMake(unittest.TestCase):
    """The CMake side: automatic CUDA target registration, STRATA_NO_SASS handling, and deferred spill-guard CTest checks."""

    def test_the_stub_is_marked_and_the_guard_skips_marked_libraries(self):
        text = (ROOT / "engine" / "cmake" / "backends" / "cuda.cmake").read_text(encoding="utf-8")
        stub = text.index("nvfp4_decode_sm120_absent.cpp")
        self.assertIn("set_property(TARGET strata_pf_fp4 PROPERTY STRATA_NO_SASS TRUE)", text[stub:stub + 400])
        guard = text[text.index("macro(strata_cuda_spill_guard)"):]
        guard = guard[:guard.index("endmacro()")]
        self.assertIn("get_target_property(_strata_no_sass ${_t} STRATA_NO_SASS)", guard)
        self.assertIn("if(NOT _strata_no_sass)", guard)

    def test_all_12_cuda_static_targets_register_and_inkling_sm120_sets_no_sass(self):
        expected = {
            ROOT / "engine" / "cmake" / "strata_gpu_engine.cmake": [
                ("strata_core", "core"),
                ("strata_kernels", "core"),
                ("strata_engine", "core"),
                ("strata_prefill", "core"),
                ("strata_qwen35", "core"),
            ],
            ROOT / "engine" / "cmake" / "backends" / "cuda.cmake": [
                ("strata_pf_fp4", "core"),
                ("strata_pf_own", "core"),
            ],
            ROOT / "engine" / "cmake" / "hy4_flash_gguf.cmake": [
                ("strata_hy4_flash_own", "core"),
                ("strata_hy4_flash", "core"),
            ],
            ROOT / "engine" / "src" / "inkling2" / "CMakeLists.txt": [
                ("strata_inkling_ep_cuda", "inkling"),
            ],
            ROOT / "engine" / "src" / "inkling2" / "cuda" / "CMakeLists.txt": [
                ("strata_inkling_cuda_sm120", "inkling"),
                ("strata_inkling_cuda", "inkling"),
            ],
        }
        for path, pairs in expected.items():
            text = path.read_text(encoding="utf-8")
            for target, group in pairs:
                self.assertIn(f"strata_register_cuda_spill_target({target} {group})", text, f"{path}: {target}")
        ink_cuda = (ROOT / "engine" / "src" / "inkling2" / "cuda" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("set_property(TARGET strata_inkling_cuda_sm120 PROPERTY STRATA_NO_SASS TRUE)", ink_cuda)
        engine_cm = (ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertLess(engine_cm.index("add_subdirectory(src/inkling2)"),
                        engine_cm.index("cmake_language(DEFER CALL strata_cuda_spill_guard)"))
        cuda_cm = (ROOT / "engine" / "cmake" / "backends" / "cuda.cmake").read_text(encoding="utf-8")
        self.assertIn("--require-q4-lite", cuda_cm)
        # the Inkling guard has no measured baseline yet: it stays opt-in so a default CUDA host-guard run is not red
        self.assertIn('option(STRATA_CUDA_SPILL_GUARD_INKLING "', cuda_cm)
        self.assertRegex(cuda_cm, r'option\(STRATA_CUDA_SPILL_GUARD_INKLING "[^"]*" OFF\)')
        self.assertIn("if(_strata_spill_inkling_libs AND STRATA_CUDA_SPILL_GUARD_INKLING)", cuda_cm)

    def test_deferred_target_registry_and_no_sass_filtering_in_cmake(self):
        cmake = shutil.which("cmake")
        if not cmake:
            self.skipTest("cmake is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "src")
            sub = src / "sub"
            bld = Path(tmp, "bld")
            sub.mkdir(parents=True)
            (src / "stub.cpp").write_text("int stub_fn() { return 0; }\n", encoding="utf-8")
            (sub / "CMakeLists.txt").write_text(
                "add_library(fake_inkling_ep STATIC ../stub.cpp)\n"
                "strata_register_cuda_spill_target(fake_inkling_ep inkling)\n"
                "add_library(fake_inkling_sm120 STATIC ../stub.cpp)\n"
                "set_property(TARGET fake_inkling_sm120 PROPERTY STRATA_NO_SASS TRUE)\n"
                "strata_register_cuda_spill_target(fake_inkling_sm120 inkling)\n"
                "add_library(fake_inkling_main STATIC ../stub.cpp)\n"
                "strata_register_cuda_spill_target(fake_inkling_main inkling)\n",
                encoding="utf-8",
            )
            cuda_cmake = (ROOT / "engine" / "cmake" / "backends" / "cuda.cmake").as_posix()
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\n"
                "project(spill_registry_test LANGUAGES CXX)\n"
                "set(STRATA_ENABLE_CUDA ON)\n"
                "set(STRATA_ENABLE_HIP OFF)\n"
                "set(STRATA_HIP_GFX906 OFF)\n"
                "set(STRATA_CUDA_SPILL_GUARD ON)\n"
                "set(STRATA_CUDA_SPILL_GUARD_INKLING ON)\n"
                "set(CUDAToolkit_BIN_DIR /fake/cuda/bin)\n"
                f'include("{cuda_cmake}")\n'
                "cmake_language(DEFER CALL strata_cuda_spill_guard)\n"
                "add_library(fake_core STATIC stub.cpp)\n"
                "strata_register_cuda_spill_target(fake_core)\n"
                "strata_register_cuda_spill_target(fake_core core)\n"
                "add_library(fake_fp4_stub STATIC stub.cpp)\n"
                "set_property(TARGET fake_fp4_stub PROPERTY STRATA_NO_SASS TRUE)\n"
                "strata_register_cuda_spill_target(fake_fp4_stub core)\n"
                "add_library(fake_hy4 STATIC stub.cpp)\n"
                "strata_register_cuda_spill_target(fake_hy4 core)\n"
                "add_subdirectory(sub)\n",
                encoding="utf-8",
            )
            r = subprocess.run([cmake, "-S", str(src), "-B", str(bld)], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ctest_file = (bld / "CTestTestfile.cmake").read_text(encoding="utf-8")
            core_line = next(l for l in ctest_file.splitlines() if re.search(r"add_test\((?:\[=\[)?cuda_spill_guard(?:\]=\])?\s", l))
            ink_line = next(l for l in ctest_file.splitlines() if re.search(r"add_test\((?:\[=\[)?cuda_spill_guard_inkling(?:\]=\])?\s", l))
            self.assertIn("fake_core", core_line)
            self.assertEqual(core_line.count("fake_core"), 1)
            self.assertIn("fake_hy4", core_line)
            self.assertNotIn("fake_fp4_stub", core_line)
            self.assertNotIn("fake_inkling", core_line)
            self.assertIn("fake_inkling_ep", ink_line)
            self.assertIn("fake_inkling_main", ink_line)
            self.assertNotIn("fake_inkling_sm120", ink_line)
            self.assertRegex(ctest_file, r'set_tests_properties\((?:\[=\[)?cuda_spill_guard(?:\]=\])? PROPERTIES\s+LABELS "host-guard" SKIP_RETURN_CODE "77"')
            self.assertRegex(ctest_file, r'set_tests_properties\((?:\[=\[)?cuda_spill_guard_inkling(?:\]=\])? PROPERTIES\s+LABELS "host-guard" SKIP_RETURN_CODE "77"')

    def test_register_rejects_non_static_target(self):
        cmake = shutil.which("cmake")
        if not cmake:
            self.skipTest("cmake is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "src")
            bld = Path(tmp, "bld")
            src.mkdir()
            (src / "main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
            cuda_cmake = (ROOT / "engine" / "cmake" / "backends" / "cuda.cmake").as_posix()
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\n"
                "project(spill_registry_bad LANGUAGES CXX)\n"
                f'include("{cuda_cmake}")\n'
                "add_executable(not_static main.cpp)\n"
                "strata_register_cuda_spill_target(not_static core)\n",
                encoding="utf-8",
            )
            r = subprocess.run([cmake, "-S", str(src), "-B", str(bld)], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("expected STATIC_LIBRARY", " ".join(r.stderr.split()))


@unittest.skipIf(os.name == "nt", "the stand-in demangler is a #!/bin/sh script; Windows cannot run it as a program (needs a POSIX shell and exec of a shebang file)")
class BaselineMain(unittest.TestCase):
    """main(): the --baseline file, the known count over the libraries, a baseline that cannot be read, --print-baseline."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.filt = demangler(self.d.name, "while read -r n; do echo '%s'; done" % KNOWN_NAME)
        self.path = Path(self.d.name, "baseline.json")
        self.path.write_text(json.dumps({"sm_86": {"instances": [
            {"name": KNOWN_KEY, "stack": 48, "local": 0, "reason": CS.KNOWN_REASON}]}}), encoding="utf-8")

    def test_known_passes_prints_the_known_count_and_a_grown_one_fails(self):
        rc, out = run_main(self.d.name, self.filt, [row()], ["--baseline", str(self.path)])
        self.assertEqual(rc, 0, out)
        self.assertIn("check_cuda_spills: baseline sm_86: 1 known violations seen, 1 listed", out)
        rc, out = run_main(self.d.name, self.filt, [row(stack=56)], ["--baseline", str(self.path)])
        self.assertEqual(rc, 1, out)
        self.assertIn("known instance grew", out)

    def test_an_unreadable_baseline_is_exit_2_and_judges_nothing(self):
        for text in ("{not json", '{"sm_86": {"instances": [{"name": "x"}]}}'):
            self.path.write_text(text, encoding="utf-8")
            rc, out = run_main(self.d.name, self.filt, [row()], ["--baseline", str(self.path)])
            self.assertEqual(rc, 2, out)
            self.assertIn("baseline", out)
            self.assertNotIn("VIOLATION", out)
        rc, out = run_main(self.d.name, self.filt, [row()], ["--baseline", str(Path(self.d.name, "none.json"))])
        self.assertEqual(rc, 2, out)

    def test_print_baseline_makes_a_file_the_check_accepts(self):
        with mock.patch.object(CS, "toolkit_line", return_value="Cuda compilation tools, release 99.9"):
            rc, out = run_main(self.d.name, self.filt, [row(), row(sm="sm_120", stack=32)], ["--print-baseline"])
        self.assertEqual(rc, 0)
        made = json.loads(out)
        self.assertEqual(sorted(made), ["sm_120", "sm_86"])
        self.assertEqual(made["sm_86"]["measured_with"], "Cuda compilation tools, release 99.9")
        self.assertEqual(made["sm_86"]["instances"], [{"name": KNOWN_KEY, "stack": 48, "local": 0, "reason": CS.KNOWN_REASON}])
        self.path.write_text(out, encoding="utf-8")
        rc, out = run_main(self.d.name, self.filt, [row(), row(sm="sm_120", stack=32)], ["--baseline", str(self.path)])
        self.assertEqual(rc, 0, out)
        self.assertIn("2 use stack / local memory, 2 of them known", out)


OBJ = "moe_iq4_w4a8.cu.o"
TK = "13.1.115"
TK_BASE = {"sm_89": {TK: {KNOWN_KEY: (48, 0, CS.KNOWN_REASON)}}}
GENERAL_89 = {"sm_89": {}}            # the shipped shape: an sm_89 block with no instances of its own


def built(ver=TK, obj=OBJ, sm="sm_89"):
    return {(obj, sm): {ver} if isinstance(ver, str) else set(ver)}


class ToolkitBaseline(unittest.TestCase):
    """A toolkit-scoped entry covers a violation only in SASS that its own ptxas release built, as the object's toolkit note says."""

    def judge(self, rows, built_by, toolkits=TK_BASE, baseline=GENERAL_89, tk_seen=None):
        return quiet(CS.check, "x.a", rows, NAMES, baseline, None, False, toolkits, built_by, tk_seen)

    def test_it_applies_to_sass_from_its_ptxas_at_or_below_its_bytes_and_is_counted(self):
        tk_seen = {}
        for stack in (48, 32):
            rc, out = self.judge([row(sm="sm_89", stack=stack)], built(), tk_seen=tk_seen)
            self.assertEqual(rc, 0, out)
            self.assertIn("1 of them known from the baseline, 0 not allowed", out)
        self.assertEqual(tk_seen, {("sm_89", TK): {KNOWN_KEY}})

    def test_another_ptxas_release_is_strict(self):
        for ver in ("13.2.51", "13.1.80", "12.8.93"):
            rc, out = self.judge([row(sm="sm_89")], built(ver))
            self.assertEqual(rc, 1, (ver, out))
            self.assertIn("its baseline entry is for another ptxas (this object: %s)" % ver, out)

    def test_no_version_read_or_two_versions_in_one_object_is_strict(self):
        for built_by in (None, {}, built(()), built(("13.1.115", "13.2.51"))):
            rc, out = self.judge([row(sm="sm_89")], built_by)
            self.assertEqual(rc, 1, (built_by, out))
            self.assertIn("VIOLATION", out)

    def test_the_version_of_another_object_or_architecture_does_not_count(self):
        rc, out = self.judge([row(sm="sm_89")], built(obj="other.cu.o"))
        self.assertEqual(rc, 1, out)
        rc, out = self.judge([row(sm="sm_89")], built(sm="sm_86"))
        self.assertEqual(rc, 1, out)

    def test_it_does_not_carry_to_another_architecture(self):
        rc, out = self.judge([row(sm="sm_86")], built(sm="sm_86"), baseline={"sm_86": {}})
        self.assertEqual(rc, 1, out)

    def test_growth_and_a_new_instance_fail_under_its_ptxas(self):
        for stack, local in ((56, 0), (48, 8)):
            rc, out = self.judge([row(sm="sm_89", stack=stack, local=local)], built())
            self.assertEqual(rc, 1, out)
            self.assertIn("known instance grew: over its ptxas 13.1.115 baseline STACK 48 LOCAL 0", out)
        rc, out = self.judge([row(sm="sm_89"), row(sm="sm_89", mangled=OTHER_MANGLED, stack=8)], built())
        self.assertEqual(rc, 1, out)
        self.assertIn("1 of them known from the baseline, 1 not allowed", out)
        self.assertIn("VIOLATION %s sm_89: STACK 8 LOCAL 0 (not in ALLOWED)" % OTHER_NAME, out)

    def test_without_toolkit_entries_nothing_changes(self):
        rc, out = quiet(CS.check, "x.a", [row(sm="sm_89")], NAMES, GENERAL_89)
        self.assertEqual(rc, 1, out)
        rc, out = quiet(CS.check, "x.a", [row()], NAMES, BASE)
        self.assertEqual(rc, 0, out)


ELF_DUMP = """
member /b/libstrata_kernels.a:moe_iq4_w4a8.cu.o:

Fatbin ptx code:
================
arch = sm_89
code version = [9,1]

Fatbin elf code:
================
arch = sm_89
code version = [1,8]

    d    780    180  0 80                     PROGBITS        6    3  8000008 .text._Z1kv

.section .note.nv.tkinfo
Entry: 1
  Owner                  Data size        Description
  NVIDIA Corp            140              NVIDIA CUDA Toolkit Information
\tNote Version: 2
\tTool Name: ptxas
\tTool Version: Cuda compilation tools, release 13.1, V13.1.115
\tTool Branch: Build cuda_13.1.r13.1/compiler.37061995_0
\tTool Command Line Arguments: -arch sm_89 -m 64

member /b/libstrata_kernels.a:old.cu.o:

Fatbin elf code:
================
arch = sm_89
code version = [1,7]
    d    780    180  0 80                     PROGBITS        6    3  8000008 .text._Z1kv

.section .nv.info

member /b/libstrata_kernels.a:linked.cu.o:

Fatbin elf code:
================
arch = sm_86
 0x3               0               0      0x3        0    0xd     .text._Z1kv

.section .note.nv.tkinfo
\tTool Name: nvlink
\tTool Version: Cuda compilation tools, release 12.8, V12.8.93
\tTool Name: ptxas
\tTool Version: Cuda compilation tools, release 13.2, V13.2.51
"""


ELF_IMAGE_NOTED = """
{member}
Fatbin elf code:
================
arch = sm_89
    d    780    180  0 80                     PROGBITS        6    3  8000008 .text._Z1kv

.section .note.nv.tkinfo
Entry: 1
\tTool Name: ptxas
\tTool Version: Cuda compilation tools, release 13.1, V{ver}
\tTool Command Line Arguments: -arch sm_89 -m 64
"""
ELF_IMAGE_BARE = """
{member}
Fatbin elf code:
================
arch = sm_89
    d    780    180  0 80                     PROGBITS        6    3  8000008 .text._Z1kv

.section .nv.info
"""
ELF_IMAGE_NO_CODE = """
{member}
Fatbin elf code:
================
arch = sm_89

.section .note.nv.tkinfo
\tTool Name: nvlink
\tTool Version: Cuda compilation tools, release 13.1, V13.1.115
"""


class PtxasVersions(unittest.TestCase):
    def run_dump(self, stdout, rc=0):
        done = mock.Mock(returncode=rc, stdout=stdout, stderr="cuobjdump fatal" if rc else "")
        with mock.patch.object(CS.subprocess, "run", return_value=done) as run:
            got = quiet(CS.ptxas_versions, "cuobjdump", "/b/libstrata_kernels.a")
        self.assertEqual(run.call_args[0][0], ["cuobjdump", "-elf", "/b/libstrata_kernels.a"])
        return got

    def test_the_ptxas_of_each_elf_image_by_object_and_architecture(self):
        got, _ = self.run_dump(ELF_DUMP)
        # the image without a toolkit note says so; only the ptxas line counts, not nvlink's
        self.assertEqual(got, {("moe_iq4_w4a8.cu.o", "sm_89"): {"13.1.115"}, ("old.cu.o", "sm_89"): {CS.NO_PTXAS_NOTE},
                               ("linked.cu.o", "sm_86"): {"13.2.51"}})

    def test_an_image_without_a_note_does_not_borrow_the_version_of_a_member_of_the_same_name(self):
        # an archive with two members named k.cu.o: one built by 13.1.115, one with no toolkit note (an older CUDA)
        dump = ELF_IMAGE_NOTED.format(member="member /b/lib.a:k.cu.o:", ver="13.1.115") + \
            ELF_IMAGE_BARE.format(member="member /b/lib.a:k.cu.o:")
        got, _ = self.run_dump(dump)
        self.assertEqual(got, {("k.cu.o", "sm_89"): {"13.1.115", CS.NO_PTXAS_NOTE}})
        rows = [("k.cu.o", "sm_89", KNOWN_MANGLED, {"REG": 64, "STACK": 48, "LOCAL": 0})]
        rc, out = quiet(CS.check, "lib.a", rows, NAMES, GENERAL_89, None, False, TK_BASE, got)
        self.assertEqual(rc, 1, out)
        self.assertIn("its baseline entry is for another ptxas", out)
        self.assertIn(CS.NO_PTXAS_NOTE, out)

    def test_a_linked_executable_with_an_image_without_a_note_gets_no_toolkit_entry(self):
        # a linked executable: no member lines, every image under the executable's name
        dump = ELF_IMAGE_NOTED.format(member="", ver="13.1.115") + ELF_IMAGE_BARE.format(member="")
        got, _ = self.run_dump(dump)
        self.assertEqual(got, {("libstrata_kernels.a", "sm_89"): {"13.1.115", CS.NO_PTXAS_NOTE}})
        self.assertEqual(CS.toolkit_entries(TK_BASE, "sm_89", got[("libstrata_kernels.a", "sm_89")]), (None, {}))

    def test_several_images_of_one_version_under_one_name_keep_the_toolkit_entry(self):
        dump = ELF_IMAGE_NOTED.format(member="", ver="13.1.115") + ELF_IMAGE_NOTED.format(member="", ver="13.1.115")
        got, _ = self.run_dump(dump)
        self.assertEqual(got, {("libstrata_kernels.a", "sm_89"): {"13.1.115"}})
        self.assertEqual(CS.toolkit_entries(TK_BASE, "sm_89", got[("libstrata_kernels.a", "sm_89")])[0], "13.1.115")

    def test_an_image_without_code_is_not_read(self):
        # the nvlink image of a linked executable: no .text section, no ptxas note, no kernel to judge
        dump = ELF_IMAGE_NO_CODE.format(member="") + ELF_IMAGE_NOTED.format(member="", ver="13.1.115")
        got, _ = self.run_dump(dump)
        self.assertEqual(got, {("libstrata_kernels.a", "sm_89"): {"13.1.115"}})
        got, _ = self.run_dump(ELF_IMAGE_NO_CODE.format(member=""))
        self.assertEqual(got, {})

    def test_two_versions_or_an_unreadable_version_in_one_image_are_no_single_version(self):
        two = ELF_IMAGE_NOTED.format(member="", ver="13.1.115") + "\tTool Name: ptxas\n\tTool Version: Cuda compilation tools, release 13.2, V13.2.51\n"
        got, _ = self.run_dump(two)
        self.assertEqual(got, {("libstrata_kernels.a", "sm_89"): {"13.1.115", "13.2.51"}})
        bad = ELF_IMAGE_NOTED.format(member="", ver="13.1.115").replace("V13.1.115", "V13.1")
        got, _ = self.run_dump(bad)
        self.assertEqual(got, {("libstrata_kernels.a", "sm_89"): {CS.NO_PTXAS_NOTE}})

    def test_an_image_count_the_resource_dump_disagrees_with_is_ambiguous(self):
        dump = ELF_IMAGE_NOTED.format(member="", ver="13.1.115")
        done = mock.Mock(returncode=0, stdout=dump, stderr="")
        key = ("libstrata_kernels.a", "sm_89")
        with mock.patch.object(CS.subprocess, "run", return_value=done):
            got, _ = quiet(CS.ptxas_versions, "cuobjdump", "/b/libstrata_kernels.a", {key: 2})
            self.assertEqual(got, {key: {"13.1.115", CS.IMAGE_COUNT_DIFFERS}})
            got, _ = quiet(CS.ptxas_versions, "cuobjdump", "/b/libstrata_kernels.a", {key: 1, ("other.cu.o", "sm_89"): 1})
            self.assertEqual(got, {key: {"13.1.115"}, ("other.cu.o", "sm_89"): {CS.IMAGE_COUNT_DIFFERS}})
            got, _ = quiet(CS.ptxas_versions, "cuobjdump", "/b/libstrata_kernels.a", {key: 1})
            self.assertEqual(got, {key: {"13.1.115"}})

    def test_resource_usage_counts_every_elf_image(self):
        image = "Fatbin elf code:\narch = sm_89\nResource usage:\n Function _Z1fv:\n  REG:8 STACK:16 SHARED:0 LOCAL:0\n Function _Z1gv:\n  REG:8 STACK:0 SHARED:0 LOCAL:0\n"
        dump = ("member /b/lib.a:k.cu.o:\n" + image + "Fatbin ptx code:\narch = sm_89\nmember /b/lib.a:k.cu.o:\n" + image +
                "Fatbin elf code:\narch = sm_89\nResource usage:\n Common:\n  GLOBAL:0\n")     # the last image has no entry function
        done = mock.Mock(returncode=0, stdout=dump, stderr="")
        with mock.patch.object(CS.subprocess, "run", return_value=done):
            rows = CS.resource_usage("cuobjdump", "/b/lib.a")
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], ("k.cu.o", "sm_89", "_Z1fv", {"REG": 8, "STACK": 16, "SHARED": 0, "LOCAL": 0}))
        self.assertEqual(rows.images, {("k.cu.o", "sm_89"): 2})

    def test_a_cuobjdump_that_fails_reads_nothing(self):
        got, out = self.run_dump("", rc=1)
        self.assertIsNone(got)
        self.assertIn("cuobjdump -elf failed", out)
        with mock.patch.object(CS.subprocess, "run", side_effect=OSError("gone")):
            got, out = quiet(CS.ptxas_versions, "cuobjdump", "x.a")
        self.assertIsNone(got)


class ToolkitBaselineFile(unittest.TestCase):
    def write(self, d, obj):
        p = Path(d, "baseline.json")
        p.write_text(json.dumps(obj), encoding="utf-8")
        return str(p)

    def entry(self, name=KNOWN_KEY, **kw):
        e = {"name": name, "stack": 48, "local": 0, "reason": CS.KNOWN_REASON}
        e.update(kw)
        return e

    def test_a_good_file_loads_and_the_general_baseline_leaves_the_toolkits_out(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.write(d, {"sm_89": {"instances": [], "toolkits": {TK: {"measured_with": "x", "instances": [self.entry()]}}},
                               "sm_86": {"instances": [self.entry()]}})
            self.assertEqual(CS.load_baseline(p), {"sm_89": {}, "sm_86": {KNOWN_KEY: (48, 0, CS.KNOWN_REASON)}})
            self.assertEqual(CS.load_toolkit_baselines(p), {"sm_89": {TK: {KNOWN_KEY: (48, 0, CS.KNOWN_REASON)}}})

    def test_a_bad_toolkit_block_is_an_error(self):
        e = self.entry()
        bad = [{"sm_89": {"instances": [], "toolkits": []}},
               {"sm_89": {"instances": [], "toolkits": {}}},
               {"sm_89": {"instances": [], "toolkits": {"13.1": {"instances": [e]}}}},
               {"sm_89": {"instances": [], "toolkits": {"V13.1.115": {"instances": [e]}}}},
               {"sm_89": {"instances": [], "toolkits": {TK: {"instances": []}}}},
               {"sm_89": {"instances": [], "toolkits": {TK: {}}}},
               {"sm_89": {"instances": [], "toolkits": {TK: {"instances": [self.entry(reason="")]}}}},
               {"sm_89": {"instances": [], "toolkits": {TK: {"instances": [e, e]}}}},
               {"sm_89": {"instances": [e], "toolkits": {TK: {"instances": [e]}}}},                  # both general and scoped
               {"sm_89": {"instances": [], "toolkits": {TK: {"instances": [e]}, "13.2.51": {"instances": [e]}}}}]
        with tempfile.TemporaryDirectory() as d:
            for obj in bad:
                with self.assertRaises(ValueError, msg=obj):
                    CS.load_toolkit_baselines(self.write(d, obj))

    def test_the_shipped_toolkit_baseline(self):
        general = CS.load_baseline(CS.BASELINE_FILE)
        toolkits = CS.load_toolkit_baselines(CS.BASELINE_FILE)
        self.assertEqual(general["sm_89"], {})                  # CUDA 13.2 and every other release: strict on sm_89
        self.assertEqual(sorted(toolkits), ["sm_89"])
        self.assertEqual(sorted(toolkits["sm_89"]), [TK])       # only the release it was measured with
        per = toolkits["sm_89"][TK]
        self.assertEqual(len(per), 15)
        for name, (stack, local, reason) in per.items():
            mangled = "_Z%d" % len(name)
            names = {mangled: "void %s()" % name}
            rows = [(OBJ, "sm_89", mangled, {"STACK": stack, "LOCAL": local})]
            self.assertEqual(len(CS.find_violations(rows, names)[2]), 1, "%s is not a violation at its own bytes: a dead entry" % name)
            rc, out = quiet(CS.check, "x.a", rows, names, general, None, False, toolkits, built())
            self.assertEqual(rc, 0, out)
            for other in (None, built("13.2.51"), built("13.1.80")):
                rc, out = quiet(CS.check, "x.a", rows, names, general, None, False, toolkits, other)
                self.assertEqual(rc, 1, (name, other))
            for grown in ((stack + 8, local), (stack, local + 8)):
                rows = [(OBJ, "sm_89", mangled, {"STACK": grown[0], "LOCAL": grown[1]})]
                rc, out = quiet(CS.check, "x.a", rows, names, general, None, False, toolkits, built())
                self.assertEqual(rc, 1, (name, grown))


@unittest.skipIf(os.name == "nt", "the stand-in demangler is a #!/bin/sh script")
class ToolkitBaselineMain(unittest.TestCase):
    """main(): the toolkit read from the libraries decides, an unreadable toolkit note is a failure and never a skip."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.filt = demangler(self.d.name, "while read -r n; do echo '%s'; done" % KNOWN_NAME)
        self.path = Path(self.d.name, "baseline.json")
        self.path.write_text(json.dumps({"sm_89": {"instances": [], "toolkits": {TK: {"instances": [
            {"name": KNOWN_KEY, "stack": 48, "local": 0, "reason": CS.KNOWN_REASON}]}}}}), encoding="utf-8")

    def main(self, built_by, per_lib=None, argv=()):
        per_lib = per_lib or [("libstrata_kernels.a", [row(sm="sm_89")])]
        with mock.patch.object(CS, "ptxas_versions", return_value=built_by) as pv:
            rc, out = run_main_libs(self.d.name, self.filt, per_lib, ["--baseline", str(self.path), *argv])
        return rc, out, pv

    def test_its_own_ptxas_passes_and_prints_the_toolkit_count(self):
        rc, out, pv = self.main(built())
        self.assertEqual(rc, 0, out)
        self.assertIn("check_cuda_spills: baseline sm_89 ptxas 13.1.115: 1 known violations seen, 1 listed", out)
        self.assertEqual(pv.call_count, 1)

    def test_another_ptxas_fails_and_says_the_toolkit_baseline_was_not_applied(self):
        rc, out, _ = self.main(built("13.2.51"))
        self.assertEqual(rc, 1, out)
        self.assertIn("baseline sm_89 ptxas 13.1.115: not applied (this sm_89 SASS was built by ptxas 13.2.51)", out)

    def test_unreadable_toolkit_notes_fail_and_are_never_a_skip(self):
        rc, out, _ = self.main(None)
        self.assertEqual(rc, 1, out)
        self.assertIn("not applied (this sm_89 SASS was built by ptxas of no version read)", out)

    def test_a_violation_beside_a_library_not_checked_stays_a_failure(self):
        rc, out, _ = self.main(built("13.2.51"), [("libstrata_kernels.a", [row(sm="sm_89")]), ("libstrata_pf_fp4.a", [])])
        self.assertEqual(rc, 1, out)
        self.assertIn("could not be checked", out)
        rc, out, _ = self.main(built(), [("libstrata_kernels.a", [row(sm="sm_89")]), ("libstrata_pf_fp4.a", [])])
        self.assertEqual(rc, 77, out)            # known only, one library not read: a skip, as before, never a pass

    def test_no_toolkit_block_for_the_architecture_reads_no_notes(self):
        rc, out, pv = self.main(built(), [("libstrata_kernels.a", [row(sm="sm_86")])])
        self.assertEqual(rc, 1, out)
        self.assertEqual(pv.call_count, 0)

    def test_list_and_print_baseline_ignore_the_toolkit_block(self):
        for argv in (["--list"], ["--print-baseline"]):
            rc, out, pv = self.main(built(), argv=argv)
            self.assertEqual(rc, 0, (argv, out))
            self.assertEqual(pv.call_count, 0)


@unittest.skipIf(os.name == "nt", "the stand-in demangler is a #!/bin/sh script; Windows cannot run it as a program (needs a POSIX shell and exec of a shebang file)")
class Demangling(unittest.TestCase):
    """A mangled name has no "::", so a kernel the demangler did not translate would read as vendored and be skipped:
    every way the demangler can be absent or wrong must end in 77, never in a pass."""

    def test_no_demangler_is_not_a_pass(self):
        rc, out = quiet(CS.demangle, None, [MANGLED])
        self.assertIsNone(rc)
        with tempfile.TemporaryDirectory() as d:
            lib = Path(d, "libstrata_kernels.a")
            lib.write_bytes(b"")
            with mock.patch.object(CS, "find_tools", return_value=("cuobjdump", None)), \
                 mock.patch.object(CS, "resource_usage", side_effect=AssertionError("read a library with no demangler")), \
                 mock.patch.object(sys, "argv", ["check_cuda_spills.py", str(lib)]):
                rc, out = quiet(CS.main)
        self.assertEqual(rc, 77)
        self.assertIn("no demangler", out)

    def test_a_demangler_that_exits_nonzero_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat >/dev/null; echo 'no such tool' >&2; exit 3")
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 77)
        self.assertIn("exited 3", out)
        self.assertNotIn("not allowed", out)

    def test_a_demangler_that_prints_the_wrong_number_of_lines_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat >/dev/null; exit 0")
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 77)
        self.assertIn("printed 0 lines for 1 names", out)

    def test_a_demangler_that_hands_a_mangled_name_back_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat")                                   # echoes every name as it came
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
            rc_list, _ = run_main(d, filt, argv=["--list"])
        self.assertEqual(rc, 77)
        self.assertEqual(rc_list, 77)
        self.assertIn("left 1 of 1 names mangled", out)

    def test_a_demangler_that_prints_a_blank_name_is_not_a_pass(self):
        # exit 0 and one line per name, but the line is empty: the key would be "" and vendored("") is true, so a
        # spilling Strata kernel would be skipped as ggml's
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "while read -r n; do echo; done")
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 77)
        self.assertIn("printed a blank name for 1 of 1 names", out)
        self.assertNotIn("VIOLATION", out)

    def test_an_unmangled_name_may_come_back_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat")
            names, _ = quiet(CS.demangle, filt, ["plain_c_kernel"])     # extern "C": nothing to demangle
        self.assertEqual(names, {"plain_c_kernel": "plain_c_kernel"})

    def test_a_working_demangler_reaches_the_verdict(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "while read -r n; do echo '%s'; done" % DEMANGLED)
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 1)
        self.assertIn("VIOLATION %s sm_86: STACK 64 LOCAL 0 (not in ALLOWED)" % DEMANGLED, out)



def _cuda_bin():
    """The CUDA toolkit's bin/ for the tests that build real objects: STRATA_TEST_CUDA_BIN, else nvcc on PATH; None without nvcc,
    cuobjdump, fatbinary and cu++filt there, or without a C compiler and ar."""
    d = os.environ.get("STRATA_TEST_CUDA_BIN") or (os.path.dirname(shutil.which("nvcc")) if shutil.which("nvcc") else "")
    tools = ("nvcc", "cuobjdump", "fatbinary", "cu++filt")
    if not d or not all(os.access(os.path.join(d, t), os.X_OK) for t in tools):
        return None
    if not (shutil.which(os.environ.get("STRATA_TEST_CC", "cc")) and shutil.which("ar")):
        return None
    return d


def _strip_tkinfo(src, dst):
    """Copy a cubin with its .note.nv.tkinfo turned into a plain PROGBITS section of another name: the image an older toolkit
    writes, with no ptxas note for cuobjdump -elf to print."""
    import struct
    b = bytearray(Path(src).read_bytes())
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3a)
    stroff, = struct.unpack_from("<Q", b, shoff + shstrndx * shentsize + 0x18)
    hit = 0
    for i in range(shnum):
        h = shoff + i * shentsize
        name, = struct.unpack_from("<I", b, h)
        end = b.index(0, stroff + name)
        if bytes(b[stroff + name:end]) == b".note.nv.tkinfo":
            struct.pack_into("<I", b, h + 4, 1)                         # SHT_NOTE -> SHT_PROGBITS
            b[stroff + name:end] = b".nv.no_tkinfo.xx"[:end - stroff - name]
            hit += 1
    if hit != 1:
        raise AssertionError("%s: %d .note.nv.tkinfo sections" % (src, hit))
    Path(dst).write_bytes(bytes(b))


SPILL_CU = """namespace strata { namespace kernels {
__global__ void spill_k(float* o, int n) { float a[64]; for (int i = 0; i < 64; i++) a[(i * n) & 63] = i * o[i]; o[threadIdx.x] = a[n & 63]; }
} }
"""
CLEAN_CU = """namespace strata { namespace kernels { __global__ void clean_k(float* o) { o[threadIdx.x] = 1.0f; } } }
int main() { return 0; }
"""


@unittest.skipIf(_cuda_bin() is None, "needs a CUDA toolkit (nvcc on PATH or STRATA_TEST_CUDA_BIN), a C compiler and ar")
class RealObjectsToolkitNote(unittest.TestCase):
    """Real CUDA objects for sm_89: a kernel with a stack frame, listed for the local ptxas in a toolkit block, built once with
    its toolkit note and once without (the note removed from the cubin, as an older toolkit's image has none).  Without the
    note it must not pass on the version of another image filed under the same (object, sm): an archive member of the same
    name, or another image of one linked executable."""

    @classmethod
    def setUpClass(cls):
        cls.bin = _cuda_bin()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        nvcc = [os.path.join(cls.bin, "nvcc"), "-arch=sm_89"]
        if os.environ.get("STRATA_TEST_NVCC_CCBIN"):
            nvcc += ["-ccbin", os.environ["STRATA_TEST_NVCC_CCBIN"]]
        cls.nvcc = nvcc
        d = cls.d
        (d / "spill.cu").write_text(SPILL_CU)
        (d / "clean.cu").write_text(CLEAN_CU)
        for sub in ("noted", "bare", "clean"):
            (d / sub).mkdir()
        cls.sh(nvcc + ["-c", "spill.cu", "-o", "noted/k.cu.o"])
        cls.sh(nvcc + ["-c", "clean.cu", "-o", "clean/k.cu.o"])
        noted = quiet(CS.ptxas_versions, os.path.join(cls.bin, "cuobjdump"), str(d / "noted" / "k.cu.o"))[0] or {}
        cls.ver = next(iter(noted.get(("k.cu.o", "sm_89"), ())), None)
        if cls.ver is None or not CS.TOOLKIT_VERSION_RE.match(cls.ver):
            cls.tmp.cleanup()
            raise unittest.SkipTest("%s writes no ptxas toolkit note (CUDA 12.x): set STRATA_TEST_CUDA_BIN to a CUDA 13 bin/" % nvcc[0])
        cls.sh(nvcc + ["-cubin", "spill.cu", "-o", "spill.cubin"])
        _strip_tkinfo(d / "spill.cubin", d / "bare.cubin")
        cls.sh([os.path.join(cls.bin, "fatbinary"), "--create=bare.fatbin", "--embedded-fatbin=bare.fatbin.c",
                "--image3=kind=elf,sm=89,file=bare.cubin"])
        (d / "bare_host.c").write_text('#include "bare.fatbin.c"\n')
        cls.sh([shutil.which(os.environ.get("STRATA_TEST_CC", "cc")), "-I", os.path.join(os.path.dirname(cls.bin), "include"),
                "-c", "bare_host.c", "-o", "bare/k.cu.o"])
        # a genuine older toolkit's object (CUDA 12.x writes no toolkit note), when STRATA_TEST_CUDA_OLD_BIN names its bin/
        cls.old = None
        old_bin = os.environ.get("STRATA_TEST_CUDA_OLD_BIN")
        if old_bin and os.access(os.path.join(old_bin, "nvcc"), os.X_OK):
            (d / "old").mkdir()
            cls.sh([os.path.join(old_bin, "nvcc")] + nvcc[1:] + ["-c", "spill.cu", "-o", "old/k.cu.o"])
            cls.old = "old/k.cu.o"
        cls.baseline = d / "baseline.json"
        cls.baseline.write_text(json.dumps({"sm_89": {"instances": [], "toolkits": {cls.ver: {"instances": [
            {"name": "strata::kernels::spill_k", "stack": 4096, "local": 0, "reason": CS.KNOWN_REASON}]}}}}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def sh(cls, cmd):
        run = subprocess.run(cmd, cwd=cls.d, capture_output=True, text=True)
        if run.returncode != 0:
            raise AssertionError("%s failed:\n%s%s" % (" ".join(map(str, cmd)), run.stdout, run.stderr))

    def guard(self, lib):
        run = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "check_cuda_spills.py"), "--cuobjdump",
                              os.path.join(self.bin, "cuobjdump"), "--baseline", str(self.baseline), str(lib)],
                             capture_output=True, text=True)
        return run.returncode, run.stdout + run.stderr

    def archive(self, name, members):
        lib = self.d / name
        self.sh(["ar", "qc", str(lib)] + [str(self.d / m) for m in members])
        return lib

    def test_the_stripped_object_has_the_spill_and_no_note(self):
        rows = CS.resource_usage(os.path.join(self.bin, "cuobjdump"), str(self.d / "bare" / "k.cu.o"))
        self.assertEqual([(sm, r["STACK"] > 0) for _, sm, _, r in rows], [("sm_89", True)])
        self.assertEqual(quiet(CS.ptxas_versions, os.path.join(self.bin, "cuobjdump"), str(self.d / "bare" / "k.cu.o"))[0],
                         {("k.cu.o", "sm_89"): {CS.NO_PTXAS_NOTE}})

    def unnoted(self):
        """The objects without a toolkit note: the stripped one, and a genuine older toolkit's when there is one."""
        return ["bare/k.cu.o"] + ([self.old] if self.old else [])

    def test_an_archive_member_without_a_note_does_not_borrow_its_namesakes_version(self):
        rc, out = self.guard(self.archive("libnoted.a", ["clean/k.cu.o", "noted/k.cu.o"]))
        self.assertEqual(rc, 0, out)                      # both k.cu.o images built by the local ptxas: the toolkit entry applies
        self.assertIn("baseline sm_89 ptxas %s: 1 known violations seen, 1 listed" % self.ver, out)
        for i, obj in enumerate(self.unnoted()):
            with self.subTest(obj=obj):
                rc, out = self.guard(self.archive("libmixed%d.a" % i, ["clean/k.cu.o", obj]))
                self.assertEqual(rc, 1, out)
                self.assertIn("VIOLATION strata::kernels::spill_k(", out)
                self.assertIn(CS.NO_PTXAS_NOTE, out)
                # the same with the unnoted member first
                rc, out = self.guard(self.archive("libmixed%d_r.a" % i, [obj, "clean/k.cu.o"]))
                self.assertEqual(rc, 1, out)

    def test_a_linked_executable_with_an_image_without_a_note_gets_no_toolkit_entry(self):
        self.sh(self.nvcc + ["clean/k.cu.o", "noted/k.cu.o", "-o", "app_noted"])
        rc, out = self.guard(self.d / "app_noted")
        self.assertEqual(rc, 0, out)
        for i, obj in enumerate(self.unnoted()):
            with self.subTest(obj=obj):
                self.sh(self.nvcc + ["clean/k.cu.o", obj, "-o", "app_mixed%d" % i])
                rc, out = self.guard(self.d / ("app_mixed%d" % i))
                self.assertEqual(rc, 1, out)
                self.assertIn("VIOLATION strata::kernels::spill_k(", out)
                self.assertIn("[app_mixed%d]" % i, out)
                self.assertIn(CS.NO_PTXAS_NOTE, out)

if __name__ == "__main__":
    unittest.main()
