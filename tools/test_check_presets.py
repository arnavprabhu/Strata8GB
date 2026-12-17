"""Tests for engine/CMakePresets.json GPU/CPU test presets and tools/check GPU step behavior."""
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRESETS_PATH = os.path.join(ROOT, "engine", "CMakePresets.json")
CHECK_PATH = os.path.join(ROOT, "tools", "check")


def load_check_module():
    loader = importlib.machinery.SourceFileLoader("strata_tools_check", CHECK_PATH)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class TestCMakePresets(unittest.TestCase):
    def setUp(self):
        with open(PRESETS_PATH, encoding="utf-8") as f:
            self.data = json.load(f)
        self.configure = {p["name"]: p for p in self.data["configurePresets"]}
        self.build = {p["name"]: p for p in self.data["buildPresets"]}
        self.test = {p["name"]: p for p in self.data["testPresets"]}

    def test_configure_presets_present_and_release_parity_preserved(self):
        for name in ("cpu-check", "cpu-check-native", "cuda-compile", "cuda-test", "hip-compile", "hip-test"):
            self.assertIn(name, self.configure)
        self.assertEqual(self.configure["cpu-check"]["cacheVariables"]["STRATA_NATIVE_EXPERTS"], "OFF")
        self.assertEqual(self.configure["cpu-check-native"]["cacheVariables"]["STRATA_NATIVE_EXPERTS"], "ON")
        self.assertEqual(self.configure["cuda-compile"]["cacheVariables"]["STRATA_BUILD_TESTS"], "OFF")
        self.assertEqual(self.configure["hip-compile"]["cacheVariables"]["STRATA_BUILD_TESTS"], "OFF")
        self.assertEqual(self.configure["cuda-test"]["inherits"], "cuda-compile")
        self.assertEqual(self.configure["cuda-test"]["cacheVariables"]["STRATA_BUILD_TESTS"], "ON")
        self.assertEqual(self.configure["hip-test"]["inherits"], "hip-compile")
        self.assertEqual(self.configure["hip-test"]["cacheVariables"]["STRATA_BUILD_TESTS"], "ON")

    def test_build_presets_build_all_test_targets(self):
        self.assertEqual(self.build["cuda-compile"]["targets"], ["strata"])
        self.assertEqual(self.build["hip-compile"]["targets"], ["strata"])
        self.assertNotIn("targets", self.build["cuda-test"])
        self.assertNotIn("targets", self.build["hip-test"])

    def test_test_presets_include_full_and_host_guard_filters(self):
        for name in ("cpu-check", "cpu-check-native", "cuda-test", "cuda-test-host", "hip-test", "hip-test-host"):
            self.assertIn(name, self.test)
        self.assertEqual(self.test["cuda-test-host"]["filter"]["include"]["label"], "^host-guard$")
        self.assertEqual(self.test["hip-test-host"]["filter"]["include"]["label"], "^host-guard$")
        self.assertNotIn("filter", self.test["cuda-test"])
        self.assertNotIn("filter", self.test["hip-test"])

    def test_gpu_presets_and_q4lite_check_coexist(self):
        """#31's q4lite-sm89-check is kept beside #37's cuda-test/hip-test and #33's sanitizer presets in every section."""
        for section in (self.configure, self.build, self.test):
            for name in ("q4lite-sm89-check", "cuda-test", "hip-test", "cpu-tsan", "cpu-asan-ubsan",
                         "cpu-tsan-offload", "cpu-asan-ubsan-offload"):
                self.assertIn(name, section)
        self.assertEqual(self.build["q4lite-sm89-check"]["targets"], ["strata", "q4_8gb_budget_parity_test"])
        self.assertEqual(self.test["q4lite-sm89-check"]["filter"]["include"]["name"],
                         "cuda_spill_guard|check_cuda_spills_unit|q4_8gb_budget_parity_test")

    def effective_cache_variables(self, name):
        preset = self.configure[name]
        merged = {}
        parent = preset.get("inherits")
        if isinstance(parent, str):
            merged.update(self.effective_cache_variables(parent))
        elif isinstance(parent, list):
            for p in parent:
                merged.update(self.effective_cache_variables(p))
        merged.update(preset.get("cacheVariables", {}))
        return merged

    def test_offload_sanitizer_and_ple_presets(self):
        self.assertEqual(self.configure["cpu-check-native"]["cacheVariables"]["STRATA_CPU_PLE_SELFTEST"], "ON")
        self.assertEqual(self.configure["cpu-check-native"]["cacheVariables"]["STRATA_INK_BUILD_PREFIX_TESTS"], "ON")
        expected_targets = [
            "pool_tasks_test",
            "pool_range_test",
            "exchange_prefetch_drain_test",
            "ple_reader_test",
            "native_arithmetic_parity",
            "pool_determinism",
        ]
        for base_name, c_flag in (("cpu-tsan", "-fsanitize=thread"),
                                  ("cpu-asan-ubsan", "-fsanitize=address,undefined")):
            base_cv = self.configure[base_name]["cacheVariables"]
            self.assertIn(c_flag, base_cv["CMAKE_C_FLAGS"], base_name)
            self.assertIn(c_flag, base_cv["CMAKE_CXX_FLAGS"], base_name)
            self.assertEqual(base_cv["STRATA_INK_BUILD_PREFIX_TESTS"], "ON", base_name)

        for name, c_flag in (("cpu-tsan-offload", "-fsanitize=thread"),
                             ("cpu-asan-ubsan-offload", "-fsanitize=address,undefined")):
            cv = self.effective_cache_variables(name)
            self.assertEqual(cv["STRATA_NATIVE_EXPERTS"], "ON", name)
            self.assertEqual(cv["STRATA_PORTABLE"], "ON", name)
            self.assertEqual(cv["STRATA_CPU_PLE_SELFTEST"], "ON", name)
            self.assertEqual(cv["STRATA_INK_BUILD_PREFIX_TESTS"], "ON", name)
            self.assertIn(c_flag, cv["CMAKE_C_FLAGS"], name)
            self.assertIn(c_flag, cv["CMAKE_CXX_FLAGS"], name)
            self.assertEqual(self.build[name]["targets"], expected_targets, name)
            self.assertEqual(self.test[name]["filter"]["include"]["label"], "^offload-sanitizer$", name)

        for release_name in ("cpu-check", "cpu-check-native", "cuda-compile", "hip-compile"):
            cv = self.effective_cache_variables(release_name)
            self.assertNotIn("CMAKE_C_FLAGS", cv, release_name)
            self.assertNotIn("CMAKE_CXX_FLAGS", cv, release_name)

    def test_hy4_flash_cpu_tests_have_host_guard_label(self):
        with open(os.path.join(ROOT, "engine", "cmake", "hy4_flash_gguf.cmake"), encoding="utf-8") as f:
            text = f.read()
        for test_name in (
            "hy4_flash_act_rule_accuracy_test",
            "hy4_flash_sampler_test",
            "hy4_flash_expert_resources_test",
            "hy4_flash_cpu_split_fit_test",
            "hy4_flash_dfly_policy_test",
            "hy4_flash_geometry_test",
            "hy4_flash_pack_index_test",
            "hy4_flash_cpu_experts_test",
            "hy4_flash_own_rows_test",
            "hy4_flash_engram_hash_test",
        ):
            self.assertRegex(text, rf'set_tests_properties\({test_name} PROPERTIES[^)]*LABELS "host-guard"\)')

    def test_cpu_and_inkling2_ctest_registrations(self):
        with open(os.path.join(ROOT, "engine", "CMakeLists.txt"), encoding="utf-8") as f:
            root_text = f.read()
        self.assertRegex(root_text, r'add_test\(NAME kv_fp8_test COMMAND kv_fp8_test\)')
        self.assertRegex(root_text, r'add_test\(NAME loop_adapter_test COMMAND loop_adapter_test\)')
        self.assertRegex(root_text, r'add_executable\(hip_uma_guard_test tests/hip/hip_uma_guard_test\.cpp\)')
        self.assertRegex(root_text, r'add_test\(NAME hip_uma_guard_test COMMAND hip_uma_guard_test\)')
        with open(os.path.join(ROOT, "engine", "src", "inkling2", "CMakeLists.txt"), encoding="utf-8") as f:
            ink_text = f.read()
        self.assertRegex(ink_text, r'add_test\(NAME strata_v1_1_inkling2_test COMMAND strata_v1_1_inkling2_test --synthetic\)')
        self.assertRegex(ink_text, r'add_executable\(ink_gguf_quant_cross_test \$\{CMAKE_CURRENT_SOURCE_DIR\}/cuda/ink_gguf_quant_cross_test\.cpp\)')
        self.assertRegex(ink_text, r'target_link_libraries\(ink_gguf_quant_cross_test PRIVATE strata_quant\)')
        self.assertRegex(ink_text, r'add_test\(NAME ink_gguf_quant_cross_test COMMAND ink_gguf_quant_cross_test\)')

    def test_cpu_cmake_labels_offload_sanitizer_tests(self):
        with open(os.path.join(ROOT, "engine", "cmake", "backends", "cpu.cmake"), encoding="utf-8") as f:
            text = f.read()
        self.assertRegex(text, r'add_test\(NAME pool_determinism_sanitizer COMMAND pool_determinism --reps 2\)')
        for test_name in ("pool_tasks_test", "pool_tasks_test_dep_off", "pool_range_test",
                          "exchange_prefetch_drain_test",
                          "ple_reader_selftest_fast", "ple_reader_selftest_rdna23", "ple_reader_selftest",
                          "native_arithmetic_parity_mt1", "pool_determinism_sanitizer"):
            self.assertRegex(text, rf'set_tests_properties\({test_name} PROPERTIES[^)]*LABELS "offload-sanitizer"\)')


class TestCudaHostGuardRegistration(unittest.TestCase):
    """cmake/backends/cuda.cmake: the GPU-free CUDA checks carry the host-guard label, so cuda-test-host runs them, and the spill
    unit tests build their real objects with the toolkit CMake selected, not the first nvcc on PATH."""

    def setUp(self):
        with open(os.path.join(ROOT, "engine", "cmake", "backends", "cuda.cmake"), encoding="utf-8") as f:
            self.text = f.read()

    def test_the_budget_parity_test_is_a_host_guard(self):
        self.assertRegex(self.text, r'set_tests_properties\(q4_8gb_budget_parity_test PROPERTIES[^)]*LABELS "host-guard"')

    def test_the_spill_unit_tests_use_the_selected_toolkit(self):
        self.assertIn('"STRATA_TEST_CUDA_BIN=${CUDAToolkit_BIN_DIR}"', self.text)
        self.assertRegex(self.text, r'set_tests_properties\(check_cuda_spills_unit PROPERTIES LABELS "host-guard" '
                                    r'ENVIRONMENT "\$\{_strata_spill_unit_env\}"\)')


# the explicit --only lists of the fork's Linux CI matrix (PR #34's .github/workflows/check.yml, `only:` per job)
CI_MATRIX_ONLY = ["docs", "cmake-cpu", "py-tests", "py-serve", "py-tools", "app-gate", "host-typecheck,host-test,host-build"]
JUNIT_XML = '<?xml version="1.0" encoding="UTF-8"?><testsuite tests="1"><testcase classname="c" name="t"/></testsuite>'


def ci_matrix_only():
    """The workflow's own `only:` values when it is in this checkout, else the list above."""
    wf = os.path.join(ROOT, ".github", "workflows", "check.yml")
    if os.path.isfile(wf):
        with open(wf, encoding="utf-8") as f:
            found = re.findall(r"only:\s*\"?([a-z0-9,-]+)\"?\s*}", f.read())
        if found:
            return found
    return CI_MATRIX_ONLY


class TestToolsCheckGpuSteps(unittest.TestCase):
    def setUp(self):
        self.check = load_check_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def ctx(self, device_tests=False):
        scratch = self.check.Scratch(os.path.join(self.tmp.name, "scratch"), keep=True)
        return self.check.Ctx(scratch, 1.0, 4, device_tests=device_tests)

    def run_main(self, argv, results):
        """main() with every step replaced by a stub that returns the given status; returns (exit code, steps called)."""
        called = []

        def stub(name):
            def run(ctx):
                called.append(name)
                r = self.check.Result(name)
                r.status = results.get(name, "passed")
                if r.status == "not run":
                    r.reason = "stub: toolkit missing"
                return r
            return run

        funcs = {name: stub(name) for name in self.check.STEPS}
        with mock.patch.dict(self.check.STEP_FUNCS, funcs), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            rc = self.check.main(argv + ["--scratch", os.path.join(self.tmp.name, "main")])
        return rc, called

    def fake_gpu_run(self, devices_text=None, probe_rc=0, target_rc=0, write_junit=True, summary="ON - cpu, cuda"):
        """A run_cmd stand-in: cmake succeeds (and leaves a strata-device in the build tree), ctest writes a passing
        junit file, strata-device prints devices_text, or "(no GPU device)" when the runtime's mask in env hides every
        device.  target_rc is the exit code of `cmake --build --target strata-device`.  Records every command."""
        seen = []

        def fake_run_cmd(cmd, cwd, env, timeout, logfile, shell=False):
            seen.append(list(cmd))
            out = ("-- strata tests: %s\n" % summary).encode()
            rc = 0
            if "--build" in cmd and "--target" in cmd:
                rc = target_rc
            elif "--build" in cmd and devices_text is not None:
                build = cmd[cmd.index("--build") + 1]
                os.makedirs(build, exist_ok=True)
                open(os.path.join(build, "strata-device" + (".exe" if self.check.WIN else "")), "w").close()
            if "--output-junit" in cmd and write_junit:
                with open(cmd[cmd.index("--output-junit") + 1], "w", encoding="utf-8") as f:
                    f.write(JUNIT_XML)
            if os.path.basename(cmd[0]).startswith("strata-device"):
                hidden = any(env.get(k) in ("", "-1") for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))
                out = ("(no GPU device)\n" if hidden else (devices_text or "")).encode()
                rc = probe_rc
            with open(logfile, "ab") as log:
                log.write(out)
            return rc, 0.1
        return seen, fake_run_cmd

    def run_gpu_step(self, device_tests, devices_text=None, probe_rc=0, env=None, step="cmake-cuda", **fake_kw):
        seen, fake = self.fake_gpu_run(devices_text, probe_rc, **fake_kw)
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake), \
             mock.patch.dict(os.environ, env or {}):
            res = self.check.STEP_FUNCS[step](self.ctx(device_tests))
        return res, seen

    def probed(self, seen):
        return any(os.path.basename(c[0]).startswith("strata-device") for c in seen)

    def ctest_ran(self, seen):
        return any("--output-junit" in c for c in seen)

    # ---- selection: opt-in GPU steps

    def test_gpu_steps_are_opt_in(self):
        for name in ("cmake-cuda", "cmake-hip"):
            self.assertIn(name, self.check.STEPS)
            self.assertIn(name, self.check.OPT_IN_STEPS)
            self.assertNotIn(name, self.check.DEFAULT_STEPS)
        self.assertIn("cmake-cpu", self.check.DEFAULT_STEPS)
        self.assertEqual([s for s in self.check.STEPS if s not in self.check.OPT_IN_STEPS], self.check.DEFAULT_STEPS)

    def test_unfiltered_strict_never_runs_or_requires_gpu_steps(self):
        rc, called = self.run_main(["--strict"], {"cmake-cuda": "not run", "cmake-hip": "not run"})
        self.assertEqual(rc, 0)
        self.assertEqual(called, self.check.DEFAULT_STEPS)
        self.assertNotIn("cmake-cuda", called)
        self.assertNotIn("cmake-hip", called)
        rc, called = self.run_main(["--strict", "--skip", "host-build"], {"cmake-cuda": "not run"})
        self.assertEqual(rc, 0)
        self.assertNotIn("cmake-cuda", called)
        self.assertNotIn("host-build", called)

    def test_unfiltered_strict_with_real_gpu_steps_and_no_toolkit_exits_0(self):
        """The real cmake-cuda / cmake-hip functions stay in place (nvcc and hipcc missing): a plain --strict run never
        reaches them, so it does not exit 2."""
        called = []

        def stub(name):
            def run(ctx):
                called.append(name)
                r = self.check.Result(name)
                r.status = "passed"
                return r
            return run

        funcs = {n: stub(n) for n in self.check.DEFAULT_STEPS}
        with mock.patch.dict(self.check.STEP_FUNCS, funcs), \
             mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: None if tool in ("nvcc", "hipcc") else "/usr/bin/" + tool), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            rc = self.check.main(["--strict", "--scratch", os.path.join(self.tmp.name, "m")])
        self.assertEqual(rc, 0)
        self.assertEqual(called, self.check.DEFAULT_STEPS)
        self.assertNotIn("cmake-cuda", out.getvalue())
        self.assertNotIn("cmake-hip", out.getvalue())

    def test_explicit_only_keeps_strict(self):
        for only in ("cmake-cuda", "cmake-hip", "cmake-cpu,cmake-cuda"):
            rc, called = self.run_main(["--strict", "--only", only], {"cmake-cuda": "not run", "cmake-hip": "not run"})
            self.assertEqual(rc, 2, only)
            self.assertEqual(called, only.split(","))
            rc, _ = self.run_main(["--only", only], {"cmake-cuda": "not run", "cmake-hip": "not run"})
            self.assertEqual(rc, 0, only)

    def test_explicit_only_real_missing_toolkit_is_not_run_and_strict_exits_2(self):
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: None if tool in ("nvcc", "hipcc") else "/usr/bin/" + tool), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            rc = self.check.main(["--strict", "--only", "cmake-cuda,cmake-hip", "--scratch", os.path.join(self.tmp.name, "m")])
        self.assertEqual(rc, 2)

    def test_device_tests_flag_needs_a_gpu_step(self):
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as cm:
            self.check.main(["--device-tests", "--scratch", os.path.join(self.tmp.name, "m")])
        self.assertEqual(cm.exception.code, 2)
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            self.check.main(["--device-tests", "--only", "cmake-cpu", "--scratch", os.path.join(self.tmp.name, "m")])
        rc, called = self.run_main(["--device-tests", "--only", "cmake-cuda"], {})
        self.assertEqual((rc, called), (0, ["cmake-cuda"]))

    def test_ci_matrix_entries_select_no_gpu_step_and_stay_strict(self):
        """PR #34's explicit `--strict --only <step>` matrix: every entry names known steps, none of them a GPU step,
        and a "not run" in an entry still exits 2."""
        for only in ci_matrix_only():
            names = only.split(",")
            for n in names:
                self.assertIn(n, self.check.STEPS, only)
                self.assertNotIn(n, self.check.OPT_IN_STEPS, only)
            rc, called = self.run_main(["--strict", "--only", only], {})
            self.assertEqual((rc, called), (0, names), only)
            rc, _ = self.run_main(["--strict", "--only", only], {names[0]: "not run"})
            self.assertEqual(rc, 2, only)

    # ---- the GPU step itself

    def test_missing_toolkit_reports_not_run(self):
        with mock.patch.object(self.check.shutil, "which", return_value=None):
            rcuda = self.check.STEP_FUNCS["cmake-cuda"](self.ctx())
            rhip = self.check.STEP_FUNCS["cmake-hip"](self.ctx())
        self.assertEqual(rcuda.status, "not run")
        self.assertIn("nvcc", rcuda.reason)
        self.assertEqual(rhip.status, "not run")
        self.assertIn("hipcc", rhip.reason)

    def test_default_runs_host_guard_only_and_never_probes(self):
        """A toolkit-only machine, or one whose nvidia-smi/rocminfo list a card: still host-guard only by default."""
        for step in ("cmake-cuda", "cmake-hip"):
            res, seen = self.run_gpu_step(False, devices_text="device 0: Some GPU\n  arch ok\n", step=step)
            self.assertEqual(res.status, "passed", step)
            ctest = [c for c in seen if "--output-junit" in c]
            self.assertEqual(len(ctest), 1)
            self.assertEqual(ctest[0][-2:], ["-L", "^host-guard$"])
            self.assertFalse(any(os.path.basename(c[0]).startswith("strata-device") for c in seen))
            self.assertFalse(any(os.path.basename(c[0]) in ("nvidia-smi", "rocminfo", "rocm-smi") for c in seen))
            self.assertIn("host-guard tests only", res.reason)
        self.assertFalse(hasattr(self.check, "has_cuda_gpu"))
        self.assertFalse(hasattr(self.check, "has_hip_gpu"))

    def test_device_tests_with_usable_runtime_device_run_everything(self):
        res, seen = self.run_gpu_step(True, devices_text="device 0: NVIDIA GeForce RTX 4070 Laptop GPU\n  compute capability 8.9, 7.6 GiB\n")
        self.assertEqual(res.status, "passed")
        ctest = [c for c in seen if "--output-junit" in c][0]
        self.assertNotIn("-L", ctest)
        self.assertTrue(any(os.path.basename(c[0]).startswith("strata-device") and c[1:] == ["--list-devices"] for c in seen))
        self.assertIn("RTX 4070", res.reason)

    def test_device_tests_with_hidden_devices_are_not_run(self):
        """CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES hide the card: the runtime enumerates none, so no device test runs
        and the step is "not run" (never a host-only pass), naming the mask."""
        cases = (("cmake-cuda", {"CUDA_VISIBLE_DEVICES": ""}, "CUDA_VISIBLE_DEVICES"),
                 ("cmake-hip", {"HIP_VISIBLE_DEVICES": "-1"}, "HIP_VISIBLE_DEVICES"),
                 ("cmake-hip", {"ROCR_VISIBLE_DEVICES": ""}, "ROCR_VISIBLE_DEVICES"))
        for step, env, var in cases:
            res, seen = self.run_gpu_step(True, devices_text="(no GPU device)\n", env=env, step=step)
            self.assertEqual(res.status, "not run", step)
            self.assertIn("no usable device", res.reason)
            self.assertIn(var, res.reason)
            self.assertFalse(any("--output-junit" in c for c in seen), step)

    def test_device_tests_with_unrunnable_or_failed_probe_are_not_run(self):
        for text, rc, why in (("device 0: NVIDIA Tesla K80\n  compute capability 3.7, 11.2 GiB\n  cannot run: sm_37 is not in this build\n", 0, "sm_37"),
                              ("device 0: (the runtime cannot describe it)\n", 0, "cannot describe"),
                              ("", 1, "exited 1"),
                              ("", None, "timed out")):
            res, seen = self.run_gpu_step(True, devices_text=text, probe_rc=rc)
            self.assertEqual(res.status, "not run", why)
            self.assertIn(why, res.reason)
            self.assertFalse(any("--output-junit" in c for c in seen), why)

    def test_device_tests_without_probe_program_are_not_run(self):
        res, seen = self.run_gpu_step(True, devices_text=None)
        self.assertEqual(res.status, "not run")
        self.assertIn("strata-device", res.reason)
        self.assertFalse(any("--output-junit" in c for c in seen))

    def test_device_tests_not_run_exits_2_under_strict(self):
        seen, fake = self.fake_gpu_run("(no GPU device)\n")
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            rc = self.check.main(["--strict", "--only", "cmake-cuda", "--device-tests", "--scratch", os.path.join(self.tmp.name, "m")])
            rc_plain = self.check.main(["--only", "cmake-cuda", "--device-tests", "--scratch", os.path.join(self.tmp.name, "m2")])
        self.assertEqual((rc, rc_plain), (2, 0))

    # ---- a reused --scratch: nothing an earlier run left there counts for this run

    GOOD = "device 0: NVIDIA GeForce RTX 4070 Laptop GPU\n  compute capability 8.9, 7.6 GiB\n"

    def first_run_saw_a_device(self, step="cmake-cuda"):
        res, _ = self.run_gpu_step(True, devices_text=self.GOOD, step=step)
        self.assertEqual(res.status, "passed")
        plog = self.ctx().scratch.path(step + "-devices.log")
        with open(plog, encoding="utf-8") as f:
            self.assertIn("RTX 4070", f.read())         # the earlier run's positive answer is still in the scratch folder
        return plog

    def test_reused_scratch_with_a_masked_device_is_not_run(self):
        for step, env, var in (("cmake-cuda", {"CUDA_VISIBLE_DEVICES": ""}, "CUDA_VISIBLE_DEVICES"),
                               ("cmake-hip", {"HIP_VISIBLE_DEVICES": "-1"}, "HIP_VISIBLE_DEVICES"),
                               ("cmake-hip", {"ROCR_VISIBLE_DEVICES": ""}, "ROCR_VISIBLE_DEVICES")):
            with self.subTest(step=step, var=var):
                plog = self.first_run_saw_a_device(step)
                res, seen = self.run_gpu_step(True, devices_text=self.GOOD, env=env, step=step)
                self.assertEqual(res.status, "not run")
                self.assertIn("no usable device", res.reason)
                self.assertIn(var, res.reason)
                self.assertNotIn("RTX 4070", res.reason)
                self.assertFalse(self.ctest_ran(seen))
                with open(plog, encoding="utf-8") as f:
                    self.assertNotIn("RTX 4070", f.read())

    def test_reused_scratch_with_a_probe_that_prints_nothing_is_not_run(self):
        self.first_run_saw_a_device()
        res, seen = self.run_gpu_step(True, devices_text="")
        self.assertEqual(res.status, "not run")
        self.assertIn("no usable device", res.reason)
        self.assertFalse(self.ctest_ran(seen))

    def test_reused_scratch_with_a_failed_or_hung_probe_is_not_run(self):
        for rc, why in ((1, "exited 1"), (None, "timed out")):
            with self.subTest(rc=rc):
                self.first_run_saw_a_device()
                res, seen = self.run_gpu_step(True, devices_text=self.GOOD, probe_rc=rc)
                self.assertEqual(res.status, "not run")
                self.assertIn(why, res.reason)
                self.assertFalse(self.ctest_ran(seen))

    def test_reused_scratch_with_a_stale_probe_program_is_not_run(self):
        """The earlier build left strata-device in the tree, but the build configured now has no such target: the old
        program is never run and the device tests do not run."""
        self.first_run_saw_a_device()
        res, seen = self.run_gpu_step(True, devices_text=self.GOOD, target_rc=1)
        self.assertEqual(res.status, "not run")
        self.assertIn("strata-device", res.reason)
        self.assertFalse(self.probed(seen))
        self.assertFalse(self.ctest_ran(seen))

    def test_reused_scratch_with_the_toolkit_gone_is_not_run_and_strict_exits_2(self):
        self.first_run_saw_a_device()
        scratch = os.path.join(self.tmp.name, "scratch")
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: None if tool == "nvcc" else "/usr/bin/" + tool), \
             mock.patch.object(self.check, "run_cmd", side_effect=AssertionError("nothing may run without nvcc")), \
             mock.patch("sys.stdout", new_callable=io.StringIO):
            out = os.path.join(self.tmp.name, "r.json")
            rc = self.check.main(["--strict", "--only", "cmake-cuda", "--device-tests", "--scratch", scratch, "--json", out])
        self.assertEqual(rc, 2)
        with open(out, encoding="utf-8") as f:
            row = json.load(f)[0]
        self.assertEqual(row["status"], "not run")
        self.assertEqual(row["passed"], 0)
        self.assertIn("nvcc", row["reason"])

    def test_reused_scratch_never_counts_an_old_junit_file_or_summary(self):
        for step, device_tests, text in (("cmake-cuda", False, None), ("cmake-cuda", True, self.GOOD), ("cmake-cpu", False, None)):
            with self.subTest(step=step, device_tests=device_tests):
                res, _ = self.run_gpu_step(device_tests, devices_text=text, step=step, summary="OLD RUN")
                self.assertEqual((res.status, res.passed), ("passed", 1))
                res, seen = self.run_gpu_step(device_tests, devices_text=text, step=step, write_junit=False, summary="NEW RUN")
                self.assertTrue(self.ctest_ran(seen))
                self.assertEqual(res.status, "failed")
                self.assertEqual(res.passed, 0)
                self.assertIn("ctest wrote no result file", res.failures)
                res, _ = self.run_gpu_step(device_tests, devices_text=text, step=step, summary="NEW RUN")
                self.assertIn("NEW RUN", res.reason)
                self.assertNotIn("OLD RUN", res.reason)

    def test_an_old_file_that_cannot_be_removed_fails_closed(self):
        with mock.patch.object(self.check, "fresh", side_effect=lambda p: "cannot remove " + p if p.endswith("-devices.log") else ""):
            res, seen = self.run_gpu_step(True, devices_text=self.GOOD)
        self.assertEqual(res.status, "not run")
        self.assertIn("cannot remove", res.reason)
        self.assertFalse(self.probed(seen))
        self.assertFalse(self.ctest_ran(seen))
        with mock.patch.object(self.check, "fresh", side_effect=lambda p: "cannot remove " + p if p.endswith(".xml") else ""):
            res, seen = self.run_gpu_step(False, devices_text=self.GOOD)
        self.assertEqual(res.status, "failed")
        self.assertEqual(seen, [])

    def test_pytest_step_never_counts_an_old_junit_file(self):
        scratch = self.ctx().scratch
        with open(scratch.path("py-tools.xml"), "w", encoding="utf-8") as f:
            f.write(JUNIT_XML)

        def fake(cmd, cwd, env, timeout, logfile, shell=False):
            with open(logfile, "ab") as log:
                log.write(b"INTERNALERROR\n")
            return 3, 0.1
        with mock.patch.object(self.check, "have_module", return_value=True), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake):
            res = self.check.STEP_FUNCS["py-tools"](self.ctx())
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.passed, 0)

    # ---- selection with both kinds of opt-in step (#33's sanitizers, #37's GPU steps)

    def test_sanitizer_and_gpu_steps_are_both_opt_in(self):
        self.assertEqual(self.check.SANITIZER_STEPS,
                         {"cmake-tsan", "cmake-asan-ubsan", "cmake-tsan-offload", "cmake-asan-ubsan-offload"})
        self.assertEqual(self.check.GPU_STEPS, {"cmake-cuda", "cmake-hip"})
        self.assertEqual(self.check.GPU_HOST_STEPS, {"cmake-q4lite-sm89"})
        self.assertEqual(self.check.OPT_IN_STEPS, self.check.SANITIZER_STEPS | self.check.GPU_STEPS | self.check.GPU_HOST_STEPS)
        rc, called = self.run_main(["--strict"], {s: "not run" for s in self.check.OPT_IN_STEPS})
        self.assertEqual((rc, called), (0, self.check.DEFAULT_STEPS))
        for only in ("cmake-tsan", "cmake-asan-ubsan", "cmake-tsan-offload", "cmake-asan-ubsan-offload", "cmake-q4lite-sm89", "cmake-tsan,cmake-cuda"):
            rc, called = self.run_main(["--strict", "--only", only], {})
            self.assertEqual((rc, called), (0, only.split(",")), only)
            rc, _ = self.run_main(["--strict", "--only", only], {only.split(",")[0]: "not run"})
            self.assertEqual(rc, 2, only)
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            self.check.main(["--device-tests", "--only", "cmake-tsan", "--scratch", os.path.join(self.tmp.name, "m")])
        with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            self.check.main(["--device-tests", "--only", "cmake-q4lite-sm89", "--scratch", os.path.join(self.tmp.name, "m")])

    def test_q4lite_sm89_step_list_toolkit_and_preset_commands(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            rc = self.check.main(["--list"])
        self.assertEqual(rc, 0)
        self.assertRegex(out.getvalue(), r"cmake-q4lite-sm89\s+timeout \d+s \(opt-in: --only\)")

        with mock.patch.object(self.check.shutil, "which", return_value=None):
            res = self.check.STEP_FUNCS["cmake-q4lite-sm89"](self.ctx())
        self.assertEqual(res.status, "not run")
        self.assertIn("nvcc", res.reason)

        seen, fake = self.fake_gpu_run(None)
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake):
            res = self.check.STEP_FUNCS["cmake-q4lite-sm89"](self.ctx())
        self.assertEqual(res.status, "passed")
        self.assertIn(["/usr/bin/cmake", "--preset", "q4lite-sm89-check"], [c[:3] for c in seen])
        builds = [c for c in seen if "--build" in c]
        self.assertEqual(len(builds), 1)
        self.assertIn("--target", builds[0])
        t_idx = builds[0].index("--target")
        self.assertEqual(builds[0][t_idx + 1:], ["strata", "q4_8gb_budget_parity_test"])
        ctests = [c for c in seen if "--output-junit" in c]
        self.assertEqual(len(ctests), 1)
        self.assertNotIn("-L", ctests[0])
        self.assertIn("-R", ctests[0])
        r_idx = ctests[0].index("-R")
        self.assertEqual(ctests[0][r_idx + 1], "^(cuda_spill_guard|check_cuda_spills_unit|q4_8gb_budget_parity_test)$")
        self.assertFalse(self.probed(seen))

    def test_offload_sanitizer_steps_build_targets_and_filter_label(self):
        expected_targets = [
            "pool_tasks_test",
            "pool_range_test",
            "exchange_prefetch_drain_test",
            "ple_reader_test",
            "native_arithmetic_parity",
            "pool_determinism",
        ]
        with open(PRESETS_PATH, encoding="utf-8") as f:
            presets_data = json.load(f)
        build_presets = {p["name"]: p for p in presets_data["buildPresets"]}
        for step, preset in (("cmake-tsan-offload", "cpu-tsan-offload"),
                             ("cmake-asan-ubsan-offload", "cpu-asan-ubsan-offload")):
            seen, fake = self.fake_gpu_run(None)
            with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
                 mock.patch.object(self.check, "run_cmd", side_effect=fake), \
                 mock.patch.object(self.check, "WIN", False):
                res = self.check.STEP_FUNCS[step](self.ctx(device_tests=False))
            self.assertEqual(res.status, "passed", step)
            self.assertIn(["/usr/bin/cmake", "--preset", preset], [c[:3] for c in seen])
            build_cmds = [c for c in seen if "--build" in c]
            self.assertEqual(len(build_cmds), 1)
            t_idx = build_cmds[0].index("--target")
            self.assertEqual(build_cmds[0][t_idx + 1:], expected_targets)
            self.assertEqual(build_presets[preset]["targets"], expected_targets, preset)
            ctest = [c for c in seen if "--output-junit" in c]
            self.assertEqual(len(ctest), 1)
            self.assertEqual(ctest[0][-2:], ["-L", "^offload-sanitizer$"])
            self.assertIn("offload-sanitizer tests only", res.reason)

    def test_sanitizer_steps_keep_their_presets_and_options(self):
        seen, fake = self.fake_gpu_run(None)
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake), \
             mock.patch.object(self.check, "WIN", False):
            for step, preset in (("cmake-tsan", "cpu-tsan"), ("cmake-asan-ubsan", "cpu-asan-ubsan")):
                res = self.check.STEP_FUNCS[step](self.ctx(device_tests=True))
                self.assertEqual(res.status, "passed", step)
                self.assertIn(["/usr/bin/cmake", "--preset", preset], [c[:3] for c in seen])
        self.assertFalse(self.probed(seen))
        self.assertFalse(any("-L" in c for c in seen if "--output-junit" in c))
        with open(PRESETS_PATH, encoding="utf-8") as f:
            presets = {p["name"]: p for p in json.load(f)["configurePresets"]}
        self.assertIn("-fsanitize=thread", presets["cpu-tsan"]["cacheVariables"]["CMAKE_C_FLAGS"])
        self.assertIn("-fsanitize=thread", presets["cpu-tsan"]["cacheVariables"]["CMAKE_CXX_FLAGS"])
        self.assertEqual(presets["cpu-tsan"]["cacheVariables"]["STRATA_INK_BUILD_PREFIX_TESTS"], "ON")
        self.assertIn("-fsanitize=address,undefined", presets["cpu-asan-ubsan"]["cacheVariables"]["CMAKE_C_FLAGS"])
        self.assertIn("-fsanitize=address,undefined", presets["cpu-asan-ubsan"]["cacheVariables"]["CMAKE_CXX_FLAGS"])
        self.assertEqual(presets["cpu-asan-ubsan"]["cacheVariables"]["STRATA_INK_BUILD_PREFIX_TESTS"], "ON")

    def test_py_tools_includes_metal_ckpt_contract(self):
        seen = []

        def fake(cmd, cwd, env, timeout, logfile, shell=False):
            seen.append(list(cmd))
            if "--junitxml" in cmd:
                with open(cmd[cmd.index("--junitxml") + 1], "w", encoding="utf-8") as f:
                    f.write(JUNIT_XML)
            return 0, 0.1

        with mock.patch.object(self.check, "have_module", return_value=True), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake):
            res = self.check.STEP_FUNCS["py-tools"](self.ctx())
        self.assertEqual(res.status, "passed")
        self.assertEqual(len(seen), 1)
        expected_path = os.path.join(ROOT, "engine", "src", "inkling2", "test_metal_ckpt_contract.py")
        self.assertIn(expected_path, seen[0])

    def test_parse_device_list(self):
        usable, unusable = self.check.parse_device_list(
            "device 0: AMD Radeon RX 7900 XTX\n  arch gfx1100, 24.0 GiB, wave32\n"
            "device 1: AMD Radeon Graphics\n  arch gfx1036, 2.0 GiB, wave32\n  cannot run: gfx1036 is not in this build\n")
        self.assertEqual(usable, ["0: AMD Radeon RX 7900 XTX"])
        self.assertEqual(len(unusable), 1)
        self.assertIn("gfx1036", unusable[0])
        self.assertEqual(self.check.parse_device_list("(no GPU device)\n"), ([], []))

    def test_cpu_step_runs_native_preset_without_label_filter(self):
        seen, fake = self.fake_gpu_run(None)
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake):
            res = self.check.STEP_FUNCS["cmake-cpu"](self.ctx(device_tests=True))
        self.assertEqual(res.status, "passed")
        self.assertIn(["/usr/bin/cmake", "--preset", "cpu-check-native"], [c[:3] for c in seen])
        ctest = [c for c in seen if "--output-junit" in c][0]
        self.assertNotIn("-L", ctest)
        self.assertFalse(any(os.path.basename(c[0]).startswith("strata-device") for c in seen))


if __name__ == "__main__":
    unittest.main()
