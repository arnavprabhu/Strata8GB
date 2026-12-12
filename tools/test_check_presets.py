"""Tests for engine/CMakePresets.json GPU/CPU test presets and tools/check GPU step behavior."""
import importlib.machinery
import importlib.util
import json
import os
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


class TestToolsCheckGpuSteps(unittest.TestCase):
    def setUp(self):
        self.check = load_check_module()

    def test_steps_include_gpu_checks(self):
        self.assertIn("cmake-cpu", self.check.STEPS)
        self.assertIn("cmake-cuda", self.check.STEPS)
        self.assertIn("cmake-hip", self.check.STEPS)

    def test_missing_toolkit_reports_not_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = self.check.Scratch(tmp, keep=True)
            ctx = self.check.Ctx(scratch, 1.0, 2)
            with mock.patch.object(self.check.shutil, "which", return_value=None):
                rcuda = self.check.STEP_FUNCS["cmake-cuda"](ctx)
                rhip = self.check.STEP_FUNCS["cmake-hip"](ctx)
            self.assertEqual(rcuda.status, "not run")
            self.assertIn("nvcc", rcuda.reason)
            self.assertEqual(rhip.status, "not run")
            self.assertIn("hipcc", rhip.reason)

    def test_gpu_step_filters_host_guard_without_gpu_and_runs_all_with_gpu(self):
        junit_xml = '<?xml version="1.0" encoding="UTF-8"?><testsuite tests="1"><testcase classname="c" name="t"/></testsuite>'

        def run_case(gpu_present):
            seen = []

            def fake_run_cmd(cmd, cwd, env, timeout, logfile, shell=False):
                seen.append(cmd)
                if "--output-junit" in cmd:
                    junit_path = cmd[cmd.index("--output-junit") + 1]
                    with open(junit_path, "w", encoding="utf-8") as f:
                        f.write(junit_xml)
                with open(logfile, "ab") as log:
                    log.write(b"-- strata tests: ON - cpu, cuda\n")
                return 0, 0.1

            with tempfile.TemporaryDirectory() as tmp:
                scratch = self.check.Scratch(tmp, keep=True)
                ctx = self.check.Ctx(scratch, 1.0, 4)
                step = self.check.step_cmake_gpu("cmake-cuda", "cuda-test", "nvcc", "CUDA", lambda: gpu_present)
                with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
                     mock.patch.object(self.check, "run_cmd", side_effect=fake_run_cmd):
                    res = step(ctx)
            return res, seen

        res_no_gpu, cmds_no_gpu = run_case(False)
        self.assertEqual(res_no_gpu.status, "passed")
        self.assertIn("-L", cmds_no_gpu[-1])
        self.assertIn("^host-guard$", cmds_no_gpu[-1])

        res_gpu, cmds_gpu = run_case(True)
        self.assertEqual(res_gpu.status, "passed")
        self.assertNotIn("-L", cmds_gpu[-1])


if __name__ == "__main__":
    unittest.main()
