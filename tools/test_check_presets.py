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

    def fake_gpu_run(self, devices_text=None, probe_rc=0):
        """A run_cmd stand-in: cmake succeeds (and leaves a strata-device in the build tree), ctest writes a passing
        junit file, strata-device prints devices_text.  Records every command."""
        seen = []

        def fake_run_cmd(cmd, cwd, env, timeout, logfile, shell=False):
            seen.append(list(cmd))
            out = b"-- strata tests: ON - cpu, cuda\n"
            if "--build" in cmd and devices_text is not None:
                build = cmd[cmd.index("--build") + 1]
                os.makedirs(build, exist_ok=True)
                open(os.path.join(build, "strata-device" + (".exe" if self.check.WIN else "")), "w").close()
            if "--output-junit" in cmd:
                with open(cmd[cmd.index("--output-junit") + 1], "w", encoding="utf-8") as f:
                    f.write(JUNIT_XML)
            if os.path.basename(cmd[0]).startswith("strata-device"):
                out = (devices_text or "").encode()
                rc = probe_rc
            else:
                rc = 0
            with open(logfile, "ab") as log:
                log.write(out)
            return rc, 0.1
        return seen, fake_run_cmd

    def run_gpu_step(self, device_tests, devices_text=None, probe_rc=0, env=None, step="cmake-cuda"):
        seen, fake = self.fake_gpu_run(devices_text, probe_rc)
        with mock.patch.object(self.check.shutil, "which", side_effect=lambda tool, **kw: "/usr/bin/" + tool), \
             mock.patch.object(self.check, "run_cmd", side_effect=fake), \
             mock.patch.dict(os.environ, env or {}):
            res = self.check.STEP_FUNCS[step](self.ctx(device_tests))
        return res, seen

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
