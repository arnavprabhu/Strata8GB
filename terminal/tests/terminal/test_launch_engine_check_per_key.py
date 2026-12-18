"""#6278 (and #5940, #5819): `strata launch` took seconds per key on some PCs. Every screen asks which engine is installed on every paint
(the step list asks whether the Drafting step exists: Catalog.installed_backend -> engine_component.status), and status() read the engine's whole
entrypoint (171 MB on Windows CUDA) to check its SHA-256 each time: 120 ms per call here with the file in the cache, seconds on a slow disk or with a
virus checker, and several calls per key. The check is made once per file as it is on disk."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import engine_component as ec
from tests.terminal.test_engine_component import make_package, speak_about_pc
from tests.terminal.test_launch_tui import Base, make_ctx, press


class QuickCheckReadsTheEntrypointOnce(unittest.TestCase):
    def setUp(self):
        speak_about_pc(self)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.folder = make_package(self.root, backend="cuda")
        p = mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cuda"})
        p.start()
        self.addCleanup(p.stop)
        ec._HASHED_OK.clear() if hasattr(ec, "_HASHED_OK") else None

    def test_twenty_listings_read_the_entrypoint_once(self):
        real = ec._sha256
        with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
            for _ in range(20):
                self.assertTrue(ec.status(self.root)["usable"])
        self.assertEqual(sha.call_count, 1)

    def test_a_changed_entrypoint_is_read_again_and_refused(self):
        exe = self.folder / ec.read_manifest(self.folder).entrypoint
        self.assertTrue(ec.status(self.root)["usable"])
        data = exe.read_bytes()
        stat = exe.stat()
        exe.write_bytes(bytes([data[0] ^ 1]) + data[1:])             # the same size, other content
        os.utime(exe, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        self.assertFalse(ec.status(self.root)["usable"])

    def test_a_start_still_reads_every_file(self):
        real = ec._sha256
        with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
            for _ in range(3):
                ec.resolve(self.root, full=True)
        self.assertEqual(sha.call_count, 3 * 3)                      # entrypoint, runtime library and BUILD.json, each time


class WizardKeysDoNotReadTheEngine(Base):
    def test_twenty_down_keys_on_the_screens_read_the_entrypoint_at_most_once(self):
        root = Path(os.environ["STRATA_COMPONENTS_DIR"])
        make_package(root, backend="cuda")
        p = mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cuda"})
        p.start()
        self.addCleanup(p.stop)
        speak_about_pc(self)
        real = ec._sha256
        ctx = make_ctx()
        ctx.settings.family, ctx.settings.model = "qwen", "IQ3_XXS"

        async def case(app, pilot, ctx):
            with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
                for step in ("model", "context", "pictures", "parallel", "tuning", "advanced", "access"):
                    app.goto(step)
                    await pilot.pause(0.1)
                    await press(pilot, *(["down"] * 20), pause=0.0)
                self.assertLessEqual(sha.call_count, 1)
        self.run_app(case, ctx=ctx)

    def test_twenty_cursor_moves_across_screens_probe_and_scan_at_most_once(self):
        root = Path(os.environ["STRATA_COMPONENTS_DIR"])
        make_package(root, backend="cuda")
        p = mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cuda"})
        p.start()
        self.addCleanup(p.stop)
        speak_about_pc(self)
        real_scan = ec.scan
        real_detect = ec.detect_backend
        ctx = make_ctx()
        ctx.settings.family, ctx.settings.model = "qwen", "IQ3_XXS"

        async def case(app, pilot, ctx):
            scan_calls = 0
            detect_calls = 0
            first_screen = True
            for step in ("model", "context", "pictures", "parallel", "tuning", "advanced", "access"):
                app.goto(step)
                await pilot.pause(0.1)
                if first_screen:
                    ctx.catalog.invalidate_installed_backend()
                    first_screen = False
                with mock.patch.object(ec, "scan", side_effect=real_scan) as scan_m, \
                        mock.patch.object(ec, "detect_backend", side_effect=real_detect) as detect_m:
                    await press(pilot, *(["down"] * 20), pause=0.0)
                scan_calls += scan_m.call_count
                detect_calls += detect_m.call_count
            self.assertLessEqual(scan_calls, 1)
            self.assertLessEqual(detect_calls, 1)

            # LaunchApp.begin_setup() and back_to_start() explicitly invalidate the Catalog cache
            self.assertIsNotNone(ctx.catalog._installed_backend_cache)
            app.back_to_start()
            await pilot.pause(0.05)
            self.assertIsNone(ctx.catalog._installed_backend_cache)
            self.assertEqual(ctx.catalog.installed_backend(), "cuda")
            self.assertIsNotNone(ctx.catalog._installed_backend_cache)
            with mock.patch.object(ctx.catalog, "invalidate_installed_backend", wraps=ctx.catalog.invalidate_installed_backend) as inv:
                app.begin_setup()
                await pilot.pause(0.05)
                self.assertEqual(inv.call_count, 1)
        self.run_app(case, ctx=ctx)


class StatusDeduplicatesScanAndDetectBackend(unittest.TestCase):
    def setUp(self):
        speak_about_pc(self)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        make_package(self.root, backend="cuda")
        p = mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cuda"})
        p.start()
        self.addCleanup(p.stop)
        ec.clear_backend_cache()
        self.addCleanup(ec.clear_backend_cache)

    def test_status_calls_scan_and_detect_backend_once_with_installed_package(self):
        real_scan = ec.scan
        real_detect = ec.detect_backend
        with mock.patch.object(ec, "scan", side_effect=real_scan) as scan_m, \
                mock.patch.object(ec, "detect_backend", side_effect=real_detect) as detect_m:
            rep = ec.status(self.root)
        self.assertTrue(rep["usable"])
        self.assertEqual(rep["engine"]["backend"], "cuda")
        self.assertEqual(scan_m.call_count, 1)
        self.assertEqual(detect_m.call_count, 1)


class DetectBackendHardwareCache(unittest.TestCase):
    def setUp(self):
        ec.clear_backend_cache()
        self.addCleanup(ec.clear_backend_cache)

    def test_hardware_probe_cached_for_30s_while_env_and_saved_choice_stay_live(self):
        import subprocess
        clock = [100.0]
        calls = []

        def fake_run(command, **kw):
            calls.append(command[0])
            return subprocess.CompletedProcess(command, 0, stdout="NVIDIA GeForce RTX 4070\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            settings_env = {"STRATA_SETTINGS_FILE": str(Path(tmp) / "settings.json")}
            with mock.patch.object(ec.time, "monotonic", side_effect=lambda: clock[0]), \
                    mock.patch.object(ec, "host_platform", return_value="linux-x86_64"), \
                    mock.patch.object(ec.shutil, "which", lambda name: name), \
                    mock.patch.object(ec.subprocess, "run", fake_run), \
                    mock.patch.object(ec, "gpu_makes_present", return_value={"cuda", "sycl"}):
                self.assertEqual(ec.detect_backend(settings_env), ("cuda", "nvidia-smi"))
                self.assertEqual(ec.detect_backend(settings_env), ("cuda", "nvidia-smi"))
                self.assertEqual(len(calls), 1, "second hardware lookup within 30s reuses cached probe")

                # STRATA_ENGINE_BACKEND is always evaluated live
                self.assertEqual(ec.detect_backend({**settings_env, ec.ENV_BACKEND: "hip"}), ("hip", "environment"))
                self.assertEqual(len(calls), 1)

                # saved_backend() is always evaluated live and save_backend() clears the hardware probe cache
                ec.save_backend("intel", settings_env)
                self.assertEqual(ec.detect_backend(settings_env), ("sycl", "saved choice"))
                self.assertEqual(len(calls), 1)

                # clearing the saved choice triggers a fresh hardware probe because save_backend() cleared the cache
                ec.save_backend(None, settings_env)
                self.assertEqual(ec.detect_backend(settings_env), ("cuda", "nvidia-smi"))
                self.assertEqual(len(calls), 2)

                # advancing past the 30s TTL re-runs the hardware probe
                clock[0] += ec.BACKEND_CACHE_SECONDS + 1.0
                self.assertEqual(ec.detect_backend(settings_env), ("cuda", "nvidia-smi"))
                self.assertEqual(len(calls), 3)


class CatalogInstalledBackendCache(unittest.TestCase):
    def setUp(self):
        speak_about_pc(self)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        ec.clear_backend_cache()
        self.addCleanup(ec.clear_backend_cache)

    def _catalog(self):
        from strata_cli.launch.catalog import Catalog
        return Catalog(hardware={"ram_gb": 32.0, "gpus": [{"vendor": "nvidia", "name": "RTX 4070", "vram_gb": 8.0, "usable": True, "index": 0}],
                                 "disk_free_gb": 100.0, "os": "Linux"})

    def test_twenty_calls_scan_and_detect_once_and_skip_shape_engine(self):
        from strata_control import shape_engine
        make_package(self.root, backend="cuda")
        with mock.patch.dict(os.environ, {ec.ENV_DIR: str(self.root), ec.ENV_BACKEND: "cuda"}), \
                mock.patch.object(ec, "cuda_archs_present", return_value=["sm_89"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="580.65"):
            cat = self._catalog()
            real_scan = ec.scan
            real_detect = ec.detect_backend
            with mock.patch.object(ec, "scan", side_effect=real_scan) as scan_m, \
                    mock.patch.object(ec, "detect_backend", side_effect=real_detect) as detect_m, \
                    mock.patch.object(shape_engine, "status", side_effect=AssertionError("shape_engine.status must not run")):
                results = [cat.installed_backend() for _ in range(20)]
            self.assertEqual(results, ["cuda"] * 20)
            self.assertEqual(scan_m.call_count, 1)
            self.assertEqual(detect_m.call_count, 1)

    def test_disk_install_modify_remove_and_env_change_invalidate_immediately(self):
        import shutil
        cat = self._catalog()
        with mock.patch.dict(os.environ, {ec.ENV_DIR: str(self.root), ec.ENV_BACKEND: "cuda"}), \
                mock.patch.object(ec, "cuda_archs_present", return_value=["sm_89"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="580.65"):
            # initially nothing installed
            self.assertIsNone(cat.installed_backend())

            # installing an engine package on disk invalidates cache immediately
            folder = make_package(self.root, backend="cuda")
            self.assertEqual(cat.installed_backend(), "cuda")

            # changing STRATA_ENGINE_BACKEND invalidates immediately
            with mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cpu"}):
                self.assertIsNone(cat.installed_backend())
            self.assertEqual(cat.installed_backend(), "cuda")

            # modifying the engine entrypoint in place invalidates immediately (integrity check fails -> None)
            exe = folder / ec.read_manifest(folder).entrypoint
            data = exe.read_bytes()
            st = exe.stat()
            exe.write_bytes(bytes([data[0] ^ 1]) + data[1:])
            os.utime(exe, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
            self.assertIsNone(cat.installed_backend())

            # restoring the package and then removing it invalidates immediately
            shutil.rmtree(folder)
            folder = make_package(self.root, version="0.1.46", backend="cuda")
            self.assertEqual(cat.installed_backend(), "cuda")
            shutil.rmtree(folder)
            self.assertIsNone(cat.installed_backend())

            # explicit invalidation clears cache
            make_package(self.root, version="0.1.47", backend="cuda")
            self.assertEqual(cat.installed_backend(), "cuda")
            cat.invalidate_installed_backend()
            self.assertIsNone(cat._installed_backend_cache)
            self.assertEqual(cat.installed_backend(), "cuda")


class PresetListIsReadOncePerChange(Base):
    """The start screen and the Advanced step's default name list every saved preset on every key; 300 presets cost 60 ms per key."""

    def test_twenty_lists_parse_each_file_once_and_a_change_is_seen(self):
        from strata_cli.launch import settings as S, store
        for i in range(5):
            store.save(S.LaunchSettings(name=f"P{i}", family="qwen", model="IQ3_XXS", context=65536))
        real = S.LaunchSettings.from_dict
        with mock.patch.object(S.LaunchSettings, "from_dict", side_effect=real) as parse:
            for _ in range(20):
                names = sorted(p.name for p in store.list_presets())
            self.assertEqual(names, [f"P{i}" for i in range(5)])
            self.assertEqual(parse.call_count, 5)
            first = store.list_presets()
            first[0].name = "changed by a caller"                   # a caller's edit never reaches the next list
            self.assertNotIn("changed by a caller", [p.name for p in store.list_presets()])
            store.save(S.LaunchSettings(name="P9", family="qwen", model="IQ3_XXS", context=131072))
            self.assertIn("P9", [p.name for p in store.list_presets()])
            store.delete("P0")
            self.assertNotIn("P0", [p.name for p in store.list_presets()])


if __name__ == "__main__":
    unittest.main()
