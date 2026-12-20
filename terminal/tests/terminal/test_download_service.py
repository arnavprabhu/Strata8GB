"""strata_control/download_service.py: the queue, per-file progress, speed and time left, the Verifying phase, pause, resume, cancel.

The downloader child is replaced by a small script that behaves like setup.py's (jsonl progress events, a `.part` file while it works, a "Verifying <name>"
phase); the service itself, its state files and its worker loop are the real ones. No network, no model, no GPU.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import download_service as svc, provenance      # noqa: E402

FAKE = r'''
import json, sys, time, os
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text())
steps = int(os.environ.get("FAKE_STEPS", "10")); nap = float(os.environ.get("FAKE_NAP", "0.12")); fail_on = os.environ.get("FAKE_FAIL", "")
def ev(**k): print(json.dumps({"schema_version": 1, **k}), flush=True)
for f in spec["files"]:
    to = Path(f["to"]); total = int(f["bytes"])
    if f.get("skip") or (to.is_file() and to.stat().st_size == total):
        ev(event="file", name=f["name"], state="done"); continue
    ev(event="file", name=f["name"], state="downloading")
    part = Path(str(to) + ".part"); part.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.is_file() else 0
    for i in range(1, steps + 1):
        n = total * i // steps
        if n <= have: continue
        part.write_bytes(b"x" * n); have = n
        ev(event="progress", label=f["name"], done_bytes=n, total_bytes=total)
        time.sleep(nap)
    if fail_on and fail_on in f["name"]:
        ev(event="error", message="disk full"); sys.exit(1)
    for i in range(1, 4):
        ev(event="progress", label="Verifying " + f["name"], done_bytes=total * i // 3, total_bytes=total); time.sleep(nap)
    os.replace(part, to)
    ev(event="file", name=f["name"], state="done")
'''


def wait_for(predicate, timeout=20.0, step=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("timed out")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "my files"
        self.dest.mkdir()
        state = self.root / "state"
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state), "FAKE_NAP": "0.12", "FAKE_STEPS": "10"})
        env.start()
        self.addCleanup(env.stop)
        noworker = mock.patch.object(svc, "ensure_worker", lambda owner_pid=None: False)      # the tests run the worker themselves
        noworker.start()
        self.addCleanup(noworker.stop)
        self.fake = self.root / "fake_child.py"
        self.fake.write_text(FAKE, encoding="utf-8")
        self.child = lambda item, spec: [sys.executable, str(self.fake), str(spec)]
        self.threads = []

    def files(self, *sizes):
        return [{"name": f"part-{i}.gguf", "to": str(self.dest / f"part-{i}.gguf"), "bytes": n, "sha256": "ab" * 32, "key": f"x|y|shard{i}|part-{i}.gguf"} for i, n in enumerate(sizes, 1)]

    def worker(self, **kw):
        t = threading.Thread(target=lambda: svc.worker_main(None, child=self.child, idle_exit=0.6, **kw), daemon=True)
        t.start()
        self.threads.append(t)
        return t

    def tearDown(self):
        for item in svc._load()["items"]:
            if item.get("child"):
                svc.kill_tree(item["child"]["pid"], item["child"]["token"])
        for t in self.threads:
            t.join(timeout=10)


class Flow(Base):
    def test_one_item_runs_to_done_with_progress_speed_verify_and_the_ledger(self):
        item = svc.add("Qwen4 UD-Q4_K_XL", self.files(3_000_000, 1_000_000), start=False)
        self.assertEqual(item["state"], "queued")
        self.worker()
        seen = {"phases": set(), "speed": 0, "verify": [], "files": set(), "eta": False}

        def poll():
            cur = svc.list_items()["items"][0]
            seen["phases"].add(cur["phase"])
            seen["speed"] = max(seen["speed"], cur["speed_bps"])
            seen["eta"] = seen["eta"] or cur["eta_s"] is not None
            if cur.get("verify_percent") is not None:
                seen["verify"].append(cur["verify_percent"])
            seen["files"].update(f["state"] for f in cur["files"])
            return cur if cur["state"] == "done" else None
        done = wait_for(poll)
        self.assertEqual(done["percent"], 100)
        self.assertEqual(done["done_bytes"], done["total_bytes"], 4_000_000)
        self.assertIn("downloading", seen["phases"])
        self.assertIn("verifying", seen["phases"])                          # "Verifying… N%" is its own phase
        self.assertTrue(seen["verify"] and max(seen["verify"]) > 0)
        self.assertGreater(seen["speed"], 0)
        self.assertTrue({"downloading", "verifying", "done"} <= seen["files"])
        for f in done["files"]:
            self.assertEqual(Path(f["to"]).stat().st_size, f["bytes"])
            self.assertTrue(provenance.is_downloaded(f["to"]), f["to"])      # Delete version may take these
            self.assertFalse(Path(f["to"] + ".part").exists())
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), ["part-1.gguf", "part-2.gguf"])     # nothing else was written in the folder

    def test_two_items_run_one_after_the_other(self):
        a = svc.add("first", self.files(500_000), start=False)
        b = svc.add("second", [{**f, "name": "b.gguf", "to": str(self.dest / "b.gguf")} for f in self.files(500_000)], start=False)
        self.worker()
        wait_for(lambda: all(i["state"] == "done" for i in svc.list_items()["items"]))
        items = {i["id"]: i for i in svc.list_items()["items"]}
        self.assertLessEqual(items[a["id"]]["ended"], items[b["id"]]["started"] + 0.5)

    def test_pause_keeps_the_pieces_and_resume_continues(self):
        item = svc.add("big", self.files(2_000_000, 2_000_000), start=False)
        t = self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["done_bytes"] > 500_000)
        svc.pause(item["id"])
        paused = wait_for(lambda: svc.list_items()["items"][0]["state"] == "paused" and svc.list_items()["items"][0])
        self.assertEqual(paused["speed_bps"], 0)
        self.assertGreater(paused["done_bytes"], 0)
        part = Path(paused["files"][0]["to"] + ".part")
        kept = part.stat().st_size if part.exists() else Path(paused["files"][0]["to"]).stat().st_size
        self.assertGreater(kept, 0)                                         # what came in stays on the disk
        t.join(timeout=10)
        svc.resume(item["id"])
        self.worker()
        done = wait_for(lambda: svc.list_items()["items"][0]["state"] == "done" and svc.list_items()["items"][0])
        self.assertEqual(done["percent"], 100)
        self.assertTrue(all(Path(f["to"]).is_file() for f in done["files"]))

    def test_cancel_with_discard_removes_only_the_half_files(self):
        item = svc.add("cancel me", self.files(2_000_000, 500_000), start=False)
        self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["done_bytes"] > 300_000)
        svc.cancel(item["id"], discard=True)
        gone = wait_for(lambda: svc.list_items()["items"][0]["state"] == "cancelled" and svc.list_items()["items"][0])
        wait_for(lambda: not any(p.name.endswith(".part") for p in self.dest.iterdir()))
        self.assertEqual(gone["state"], "cancelled")
        self.assertFalse(any(Path(f["to"]).exists() for f in gone["files"] if f["state"] != "done"))

    def test_a_failed_download_says_why_and_can_be_resumed(self):
        os.environ["FAKE_FAIL"] = "part-1"
        self.addCleanup(os.environ.pop, "FAKE_FAIL", None)
        item = svc.add("fails", self.files(300_000), start=False)
        self.worker()
        failed = wait_for(lambda: svc.list_items()["items"][0]["state"] == "failed" and svc.list_items()["items"][0])
        self.assertEqual(failed["error"], "disk full")
        os.environ.pop("FAKE_FAIL")
        svc.resume(item["id"])
        self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["state"] == "done")

    def test_an_item_the_worker_died_on_is_shown_paused_not_running(self):
        item = svc.add("orphan", self.files(300_000), start=False)
        svc._mutate(item["id"], lambda i: i.update(state="running"))
        shown = svc.list_items()["items"][0]
        self.assertEqual(shown["state"], "paused")
        self.assertIn("Resume", shown["error"])

    def test_clear_removes_finished_items_only(self):
        svc.add("done soon", self.files(200_000), start=False)
        self.worker()
        wait_for(lambda: svc.list_items()["items"][0]["state"] == "done")
        svc.add("later", [{**self.files(10)[0], "name": "later.gguf", "to": str(self.dest / "later.gguf")}], start=False)
        self.assertEqual(svc.clear(), 1)
        self.assertEqual([i["title"] for i in svc.list_items()["items"]], ["later"])
        self.assertTrue((self.dest / "part-1.gguf").is_file())              # a file is never touched by clear


class FromScan(Base):
    def test_the_items_files_are_what_the_scan_says_is_missing_and_where(self):
        scan = {"builds": [{"title": "Qwen4-35B-A3B UD-Q4_K_XL", "family": "qwen4-35b-a3b", "model": "UD-Q4_K_XL",
                            "missing": [{"name": "mmproj-BF16.gguf", "bytes": 900, "sha256": "cd" * 32, "role": "mmproj", "to": str(self.dest / "mmproj-BF16.gguf"), "key": "k"}],
                            "optional_missing": [{"name": "Loop.safetensors", "bytes": 10, "role": "loop", "to": str(self.dest / "Loop.safetensors"), "key": "l"}]}]}
        item = svc.add_from_scan(scan, 0, start=False)
        self.assertEqual([f["name"] for f in item["files"]], ["mmproj-BF16.gguf"])
        self.assertEqual(item["files"][0]["to"], str(self.dest / "mmproj-BF16.gguf"))
        both = svc.add_from_scan(scan, 0, include_optional=True, start=False)
        self.assertEqual(len(both["files"]), 2)
        with self.assertRaises(ValueError):
            svc.add_from_scan({"builds": [{"title": "x", "missing": []}]}, 0, start=False)


class Cli(Base):
    def test_list_json(self):
        import io
        from contextlib import redirect_stdout
        from strata_cli import cli
        svc.add("listed", self.files(100), start=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main(["downloads", "list", "--output", "json"]), 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"][0]["title"], "listed")
        self.assertEqual(data["active"], 1)


class RealChild(Base):
    """strata_control/download_files.py with setup.py's real downloader (a file:// source), run as the service runs it."""

    def test_the_real_downloader_writes_the_file_and_nothing_beside_it_and_says_so(self):
        import hashlib
        import subprocess
        payload = b"model bytes " * 5000
        src = self.root / "source.gguf"
        src.write_bytes(payload)
        spec = {"files": [{"name": "mine.gguf", "to": str(self.dest / "mine.gguf"), "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                           "key": "x|y|shard1|mine.gguf", "role": "shard1"}]}
        spec_file = self.root / "spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        runner = self.root / "runner.py"
        runner.write_text(
            "import sys\nsys.path.insert(0, sys.argv[1])\n"
            "from strata_control import download_files\n"
            f"download_files.urls_for = lambda setup, spec, f: [{str(src)!r}]\n"
            "sys.exit(download_files.main(sys.argv[2]))\n", encoding="utf-8")
        done = subprocess.run([sys.executable, "-I", "-B", str(runner), str(ROOT), str(spec_file)], capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, STRATA_HOME=str(self.root / "home")))
        events = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        self.assertEqual((self.dest / "mine.gguf").read_bytes(), payload)
        self.assertEqual([(e["name"], e["state"]) for e in events if e.get("event") == "file"], [("mine.gguf", "downloading"), ("mine.gguf", "done")])
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), ["mine.gguf"])        # no .done mark, no .part beside the file

    def test_the_real_downloader_accepts_alt_sha256(self):
        import hashlib
        import subprocess
        payload = b"earlier unsloth bytes " * 500
        src = self.root / "source_old.gguf"
        src.write_bytes(payload)
        primary_sha = hashlib.sha256(b"new" + payload[3:]).hexdigest()
        alt_sha = hashlib.sha256(payload).hexdigest()
        spec = {"files": [{"name": "mine.gguf", "to": str(self.dest / "mine.gguf"), "bytes": len(payload),
                           "sha256": primary_sha, "alt_sha256": [alt_sha],
                           "key": "x|y|shard1|mine.gguf", "role": "shard1"}]}
        spec_file = self.root / "spec_alt.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        runner = self.root / "runner_alt.py"
        runner.write_text(
            "import sys\nsys.path.insert(0, sys.argv[1])\n"
            "from strata_control import download_files\n"
            f"download_files.urls_for = lambda setup, spec, f: [{str(src)!r}]\n"
            "sys.exit(download_files.main(sys.argv[2]))\n", encoding="utf-8")
        done = subprocess.run([sys.executable, "-I", "-B", str(runner), str(ROOT), str(spec_file)], capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, STRATA_HOME=str(self.root / "home")))
        self.assertEqual(done.returncode, 0, done.stderr[-800:])
        self.assertEqual((self.dest / "mine.gguf").read_bytes(), payload)

    def test_a_file_with_no_source_is_said_not_guessed(self):
        import subprocess
        spec = {"files": [{"name": "nowhere.gguf", "to": str(self.dest / "nowhere.gguf"), "bytes": 5, "key": "nobody|m|model|nowhere.gguf"}]}
        spec_file = self.root / "spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        code = "import sys; sys.path.insert(0, sys.argv[1]); from strata_control import download_files as d; sys.exit(d.main(sys.argv[2]))"
        done = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT), str(spec_file)], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 2)
        self.assertIn("No download source", done.stdout)


class Speed(unittest.TestCase):
    def test_the_speed_shows_early_and_the_time_left_waits_for_enough_samples(self):
        sp = svc._Speed()
        sp.add(0, now=0.0)
        self.assertEqual(sp.add(1_000_000, now=1.0), 1_000_000)          # a speed after one second
        self.assertLess(sp.span(), svc.ETA_AFTER_S)                      # but not yet a time left: a slow start reads like 26 hours
        for t in range(2, 10):
            sp.add(t * 1_000_000, now=float(t))
        self.assertGreaterEqual(sp.span(), svc.ETA_AFTER_S)
        self.assertEqual(svc._Speed().span(), 0.0)


class Events(unittest.TestCase):
    def item(self):
        return {"files": [{"name": "a.gguf", "state": "queued", "done_bytes": 0, "total_bytes": 100, "bytes": 100, "verify_done": 0}], "current": None}

    def test_the_downloaders_events_fold_into_the_item(self):
        item = self.item()
        svc._apply_event(item, {"event": "progress", "label": "a.gguf", "done_bytes": 40, "total_bytes": 100})
        self.assertEqual((item["files"][0]["state"], item["files"][0]["done_bytes"]), ("downloading", 40))
        svc._apply_event(item, {"event": "progress", "label": "Verifying a.gguf", "done_bytes": 50, "total_bytes": 100})
        self.assertEqual((item["files"][0]["state"], item["files"][0]["verify_done"]), ("verifying", 50))
        svc._apply_event(item, {"event": "file", "name": "a.gguf", "state": "done"})
        self.assertEqual(item["files"][0]["state"], "done")
        svc._summarize({**item, "state": "running"})
        self.assertFalse(svc._apply_event(item, {"event": "progress", "label": "something else", "done_bytes": 1, "total_bytes": 2}))


class FlushAndLocking(Base):
    def test_idle_download_skips_wait_loop_writes_and_active_download_respects_tick(self):
        from strata_control import atomic

        idle_script = self.root / "idle_child.py"
        idle_script.write_text("import time\ntime.sleep(2.0)\n", encoding="utf-8")
        idle_item = svc.add("idle", self.files(1_000_000), start=False)

        save_calls = []
        replace_calls = []
        orig_save = svc._save
        orig_replace = atomic.replace

        def count_save(data):
            save_calls.append(time.monotonic())
            return orig_save(data)

        def count_replace(*args, **kwargs):
            replace_calls.append(time.monotonic())
            return orig_replace(*args, **kwargs)

        with mock.patch.object(svc, "_save", side_effect=count_save), mock.patch.object(atomic, "replace", side_effect=count_replace):
            svc.run_item(idle_item["id"], child=lambda item, spec: [sys.executable, str(idle_script)], tick=0.4)

        # 3 lifecycle saves outside the wait loop: running, child pid, final teardown
        self.assertEqual(len(save_calls) - 3, 0, f"expected 0 idle wait-loop _save calls, got {len(save_calls) - 3}")
        self.assertEqual(len(replace_calls) - 3, 0, f"expected 0 idle wait-loop atomic.replace calls, got {len(replace_calls) - 3}")

        active_script = self.root / "active_child.py"
        active_script.write_text(
            "import json, time\n"
            "end = time.monotonic() + 2.0\n"
            "done = 0\n"
            "while time.monotonic() < end:\n"
            "    done += 10_000\n"
            "    print(json.dumps({'schema_version': 1, 'event': 'progress', 'label': 'part-1.gguf', 'done_bytes': done, 'total_bytes': 1_000_000}), flush=True)\n"
            "    time.sleep(0.05)\n",
            encoding="utf-8",
        )
        active_item = svc.add("active", self.files(1_000_000), start=False)
        save_calls.clear()
        replace_calls.clear()

        with mock.patch.object(svc, "_save", side_effect=count_save), mock.patch.object(atomic, "replace", side_effect=count_replace):
            svc.run_item(active_item["id"], child=lambda item, spec: [sys.executable, str(active_script)], tick=0.4)

        wait_saves = len(save_calls) - 3
        wait_replaces = len(replace_calls) - 3
        self.assertGreaterEqual(wait_saves, 1)
        self.assertLessEqual(wait_saves, 5, f"expected at most 5 active wait-loop _save calls, got {wait_saves}")
        self.assertLessEqual(wait_replaces, 5, f"expected at most 5 active wait-loop atomic.replace calls, got {wait_replaces}")

    def test_concurrent_pump_mutations_and_flush_snapshots_stay_consistent(self):
        burst_script = self.root / "burst_child.py"
        burst_script.write_text(
            "import json, time\n"
            "for name in ('part-1.gguf', 'part-2.gguf'):\n"
            "    print(json.dumps({'schema_version': 1, 'event': 'file', 'name': name, 'state': 'downloading'}), flush=True)\n"
            "    for i in range(1, 201):\n"
            "        print(json.dumps({'schema_version': 1, 'event': 'progress', 'label': name, 'done_bytes': i * 5000, 'total_bytes': 1_000_000}), flush=True)\n"
            "        if i % 20 == 0:\n"
            "            time.sleep(0.005)\n"
            "    print(json.dumps({'schema_version': 1, 'event': 'file', 'name': name, 'state': 'done'}), flush=True)\n",
            encoding="utf-8",
        )
        item = svc.add("burst", self.files(1_000_000, 1_000_000), start=False)
        errors = []
        last_done = 0
        orig_save = svc._save

        def checking_save(data):
            nonlocal last_done
            try:
                cur = svc._find(data, item["id"])
                if cur is not None:
                    self.assertEqual(len(cur["files"]), 2)
                    for f in cur["files"]:
                        self.assertIsInstance(f["done_bytes"], int)
                        self.assertIsInstance(f["total_bytes"], int)
                        self.assertGreaterEqual(f["done_bytes"], 0)
                        self.assertLessEqual(f["done_bytes"], f["total_bytes"])
                    self.assertGreaterEqual(cur["done_bytes"], last_done)
                    last_done = cur["done_bytes"]
            except Exception as exc:                      # noqa: BLE001
                errors.append(exc)
            return orig_save(data)

        with mock.patch.object(svc, "_save", side_effect=checking_save):
            final = svc.run_item(item["id"], child=lambda it, spec: [sys.executable, str(burst_script)], tick=0.01)

        self.assertEqual(errors, [])
        self.assertEqual(final, "done")
        saved = svc._find(svc._load(), item["id"])
        self.assertEqual(saved["percent"], 100)
        self.assertEqual(saved["done_bytes"], 2_000_000)

    def test_pause_and_cancel_stop_idle_download_within_one_second(self):
        idle_script = self.root / "sleep_child.py"
        idle_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

        for action, expected in (("pause", "paused"), ("cancel", "cancelled")):
            item = svc.add(f"idle-{action}", self.files(1_000_000), start=False)
            result = {}

            def run_target(item_id=item["id"], out=result):
                out["state"] = svc.run_item(item_id, child=lambda it, spec: [sys.executable, str(idle_script)], tick=0.4)

            t = threading.Thread(target=run_target, daemon=True)
            t.start()
            self.threads.append(t)
            wait_for(lambda item_id=item["id"]: (svc._find(svc._load(), item_id) or {}).get("child") is not None)

            with mock.patch.object(svc, "_kill_child_of", lambda _id: None):
                t0 = time.monotonic()
                getattr(svc, action)(item["id"])
                t.join(timeout=2.0)
                elapsed = time.monotonic() - t0

            self.assertFalse(t.is_alive(), f"run_item did not stop after {action}")
            self.assertLess(elapsed, 1.0, f"{action} took {elapsed:.3f}s on idle download")
            self.assertEqual(result.get("state"), expected)

    def test_list_items_is_lock_free_with_live_worker_and_recovers_orphans_under_lock(self):
        item = svc.add("running-item", self.files(500_000), start=False)
        svc._mutate(item["id"], lambda i: i.update(state="running"))
        svc._worker_file().write_text(
            json.dumps({"pid": os.getpid(), "token": svc._token(os.getpid()), "started": time.time(), "owner_pid": None}),
            encoding="utf-8",
        )

        lock_calls = 0
        orig_locked = svc._locked

        def counting_locked(*args, **kwargs):
            nonlocal lock_calls
            lock_calls += 1
            return orig_locked(*args, **kwargs)

        with mock.patch.object(svc, "_locked", side_effect=counting_locked):
            for _ in range(5):
                listing = svc.list_items()
                self.assertTrue(listing["worker"])
                self.assertEqual(listing["items"][0]["state"], "running")
            self.assertEqual(lock_calls, 0)

            svc._worker_file().unlink()
            recovered = svc.list_items()
            self.assertFalse(recovered["worker"])
            self.assertEqual(recovered["items"][0]["state"], "paused")
            self.assertIn("Resume", recovered["items"][0]["error"])
            self.assertEqual(lock_calls, 1)

            # Subsequent polls with no orphaned running/verifying items stay lock-free
            after = svc.list_items()
            self.assertEqual(after["items"][0]["state"], "paused")
            self.assertEqual(lock_calls, 1)


if __name__ == "__main__":
    unittest.main()
