"""The monitor's Overview (view 1): numbers from /metrics, the drawing, glyph fallbacks, and the monitor showing it."""

from __future__ import annotations

import asyncio
import io
import time
import unittest

from rich.console import Console

from strata_cli import overview
from strata_cli.monitor import MonitorApp

GIB = 2 ** 30


def metrics(state="reading", **over):
    now = time.time()
    hist = lambda base, amp: [base + amp * ((i * 7) % 5) / 4 for i in range(60)]     # noqa: E731
    m = {"time": now,
         "engine": {"model": "IQ3_S", "max_context": 131072, "expert_slots": 1644, "experts": 5120, "expert_cache_mib": 3280},
         "live": {"state": state, "queued": 0, "prompt_read": 35610 if state == "reading" else None, "prompt_total": 36742 if state == "reading" else None,
                  "prompt_tokens": 36742, "generated": 120 if state == "generating" else 0, "max_tokens": 4096,
                  "tok_s": 50.4 if state == "generating" else None, "prefill_tok_s_mean": 820.0},
         "hardware": {"gpu_util": 88, "gpu_mem_used": 11.2 * GIB, "gpu_mem_total": 12 * GIB, "gpu_temp": 54, "gpu_power": 114, "gpu_power_limit": 250,
                      "gpu_pcie_rx_mb": 18237, "gpu_pcie_gen": 4, "gpu_pcie_width": 16, "cpu": 14, "ram_used": 58.5 * GIB, "ram_total": 63 * GIB,
                      "disk_read_mb": 0.1, "disk_write_mb": 0.0},
         "hardware_static": {"gpu_name": "RTX 5070", "gpu_count": 1, "cores": 6, "threads": 12},
         "history": {"tok_s": hist(40, 10), "gpu_util": hist(80, 10), "gpu_mem_used": [11.2 * GIB] * 60, "gpu_temp": [54] * 60,
                     "gpu_power": hist(110, 10), "gpu_pcie_rx_mb": hist(10000, 9000), "cpu": hist(10, 8), "disk_read_mb": hist(0, 3)},
         "requests": [{"id": "a", "time": now - 5, "duration_s": 429.8, "finish_reason": "stop", "prompt_tokens": 17183, "reused": 0,
                       "output_tokens": 19511, "decode_ms": 386000},
                      {"id": "b", "time": now - 9, "duration_s": 4.0, "finish_reason": "stop", "prompt_tokens": 626, "reused": 0,
                       "output_tokens": 11, "decode_ms": 410}],
          "totals": {"requests": 12, "prompt_tokens": 90000, "reused": 5000, "output_tokens": 40000,
                     "prompt_ms": 120000.0, "decode_ms": 1000000.0}}
    m.update(over)
    return m


def draw(model, width=110, height=30, **kw) -> str:
    c = Console(width=width + 2, record=True, file=io.StringIO(), force_terminal=False, legacy_windows=False)
    c.print(overview.render(model, width=width, height=height, connection="http://127.0.0.1:8080", **kw))
    return c.export_text()


class AsciiLook(unittest.TestCase):
    """The ASCII look is pure ASCII: written to a stdout that cannot encode U+00B7 (cp852, cp874, cp932, ascii) it must not raise UnicodeEncodeError."""

    def test_the_ascii_look_has_no_middle_dot(self):
        for state in ("idle", "reading", "generating"):
            text = draw(overview.build(metrics(state)), glyphs="ascii")
            self.assertNotIn("·", text, state)      # (the box lines are rich's: it swaps them for + - | on a stream that cannot encode them)
        self.assertIn("·", draw(overview.build(metrics("reading")), glyphs="unicode"), "the Unicode look keeps it")

    def test_it_writes_to_strict_streams_of_the_legacy_code_pages(self):
        from rich.console import Console as C
        for enc in ("cp437", "cp852", "cp874", "cp932", "ascii"):
            raw = io.BytesIO()
            f = io.TextIOWrapper(raw, encoding=enc, errors="strict")
            c = C(file=f, width=112, force_terminal=False, legacy_windows=False)
            for state in ("idle", "reading", "generating"):
                c.print(overview.render(overview.build(metrics(state)), width=110, height=30, connection="http://127.0.0.1:8080", glyphs="ascii"))
            f.flush()
            self.assertGreater(len(raw.getvalue()), 1000, enc)


class Build(unittest.TestCase):
    def test_reading_state_and_progress(self):
        m = overview.build(metrics("reading"))
        self.assertEqual(m["state"], "Reading")
        self.assertEqual(m["progress"], (35610.0, 36742.0))
        self.assertEqual(m["context"], (36742.0, 131072.0))
        self.assertEqual(m["speed"][:2], (820.0, "reading the prompt"))

    def test_generating_uses_the_live_rate_and_prompt_plus_generated_for_context(self):
        m = overview.build(metrics("generating"))
        self.assertEqual(m["state"], "Generating")
        self.assertEqual(m["speed"][:2], (50.4, "now"))
        self.assertEqual(m["context"][0], 36742 + 120)
        self.assertEqual(m["progress"], (120.0, 4096.0))

    def test_idle_shows_the_run_average(self):
        m = overview.build(metrics("idle"))
        self.assertEqual(m["state"], "Idle")
        self.assertEqual(m["speed"][1], "average of the run")
        self.assertAlmostEqual(m["speed"][0], 40.0, places=1)               # totals: 40000 tokens in 1000 s, not the last request's 50.5
        self.assertEqual(m["context"][0], 17183 + 19511)
        self.assertEqual(m["progress"], (None, None))

    def test_the_run_average_is_token_weighted_and_never_invented(self):
        """Community patch (keinebenutzer/STRATA-average-patch, MIT): the idle tile is every token over the run's decode time, from the server's totals."""
        self.assertEqual(overview.run_average_speed({"totals": {"output_tokens": 40000, "decode_ms": 1000000.0}}), 40.0)
        # a long request and a short one: the long one counts for what it is (a plain mean of the two would be 30.3)
        self.assertEqual(overview.run_average_speed({"totals": {"output_tokens": 19522, "decode_ms": 386410.0}}), 50.5)
        for totals in (None, {}, {"output_tokens": 0, "decode_ms": 100.0}, {"output_tokens": 1, "decode_ms": 100.0}, {"output_tokens": 500, "decode_ms": 0},
                       {"output_tokens": 500}, {"decode_ms": 500.0}, {"output_tokens": True, "decode_ms": 5.0}, {"output_tokens": "9", "decode_ms": 3.0},
                       {"output_tokens": float("nan"), "decode_ms": 3.0}):
            self.assertIsNone(overview.run_average_speed({"totals": totals}), totals)
        self.assertIsNone(overview.run_average_speed({}))

    def test_without_totals_idle_falls_back_to_the_last_request(self):
        m = metrics("idle")
        del m["totals"]
        built = overview.build(m)
        self.assertEqual(built["speed"][1], "last request")
        self.assertAlmostEqual(built["speed"][0], 50.5, places=1)
        m = metrics("idle", totals={"requests": 0, "output_tokens": 0, "decode_ms": 0.0})
        self.assertEqual(overview.build(m)["speed"][1], "last request", "an empty run is not an average of zero")

    def test_live_values_stay_live(self):
        """Only the idle value is an average: generating and reading are what they were."""
        self.assertEqual(overview.build(metrics("generating"))["speed"][:2], (50.4, "now"))
        self.assertEqual(overview.build(metrics("reading"))["speed"][:2], (820.0, "reading the prompt"))
        self.assertIn("average of the run", draw(overview.build(metrics("idle"))))

    def test_queued_and_error(self):
        self.assertEqual(overview.build(metrics("idle", live={"state": "idle", "queued": 3}))["state"], "Queued")
        self.assertEqual(overview.build(metrics("idle", engine={"model": "x", "error": "boom"}))["state"], "Error")

    def test_hardware_in_gb(self):
        m = overview.build(metrics())
        self.assertAlmostEqual(m["gpu"]["vram_used"], 11.2)
        self.assertEqual(m["gpu"]["vram_total"], 12.0)
        self.assertAlmostEqual(m["ram"][0], 58.5)
        self.assertEqual(m["experts"], {"slots": 1644.0, "total": 5120.0, "gb": 3280 / 1024.0})

    def test_missing_numbers_stay_missing(self):
        m = overview.build({"live": {"state": "idle"}, "engine": {}, "hardware": {}, "requests": []})
        self.assertIsNone(m["gpu"]["util"])
        self.assertIsNone(m["speed"][0])
        text = draw(m)
        self.assertIn("-- tok/s", text)
        self.assertIn("No requests yet", text)
        self.assertNotIn("0 %", text.replace("-- %", ""))                    # no invented zero

    def test_a_server_without_metrics_gives_none(self):
        self.assertIsNone(overview.build(None))
        self.assertIsNone(overview.build({"engine": {}}))


class Draw(unittest.TestCase):
    def test_the_approved_layout(self):
        text = draw(overview.build(metrics("reading")), connect=True)
        for part in ("STRATA  Overview", "IQ3_S 128K", "Reading prompt · 97%", "[LIVE]", "[1 Overview]", "7 Connect",
                     "Model state", "[Reading]", "35,610 / 36,742 tokens · 97%",
                     "Speed", "GPU load", "VRAM", "GPU temp", "Power", "PCIe", "CPU", "Disk read",
                     "88 %", "RTX 5070", "11.2 / 12 GB", "1,644 experts cached", "54 °C", "114 W", "of 250 W limit", "Gen4 x16",
                     "to GPU 18,237 MB/s", "6 cores · 12 threads", "0.1 MB/s", "write 0.0 MB/s",
                     "Context fill", "36K / 128K", "Experts in VRAM", "1,644 · 3.2 GB", "System RAM", "58.5 / 63 GB",
                     "Recent requests", "TIME", "STATUS", "PROMPT", "REUSED", "OUTPUT", "TOK/S", "DURATION", "17,183", "19,511", "429.8 s",
                     "1-7 views", "b open in browser", "q quit"):
            self.assertIn(part, text, part)

    def test_without_connect_the_hint_says_six_views(self):
        text = draw(overview.build(metrics()), connect=False)
        self.assertIn("1-6 views", text)
        self.assertNotIn("7 Connect", text)

    def test_ascii_mode_has_no_glyphs_the_classic_windows_console_font_lacks(self):
        text = draw(overview.build(metrics()), glyphs="ascii", color=False)
        for bad in "▁▂▃▄▅▆▇█░╭╮╰╯✓●":
            self.assertNotIn(bad, text, bad)
        self.assertIn("#", text)
        self.assertIn("54 C", text)

    def test_fits_the_width_it_is_given(self):
        for w in (80, 100, 120):
            text = draw(overview.build(metrics()), width=w - 2)
            self.assertTrue(all(len(line) <= w for line in text.splitlines()), w)

    def test_spark(self):
        self.assertEqual(len(overview.spark([1, 2, 3], 8, "unicode")), 8)
        self.assertEqual(overview.spark([None, None], 4, "unicode"), "    ")
        self.assertEqual(overview.spark([0, 100], 2, "unicode", lo=0, hi=100), "▁█")
        self.assertEqual(overview.spark([0, 100], 2, "ascii", lo=0, hi=100), ".@")


class Source:
    root = "http://127.0.0.1:8095"

    def __init__(self, raw):
        self.raw = raw
        self.base_url = self.root

    def get(self, path):
        if path == "/metrics":
            return self.raw
        raise AssertionError(path)

    def snapshot(self):
        return {"source": "fixture", "sampled_at": time.time(), "schema_version": 1, "instance": {"id": "x"},
                "model": {"id": "IQ3_S", "loaded": True}, "work": {}, "rates": {}, "devices": [], "recent": [], "totals": {},
                "topology": {}, "quality": {}}


class InTheMonitor(unittest.TestCase):
    def test_view_one_is_the_new_overview_and_the_others_stay(self):
        async def go():
            app = MonitorApp(Source(metrics("generating")), None, interval=30)
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause(0.5)
                shown = "\n".join(s.text for s in app.screen._compositor.render_strips())
                self.assertIn("Model state", shown)
                self.assertIn("Generating", shown)
                await pilot.press("2")
                await pilot.pause(0.2)
                shown = "\n".join(s.text for s in app.screen._compositor.render_strips())
                self.assertNotIn("Model state", shown)
                self.assertIn("Serving", shown)
        asyncio.run(go())

    def test_an_older_server_without_metrics_keeps_the_earlier_overview(self):
        class Old(Source):
            def get(self, path):
                from strata_cli.client import ClientError
                raise ClientError("not found", http_status=404)

        async def go():
            app = MonitorApp(Old(None), None, interval=30)
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause(0.5)
                shown = "\n".join(s.text for s in app.screen._compositor.render_strips())
                self.assertNotIn("Model state", shown)
                self.assertIn("MONITOR", shown)
        asyncio.run(go())


class EmbeddedOverviewTelemetry(unittest.TestCase):
    def _multi_gpu_metrics(self, state="generating"):
        m = metrics(state)
        m["hardware"]["gpus"] = [
            {"index": 0, "name": "RTX 4090", "util": 92, "mem_used": 18 * GIB, "mem_total": 24 * GIB,
             "temp": 68, "power": 310, "power_limit": 450,
             "pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 16, "pcie_width_max": 16},
            {"index": 1, "name": "RTX 4090", "util": 75, "mem_used": 16 * GIB, "mem_total": 24 * GIB,
             "temp": 63, "power": 280, "power_limit": 450,
             "pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 8, "pcie_width_max": 16},
        ]
        m["hardware_static"]["gpu_count"] = 2
        return m

    def test_sanitize_overview_bounds_and_redacts_secrets(self):
        from strata_cli.client import sanitize_overview, sanitize_telemetry

        m = metrics("generating")
        m["engine"]["secret_key"] = "sk-do-not-leak"
        m["engine"]["error"] = "internal prompt text"
        m["history"]["tok_s"] = list(range(120)) + [float("nan"), float("inf"), True, None]
        m["history"]["extra_secret_series"] = [1, 2, 3]
        m["hardware"]["gpus"] = [{"index": i, "name": f"GPU-{i}\x1b[31m", "util": i, "secret": "x"} for i in range(25)]
        m["requests"] = [
            {"time": 100.0 + i, "prompt": "SECRET_PROMPT", "input": "SECRET_INPUT", "output": "SECRET_OUTPUT",
             "error": "sensitive error" if i == 0 else None, "finish_reason": "stop", "prompt_tokens": 10,
             "reused": 0, "output_tokens": 20, "decode_ms": 500.0, "duration_s": 1.0}
            for i in range(12)
        ]

        clean = sanitize_telemetry({"schema_version": 1, "source": "server-v1", "overview": m})
        self.assertEqual(clean["schema_version"], 1)
        ov = clean["overview"]
        self.assertEqual(len(ov["history"]["tok_s"]), 60)
        self.assertNotIn("extra_secret_series", ov["history"])
        self.assertEqual(ov["history"]["tok_s"][-4:], [None, None, None, None])
        self.assertEqual(len(ov["hardware"]["gpus"]), 16)
        self.assertNotIn("\x1b", ov["hardware"]["gpus"][0]["name"])
        self.assertEqual(len(ov["requests"]), 6)
        self.assertIs(ov["engine"]["error"], True)
        self.assertIs(ov["requests"][0]["error"], True)
        self.assertIs(ov["requests"][1]["error"], False)
        import json
        dumped = json.dumps(ov)
        for secret in ("sk-do-not-leak", "SECRET_PROMPT", "SECRET_INPUT", "SECRET_OUTPUT", "sensitive error", "internal prompt text"):
            self.assertNotIn(secret, dumped)

        # Missing or invalid overview is omitted cleanly
        self.assertNotIn("overview", sanitize_telemetry({"schema_version": 1}))
        self.assertNotIn("overview", sanitize_telemetry({"schema_version": 1, "overview": {"engine": {}}}))
        self.assertIsNone(sanitize_overview(None))

    def test_embedded_overview_matches_metrics_across_states_and_multi_gpu(self):
        from strata_cli.client import sanitize_overview

        cases = [
            ("single-idle", metrics("idle")),
            ("single-reading", metrics("reading")),
            ("single-generating", metrics("generating")),
            ("single-queued", metrics("idle", live={"state": "idle", "queued": 3})),
            ("single-error", metrics("idle", engine={"model": "IQ3_S", "error": "boom"})),
            ("multi-generating", self._multi_gpu_metrics("generating")),
            ("multi-idle", self._multi_gpu_metrics("idle")),
        ]
        for label, raw in cases:
            with self.subTest(case=label):
                from_metrics = overview.build(raw)
                from_embedded = overview.build(sanitize_overview(raw))
                self.assertEqual(from_embedded, from_metrics)
                self.assertEqual(draw(from_embedded), draw(from_metrics))

    def test_updated_server_polls_telemetry_once_and_zero_metrics_across_all_views(self):
        import http.server
        import threading
        from serve import server as srv
        from strata_cli.client import Endpoint
        from strata_cli.launch.monitor_ext import LaunchMonitor

        class _FakeTok:
            control_tokens = ()

            def encode(self, *_a, **_kw):
                return []

        class _FakeEngine:
            model = "IQ3_S"
            info = {"expert_slots": 1644, "experts": 5120, "expert_cache_mib": 3280}
            progress = None
            prefill_tok_s_mean = 820.0
            reused = 0
            gen = 1
            log_path = None
            log_start = None
            batch = 0

            def alive(self):
                return True

        class _FakeTel:
            def snapshot(self):
                m = metrics("generating")
                return {"now": m["hardware"], "static": m["hardware_static"], "history": m["history"]}

        svc = srv.Service(_FakeEngine(), _FakeTok(), None, model_name="IQ3_S")
        svc.telemetry = _FakeTel()
        svc.api_key = "inference-secret"
        svc.telemetry_key = "read-only-secret"
        svc.history.append({"id": "a", "time": time.time() - 5, "duration_s": 4.0,
                            "finish_reason": "stop", "prompt_tokens": 500, "reused": 0,
                            "output_tokens": 100, "decode_ms": 2000.0})
        svc.totals.update(requests=1, prompt_tokens=500, reused=0, output_tokens=100, decode_ms=2000.0)

        metrics_calls = 0
        orig_metrics = svc.metrics

        def counted_metrics(*a, **kw):
            nonlocal metrics_calls
            metrics_calls += 1
            return orig_metrics(*a, **kw)

        svc.metrics = counted_metrics

        seen: list[tuple[str, int]] = []
        base_handler = srv.make_handler(svc)

        class RecordingHandler(base_handler):
            def send_response(self, code, message=None):
                seen.append((self.path.split("?")[0], code))
                return super().send_response(code, message)

            def log_message(self, *_a):
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RecordingHandler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_port}"
            endpoint = Endpoint(url, credential="read-only-secret")

            async def exercise(app_cls, views, extra_kw):
                nonlocal metrics_calls
                seen.clear()
                metrics_calls = 0
                app = app_cls(endpoint, None, interval=60.0, **extra_kw)
                async with app.run_test(size=(120, 36)) as pilot:
                    await pilot.pause(0.3)
                    shown = "\n".join(s.text for s in app.screen._compositor.render_strips())
                    self.assertIn("Model state", shown)
                    self.assertIsNotNone(app.metrics_model)
                    seen.clear()
                    metrics_calls = 0
                    for v in views:
                        app._set_view(v)
                        await app._poll()
                    self.assertEqual([p for p, _ in seen], ["/v1/telemetry"] * len(views))
                    self.assertTrue(all(code == 200 for _, code in seen), seen)
                    self.assertEqual(metrics_calls, len(views))

            asyncio.run(exercise(MonitorApp, range(6), {}))
            info = {"url": url, "urls": [url], "key": "", "model": "IQ3_S", "profile": None, "name": None}
            asyncio.run(exercise(LaunchMonitor, range(7), {"info": info, "ask_quit": False}))
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)

    def test_older_server_without_overview_fetches_metrics_only_on_visible_unfrozen_overview(self):
        calls: list[str] = []

        class OlderSource:
            root = "http://127.0.0.1:8095"
            base_url = root

            def get(self, path):
                calls.append(path)
                if path == "/metrics":
                    return metrics("generating")
                raise AssertionError(path)

            def snapshot(self):
                calls.append("/v1/telemetry")
                return {"source": "server-v1", "sampled_at": time.time(), "schema_version": 1,
                        "instance": {"id": "old"}, "model": {"id": "IQ3_S", "loaded": True},
                        "work": {}, "rates": {}, "devices": [], "recent": [], "totals": {},
                        "topology": {}, "quality": {}}

        async def go():
            app = MonitorApp(OlderSource(), None, interval=60.0)
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause(0.3)
                self.assertEqual(calls, ["/v1/telemetry", "/metrics"])
                self.assertIsNotNone(app.metrics_model)

                # Views 1..5 skip /metrics
                calls.clear()
                for v in range(1, 6):
                    app._set_view(v)
                    await app._poll()
                self.assertEqual(calls, ["/v1/telemetry"] * 5)

                # Switching back to view 0 triggers immediate refresh
                calls.clear()
                app._set_view(0)
                await pilot.pause(0.3)
                self.assertEqual(calls, ["/v1/telemetry", "/metrics"])

                # Frozen view 0 skips /metrics; unfreezing triggers immediate refresh
                calls.clear()
                app.action_freeze()
                await app._poll()
                self.assertEqual(calls, ["/v1/telemetry"])
                calls.clear()
                app.action_freeze()
                await pilot.pause(0.3)
                self.assertEqual(calls, ["/v1/telemetry", "/metrics"])

            # Starting small (< 78x23) skips /metrics; resizing into >= 78x23 triggers immediate refresh
            calls.clear()
            small_app = MonitorApp(OlderSource(), None, interval=60.0)
            async with small_app.run_test(size=(60, 20)) as pilot:
                await pilot.pause(0.3)
                self.assertEqual(calls, ["/v1/telemetry"])
                self.assertIsNone(small_app.metrics_model)
                calls.clear()
                await pilot.resize_terminal(120, 36)
                await pilot.pause(0.3)
                self.assertEqual(calls, ["/v1/telemetry", "/metrics"])
                self.assertIsNotNone(small_app.metrics_model)

        asyncio.run(go())

    def test_legacy_404_server_fetches_metrics_at_most_once_per_tick(self):
        import http.server
        import json
        import threading
        from strata_cli.client import Endpoint

        paths: list[str] = []
        raw_metrics = metrics("generating")
        raw_status = {"service": "strata", "model": "IQ3_S", "loaded": True, "started": 1_790_000_000}

        class LegacyHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                if self.path == "/v1/telemetry":
                    self.send_error(404)
                    return
                if self.path == "/metrics":
                    payload = raw_metrics
                elif self.path == "/v1/status":
                    payload = raw_status
                else:
                    self.send_error(404)
                    return
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LegacyHandler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = Endpoint(f"http://127.0.0.1:{httpd.server_port}")

            async def go():
                app = MonitorApp(endpoint, None, interval=60.0)
                async with app.run_test(size=(120, 36)) as pilot:
                    await pilot.pause(0.3)
                    self.assertEqual(paths, ["/v1/telemetry", "/metrics", "/v1/status"])
                    self.assertIsNotNone(app.metrics_model)
                    paths.clear()
                    await app._poll()
                    self.assertEqual(paths, ["/v1/telemetry", "/metrics", "/v1/status"])

            asyncio.run(go())
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
