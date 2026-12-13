"""Regression and benchmark tests for parallel image downloads and single-pass pre-normalization outside locks.

    python3 -m unittest serve.test_vision_parallel_prepare -v
"""
import base64
import contextlib
import hashlib
import http.server
import io
import ssl
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate

try:
    from PIL import Image
except ImportError:
    Image = None

ROOT = Path(__file__).resolve().parents[1]


def make_png(seed: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + seed.to_bytes(4, "big")


def make_exif_jpeg_data_url(seed: int, size=(128, 96)) -> str:
    im = Image.new("RGB", size, ((seed * 37) % 256, (seed * 73) % 256, (seed * 19) % 256))
    exif = Image.Exif()
    exif[0x0112] = 6
    out = io.BytesIO()
    im.save(out, format="JPEG", exif=exif)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def make_webp_data_url(seed: int, size=(128, 96)) -> str:
    im = Image.new("RGB", size, ((seed * 53) % 256, (seed * 29) % 256, (seed * 97) % 256))
    out = io.BytesIO()
    im.save(out, format="WEBP")
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode("ascii")


class TimingLock:
    """Wraps a Lock or RLock and records cumulative wall-clock hold time across outermost acquisitions."""

    def __init__(self, lock):
        self._lock = lock
        self._depth = 0
        self._t0 = 0.0
        self.total_s = 0.0
        self.acquires = 0

    def reset(self):
        self.total_s = 0.0
        self.acquires = 0

    def acquire(self, *args, **kwargs):
        ok = self._lock.acquire(*args, **kwargs)
        if ok:
            if self._depth == 0:
                self._t0 = time.perf_counter()
                self.acquires += 1
            self._depth += 1
        return ok

    def release(self):
        self._depth -= 1
        if self._depth == 0:
            self.total_s += time.perf_counter() - self._t0
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class FakeEncoderPipe:
    def __init__(self, root: Path):
        self.root = root
        self.calls = 0
        self.answer = ""

    def write(self, line: str):
        _, image, out = line.split()
        self.calls += 1
        data = (self.root / image).read_bytes()
        (self.root / out).write_bytes(hashlib.sha256(data).digest())
        self.answer = "OK 1 1 1 0\n"

    def flush(self):
        pass

    def readline(self) -> str:
        return self.answer


class DelayedImageServer:
    """Local ThreadingHTTPServer serving PNG bytes with configurable per-request latency."""

    def __init__(self, latency_s: float = 0.05, fail_paths=()):
        self.latency_s = latency_s
        self.fail_paths = set(fail_paths)
        self.hits: dict[str, int] = {}
        self._hits_lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                with parent._hits_lock:
                    parent.hits[self.path] = parent.hits.get(self.path, 0) + 1
                if parent.latency_s:
                    time.sleep(parent.latency_s)
                if self.path in parent.fail_paths:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"not found")
                    return
                idx = int(self.path.rsplit("/", 1)[-1].split(".")[0])
                body = make_png(idx)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class _Server(http.server.ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 64     # the default backlog of 5 drops some of 8+ concurrent SYNs: a 1 s retransmit, not the code under test

        self._httpd = _Server(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def url(self, name: str) -> str:
        return f"http://images.example:{self.port}/{name}"

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


class VisionParallelPrepareTests(unittest.TestCase):
    @contextlib.contextmanager
    def service(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            v = server.Vision.__new__(server.Vision)
            v.dir = root
            v.lock = TimingLock(threading.RLock())
            v.cache = {}
            v.cache_batches = 0
            v.stopped = False
            v.max_tokens = 1024
            pipe = FakeEncoderPipe(root)
            v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
            tok = server.ByteTokenizer()
            svc = server.Service(
                server.MockEngine(tok, "ok", max_context=131072),
                tok,
                ChatTemplate(ROOT / "serve/chat_template.jinja"),
                vision=v,
            )
            svc.fifo = TimingLock(threading.Lock())
            counter = 0

            def combined(*args):
                nonlocal counter
                counter += 1
                return root / f"req-{counter}.sve"

            with mock.patch.object(server, "combined_embeddings_path", side_effect=combined):
                try:
                    yield svc, v, pipe
                finally:
                    svc.drop_embeddings()

    def test_shared_ssl_context_in_image_opener(self):
        opener1 = server.Vision._build_image_opener()
        opener2 = server.Vision._build_image_opener()
        h1 = [h for h in opener1.handlers if isinstance(h, server._ValidatedHTTPSHandler)][0]
        h2 = [h for h in opener2.handlers if isinstance(h, server._ValidatedHTTPSHandler)][0]
        self.assertIs(h1._context, h2._context)
        self.assertTrue(h1._context.check_hostname)
        self.assertEqual(h1._context.verify_mode, ssl.CERT_REQUIRED)

    def test_parallel_http_downloads_benchmark_dedup_and_order(self):
        srv = DelayedImageServer(latency_s=0.05)
        self.addCleanup(srv.close)
        # 8 distinct URLs plus 2 duplicates to verify deduplication and order preservation.
        distinct = [srv.url(f"{i}.png") for i in range(8)]
        urls_with_dups = distinct + [distinct[2], distinct[0]]
        messages = [{"role": "user", "content": [{"type": "image", "source": u} for u in urls_with_dups]}]

        with self.service() as (svc, v, pipe), \
                mock.patch.object(server.Vision, "_validate_image_url", return_value=("127.0.0.1",)):
            t0 = time.perf_counter()
            svc.prepare(messages, None, {"enable_thinking": False})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # 8 remote HTTP images with 50ms latency each must finish well under 342 ms (2x faster than 684.1 ms baseline).
            self.assertLess(elapsed_ms, 342.0, f"expected parallel fetch < 342 ms, got {elapsed_ms:.1f} ms")
            # Each distinct URL downloaded exactly once despite duplicates in the prompt.
            self.assertEqual(len(srv.hits), 8)
            self.assertTrue(all(count == 1 for count in srv.hits.values()), srv.hits)
            # Encoded embeddings preserve exact original image order (including duplicates).
            expected = b"".join(
                hashlib.sha256(make_png(i)).digest() for i in list(range(8)) + [2, 0]
            )
            self.assertEqual(svc.embeddings.path.read_bytes(), expected)
            self.assertEqual(pipe.calls, 8)

    def test_parallel_downloads_honor_cancel_event(self):
        cancel = threading.Event()
        started = []
        started_lock = threading.Lock()
        first_entered = threading.Event()
        release_first = threading.Event()

        def slow_download(url):
            with started_lock:
                started.append(url)
            first_entered.set()
            release_first.wait(timeout=2.0)
            return make_png(0)

        # 12 URLs (> MAX_DOWNLOAD_WORKERS=8), so at least 4 remain queued when cancel fires.
        urls = [f"http://images.example/{i}.png" for i in range(12)]

        def trigger_cancel():
            first_entered.wait(timeout=2.0)
            cancel.set()

        t = threading.Thread(target=trigger_cancel, daemon=True)
        t.start()
        try:
            with mock.patch.object(server.Vision, "download", side_effect=slow_download):
                with self.assertRaises(server.ClientGone):
                    server.Vision.download_many(urls, cancel=cancel)
        finally:
            release_first.set()
            t.join(timeout=2.0)

        self.assertLess(len(started), len(urls), "cancelled download_many should not start all queued URLs")

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_single_pass_prenormalize_and_sub_5ms_locks_on_cached_images(self):
        for label, builder in (("exif_jpeg", make_exif_jpeg_data_url), ("webp", make_webp_data_url)):
            with self.subTest(kind=label), self.service() as (svc, v, pipe):
                urls = [builder(i) for i in range(8)]
                messages = [{"role": "user", "content": [{"type": "image", "source": u} for u in urls]}]
                # Prime the Vision cache with all 8 images.
                svc.prepare(messages, None, {"enable_thinking": False})
                self.assertEqual(pipe.calls, 8)
                svc.drop_embeddings()

                load_calls = 0
                norm_calls = 0
                orig_load = server.Vision.load
                orig_norm = server.Vision.normalize

                def count_load(src):
                    nonlocal load_calls
                    load_calls += 1
                    return orig_load(src)

                def count_norm(data, *, force=False):
                    nonlocal norm_calls
                    norm_calls += 1
                    return orig_norm(data, force=force)

                svc.fifo.reset()
                v.lock.reset()
                with mock.patch.object(server.Vision, "load", side_effect=count_load), \
                        mock.patch.object(server.Vision, "normalize", side_effect=count_norm):
                    svc.prepare(messages, None, {"enable_thinking": False})

                # 1x per image (8 total), NOT 2x (16 total).
                self.assertEqual(load_calls, 8, f"{label}: Vision.load ran {load_calls} times")
                self.assertEqual(norm_calls, 8, f"{label}: Vision.normalize ran {norm_calls} times")
                # Zero new encoder calls (100% cache hit).
                self.assertEqual(pipe.calls, 8)
                # Lock hold times on self.fifo and self.vision.lock must be under 5 ms.
                fifo_ms = svc.fifo.total_s * 1000.0
                vlock_ms = v.lock.total_s * 1000.0
                self.assertLess(fifo_ms, 5.0, f"{label}: fifo held for {fifo_ms:.3f} ms")
                self.assertLess(vlock_ms, 5.0, f"{label}: vision.lock held for {vlock_ms:.3f} ms")

    def test_tool_images_parallel_fetch_omission_single_turn_and_no_redecode(self):
        srv = DelayedImageServer(latency_s=0.05, fail_paths={"/bad.png"})
        self.addCleanup(srv.close)
        good_urls = [srv.url(f"{i}.png") for i in range(4)]
        bad_url = srv.url("bad.png")
        messages = [
            {"role": "user", "content": "inspect these tool images"},
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content": [
                    {"type": "image", "source": good_urls[0]},
                    {"type": "image", "source": bad_url},
                    {"type": "image", "source": good_urls[1]},
                    {"type": "image", "source": good_urls[2]},
                    {"type": "image", "source": good_urls[3]},
                ],
            },
        ]

        with self.service() as (svc, v, pipe), \
                mock.patch.object(server.Vision, "_validate_image_url", return_value=("127.0.0.1",)):
            norm_calls = 0
            orig_norm = server.Vision.normalize

            def count_norm(data, *, force=False):
                nonlocal norm_calls
                norm_calls += 1
                return orig_norm(data, force=force)

            svc.fifo.reset()
            t0 = time.perf_counter()
            with mock.patch.object(server.Vision, "normalize", side_effect=count_norm):
                svc.prepare(messages, None, {"enable_thinking": False})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # 5 URLs (50ms each) downloaded in parallel, well below 250ms serial floor.
            self.assertLess(elapsed_ms, 220.0, f"expected parallel tool fetch < 220 ms, got {elapsed_ms:.1f} ms")
            # Unreadable tool image was replaced with an omission note, valid ones preserved.
            tool_parts = messages[1]["content"]
            self.assertEqual(tool_parts[1]["type"], "text")
            self.assertIn("[image omitted:", tool_parts[1]["text"])
            for idx in (0, 2, 3, 4):
                self.assertEqual(tool_parts[idx]["type"], "image")
            # Each URL fetched at most once (no re-download in Service.prepare).
            self.assertTrue(all(count == 1 for count in srv.hits.values()), srv.hits)
            # Zero redundant re-decoding: normalize ran exactly 4 times (once per valid tool image).
            self.assertEqual(norm_calls, 4, f"expected 4 normalize calls, got {norm_calls}")
            # Single self._turn acquisition in _note_unreadable_tool_images + 1 in Service.prepare = 2 total (not 5).
            self.assertEqual(svc.fifo.acquires, 2, f"expected 2 fifo acquires, got {svc.fifo.acquires}")
            # Embeddings contain all 4 valid tool images in order.
            expected = b"".join(hashlib.sha256(make_png(i)).digest() for i in range(4))
            self.assertEqual(svc.embeddings.path.read_bytes(), expected)

    def test_backward_compatible_raw_str_and_bytes_api(self):
        png0 = make_png(10)
        png1 = make_png(11)
        data_url1 = "data:image/png;base64," + base64.b64encode(png1).decode("ascii")
        with self.service() as (_svc, v, pipe):
            self.assertFalse(v.all_cached([png0, data_url1]))
            out = v.encode_all([png0, data_url1], cancel=threading.Event())
            self.assertEqual(len(out), 2)
            self.assertEqual(pipe.calls, 2)
            self.assertTrue(v.all_cached([png0, data_url1]))
            path0, tok0 = v.encode(png0)
            path1, tok1 = v.encode(data_url1)
            self.assertEqual((path0, tok0), out[0])
            self.assertEqual((path1, tok1), out[1])
            self.assertEqual(pipe.calls, 2)


if __name__ == "__main__":
    unittest.main()
