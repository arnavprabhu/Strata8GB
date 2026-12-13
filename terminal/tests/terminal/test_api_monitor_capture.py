"""Unit tests for bounded list-buffered stream capture in the API monitor."""
import threading
import time
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, make_handler

CAPTURE_LIMIT = 262144


class CountingLock:
    """Thin lock wrapper that counts context-manager acquisitions."""

    def __init__(self):
        self._lock = threading.Lock()
        self.acquisitions = 0

    def __enter__(self):
        self._lock.acquire()
        self.acquisitions += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self._lock.release()
        return False


class ApiMonitorStreamCaptureTest(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        tpl = Path(__file__).resolve().parents[2] / "serve" / "chat_template.jinja"
        self.svc = Service(MockEngine(self.tok, "ok", max_context=4096), self.tok, ChatTemplate(tpl))
        self.svc.api_monitor = True
        self.handler_cls = make_handler(self.svc)

    def _new_handler(self, path="/v1/chat/completions", req=None):
        handler = object.__new__(self.handler_cls)
        handler.record = self.svc.begin_request(path, req or {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        return handler

    def test_openai_responses_and_anthropic_stream_capture(self):
        cases = [
            (
                "openai",
                "/v1/chat/completions",
                [
                    None,
                    {"choices": [{"delta": {"role": "assistant"}}]},
                    {"choices": [{"delta": {"reasoning_content": "plan "}}]},
                    {"choices": [{"delta": {"reasoning_content": "step"}}]},
                    {"choices": [{"delta": {"content": "hello "}}]},
                    {"choices": [{"delta": {"content": "world"}}], "usage": {"completion_tokens": 4}, "timings": {"tok_s": 50.0}},
                ],
                "hello world",
                "plan step",
                {"completion_tokens": 4},
                {"tok_s": 50.0},
            ),
            (
                "responses",
                "/v1/responses",
                [
                    None,
                    {"type": "response.created", "response": {"id": "resp_1"}},
                    {"type": "response.reasoning_text.delta", "delta": "think-1"},
                    {"type": "response.reasoning_text.delta", "delta": "+2"},
                    {"type": "response.output_text.delta", "delta": "ans-1"},
                    {"type": "response.output_text.delta", "delta": "+2"},
                    {"type": "response.completed", "response": {"usage": {"output_tokens": 6}}},
                ],
                "ans-1+2",
                "think-1+2",
                {"output_tokens": 6},
                None,
            ),
            (
                "anthropic",
                "/v1/messages",
                [
                    None,
                    ("message_start", {"type": "message_start", "message": {}}),
                    ("content_block_delta", {"delta": {"thinking": "deep "}}),
                    ("content_block_delta", {"delta": {"thinking": "thought"}}),
                    ("content_block_delta", {"delta": {"text": "final "}}),
                    ("content_block_delta", {"delta": {"text": "answer"}}),
                    ("message_delta", {"delta": {}, "usage": {"output_tokens": 9}}),
                ],
                "final answer",
                "deep thought",
                {"output_tokens": 9},
                None,
            ),
        ]

        for api, path, items, want_out, want_reas, want_usage, want_timings in cases:
            with self.subTest(api=api):
                handler = self._new_handler(path=path)
                yielded = list(handler._capture((item for item in items), api))
                self.assertEqual(yielded, items)

                # Chunk lists are materialized and released after stream completion.
                self.assertEqual(handler.record["output"], want_out)
                self.assertEqual(handler.record["reasoning"], want_reas)
                self.assertFalse(handler.record["output_truncated"])
                self.assertFalse(handler.record["reasoning_truncated"])
                self.assertNotIn("_output_parts", handler.record)
                self.assertNotIn("_reasoning_parts", handler.record)

                detail = self.svc.request_records(handler.record["id"])
                self.assertEqual(detail["output"], want_out)
                self.assertEqual(detail["reasoning"], want_reas)
                self.assertEqual(detail["usage"], want_usage)
                if want_timings is not None:
                    self.assertEqual(detail["timings"], want_timings)
                self.assertFalse(any(k.startswith("_") for k in detail))

    def test_exact_truncation_boundaries(self):
        # Reaching exactly 262,144 chars must NOT set *_truncated until an extra char arrives.
        handler = self._new_handler()
        rec_id = handler.record["id"]

        def stream():
            yield {"choices": [{"delta": {"content": "a" * (CAPTURE_LIMIT - 4), "reasoning_content": "r" * (CAPTURE_LIMIT - 2)}}]}
            yield {"choices": [{"delta": {"content": "bbbb", "reasoning_content": "qq"}}]}
            # Empty chunk at exact boundary must still not mark truncated.
            yield {"choices": [{"delta": {"content": "", "reasoning_content": ""}}]}
            # One extra character triggers truncation without growing beyond 262,144.
            yield {"choices": [{"delta": {"content": "Z", "reasoning_content": "Y"}}]}
            # Additional post-truncation chunks are ignored.
            yield {"choices": [{"delta": {"content": "more", "reasoning_content": "more"}}]}

        gen = handler._capture(stream(), "openai")
        next(gen)
        next(gen)
        mid_exact = self.svc.request_records(rec_id)
        self.assertEqual(len(mid_exact["output"]), CAPTURE_LIMIT)
        self.assertEqual(len(mid_exact["reasoning"]), CAPTURE_LIMIT)
        self.assertFalse(mid_exact["output_truncated"])
        self.assertFalse(mid_exact["reasoning_truncated"])

        next(gen)
        mid_empty = self.svc.request_records(rec_id)
        self.assertFalse(mid_empty["output_truncated"])
        self.assertFalse(mid_empty["reasoning_truncated"])

        next(gen)
        mid_over = self.svc.request_records(rec_id)
        self.assertEqual(len(mid_over["output"]), CAPTURE_LIMIT)
        self.assertEqual(len(mid_over["reasoning"]), CAPTURE_LIMIT)
        self.assertTrue(mid_over["output_truncated"])
        self.assertTrue(mid_over["reasoning_truncated"])
        self.assertTrue(mid_over["output"].endswith("bbbb"))
        self.assertTrue(mid_over["reasoning"].endswith("qq"))

        list(gen)
        final = self.svc.request_records(rec_id)
        self.assertEqual(final["output"], "a" * (CAPTURE_LIMIT - 4) + "bbbb")
        self.assertEqual(final["reasoning"], "r" * (CAPTURE_LIMIT - 2) + "qq")
        self.assertTrue(final["output_truncated"])
        self.assertTrue(final["reasoning_truncated"])

    def test_straddling_chunk_truncates_cleanly(self):
        handler = self._new_handler()
        chunks = [
            {"choices": [{"delta": {"content": "x" * (CAPTURE_LIMIT - 3)}}]},
            {"choices": [{"delta": {"content": "123456"}}]},
        ]
        list(handler._capture((c for c in chunks), "openai"))
        self.assertEqual(len(handler.record["output"]), CAPTURE_LIMIT)
        self.assertTrue(handler.record["output"].endswith("123"))
        self.assertTrue(handler.record["output_truncated"])

    def test_mid_stream_inspection_and_list_summary(self):
        handler = self._new_handler()
        rec_id = handler.record["id"]

        def stream():
            yield {"choices": [{"delta": {"reasoning_content": "step1 "}}]}
            yield {"choices": [{"delta": {"content": "part1 "}}]}
            yield {"choices": [{"delta": {"reasoning_content": "step2", "content": "part2"}}]}

        gen = handler._capture(stream(), "openai")
        next(gen)
        snap1 = self.svc.request_records(rec_id)
        self.assertEqual(snap1["reasoning"], "step1 ")
        self.assertEqual(snap1["output"], "")
        self.assertFalse(any(k.startswith("_") for k in snap1))

        # Summary list omits output/reasoning and private keys.
        summary = self.svc.request_records()[0]
        self.assertEqual(summary["id"], rec_id)
        self.assertNotIn("output", summary)
        self.assertNotIn("reasoning", summary)
        self.assertFalse(any(k.startswith("_") for k in summary))

        next(gen)
        snap2 = self.svc.request_records(rec_id)
        self.assertEqual(snap2["output"], "part1 ")
        self.assertEqual(snap2["reasoning"], "step1 ")

        list(gen)
        final = self.svc.request_records(rec_id)
        self.assertEqual(final["output"], "part1 part2")
        self.assertEqual(final["reasoning"], "step1 step2")
        self.assertNotIn("_output_parts", handler.record)
        self.assertNotIn("_reasoning_parts", handler.record)

    def test_early_close_and_generator_error_materialize_partial_output(self):
        # 1. Early close (client disconnect / consumer break)
        closed = False

        def stream_early():
            nonlocal closed
            try:
                yield {"choices": [{"delta": {"content": "hello ", "reasoning_content": "think "}}]}
                yield {"choices": [{"delta": {"content": "partial"}}]}
                yield {"choices": [{"delta": {"content": " unseen"}}]}
            finally:
                closed = True

        h1 = self._new_handler()
        gen = h1._capture(stream_early(), "openai")
        next(gen)
        next(gen)
        gen.close()

        self.assertTrue(closed)
        self.assertEqual(h1.record["output"], "hello partial")
        self.assertEqual(h1.record["reasoning"], "think ")
        self.assertNotIn("_output_parts", h1.record)
        self.assertNotIn("_reasoning_parts", h1.record)
        self.assertEqual(self.svc.request_records(h1.record["id"])["output"], "hello partial")

        # 2. Upstream generator exception
        err_closed = False

        def stream_error():
            nonlocal err_closed
            try:
                yield {"choices": [{"delta": {"content": "before-boom"}}]}
                raise RuntimeError("boom")
            finally:
                err_closed = True

        h2 = self._new_handler()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            list(h2._capture(stream_error(), "openai"))

        self.assertTrue(err_closed)
        self.assertEqual(h2.record["output"], "before-boom")
        self.assertNotIn("_output_parts", h2.record)
        self.assertNotIn("_reasoning_parts", h2.record)
        self.assertEqual(self.svc.request_records(h2.record["id"])["output"], "before-boom")

    def test_empty_chunks_skip_status_lock(self):
        counting_lock = CountingLock()
        self.svc.status_lock = counting_lock
        handler = self._new_handler()
        before = counting_lock.acquisitions

        empty_chunks = [
            None,
            {"choices": [{"delta": {}}]},
            {"choices": [{"delta": {"role": "assistant", "content": "", "reasoning_content": ""}}]},
            {"choices": [{"delta": {"content": None, "reasoning_content": None}}]},
        ]
        # Only the finally block should touch status_lock (2 acquisitions: snapshot + finalize), not the 4 empty chunks.
        list(handler._capture((c for c in empty_chunks), "openai"))
        self.assertLessEqual(counting_lock.acquisitions - before, 2)
        self.assertEqual(handler.record["output"], "")
        self.assertEqual(handler.record["reasoning"], "")

    def test_concurrent_request_records_during_stream_and_finalization(self):
        handler = self._new_handler()
        rec_id = handler.record["id"]
        stop = threading.Event()
        errors = []
        observed_lens = []

        def reader():
            last_len = 0
            try:
                while not stop.is_set():
                    snap = self.svc.request_records(rec_id)
                    if snap is None:
                        errors.append("missing record")
                        return
                    if any(k.startswith("_") for k in snap):
                        errors.append("leaked private key")
                        return
                    cur_len = len(snap["output"])
                    if cur_len < last_len:
                        errors.append(f"output length regressed: {cur_len} < {last_len}")
                        return
                    last_len = cur_len
                    observed_lens.append(cur_len)
            except Exception as exc:
                errors.append(repr(exc))

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            chunks = ({"choices": [{"delta": {"content": "abcd"}}]} for _ in range(2000))
            for _ in handler._capture(chunks, "openai"):
                pass
        finally:
            stop.set()
            t.join(timeout=5)

        self.assertEqual(errors, [])
        final = self.svc.request_records(rec_id)
        self.assertEqual(len(final["output"]), 8000)

    def test_linear_scaling_on_30000_plus_chunks(self):
        def run_chunks(count):
            handler = self._new_handler()
            chunk = {"choices": [{"delta": {"content": "abcd", "reasoning_content": "efgh"}}]}
            t0 = time.perf_counter()
            for _ in handler._capture((chunk for _ in range(count)), "openai"):
                pass
            elapsed = time.perf_counter() - t0
            return elapsed, handler.record

        # Warm up
        run_chunks(1000)

        t_small, rec_small = run_chunks(10000)
        t_large, rec_large = run_chunks(32768)

        self.assertEqual(len(rec_small["output"]), 40000)
        self.assertFalse(rec_small["output_truncated"])
        self.assertEqual(len(rec_large["output"]), 131072)
        self.assertEqual(len(rec_large["reasoning"]), 131072)
        self.assertFalse(rec_large["output_truncated"])
        self.assertFalse(rec_large["reasoning_truncated"])
        self.assertNotIn("_output_parts", rec_large)
        self.assertNotIn("_reasoning_parts", rec_large)

        # 3.28x more chunks must stay well below quadratic (~10.7x) scaling and finish quickly.
        self.assertLess(t_large, 2.0, f"32,768 chunks took {t_large:.3f}s")
        self.assertLess(t_large, max(t_small * 6.5, 0.25), f"non-linear scaling: 10k={t_small:.4f}s, 32.7k={t_large:.4f}s")


if __name__ == "__main__":
    unittest.main()
