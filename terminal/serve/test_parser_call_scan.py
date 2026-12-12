"""Wrapped-call precheck parity against the original structural walk."""
import itertools
import random
import unittest
from unittest.mock import patch

from serve import frontend


class ReferenceParser(frontend.OutputParser):
    def _wrapped_call_end(self):
        return frontend.call_end(self.buf, self._final)


def events_without_ids(events):
    return [(e.kind, e.text, (e.call.name, e.call.arguments) if e.call else None) for e in events]


def coalesce_events(events):
    out = []
    for kind, text, call in events_without_ids(events):
        if out and kind in ("reasoning", "content", "tool_args") and out[-1][0] == kind and out[-1][2] == call:
            out[-1] = (kind, out[-1][1] + text, call)
        else:
            out.append((kind, text, call))
    return out


class CallScanTests(unittest.TestCase):
    def test_chunk_boundaries_literal_tags_multiple_calls_and_recovery(self):
        def call(value):
            return "<tool_call><function=write><parameter=text>" + value + "</parameter></function></tool_call>"
        bodies = [call("ordinary"), call("literal </tool_call> text </function> here"),
                  call("literal </parameter> prose"), call("a") + call("b"),
                  call("unfinished")[:-5], call("incomplete </tool_call> prose")[:-30],
                  "<tool_call><function=write></function></tool_call>",
                  "<function=write><parameter=text>bare</parameter></function>",
                  "<tool_call><function=write><parameter=text>a</parameter></function>"
                  "<parameter=write><parameter=text>b</parameter></function></tool_call>"]
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        rng = random.Random(1030)
        for text, stream, recover in itertools.product(bodies, (False, True), (False, True)):
            # Every fixed chunk width, plus random partitions; compare after EACH feed.
            for width in range(1, 16):
                a = frontend.OutputParser(thinking=False, tools=tools, stream_tools=stream, recover=recover)
                b = ReferenceParser(thinking=False, tools=tools, stream_tools=stream, recover=recover)
                pos = 0
                while pos < len(text):
                    end = pos + (rng.randint(1, 20) if width == 15 else width)
                    delta = text[pos:end]
                    self.assertEqual(events_without_ids(a.feed(delta)), events_without_ids(b.feed(delta)))
                    pos = end
                self.assertEqual(events_without_ids(a.finish()), events_without_ids(b.finish()))

    def test_no_structural_rescans_until_closer_and_reset_for_next_call(self):
        parser = frontend.OutputParser(thinking=False)
        with patch.object(frontend, "call_end", wraps=frontend.call_end) as walk:
            for _ in range(2):
                parser.feed("<tool_call><function=write><parameter=text>")
                before = walk.call_count
                for _ in range(100):
                    parser.feed("abcdefgh")
                self.assertEqual(walk.call_count, before)
                for char in "</parameter></function></tool_call>":
                    parser.feed(char)
                # A closer may need one extra final-state probe to distinguish #4701 lookahead from a literal tag.
                self.assertGreaterEqual(walk.call_count - before, 1)
                self.assertLessEqual(walk.call_count - before, 2)
                parser.finish()                    # #4701: a closed call waits for what might follow it; the end of the turn settles it
                self.assertEqual(parser._call_end_checked, 0)

    def test_rcall_no_structural_rescans_until_closer_and_clean_state(self):
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        # Wrapped rcall: O(1) call_end and function_end calls, compacted prefix keeps clean == False.
        parser = frontend.OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
        with patch.object(frontend, "call_end", wraps=frontend.call_end) as walk_call, \
                patch.object(frontend, "function_end", wraps=frontend.function_end) as walk_func:
            parser.feed("Thinking...\n<tool_call><function=write><parameter=text>")
            before_call, before_func = walk_call.call_count, walk_func.call_count
            for _ in range(700):
                parser.feed("abcdefgh")
            self.assertEqual(walk_call.call_count, before_call)
            self.assertEqual(walk_func.call_count, before_func)
            self.assertTrue(parser._rcall_parts)
            self.assertFalse(parser.clean)
            events = []
            for ch in "</parameter></function></tool_call></think>":
                events += parser.feed(ch)
            events += parser.finish("stop")
            self.assertLessEqual(walk_call.call_count - before_call, 2)
            self.assertLessEqual(walk_func.call_count - before_func, 2)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls], [("write", {"text": "abcdefgh" * 700})])
            self.assertTrue(parser.clean)

        # Bare rcall (rbare=True): skips call_end completely and runs function_end once on </function>.
        bare = frontend.OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
        with patch.object(frontend, "call_end", wraps=frontend.call_end) as walk_call, \
                patch.object(frontend, "function_end", wraps=frontend.function_end) as walk_func:
            bare.feed("Thinking...\n<function=write><parameter=text>")
            before_call, before_func = walk_call.call_count, walk_func.call_count
            for _ in range(700):
                bare.feed("abcdefgh")
            self.assertEqual(walk_call.call_count, before_call)
            self.assertEqual(walk_func.call_count, before_func)
            self.assertTrue(bare._rcall_parts)
            self.assertFalse(bare.clean)
            events = []
            for ch in "</parameter></function></think>":
                events += bare.feed(ch)
            events += bare.finish("stop")
            self.assertEqual(walk_call.call_count, before_call)
            self.assertLessEqual(walk_func.call_count - before_func, 2)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls], [("write", {"text": "abcdefgh" * 700})])

    def test_rcall_edge_cases_and_chunk_parity(self):
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        long_val = "x" * 5000
        cases = [
            "Plan:\n<tool_call><function=write><parameter=text>" + long_val
            + " literal </tool_call> and </function> end</parameter></function></tool_call></think>",
            # Omitted </tool_call> confirmed by a following <tool_call><function=...>
            "Plan:\n<tool_call><function=write><parameter=text>" + long_val
            + "</parameter></function>\n<tool_call><function=write><parameter=text>second"
            + "</parameter></function></tool_call></think>",
            # </think> inside rcall cancels the call and restores compacted prefix as reasoning
            "Plan:\n<tool_call><function=write><parameter=text>" + long_val + "</think>Answer.",
            # RCALL_MAX overflow restores compacted prefix as reasoning
            "Plan:\n<tool_call><function=write><parameter=text>" + ("y" * (frontend.RCALL_MAX + 100)) + "</think>Done.",
            # Incomplete rcall at finish()
            "Plan:\n<tool_call><function=write><parameter=text>" + long_val,
            # Omitted </tool_call> at natural end of turn in finish()
            "Plan:\n<tool_call><function=write><parameter=text>" + long_val + "</parameter></function>",
        ]
        for text in cases:
            ref = frontend.OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
            want = coalesce_events(ref.feed(text) + ref.finish("stop"))
            for step in (3, 17, 1024):
                p = frontend.OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True)
                got = []
                for k in range(0, len(text), step):
                    got += p.feed(text[k:k + step])
                got += p.finish("stop")
                self.assertEqual(coalesce_events(got), want, f"step={step} text={text[:60]!r}")

    def test_raw_param_no_rescans_until_closer_and_parity(self):
        tools = [{"name": "todo", "parameters": {"properties": {
            "items": {"type": "array"}, "n": {"type": "integer"}, "note": {"type": "string"}}}}]
        parser = frontend.OutputParser(thinking=False, tools=tools, stream_tools=True, recover=True)
        with patch.object(frontend, "param_end", wraps=frontend.param_end) as walk_param:
            parser.feed("<tool_call><function=todo><parameter=items>\n[")
            before = walk_param.call_count
            for i in range(600):
                parser.feed(f'{{"k":"{"x" * 10}"}},')
            # No </parameter> arrived during body streaming -> param_end must not have been called.
            self.assertEqual(walk_param.call_count, before)
            self.assertTrue(parser._scan_parts)
            events = []
            for tok in ('1]\n', '</parameter>', '<parameter=n>7', '</parameter>', '</function>', '</tool_call>'):
                events += parser.feed(tok)
            events += parser.finish("stop")
            self.assertLessEqual(walk_param.call_count - before, 20)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].arguments["n"], 7)
            self.assertEqual(len(calls[0].arguments["items"]), 601)

        # Parity with literal </parameter> inside a raw JSON string, split closers, and element closer <items>...</items>.
        raw_cases = [
            '<tool_call><function=todo><parameter=items>["' + ("a" * 5000) + ' literal </parameter> more", 2]</parameter></function></tool_call>',
            '<tool_call><function=todo><items>["' + ("b" * 5000) + '", 3]</items><parameter=n>9</parameter></function></tool_call>',
            '<tool_call><function=todo><parameter=items>["' + ("c" * 5000),
        ]
        for text in raw_cases:
            ref = frontend.OutputParser(thinking=False, tools=tools, stream_tools=True, recover=True)
            want = coalesce_events(ref.feed(text) + ref.finish("stop"))
            for step in (3, 19, 1024):
                p = frontend.OutputParser(thinking=False, tools=tools, stream_tools=True, recover=True)
                got = []
                for k in range(0, len(text), step):
                    got += p.feed(text[k:k + step])
                got += p.finish("stop")
                self.assertEqual(coalesce_events(got), want, f"step={step} text={text[:60]!r}")


if __name__ == "__main__":
    unittest.main()
