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

    def test_json_compaction_clean_state_and_chunk_parity(self):
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        long_val = "a" * 5000

        # Streaming compaction keeps self.buf bounded, clean == False, and resets cleanly on close.
        parser = frontend.JsonOutputParser(thinking=False, tools=tools)
        parser.feed('<tool_call>\n{"name": "write", "arguments": {"text": "')
        for _ in range(700):
            parser.feed("abcdefgh")
        self.assertTrue(parser._json_parts)
        self.assertLess(len(parser.buf), 4096 + 512)
        self.assertFalse(parser.clean)
        events = []
        for ch in '"}}\n</tool_call>':
            events += parser.feed(ch)
        events += parser.finish("stop")
        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("write", {"text": "abcdefgh" * 700})])
        self.assertEqual(parser._json_end_checked, 0)
        self.assertFalse(parser._json_parts)
        self.assertTrue(parser.clean)

        # Chunk-boundary parity across valid, invalid/undeclared, incomplete, and misspelled-follower cases.
        json_cases = [
            '<tool_call>\n{"name": "write", "arguments": {"text": "' + long_val + '"}}\n</tool_call>',
            'Intro\n<tool_call>\n{"name": "write", "arguments": {"text": "' + long_val + '"}}\n</tool_call>\nOutro',
            # Invalid JSON falls back to content and increments unread.
            '<tool_call>\n{"name": "write", "arguments": {"text": "' + long_val + '", broken}\n</tool_call>',
            # Undeclared tool falls back to content and increments unread.
            '<tool_call>\n{"name": "other", "arguments": {"text": "' + long_val + '"}}\n</tool_call>',
            # Incomplete JSON call at finish().
            '<tool_call>\n{"name": "write", "arguments": {"text": "' + long_val,
            # Misspelled opener immediately following </tool_call> in the same token.
            '<tool_call>\n{"name": "write", "arguments": {"text": "' + long_val + '"}}\n</tool_call>'
            '<toolcall><function=write><parameter=text>second</parameter></function></tool_call>',
        ]
        for text in json_cases:
            ref = frontend.JsonOutputParser(thinking=False, tools=tools)
            want = coalesce_events(ref.feed(text) + ref.finish("stop"))
            want_unread = ref.unread
            for step in (1, 5, 19, 1024):
                p = frontend.JsonOutputParser(thinking=False, tools=tools)
                got = []
                for k in range(0, len(text), step):
                    got += p.feed(text[k:k + step])
                got += p.finish("stop")
                self.assertEqual(coalesce_events(got), want, f"step={step} text={text[:60]!r}")
                self.assertEqual(p.unread, want_unread, f"unread step={step} text={text[:60]!r}")
                self.assertTrue(p.clean, f"clean step={step} text={text[:60]!r}")
                self.assertEqual(p._json_end_checked, 0)

    def test_inkling_json_chunk_parity_and_clean_state(self):
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        long_val = "z" * 5000
        inkling_cases = [
            '<|message_model|>write<|content_invoke_tool_json|>{"name":"write","args":{"text":"'
            + long_val + '"}}<|end_message|><|content_model_end_sampling|>',
            '<|message_model|><|content_text|><tool_call>\n{"name": "write", "arguments": {"text": "'
            + long_val + '"}}\n</tool_call><|end_message|><|content_model_end_sampling|>',
            '<|message_model|><|content_text|><tool_call>\n{"name": "write", "arguments": {"text": "'
            + long_val,
        ]
        for text in inkling_cases:
            ref = frontend.InklingOutputParser(tools=tools)
            want = coalesce_events(ref.feed(text) + ref.finish("stop"))
            for step in (3, 17, 1024):
                p = frontend.InklingOutputParser(tools=tools)
                got = []
                for k in range(0, len(text), step):
                    got += p.feed(text[k:k + step])
                got += p.finish("stop")
                self.assertEqual(coalesce_events(got), want, f"step={step} text={text[:60]!r}")
                self.assertTrue(p.clean, f"clean step={step} text={text[:60]!r}")

    def test_invoke_regex_scan_count_compaction_and_chunk_parity(self):
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]

        class CountingPattern:
            def __init__(self, pat):
                self._pat = pat
                self.calls = 0

            def search(self, *args, **kwargs):
                self.calls += 1
                return self._pat.search(*args, **kwargs)

        # Verify O(1) _INVOKE_END.search calls until </invoke> arrives, including after a literal </invoke>.
        counter = CountingPattern(frontend._INVOKE_END)
        with patch.object(frontend, "_INVOKE_END", counter):
            parser = frontend.OutputParser(thinking=False, tools=tools, recover=True)
            parser.feed('<tool_call>\n<invoke name="write">\n<parameter name="text">')
            before = counter.calls
            for _ in range(700):
                parser.feed("abcdefgh")
            self.assertEqual(counter.calls, before)
            self.assertTrue(parser._invoke_parts)
            self.assertLess(len(parser.buf), 4096 + 512)
            self.assertFalse(parser.clean)

            # Literal </invoke> inside parameter triggers one regex check, then resumes 0-scan streaming.
            parser.feed(" literal </invoke> ")
            after_literal = counter.calls
            self.assertEqual(after_literal - before, 1)
            for _ in range(700):
                parser.feed("ijklmnop")
            self.assertEqual(counter.calls, after_literal)
            self.assertTrue(parser._invoke_parts)
            self.assertFalse(parser.clean)

            events = []
            for ch in '</parameter>\n</invoke>\n</tool_call>':
                events += parser.feed(ch)
            events += parser.finish("stop")
            # Only bounded tail checks once </invoke> arrives (1 for </invoke> + split </tool_call>).
            self.assertLessEqual(counter.calls - after_literal, 20)
            calls = [e.call for e in events if e.kind == "tool_call"]
            expected_text = ("abcdefgh" * 700) + " literal </invoke> " + ("ijklmnop" * 700)
            self.assertEqual([(c.name, c.arguments) for c in calls], [("write", {"text": expected_text})])
            self.assertEqual(parser._invoke_end_checked, 0)
            self.assertFalse(parser._invoke_parts)
            self.assertTrue(parser.clean)

        # Chunk-boundary parity for invoke payloads > 4096 bytes.
        long_val = "v" * 5000
        invoke_cases = [
            '<tool_call>\n<invoke name="write">\n<parameter name="text">' + long_val
            + '</parameter>\n</invoke>\n</tool_call>',
            # Literal </invoke> inside parameter value.
            '<tool_call>\n<invoke name="write">\n<parameter name="text">' + long_val
            + ' literal </invoke> tail</parameter>\n</invoke>\n</tool_call>',
            # Large whitespace gap between </parameter> and </invoke> spanning compaction boundary.
            '<tool_call>\n<invoke name="write">\n<parameter name="text">short</parameter>'
            + (' ' * 5000) + '</invoke>\n</tool_call>',
            # Wrapped in <function_calls>...</function_calls>.
            '<function_calls>\n<invoke name="write">\n<parameter name="text">' + long_val
            + '</parameter>\n</invoke>\n</function_calls>',
            # Omitted trailing closer at finish().
            '<tool_call>\n<invoke name="write">\n<parameter name="text">' + long_val
            + '</parameter>\n</invoke>',
            # Omitted trailing closer followed by prose.
            '<tool_call>\n<invoke name="write">\n<parameter name="text">' + long_val
            + '</parameter>\n</invoke>\nDone.',
            # Incomplete invoke call at finish().
            '<tool_call>\n<invoke name="write">\n<parameter name="text">' + long_val,
            # Misspelled opener immediately following </tool_call> in the same token.
            '<tool_call>\n<invoke name="write">\n<parameter name="text">' + long_val
            + '</parameter>\n</invoke>\n</tool_call><toolcall><function=write><parameter=text>next</parameter></function></tool_call>',
        ]
        for text in invoke_cases:
            ref = frontend.OutputParser(thinking=False, tools=tools, recover=True)
            want = coalesce_events(ref.feed(text) + ref.finish("stop"))
            for step in (1, 5, 19, 1024):
                p = frontend.OutputParser(thinking=False, tools=tools, recover=True)
                got = []
                for k in range(0, len(text), step):
                    got += p.feed(text[k:k + step])
                got += p.finish("stop")
                self.assertEqual(coalesce_events(got), want, f"step={step} text={text[:60]!r}")
                self.assertTrue(p.clean, f"clean step={step} text={text[:60]!r}")
                self.assertEqual(p._invoke_end_checked, 0)

    def test_compacted_body_keeps_code_fence_state_for_misspelt_opener(self):
        # A json/invoke call body moved out of self.buf still counts for the code-fence state a misspelt opener
        # after it is read in: an odd fence inside the body leaves `<toolcall>` as it was, as with the whole text.
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        follower = "</tool_call><toolcall><function=write><parameter=text>n</parameter></function></tool_call>"
        cases = [
            '<tool_call>\n{"name": "other", "arguments": {"text": "```\n' + "c" * 6000 + '"}}\n' + follower,
            '<tool_call>\n<invoke name="other">\n<parameter name="text">```\n' + "c" * 6000
            + "</parameter>\n</invoke>\n" + follower,
        ]
        for text in cases:
            for make in (lambda: frontend.JsonOutputParser(thinking=False, tools=tools),
                         lambda: frontend.OutputParser(thinking=False, tools=tools, recover=True)):
                ref = make()
                want = coalesce_events(ref.feed(text) + ref.finish("stop"))
                p = make()
                got = p.feed(text[:-120]) + p.feed(text[-120:]) + p.finish("stop")
                self.assertEqual(coalesce_events(got), want, text[:60])


if __name__ == "__main__":
    unittest.main()
