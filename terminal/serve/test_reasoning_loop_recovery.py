"""CPU-only regression for opt-in reasoning recovery: python -m unittest serve.test_reasoning_loop_recovery."""
import contextlib
import io
import random
import threading
import unittest
from pathlib import Path
from unittest import mock
from serve.frontend import ChatTemplate
from serve.server import (Service, ByteTokenizer, MockEngine, HIGH_EFFORT, LOW_EFFORT, REASONING_WRAP_UP,
                          LOOP_HISTORY_WORDS, LOOP_TAIL_CHARS,
                          ReasoningLoopDetector,
                          reasoning_repeat_coverage, focused_recovery_prompt)


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.calls = []
        self.sampling_calls = []
        self.sampling_objects = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        self.sampling_objects.append(sampling)
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class ReasoningLoopRecovery(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True)
        self.loop = 'Need maybe Agent support agent seven b. ' * 700

    def test_repetition_and_novel_work(self):
        self.assertEqual(reasoning_repeat_coverage(' '.join(str(i) for i in range(4000))), 0)
        self.assertGreater(reasoning_repeat_coverage(self.loop), .9)

    def test_a_loop_written_as_one_long_word(self):
        """#1753: a 24k-digit string cycling an 11-digit pattern is one word to the split and never one token twice."""
        self.assertEqual(reasoning_repeat_coverage('Counting the digits of 9^104. ' + '58747693387' * 3000), 1)
        counted = 'Digits: ' + ''.join(str(i) for i in range(1000))     # 2,893 chars that never repeat
        self.assertEqual(reasoning_repeat_coverage(counted), 0)
        self.assertEqual(reasoning_repeat_coverage('58747693387' * 100), 0)   # a tail too short to judge

    def test_user_instruction_is_never_rewritten(self):
        ids = self.tok.encode('<|im_start|>user\n' + HIGH_EFFORT, parse_special=True)
        self.assertIsNone(focused_recovery_prompt(self.tok, ids, []))

    def test_preserves_task_and_exact_generated_tokens(self):
        generated = self.tok.encode('中文 partially checked code', parse_special=False)
        prompt = focused_recovery_prompt(self.tok, self.ids, generated)
        self.assertEqual(prompt[-len(generated):], generated)
        self.assertIn('Solve this unchanged task', self.tok.decode(prompt))
        self.assertNotIn('</think>', self.tok.decode(prompt))

    def run_case(self, enabled):
        engine = RecordingEngine(self.tok, [self.loop,
            'I have verified the solution.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = enabled
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        return engine, events

    def test_old_explicit_sampler_recovers_without_mutating_request(self):
        engine = RecordingEngine(self.tok, [self.loop,
            'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        request = {'temperature': .2, 'presence_penalty': 0, 'top_p': .95, 'top_k': 64, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, request, threading.Event()))
        self.assertEqual(engine.sampling_calls[0], request)
        self.assertEqual(engine.sampling_calls[1]['temperature'], 1.0)
        self.assertEqual(engine.sampling_calls[1]['presence_penalty'], 1.5)
        self.assertEqual(engine.sampling_calls[1]['top_k'], 64)      # a client's top_k and top_p are never touched
        self.assertEqual(engine.sampling_calls[1]['top_p'], .95)
        self.assertEqual(engine.sampling_calls[1]['seed'], request['seed'])
        self.assertEqual(request['temperature'], .2)
        self.assertEqual(request['presence_penalty'], 0)

    def test_frozen_cohort_sampler_is_unchanged_during_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        sampler = {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'presence_penalty': 1.5, 'seed': 2}
        list(service.run(self.ids, True, [], 40000, sampler, threading.Event()))
        self.assertEqual(len(engine.sampling_objects), 2)
        self.assertIs(engine.sampling_objects[0], engine.sampling_objects[1])
        self.assertIs(engine.sampling_objects[1], sampler)

    def test_a_lower_top_p_and_top_k_are_never_raised_or_lowered(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Verified.\n</think>\nComplete solution.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "recover"
        list(service.run(self.ids, True, [], 40000, {'temperature': 0, 'top_p': .5, 'top_k': 5}, threading.Event()))
        self.assertEqual((engine.sampling_calls[1]['top_p'], engine.sampling_calls[1]['top_k']), (.5, 5))
        self.assertEqual((engine.sampling_calls[1]['temperature'], engine.sampling_calls[1]['presence_penalty']), (1.0, 1.5))

    def test_the_splice_keeps_a_literal_think_tag_as_text(self):
        """#537: the prompt is spliced as token ids, never decoded and encoded again."""
        from serve.frontend import THINK_TAGS
        head = '<|im_start|>system\n' + HIGH_EFFORT
        marked = self.tok.encode(head + '<|im_end|>\n<|im_start|>user\nquote ' + THINK_TAGS['</think>'] +
                                 ' please<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)
        spliced = focused_recovery_prompt(self.tok, marked, [])
        tail = marked[len(self.tok.encode(head, parse_special=True)):]
        self.assertEqual(spliced[-len(tail):], tail)             # everything after the sentence is the same ids
        self.assertNotEqual(spliced, marked)

    def test_stop_mode_ends_the_reply_at_the_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 20000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)
        self.assertIn("the thinking repeated the same passages", out.getvalue())
        self.assertNotIn("reached max tokens while still thinking", out.getvalue())

    def test_single_token_stop_does_not_log_budget_advice(self):
        service = Service(RecordingEngine(self.tok, ['x' * 1000]), self.tok, None)
        service.answer_room = False
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 1000)
        self.assertIn("the reply repeated one token", out.getvalue())
        self.assertNotIn("reached max tokens while still thinking", out.getvalue())

    def test_stop_mode_ends_a_loop_written_as_one_long_word(self):
        """#1753: the word count never sees the digits, so only the tail's period ends the reply."""
        engine = RecordingEngine(self.tok, ['9^104 = ' + '58747693387' * 3000])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = "stop"
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 5000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_disabled_is_one_pass(self):
        engine, events = self.run_case(False)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_default_single_token_guard_does_not_detect_passage_loop(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(service.repeat_stop_tokens, 256)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertFalse(any(e.kind == 'content' for kind, e in events if kind == 'event'))

    def test_recovery_is_once_and_never_extends_output_limit(self):
        engine = RecordingEngine(self.tok, [self.loop, self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 16384, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)

    def test_repeated_final_text_does_not_change_sampler_or_prompt(self):
        engine = RecordingEngine(self.tok, [self.loop])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, False, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_missing_native_high_hint_wraps_up_the_thinking(self):
        """#8669: no xhigh sentence to swap: the loop is closed the way the thinking budget closes it (wrap-up and
        </think>, the prompt itself untouched) and the model answers, instead of thinking on in the loop to the cap."""
        engine = RecordingEngine(self.tok, [self.loop, 'Short answer.'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        ids = self.tok.encode('<|im_start|>user\nTask<|im_end|>\n', parse_special=True)
        events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 2)
        second = engine.calls[1][0]
        self.assertEqual(second[:len(ids)], ids)
        self.assertTrue(self.tok.decode(second).endswith(REASONING_WRAP_UP))
        self.assertLess(events[-1][1]['completion_tokens'], 40000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertIn('Short answer.', ''.join(e.text for kind, e in events
                                               if kind == 'event' and e.kind == 'content'))

    def test_cancel_during_reasoning_does_not_start_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Unused'])
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        cancel = threading.Event()
        events = []
        for event in service.run(self.ids, True, [], 40000, {}, cancel):
            events.append(event)
            if event[0] == 'event':
                cancel.set()
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'cancel')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_batch_status_and_history_record_recovery(self):
        engine = RecordingEngine(self.tok, [self.loop, 'Done.\n</think>\nAnswer.'])
        engine.batch = 2
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        service.reasoning_loop_recovery = True
        events = list(service.run(self.ids, True, [], 40000, {}, threading.Event()))
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(service.history[-1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.history[-1]['reasoning_repeat_coverage'], .25)
        self.assertFalse(service.status['busy'])
        self.assertEqual(service.live_reqs, {})

    def test_natural_answer_with_shared_budget_and_preserved_prefix(self):
        engine, events = self.run_case(True)
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Complete solution.')
        head_size = len(focused_recovery_prompt(self.tok, self.ids, []))
        retained = engine.calls[1][0][head_size:]
        self.assertEqual(retained, self.tok.encode(self.loop)[:len(retained)])
        self.assertEqual(engine.calls[1][1], 40000 - len(retained))
        self.assertNotIn('</think>', self.tok.decode(engine.calls[1][0]))

    def qwen4_ids(self, effort, tools=False, after='', extra_system=None):
        system = (f'Reasoning effort is set to {effort}.{after}'
                  + ('\n\n# Tools\n\nYou may call one or more functions.' if tools else ''))
        client_sys = f'<|im_start|>system\n{extra_system}<|im_end|>\n' if extra_system else ''
        return self.tok.encode(
            f'<|im_start|>system\n{system}<|im_end|>\n{client_sys}'
            '<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>',
            parse_special=True,
        )

    def test_qwen4_turn0_effort_header_is_lowered(self):
        for effort in ('xhigh', 'high'):
            for tools in (False, True):
                with self.subTest(effort=effort, tools=tools):
                    ids = self.qwen4_ids(effort, tools=tools, extra_system='Keep answers concise.')
                    generated = self.tok.encode('partially checked', parse_special=False)
                    prompt = focused_recovery_prompt(self.tok, ids, generated)
                    self.assertIsNotNone(prompt)
                    text = self.tok.decode(prompt)
                    expected = '<|im_start|>system\nReasoning effort is set to low.' + (
                        '\n\n# Tools\n\n' if tools else '<|im_end|>'
                    )
                    self.assertTrue(text.startswith(expected), text[:120])
                    self.assertNotIn(f'Reasoning effort is set to {effort}.', text)
                    self.assertIn('<|im_start|>system\nKeep answers concise.<|im_end|>', text)
                    self.assertIn('Solve this unchanged task', text)
                    self.assertEqual(prompt[-len(generated):], generated)

    def test_qwen4_turn0_splice_preserves_literal_think_tag_and_bpe_period_newlines(self):
        """A BPE tokenizer that merges '.\\n\\n' into one token still splices Turn-0 cleanly without re-encoding."""
        class MergedPeriodNewlinesTokenizer(Tokenizer):
            DOT_NL_NL = 500

            def encode(self, text, parse_special=True):
                if parse_special:
                    parts = text.split('.\n\n')
                    out = []
                    for idx, part in enumerate(parts):
                        out.extend(super().encode(part, parse_special=True))
                        if idx + 1 < len(parts):
                            out.append(self.DOT_NL_NL)
                    return out
                return super().encode(text, parse_special=False)

            def decode(self, ids):
                base_decode = super().decode
                return ''.join('.\n\n' if t == self.DOT_NL_NL else base_decode([t]) for t in ids)

        btok = MergedPeriodNewlinesTokenizer()
        raw = (
            '<|im_start|>system\nReasoning effort is set to xhigh.\n\n# Tools\n\nYou may call a tool.<|im_end|>\n'
            '<|im_start|>user\nquote </think> verbatim<|im_end|>\n<|im_start|>assistant\n<think>'
        )
        ids = btok.encode(raw, parse_special=True)
        self.assertIn(MergedPeriodNewlinesTokenizer.DOT_NL_NL, ids)
        spliced = focused_recovery_prompt(btok, ids, [])
        self.assertIsNotNone(spliced)
        self.assertIn(MergedPeriodNewlinesTokenizer.DOT_NL_NL, spliced)
        self.assertTrue(btok.decode(spliced).startswith(
            '<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\n'
        ))
        self.assertIn('quote </think> verbatim', btok.decode(spliced))

    def test_qwen4_quoted_text_and_non_headers_are_never_matched(self):
        """Adversarial negative tests: quoted headers in user or client system text, extended sentences,
        non-tool trailing text, and low/off efforts must never match."""
        # Quoted exact Turn-0 header inside a user message after a low Turn-0 header
        quoted_user = self.tok.encode(
            '<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n'
            '<|im_start|>user\nQuote this verbatim: <|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>'
            '<|im_end|>\n<|im_start|>assistant\n<think>',
            parse_special=True,
        )
        self.assertIsNone(focused_recovery_prompt(self.tok, quoted_user, []))

        # User-only prompt containing the Qwen4 effort sentence
        user_only = self.tok.encode(
            '<|im_start|>user\nReasoning effort is set to xhigh.<|im_end|>\n', parse_special=True
        )
        self.assertIsNone(focused_recovery_prompt(self.tok, user_only, []))

        # Quoted Qwen4 effort sentence inside client system text after low effort (Flash-Next or Qwen4)
        for lead in ('Reasoning effort is set to low.', LOW_EFFORT):
            for quoted in ('Reasoning effort is set to xhigh.', 'Reasoning effort is set to high.'):
                with self.subTest(lead=lead[:32], quoted=quoted):
                    ids = self.tok.encode(
                        f'<|im_start|>system\n{lead}\n\nQuote verbatim: {quoted}<|im_end|>\n'
                        '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>',
                        parse_special=True,
                    )
                    self.assertIsNone(focused_recovery_prompt(self.tok, ids, []))

        # Client system prompt starting with the sentence followed by non-tool instructions
        # (e.g., Flash-Next medium effort where the template adds no effort header)
        client_starts = self.tok.encode(
            '<|im_start|>system\nReasoning effort is set to xhigh.\n\nFollow these custom rules.<|im_end|>\n'
            '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n',
            parse_special=True,
        )
        self.assertIsNone(focused_recovery_prompt(self.tok, client_starts, []))

        # Separate Turn-1 system message quoting the header after a Turn-0 low header
        self.assertIsNone(focused_recovery_prompt(
            self.tok, self.qwen4_ids('low', extra_system='Reasoning effort is set to xhigh.'), []
        ))

        # Sentences that continue past the period, and low/off headers
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('high', after=' Please think carefully.'), []))
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('xhigh', after=' Be thorough.', tools=True), []))
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('low'), []))
        self.assertIsNone(focused_recovery_prompt(self.tok, self.qwen4_ids('off'), []))

    def test_qwen4_rendered_template_recovers_in_service_run(self):
        qwen4_tpl = Path(__file__).resolve().parents[1] / 'tests' / 'data' / 'qwen4' / 'chat_template.jinja'
        ct = ChatTemplate(qwen4_tpl)
        tools = [{'type': 'function', 'function': {'name': 'lookup', 'description': 'Look up.',
                                                   'parameters': {'type': 'object', 'properties': {}}}}]
        for effort in ('xhigh', 'high'):
            for use_tools in (False, True):
                with self.subTest(effort=effort, tools=use_tools):
                    rendered = ct.render(
                        [{'role': 'system', 'content': 'Quote: Reasoning effort is set to xhigh.'},
                         {'role': 'user', 'content': 'Solve this task.'}],
                        tools=tools if use_tools else None,
                        reasoning_effort=effort,
                    )
                    ids = self.tok.encode(rendered, parse_special=True)
                    engine = RecordingEngine(self.tok, [self.loop, 'Done.</think>Complete answer.'])
                    service = Service(engine, self.tok, ct)
                    service.answer_room = False
                    service.reasoning_loop_recovery = 'recover'
                    events = list(service.run(ids, True, [], 40000, {}, threading.Event()))
                    self.assertEqual(len(engine.calls), 2)
                    self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
                    second = self.tok.decode(engine.calls[1][0])
                    self.assertTrue(second.startswith('<|im_start|>system\nReasoning effort is set to low.'))
                    # Client's Turn-1 system message quoting xhigh stays untouched.
                    self.assertIn('<|im_start|>system\nQuote: Reasoning effort is set to xhigh.<|im_end|>', second)


class IncrementalReasoningLoopDetectorTests(unittest.TestCase):
    def _assert_chunks_match_stateless(self, text: str, chunks: list[str], check_every: int = 0) -> ReasoningLoopDetector:
        det = ReasoningLoopDetector()
        acc = []
        for idx, chunk in enumerate(chunks, 1):
            det.feed(chunk)
            acc.append(chunk)
            if check_every and idx % check_every == 0:
                self.assertEqual(det.coverage(), reasoning_repeat_coverage(''.join(acc)))
        self.assertEqual(det.coverage(), reasoning_repeat_coverage(text))
        return det

    def test_short_and_token_chunk_parity(self):
        short_text = ' '.join(f'tok{i}' for i in range(500))
        self._assert_chunks_match_stateless(short_text, list(short_text), check_every=50)

        # Partial repetition (between 0 and 1) with mixed punctuation and case
        phrase = 'Check Whether Every Single Step Produces Exact Output Value Now Here Please! '
        novel = ' '.join(f'word{i}' for i in range(2500))
        mixed = novel + ' ' + phrase * 3 + ' ' + ' '.join(f'tail{i}' for i in range(400)) + ' ' + phrase * 2
        rng = random.Random(42)
        chunks = []
        pos = 0
        while pos < len(mixed):
            step = rng.randint(1, 13)
            chunks.append(mixed[pos:pos + step])
            pos += step
        det = self._assert_chunks_match_stateless(mixed, chunks, check_every=150)
        cov = det.coverage()
        self.assertGreater(cov, 0.0)
        self.assertLess(cov, 1.0)

    def test_one_char_and_unicode_word_boundary_splitting(self):
        # Split ASCII, underscore, Latin-1 accented, Cyrillic, and CJK \w+ words mid-word
        repeated = 'Café_123 привет_мир 変数_名 alpha_beta gamma delta epsilon zeta eta theta iota kappa. '
        prefix = ' '.join(f'préfix_{i}' for i in range(1950)) + ' '
        text = prefix + repeated * 4 + 'naïve_end'
        # 1-character chunks force every multi-char \w+ word to cross chunk boundaries
        det = self._assert_chunks_match_stateless(text, list(text), check_every=257)
        self.assertEqual(det.coverage(), reasoning_repeat_coverage(text))
        # Calling coverage() again with an uncommitted trailing word must not mutate state
        self.assertEqual(det.coverage(), reasoning_repeat_coverage(text))
        det.feed('ing ')
        self.assertEqual(det.coverage(), reasoning_repeat_coverage(text + 'ing '))

    def test_periodic_digit_tail_parity_and_recovery_to_non_periodic(self):
        periodic = 'Counting 9^104 = ' + '58747693387' * 300
        # 1-char chunks
        det1 = self._assert_chunks_match_stateless(periodic, list(periodic), check_every=512)
        self.assertEqual(det1.coverage(), 1.0)
        # Random-length chunks + subsequent non-periodic text must stay consistent
        rng = random.Random(7)
        chunks = []
        pos = 0
        while pos < len(periodic):
            step = rng.randint(1, 29)
            chunks.append(periodic[pos:pos + step])
            pos += step
        det2 = self._assert_chunks_match_stateless(periodic, chunks, check_every=40)
        self.assertEqual(det2.coverage(), 1.0)
        after = ' ' + ' '.join(f'after{i}' for i in range(2200))
        det2.feed(after)
        self.assertEqual(det2.coverage(), reasoning_repeat_coverage(periodic + after))

    def test_30k_and_60k_word_eviction_parity_and_bounded_memory(self):
        phrase = 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu '
        # 30,000-word boundary with repetitions both early (to be evicted) and late
        words_30k = (phrase * 3) + ' '.join(f'u{i}' for i in range(29900)) + ' ' + (phrase * 3)
        rng = random.Random(123)
        chunks = []
        pos = 0
        while pos < len(words_30k):
            step = rng.randint(3, 19)
            chunks.append(words_30k[pos:pos + step])
            pos += step
        det = self._assert_chunks_match_stateless(words_30k, chunks, check_every=2500)
        self.assertLessEqual(len(det._words), LOOP_HISTORY_WORDS)
        self.assertLessEqual(len(det._grams), LOOP_HISTORY_WORDS - 11)
        self.assertLessEqual(len(det._tail), LOOP_TAIL_CHARS)

        # Push another 30,000 words so the early repetitions are evicted completely (60,000 total)
        extra_30k = ' ' + ' '.join(f'v{i}' for i in range(29940)) + ' ' + (phrase * 2) + 'final_frag'
        pos = 0
        acc = words_30k
        while pos < len(extra_30k):
            step = rng.randint(5, 31)
            piece = extra_30k[pos:pos + step]
            det.feed(piece)
            acc += piece
            pos += step
        self.assertEqual(det.coverage(), reasoning_repeat_coverage(acc))
        self.assertEqual(len(det._words), LOOP_HISTORY_WORDS)
        self.assertEqual(len(det._grams), LOOP_HISTORY_WORDS - 11)
        self.assertEqual(len(det._tail), LOOP_TAIL_CHARS)
        self.assertEqual(sum(det._counts.values()), len(det._grams))
        self.assertTrue(all(v > 0 for v in det._counts.values()))

    def test_transient_carry_eviction_at_30k_boundary_does_not_mutate_state(self):
        # Build exactly 30,000 committed words where the very first 12-gram appears 3 times total
        # (once at index 0 and twice inside the trailing 2,000-word window).
        g = [f'g{i}' for i in range(12)]
        middle = [f'm{i}' for i in range(LOOP_HISTORY_WORDS - 36)]
        words_30k = g + middle + g + g
        self.assertEqual(len(words_30k), LOOP_HISTORY_WORDS)
        base_text = ' '.join(words_30k) + ' '

        det = ReasoningLoopDetector()
        det.feed(base_text)
        cov_before = det.coverage()
        self.assertEqual(cov_before, reasoning_repeat_coverage(base_text))
        self.assertGreater(cov_before, 0.0)

        # Feed an uncommitted fragment (no trailing space): transiently evicts g at index 0,
        # dropping g's count from 3 to 2 so coverage must drop to 0.0 without mutating _words/_counts.
        det.feed('partial')
        self.assertEqual(det.coverage(), reasoning_repeat_coverage(base_text + 'partial'))
        self.assertEqual(det.coverage(), 0.0)
        self.assertEqual(len(det._words), LOOP_HISTORY_WORDS)
        self.assertEqual(det._carry, 'partial')
        self.assertEqual(det._counts[tuple(g)], 3)

        # Finish the word and verify permanent eviction matches stateless coverage
        det.feed('word ')
        full = base_text + 'partialword '
        self.assertEqual(det.coverage(), reasoning_repeat_coverage(full))
        self.assertEqual(det._counts[tuple(g)], 2)

        # Also verify transient added_gram == evicted_gram (canceling +1/-1)
        det2 = ReasoningLoopDetector()
        g_prefix = g[:11]
        filler = [f'f{i}' for i in range(LOOP_HISTORY_WORDS - 35)]
        seq = g + filler + g + g_prefix
        self.assertEqual(len(seq), LOOP_HISTORY_WORDS)
        text2 = ' '.join(seq) + ' '
        det2.feed(text2)
        det2.feed(g[11])  # uncommitted trailing word completes g again, matching evicted_gram == g
        self.assertEqual(det2.coverage(), reasoning_repeat_coverage(text2 + g[11]))

    def test_service_uses_incremental_detector_and_stops_feeding_after_recovery(self):
        tok = Tokenizer()
        ids = tok.encode(
            '<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True,
        )
        loop = 'Need maybe Agent support agent seven b. ' * 700

        created = []

        class SpyDetector(ReasoningLoopDetector):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.feed_calls = 0
                self.coverage_calls = 0
                created.append(self)

            def feed(self, delta):
                self.feed_calls += 1
                super().feed(delta)

            def coverage(self):
                self.coverage_calls += 1
                return super().coverage()

        engine = RecordingEngine(tok, [loop, loop])
        service = Service(engine, tok, None)
        service.answer_room = False
        service.reasoning_loop_recovery = True

        with mock.patch('serve.server.reasoning_repeat_coverage', side_effect=AssertionError('rescanning reintroduced')), \
             mock.patch('serve.server.ReasoningLoopDetector', SpyDetector):
            events = list(service.run(ids, True, [], 16384, {}, threading.Event()))

        self.assertEqual(len(created), 1)
        det = created[0]
        self.assertGreater(det.coverage_calls, 0)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        # First pass triggers at 2048 tokens; second pass runs ~14,336 tokens without feeding the detector
        self.assertLessEqual(det.feed_calls, 2100)

    def test_parallel_batch_requests_do_not_share_detector_state(self):
        tok = Tokenizer()
        ids = tok.encode(
            '<|im_start|>system\n' + HIGH_EFFORT +
            '<|im_end|>\n<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n', parse_special=True,
        )
        loop = 'Need maybe Agent support agent seven b. ' * 700
        novel = ' '.join(f'unique{i}' for i in range(600)) + '\n</think>\nClean answer.'

        engine_a = RecordingEngine(tok, [loop, 'Done.\n</think>\nRecovered answer.'])
        engine_a.batch = 2
        service_a = Service(engine_a, tok, None)
        service_a.answer_room = False
        service_a.reasoning_loop_recovery = True

        engine_b = RecordingEngine(tok, [novel])
        engine_b.batch = 2
        service_b = Service(engine_b, tok, None)
        service_b.answer_room = False
        service_b.reasoning_loop_recovery = True

        results = {}

        def run_req(key, svc):
            evs = list(svc.run(ids, True, [], 40000, {}, threading.Event()))
            results[key] = evs[-1][1]

        t1 = threading.Thread(target=run_req, args=('loop', service_a))
        t2 = threading.Thread(target=run_req, args=('novel', service_b))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(results['loop']['reasoning_recoveries'], 1)
        self.assertEqual(results['novel']['reasoning_recoveries'], 0)


if __name__ == '__main__':
    unittest.main()
