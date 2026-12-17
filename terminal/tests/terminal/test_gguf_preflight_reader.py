"""Unit and regression tests for the chunked buffered GGUF _Reader and single-pass
shard inspection in gguf_preflight and models.plan_import."""

from __future__ import annotations

import io
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import gguf_preflight, model_scan, models
from strata_control.profiles import ProfileError
from tests.terminal.test_own_files import gguf_bytes


def _pack_str(value: str | bytes) -> bytes:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def _build_gguf(
    pairs: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[int], int, int, int]],
    *,
    version: int = 3,
    alignment: int = 32,
) -> bytes:
    """Build a GGUF binary from (key, kind, raw_value) pairs and
    (name, dims, type_id, offset, payload_bytes) tensor descriptors."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(pairs)))
    for key, kind, value in pairs:
        header += _pack_str(key) + struct.pack("<I", kind) + value
    max_end = 0
    for name, dims, type_id, offset, payload_bytes in tensors:
        header += _pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", type_id, offset)
        max_end = max(max_end, offset + payload_bytes)
    pad = (-len(header)) % alignment
    header += b"\x00" * pad
    return bytes(header) + b"\x00" * max_end


def _build_qwen_sized_fixture(
    *,
    token_count: int = 151_936,
    merge_count: int = 151_387,
    tensor_count: int = 400,
    arch: str = "qwen35moe",
    maker_name: str | None = "Qwen3.6-35B-A3B-Test",
) -> bytes:
    tokens = b"".join(_pack_str(f"tok{i:06d}") for i in range(token_count))
    merges = b"".join(_pack_str(f"a{i:05d} b{i:05d}") for i in range(merge_count))
    pairs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str(arch)),
        ("tokenizer.ggml.model", 8, _pack_str("gpt2")),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, token_count) + tokens),
        ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, merge_count) + merges),
    ]
    if maker_name is not None:
        pairs.insert(1, ("general.name", 8, _pack_str(maker_name)))

    tensors: list[tuple[str, list[int], int, int, int]] = []
    offset = 0
    for i in range(tensor_count):
        if i < 40:
            name, tid, blk, bsz = f"blk.{i}.ffn_gate_exps.weight", 12, 256, 144  # Q4_K
        else:
            name, tid, blk, bsz = f"blk.{i}.attn_q.weight", 8, 32, 34  # Q8_0
        tensors.append((name, [blk], tid, offset, bsz))
        offset += ((bsz + 31) // 32) * 32
    return _build_gguf(pairs, tensors)


class _CountingStream:
    """Wraps a binary stream and records read/seek counts and max read size."""

    def __init__(self, inner):
        self._inner = inner
        self.read_calls = 0
        self.seek_calls = 0
        self.bytes_read = 0
        self.max_read_size = 0

    def read(self, n: int = -1) -> bytes:
        self.read_calls += 1
        data = self._inner.read(n)
        self.bytes_read += len(data)
        self.max_read_size = max(self.max_read_size, len(data))
        return data

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self.seek_calls += 1
        return self._inner.seek(offset, whence)

    def fileno(self) -> int:
        return self._inner.fileno()


class TestChunkedReader(unittest.TestCase):
    def test_take_skip_u32_u64_across_chunk_boundaries(self):
        chunk = gguf_preflight.READ_CHUNK_BYTES
        # Build a stream spanning > 2 chunks with known values straddling chunk boundary
        buf = bytearray(b"\xaa" * (chunk - 3))
        buf += struct.pack("<I", 0x12345678)  # straddles first 256 KiB boundary
        buf += b"\xbb" * (chunk - 5)
        buf += struct.pack("<Q", 0x0102030405060708)  # straddles second boundary
        buf += b"tail-bytes"

        stream = _CountingStream(io.BytesIO(bytes(buf)))
        reader = gguf_preflight._Reader(stream, len(buf))
        self.assertEqual(reader.take(chunk - 3), b"\xaa" * (chunk - 3))
        self.assertEqual(reader.u32(), 0x12345678)
        reader.skip(chunk - 5)
        self.assertEqual(reader.u64(), 0x0102030405060708)
        self.assertEqual(reader.take(10), b"tail-bytes")
        self.assertEqual(reader.used, len(buf))
        self.assertLessEqual(len(reader._buf), chunk)

    def test_large_captured_string_exceeding_chunk_size(self):
        chunk = gguf_preflight.READ_CHUNK_BYTES
        big = "z" * (chunk + 12345)
        raw = _pack_str(big) + struct.pack("<I", 99)
        stream = _CountingStream(io.BytesIO(raw))
        reader = gguf_preflight._Reader(stream, len(raw))
        self.assertEqual(reader.string(capture=True), big)
        self.assertEqual(reader.u32(), 99)
        self.assertEqual(reader.used, len(raw))
        self.assertLessEqual(len(reader._buf), chunk)

    def test_large_skip_uses_seek_cur_instead_of_reading(self):
        chunk = gguf_preflight.READ_CHUNK_BYTES
        skip_len = chunk * 3
        raw = struct.pack("<I", 42) + (b"\x00" * skip_len) + struct.pack("<Q", 777)
        stream = _CountingStream(io.BytesIO(raw))
        reader = gguf_preflight._Reader(stream, len(raw))
        self.assertEqual(reader.u32(), 42)
        reader.skip(skip_len)
        self.assertEqual(reader.u64(), 777)
        self.assertEqual(reader.used, len(raw))
        self.assertEqual(stream.seek_calls, 1)
        # Only initial chunk + final tail read; never read the skipped middle chunks
        self.assertLess(stream.bytes_read, chunk + 1024)

    def test_error_codes_and_messages_preserved(self):
        # Negative count and limit exceeded
        r = gguf_preflight._Reader(io.BytesIO(b"1234"), 4)
        with self.assertRaises(ProfileError) as ctx:
            r.take(-1)
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIn("bounded inspection limit", str(ctx.exception))

        with self.assertRaises(ProfileError) as ctx:
            r.take(5)
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIn("bounded inspection limit", str(ctx.exception))

        # Truncated stream (size says 16, stream only has 4)
        r_trunc = gguf_preflight._Reader(io.BytesIO(b"1234"), 16)
        with self.assertRaises(ProfileError) as ctx:
            r_trunc.u64()
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIn("truncated", str(ctx.exception))

        # Oversized string in string array
        bad_arr = struct.pack("<IQ", 8, 1) + struct.pack("<Q", gguf_preflight.MAX_STRING_BYTES + 1)
        r_str = gguf_preflight._Reader(io.BytesIO(bad_arr), len(bad_arr) + 100)
        with self.assertRaises(ProfileError) as ctx:
            r_str.value(9)
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIn("string is too large", str(ctx.exception))

        # Oversized array count
        bad_cnt = struct.pack("<IQ", 4, gguf_preflight.MAX_ARRAY_ITEMS + 1)
        r_arr = gguf_preflight._Reader(io.BytesIO(bad_cnt), len(bad_cnt))
        with self.assertRaises(ProfileError) as ctx:
            r_arr.value(9)
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIn("array exceeds", str(ctx.exception))

        # Unsupported value type and array type
        r_val = gguf_preflight._Reader(io.BytesIO(b""), 0)
        with self.assertRaises(ProfileError) as ctx:
            r_val.value(99)
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIn("unsupported value type", str(ctx.exception))

        bad_atype = struct.pack("<IQ", 99, 1)
        r_at = gguf_preflight._Reader(io.BytesIO(bad_atype), len(bad_atype))
        with self.assertRaises(ProfileError) as ctx:
            r_at.value(9)
        self.assertEqual(ctx.exception.exit_code, 5)
        self.assertIn("unsupported array type", str(ctx.exception))

    def test_general_name_edge_cases_in_bundle(self):
        with tempfile.TemporaryDirectory(prefix="strata-gguf-edge-") as tmp:
            base = Path(tmp)
            # 1) Invalid UTF-8 in general.name must NOT break inspect_metadata or inspect_shard_bundle
            p_bad_utf8 = base / "bad_utf8.gguf"
            p_bad_utf8.write_bytes(_build_gguf(
                [
                    ("general.architecture", 8, _pack_str("qwen4exp")),
                    ("general.name", 8, _pack_str(b"\xff\xfe\xfd")),
                    ("tokenizer.ggml.model", 8, _pack_str("gpt2")),
                    ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 1) + _pack_str("a")),
                    ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + _pack_str("a b")),
                ],
                [("blk.0.ffn_gate_exps.weight", [32], 8, 0, 34)],
            ))
            bundle = gguf_preflight.inspect_shard_bundle(p_bad_utf8)
            self.assertIsNone(bundle["general_name"])
            self.assertIsNone(gguf_preflight.general_name(p_bad_utf8))
            self.assertEqual(bundle["metadata"], gguf_preflight.inspect_metadata(p_bad_utf8))
            self.assertEqual(bundle["tensor_types"], gguf_preflight.tensor_types(p_bad_utf8))

            # 2) Non-string general.name (uint32) must NOT raise and yields None
            p_non_str = base / "non_str.gguf"
            p_non_str.write_bytes(_build_gguf(
                [
                    ("general.architecture", 8, _pack_str("qwen4exp")),
                    ("general.name", 4, struct.pack("<I", 12345)),
                    ("tokenizer.ggml.model", 8, _pack_str("gpt2")),
                ],
                [("blk.0.ffn_gate_exps.weight", [32], 8, 0, 34)],
            ))
            bundle2 = gguf_preflight.inspect_shard_bundle(p_non_str)
            self.assertIsNone(bundle2["general_name"])
            self.assertIsNone(gguf_preflight.general_name(p_non_str))
            self.assertEqual(bundle2["metadata"], gguf_preflight.inspect_metadata(p_non_str))

            # 3) Missing general.name yields None without failing
            p_absent = base / "absent.gguf"
            p_absent.write_bytes(gguf_bytes(["Q8_0"]))
            bundle3 = gguf_preflight.inspect_shard_bundle(p_absent)
            self.assertIsNone(bundle3["general_name"])
            self.assertEqual(bundle3["metadata"], gguf_preflight.inspect_metadata(p_absent))
            self.assertEqual(bundle3["tensor_types"], gguf_preflight.tensor_types(p_absent))


class TestSinglePassAndStreamBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="strata-qwen-bench-")
        cls.fixture_dir = Path(cls._tmp.name)
        cls.fixture_path = cls.fixture_dir / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
        cls.fixture_path.write_bytes(_build_qwen_sized_fixture())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_qwen_fixture_stream_calls_under_500_for_preflight_and_scan(self):
        # Track stream read/seek calls by wrapping _Reader.__init__
        counters: list[_CountingStream] = []
        orig_init = gguf_preflight._Reader.__init__

        def wrapped_init(self_r, stream, size):
            wrapped = _CountingStream(stream)
            counters.append(wrapped)
            orig_init(self_r, wrapped, size)

        with mock.patch.object(gguf_preflight._Reader, "__init__", wrapped_init):
            meta = gguf_preflight.inspect_metadata(self.fixture_path)
            self.assertEqual(meta["architecture"], "qwen35moe")
            self.assertEqual(meta["tensor_count_scanned"], 400)
            self.assertTrue(meta["tokenizer_tokens_present"])
            self.assertTrue(meta["tokenizer_merges_present"])
            self.assertEqual(len(counters), 1)
            preflight_calls = counters[0].read_calls + counters[0].seek_calls
            self.assertLess(preflight_calls, 500, f"expected <500 stream calls, got {preflight_calls}")
            self.assertLessEqual(counters[0].max_read_size, gguf_preflight.READ_CHUNK_BYTES)

            counters.clear()
            scanned = model_scan._read_gguf(self.fixture_path)
            self.assertEqual(scanned["arch"], "qwen35moe")
            self.assertEqual(scanned["name"], "Qwen3.6-35B-A3B-Test")
            self.assertEqual(scanned["tensors"], 400)
            self.assertEqual(len(counters), 1)
            scan_calls = counters[0].read_calls + counters[0].seek_calls
            self.assertLess(scan_calls, 500, f"expected <500 stream calls, got {scan_calls}")
            self.assertLessEqual(counters[0].max_read_size, gguf_preflight.READ_CHUNK_BYTES)

    def test_plan_import_is_single_pass_on_default_python_path(self):
        reader_count = 0
        orig_init = gguf_preflight._Reader.__init__

        def counting_init(self_r, stream, size):
            nonlocal reader_count
            reader_count += 1
            orig_init(self_r, stream, size)

        with mock.patch.object(gguf_preflight._Reader, "__init__", counting_init), \
                mock.patch.object(gguf_preflight, "tensor_types",
                                  side_effect=AssertionError("plan_import must not re-invoke tensor_types")), \
                mock.patch.object(gguf_preflight, "general_name",
                                  side_effect=AssertionError("plan_import must not re-invoke general_name")):
            plan = models.plan_import(str(self.fixture_path))

        self.assertEqual(reader_count, 1, f"expected 1 header parse, got {reader_count}")
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["metadata"]["architecture"], "qwen35moe")
        self.assertEqual(plan["candidate_selection"]["family"], "qwen36")
        self.assertEqual(plan["candidate_selection"]["suggested_label"], "Qwen3.6-35B-A3B-Test")

    def test_plan_import_falls_back_when_native_inspect_answers(self):
        python_meta = gguf_preflight.inspect_metadata(self.fixture_path)
        with mock.patch.object(gguf_preflight, "_native_inspect", return_value=python_meta) as native_mock, \
                mock.patch.object(gguf_preflight, "tensor_types", wraps=gguf_preflight.tensor_types) as tt_mock, \
                mock.patch.object(gguf_preflight, "general_name", wraps=gguf_preflight.general_name) as gn_mock:
            plan = models.plan_import(str(self.fixture_path))

        self.assertEqual(native_mock.call_count, 1)
        self.assertEqual(tt_mock.call_count, 1)
        self.assertEqual(gn_mock.call_count, 1)
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["candidate_selection"]["family"], "qwen36")
        self.assertEqual(plan["candidate_selection"]["suggested_label"], "Qwen3.6-35B-A3B-Test")

    def test_plan_import_falls_back_when_inspect_metadata_is_monkeypatched(self):
        python_meta = gguf_preflight.inspect_metadata(self.fixture_path)
        with mock.patch.object(models, "inspect_metadata", return_value=python_meta) as im_mock, \
                mock.patch.object(gguf_preflight, "tensor_types", wraps=gguf_preflight.tensor_types) as tt_mock, \
                mock.patch.object(gguf_preflight, "general_name", wraps=gguf_preflight.general_name) as gn_mock:
            plan = models.plan_import(str(self.fixture_path))

        self.assertEqual(im_mock.call_count, 1)
        self.assertEqual(tt_mock.call_count, 1)
        self.assertEqual(gn_mock.call_count, 1)
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["candidate_selection"]["family"], "qwen36")
        self.assertEqual(plan["candidate_selection"]["suggested_label"], "Qwen3.6-35B-A3B-Test")


if __name__ == "__main__":
    unittest.main()
