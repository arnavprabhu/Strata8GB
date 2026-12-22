"""Cross-layer parity check for the four GGUF tensor geometry tables.

Validates that:
  1. tools/gguf_type_geometry.json (canonical 43-type contract)
  2. terminal/tools/gguf_reader.py (GGML_TYPES + BLOCK_GEOMETRY)
  3. app/host/server/gguf.mjs (tensorSizes)
  4. engine/include/strata/artifact/gguf_reader.hpp (gguf_type_name + block_geometry)
  5. terminal/crates/strata-gguf-preflight/src/lib.rs (ggml_type_geometry)

all agree on the exact same GGUF type IDs, canonical names (where named),
block element counts, and block byte sizes. Uses only the Python standard
library so it runs in every CI environment (including jobs without Node,
Rust, or CMake installed).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTRACT_PATH = ROOT / "tools" / "gguf_type_geometry.json"
NODE_GGUF_PATH = ROOT / "app" / "host" / "server" / "gguf.mjs"
CPP_GGUF_PATH = ROOT / "engine" / "include" / "strata" / "artifact" / "gguf_reader.hpp"
PY_GGUF_PATH = ROOT / "terminal" / "tools" / "gguf_reader.py"
RUST_GGUF_PATH = ROOT / "terminal" / "crates" / "strata-gguf-preflight" / "src" / "lib.rs"


def load_contract() -> dict[int, tuple[str, int, int]]:
    raw = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if raw.get("schema") != 1:
        raise AssertionError(f"unexpected schema in {CONTRACT_PATH}: {raw.get('schema')!r}")
    entries = raw.get("types")
    if not isinstance(entries, list) or not entries:
        raise AssertionError(f"{CONTRACT_PATH} must define a non-empty 'types' list")
    out: dict[int, tuple[str, int, int]] = {}
    prev_id = -1
    seen_names: set[str] = set()
    for item in entries:
        tid = item["id"]
        name = item["name"]
        elems = item["block_elements"]
        nbytes = item["block_bytes"]
        if not (isinstance(tid, int) and tid >= 0 and tid > prev_id):
            raise AssertionError(f"contract IDs must be strictly increasing non-negative ints: {item}")
        if not (isinstance(name, str) and name and name not in seen_names):
            raise AssertionError(f"contract names must be unique non-empty strings: {item}")
        if not (isinstance(elems, int) and elems > 0 and isinstance(nbytes, int) and nbytes > 0):
            raise AssertionError(f"contract block sizes must be positive ints: {item}")
        prev_id = tid
        seen_names.add(name)
        out[tid] = (name, elems, nbytes)
    return out


def load_python_table() -> tuple[dict[int, tuple[str, int, int]], dict[int, str], dict[str, tuple[int, int]]]:
    mod_name = "strata_gguf_reader_parity"
    spec = importlib.util.spec_from_file_location(mod_name, PY_GGUF_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    ggml_types: dict[int, str] = dict(mod.GGML_TYPES)
    block_geom: dict[str, tuple[int, int]] = dict(mod.BLOCK_GEOMETRY)
    supported: dict[int, tuple[str, int, int]] = {}
    for tid, name in ggml_types.items():
        if name in block_geom:
            elems, nbytes = block_geom[name]
            supported[tid] = (name, elems, nbytes)
    return supported, ggml_types, block_geom


def parse_node_tensor_sizes(path: pathlib.Path = NODE_GGUF_PATH) -> dict[int, tuple[int, int]]:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"const\s+tensorSizes\s*=\s*\{([^}]*)\}\s*;", text)
    if not m:
        raise AssertionError(f"could not locate tensorSizes in {path}")
    body = m.group(1)
    # Strip JS comments if any.
    body = re.sub(r"//[^\n]*", "", body)
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    out: dict[int, tuple[int, int]] = {}
    pos = 0
    entry_re = re.compile(r"\s*(\d+)\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*(?:,|$)")
    while pos < len(body):
        if not body[pos:].strip():
            break
        em = entry_re.match(body, pos)
        if not em:
            raise AssertionError(f"unparsed tensorSizes entry in {path} near: {body[pos:pos + 40]!r}")
        tid, elems, nbytes = int(em.group(1)), int(em.group(2)), int(em.group(3))
        if tid in out:
            raise AssertionError(f"duplicate type ID {tid} in {path}")
        out[tid] = (elems, nbytes)
        pos = em.end()
    return out


def _extract_braced_function_body(text: str, signature_regex: str, path: pathlib.Path) -> str:
    m = re.search(signature_regex, text)
    if not m:
        raise AssertionError(f"could not locate {signature_regex!r} in {path}")
    start = text.index("{", m.end() - 1)
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx]
    raise AssertionError(f"unbalanced braces in {path} for {signature_regex!r}")


def _strip_cpp_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def parse_cpp_gguf_type_names(path: pathlib.Path = CPP_GGUF_PATH) -> dict[int, str]:
    text = path.read_text(encoding="utf-8")
    body = _strip_cpp_comments(
        _extract_braced_function_body(text, r"inline\s+const\s+char\*\s+gguf_type_name\s*\([^)]*\)\s*\{", path)
    )
    out: dict[int, str] = {}
    pending: list[int] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("switch") or line in ("{", "}"):
            continue
        if line.startswith("default:"):
            pending.clear()
            continue
        cm = re.fullmatch(r"case\s+(\d+)\s*:(.*)", line)
        if cm:
            tid = int(cm.group(1))
            if tid in out or tid in pending:
                raise AssertionError(f"duplicate case {tid} in gguf_type_name() in {path}")
            pending.append(tid)
            rest = cm.group(2).strip()
            if not rest:
                continue
            line = rest
        rm = re.fullmatch(r'return\s+"([^"]+)"\s*;', line)
        if rm:
            if pending:
                for tid in pending:
                    out[tid] = rm.group(1)
                pending.clear()
            continue
        raise AssertionError(f"unparsed line in gguf_type_name() in {path}: {line!r}")
    if pending:
        raise AssertionError(f"dangling case labels in gguf_type_name(): {pending}")
    return out


def parse_cpp_block_geometry(path: pathlib.Path = CPP_GGUF_PATH) -> dict[int, tuple[int, int]]:
    text = path.read_text(encoding="utf-8")
    body = _strip_cpp_comments(
        _extract_braced_function_body(text, r"inline\s+bool\s+block_geometry\s*\([^)]*\)\s*\{", path)
    )
    out: dict[int, tuple[int, int]] = {}
    pending: list[int] = []
    elems: int | None = None
    nbytes: int | None = None
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("switch") or line in ("{", "}"):
            continue
        if line.startswith("default:"):
            pending.clear()
            elems = nbytes = None
            continue
        cm = re.fullmatch(r"case\s+(\d+)\s*:", line)
        if cm:
            tid = int(cm.group(1))
            if tid in out or tid in pending:
                raise AssertionError(f"duplicate case {tid} in block_geometry() in {path}")
            pending.append(tid)
            continue
        em = re.fullmatch(r"elems\s*=\s*(\d+)\s*;", line)
        if em:
            elems = int(em.group(1))
            continue
        bm = re.fullmatch(r"bytes\s*=\s*(\d+)\s*;", line)
        if bm:
            nbytes = int(bm.group(1))
            continue
        if line == "return true;":
            if not pending or elems is None or nbytes is None:
                raise AssertionError(f"incomplete case before return true in block_geometry(): {pending}")
            for tid in pending:
                out[tid] = (elems, nbytes)
            pending.clear()
            elems = nbytes = None
            continue
        if line == "return false;":
            pending.clear()
            elems = nbytes = None
            continue
        raise AssertionError(f"unparsed line in block_geometry() in {path}: {line!r}")
    if pending:
        raise AssertionError(f"dangling case labels in block_geometry(): {pending}")
    return out


def parse_rust_ggml_type_geometry(path: pathlib.Path = RUST_GGUF_PATH) -> dict[int, tuple[str, int, int]]:
    text = path.read_text(encoding="utf-8")
    body = _extract_braced_function_body(
        text, r"fn\s+ggml_type_geometry\s*\([^)]*\)\s*->\s*Option<[^>]+>\s*\{", path
    )
    body = re.sub(r"//[^\n]*", "", body)
    mm = re.search(r"match\s+type_id\s*\{(.*)\}", body, flags=re.S)
    if not mm:
        raise AssertionError(f"could not locate match type_id in {path}")
    out: dict[int, tuple[str, int, int]] = {}
    for raw_line in mm.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("_ =>"):
            continue
        am = re.fullmatch(r'(\d+)\s*=>\s*Some\(\(\s*"([^"]+)"\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\)\s*,?', line)
        if not am:
            raise AssertionError(f"unparsed match arm in ggml_type_geometry() in {path}: {line!r}")
        tid, name, elems, nbytes = int(am.group(1)), am.group(2), int(am.group(3)), int(am.group(4))
        if tid in out:
            raise AssertionError(f"duplicate type ID {tid} in {path}")
        out[tid] = (name, elems, nbytes)
    return out


class GgufTypeGeometryParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract()

    def test_contract_has_43_types(self):
        self.assertEqual(len(self.contract), 43)
        self.assertEqual(self.contract[41], ("Q1_0", 128, 18))
        self.assertEqual(self.contract[43], ("F8_E4M3", 1, 1))
        for tid in range(143, 150):
            self.assertIn(tid, self.contract)

    def test_python_matches_contract(self):
        py_table, ggml_types, block_geom = load_python_table()
        self.assertEqual(ggml_types.get(41), "Q1_0", "GGML_TYPES[41] must map to Q1_0")
        # Every BLOCK_GEOMETRY entry must be reachable via GGML_TYPES.
        known_names = set(ggml_types.values())
        orphans = set(block_geom) - known_names
        self.assertEqual(orphans, set(), f"BLOCK_GEOMETRY entries missing from GGML_TYPES: {orphans}")
        self.assertEqual(py_table, self.contract)

    def test_node_matches_contract(self):
        node_table = parse_node_tensor_sizes()
        expected = {tid: (elems, nbytes) for tid, (_name, elems, nbytes) in self.contract.items()}
        self.assertEqual(node_table, expected)

    def test_cpp_matches_contract(self):
        cpp_names = parse_cpp_gguf_type_names()
        cpp_geom = parse_cpp_block_geometry()
        expected_names = {tid: name for tid, (name, _elems, _nbytes) in self.contract.items()}
        expected_geom = {tid: (elems, nbytes) for tid, (_name, elems, nbytes) in self.contract.items()}
        self.assertEqual(cpp_names, expected_names)
        self.assertEqual(cpp_geom, expected_geom)

    def test_rust_matches_contract(self):
        rust_table = parse_rust_ggml_type_geometry()
        self.assertEqual(rust_table, self.contract)


if __name__ == "__main__":
    unittest.main()
