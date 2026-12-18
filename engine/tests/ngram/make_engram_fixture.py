#!/usr/bin/env python3
"""Generate a synthetic .strata v1.0 EngramShard fixture for hy4_engram_reader_test.

Writes 2 x 4 KiB pages (80 rows x 100 B/row: 4 B float32 scale + 96 B int8 values,
padded to 4096 B per page) into Section 4 with PROFILE_ENGRAM_SHARD.
Uses only stdlib, numpy, and zstandard (via tools/squant/strata_format.py).
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools"))
from squant.strata_format import (  # noqa: E402
    PAGE_SIZE,
    PROFILE_ENGRAM_SHARD,
    StrataWriter,
    verify_strata_file,
)

ROW_DIM = 96
ROW_BYTES = 100       # 4 B float32 scale + 96 B int8
ROWS_PER_PAGE = 40    # floor(4096 / 100) = 40 whole rows/page
NUM_PAGES = 2         # covers row IDs 0..79 (test fetches {0, 1, 39, 40, 41, 79})


def build_engram_fixture(out_path: Path) -> None:
    rng = np.random.default_rng(20261217)
    sec4 = bytearray()
    for _ in range(NUM_PAGES):
        page = bytearray(PAGE_SIZE)
        for slot in range(ROWS_PER_PAGE):
            scale = float(rng.uniform(0.01, 0.25))
            q = rng.integers(-127, 128, size=ROW_DIM, dtype=np.int8)
            off = slot * ROW_BYTES
            page[off : off + 4] = struct.pack("<f", scale)
            page[off + 4 : off + ROW_BYTES] = q.tobytes()
        sec4.extend(page)

    manifest = {
        "model_type": "hy_v4_flash_engram_fixture",
        "format": "Q8_INT8_SCALE_F32",
        "row_dim": ROW_DIM,
        "row_bytes": ROW_BYTES,
        "rows_per_4k_page": ROWS_PER_PAGE,
        "total_rows": NUM_PAGES * ROWS_PER_PAGE,
        "total_pages": NUM_PAGES,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = StrataWriter(
        str(out_path),
        profile=PROFILE_ENGRAM_SHARD,
        engram_shard_sha256=hashlib.sha256(bytes(sec4)).digest(),
    )
    writer.write_manifest(manifest)
    writer.write_section_bytes(1, b"\x00" * PAGE_SIZE)
    writer.write_section_bytes(2, b"\x00" * PAGE_SIZE)
    writer.write_section_bytes(3, b"\x00" * PAGE_SIZE)
    writer.write_section_bytes(4, bytes(sec4))
    writer.write_section_bytes(5, b"\x00" * PAGE_SIZE)
    writer.finalize()
    verify_strata_file(str(out_path), verify_hashes=True)
    print(f"Wrote & verified synthetic EngramShard fixture -> {out_path} ({out_path.stat().st_size} B)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output path for synthetic engram .strata fixture")
    args = ap.parse_args()
    build_engram_fixture(Path(args.out))
