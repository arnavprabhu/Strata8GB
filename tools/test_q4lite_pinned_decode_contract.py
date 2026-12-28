"""Static contract tests for pinned decode-loop transfers in Q4Lite.

Audits engine/src/q4lite/q4_engine.cu and engine/src/q4lite/q4_mixers_fn.cu to
ensure every hot decode-loop cudaMemcpyAsync uses cudaMallocHost-pinned memory:
  1. I.ple_host and I.pre_host are pinned float* buffers (not std::vector<float>),
     swapped via O(1) pointer swap, and freed via cudaFreeHost before stream destroy.
  2. Engine control fields (h_p0, h_fin, bslot, bpos, h_ple_seed_idx) and caller
     staging slots (h_ids, h_argmax, h_keep, h_next_tok) are pinned via
     cudaMallocHost / halloc and freed via cudaFreeHost before stream destroy.
  3. I.h_logits_stage is lazily allocated via cudaMallocHost on first host-logits
     request (not eagerly in Q4Engine::init), clears CUDA error state with
     cudaGetLastError() on allocation failure and falls back cleanly, and is freed
     via cudaFreeHost before stream destroy.
  4. Zero decode-loop cudaMemcpyAsync sites pass pageable stack/struct/vector or
     raw caller pointers (ids, argmax_out, &keep, &next_tok, &I.h_p0, &I.h_fin,
     I.bslot.data(), I.bpos.data(), I.ple_host.data(), I.h_ple_seed_idx.data(),
     or raw logits->data() / host without ensure_logits_stage).
  5. Mixers::batch_prepare_dev in q4_mixers_fn.cu is invoked with pinned I.bslot
     and I.bpos pointers.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("STRATA_CONTRACT_ROOT") or Path(__file__).resolve().parent.parent)
Q4_ENGINE_CU = ROOT / "engine" / "src" / "q4lite" / "q4_engine.cu"
Q4_MIXERS_FN_CU = ROOT / "engine" / "src" / "q4lite" / "q4_mixers_fn.cu"


def extract_function_body(src: str, func_sig_pattern: str) -> str:
    """Return the C++/CUDA definition body matching func_sig_pattern."""
    pat = re.compile(func_sig_pattern)
    for m in pat.finditer(src):
        pos = m.end() - 1
        brace = src.find("{", pos)
        if brace == -1:
            continue
        depth = 0
        for i in range(brace, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    return src[m.start() : i + 1]
    return ""


def audit_q4lite_pinned_decode(engine_src: str, mixers_src: str) -> list[str]:
    """Return a list of contract violation IDs (empty means PASS)."""
    errors: list[str] = []

    impl_body = extract_function_body(engine_src, r"struct\s+Q4Engine::Impl\b[^{]*\{")
    init_body = extract_function_body(engine_src, r"bool\s+Q4Engine::init\s*\([^)]*\)\s*\{")
    destroy_body = extract_function_body(engine_src, r"void\s+Q4Engine::destroy\s*\([^)]*\)\s*\{")
    forward_body = extract_function_body(engine_src, r"bool\s+Q4Engine::forward\s*\([^)]*\)\s*\{")
    spec_logits_body = extract_function_body(engine_src, r"bool\s+Q4Engine::spec_logits\s*\([^)]*\)\s*\{")
    spec_commit_body = extract_function_body(engine_src, r"bool\s+Q4Engine::spec_commit_keep\s*\([^)]*\)\s*\{")

    if not impl_body:
        return ["MISSING_IMPL_STRUCT"]
    if not init_body:
        return ["MISSING_INIT"]
    if not destroy_body:
        return ["MISSING_DESTROY"]
    if not forward_body:
        return ["MISSING_FORWARD"]
    if not spec_logits_body:
        return ["MISSING_SPEC_LOGITS"]
    if not spec_commit_body:
        return ["MISSING_SPEC_COMMIT_KEEP"]

    # 1. Pageable container/scalar declarations must not reappear in Q4Engine::Impl.
    forbidden_impl_decls = [
        ("PAGEABLE_PLE_HOST_DECL", r"\bstd::vector\s*<\s*float\s*>\s+ple_host\b"),
        ("PAGEABLE_PRE_HOST_DECL", r"\bstd::vector\s*<\s*float\s*>\s+pre_host\b"),
        ("PAGEABLE_BSLOT_DECL", r"\bstd::vector\s*<\s*int\s*>\s+bslot\b"),
        ("PAGEABLE_BPOS_DECL", r"\bstd::vector\s*<\s*int\s*>\s+bpos\b"),
        ("PAGEABLE_PLE_SEED_IDX_DECL", r"\bstd::vector\s*<\s*int\s*>\s+h_ple_seed_idx\b"),
        ("PAGEABLE_H_P0_DECL", r"\bint\s+h_p0\s*="),
        ("PAGEABLE_H_FIN_DECL", r"\bint\s+h_fin\s*="),
    ]
    for code, rx in forbidden_impl_decls:
        if re.search(rx, impl_body):
            errors.append(code)

    # 2. Pinned allocations in Q4Engine::init (and lazy-only for h_logits_stage).
    required_init_allocs = [
        ("MISSING_PLE_HOST_PIN_ALLOC", r"\bhalloc\s*\(\s*&I\.ple_host\b"),
        ("MISSING_PRE_HOST_PIN_ALLOC", r"\bhalloc\s*\(\s*&I\.pre_host\b"),
        ("MISSING_PLE_SEED_IDX_PIN_ALLOC", r"\bhalloc\s*\(\s*&I\.h_ple_seed_idx\b"),
        ("MISSING_CTRL_SLAB_PIN_ALLOC", r"\bhalloc\s*\(\s*&I\.h_ctrl_slab\b"),
    ]
    for code, rx in required_init_allocs:
        if not re.search(rx, init_body):
            errors.append(code)

    if re.search(r"h_logits_stage", init_body):
        errors.append("EAGER_LOGITS_STAGE_IN_INIT")

    # 3. Lazy h_logits_stage allocator must use cudaMallocHost + cudaGetLastError fallback.
    if not re.search(r"cudaMallocHost\s*\([^;]*h_logits_stage", impl_body):
        errors.append("MISSING_LAZY_LOGITS_STAGE_MALLOC_HOST")
    if not re.search(r"cudaGetLastError\s*\(\s*\)", impl_body):
        errors.append("MISSING_LAZY_LOGITS_STAGE_ERROR_CLEAR")

    # 4. All pinned buffers must be freed via cudaFreeHost in destroy() BEFORE cudaStreamDestroy(I.s).
    stream_destroy_pos = destroy_body.find("cudaStreamDestroy(I.s)")
    if stream_destroy_pos == -1:
        errors.append("MISSING_STREAM_DESTROY")
    else:
        before_stream_destroy = destroy_body[:stream_destroy_pos]
        for field in ("ple_host", "pre_host", "h_ple_seed_idx", "h_ctrl_slab", "h_logits_stage"):
            if not re.search(rf"\bcudaFreeHost\s*\(\s*I\.{field}\s*\)", before_stream_destroy):
                errors.append(f"MISSING_FREE_HOST_BEFORE_STREAM_DESTROY:{field}")

    # 5. O(1) pointer swap for ple_host / pre_host.
    if not re.search(r"\bstd::swap\s*\(\s*I\.ple_host\s*,\s*I\.pre_host\s*\)", forward_body):
        errors.append("MISSING_PLE_HOST_POINTER_SWAP")

    # 6. No pageable pointers passed to cudaMemcpyAsync in decode paths.
    forbidden_memcpy_patterns = [
        ("PAGEABLE_IDS_H2D", r"cudaMemcpyAsync\s*\(\s*I\.d_ids\s*,\s*ids\s*,"),
        ("PAGEABLE_LOGITS_D2H", r"cudaMemcpyAsync\s*\(\s*logits->data\s*\(\s*\)"),
        ("PAGEABLE_PLE_HOST_H2D", r"cudaMemcpyAsync\s*\(\s*I\.ple_emb\s*,\s*I\.ple_host\.data\s*\(\s*\)"),
        ("PAGEABLE_PLE_SEED_H2D", r"cudaMemcpyAsync\s*\(\s*I\.d_ple_seed_idx\s*,\s*I\.h_ple_seed_idx\.data\s*\(\s*\)"),
        ("PAGEABLE_P0_H2D", r"cudaMemcpyAsync\s*\(\s*I\.d_p0\s*,\s*&I\.h_p0\b"),
        ("PAGEABLE_FIN_D2H", r"cudaMemcpyAsync\s*\(\s*&I\.h_fin\s*,\s*I\.d_fin\b"),
        ("PAGEABLE_BSLOT_H2D", r"cudaMemcpyAsync\s*\(\s*I\.d_bslot\s*,\s*I\.bslot\.data\s*\(\s*\)"),
        ("PAGEABLE_ARGMAX_D2H", r"cudaMemcpyAsync\s*\(\s*argmax_out\s*,\s*I\.d_argmax\b"),
        ("PAGEABLE_KEEP_H2D", r"cudaMemcpyAsync\s*\(\s*I\.d_keep\s*,\s*&keep\b"),
        ("PAGEABLE_NEXT_TOK_H2D", r"cudaMemcpyAsync\s*\([^,]*,\s*&next_tok\b"),
        ("PAGEABLE_COND_PARAMS_H2D", r"cudaMemcpyAsync\s*\(\s*I\.d_cond_params\s*,\s*hparams\b"),
        ("PAGEABLE_COND_STOPS_H2D", r"cudaMemcpyAsync\s*\(\s*I\.d_cond_stops\s*,\s*I\.cond_stops_host\b"),
        ("PAGEABLE_COND_STATE_D2H", r"cudaMemcpyAsync\s*\(\s*hstate\s*,\s*I\.d_cond_state\b"),
    ]
    for code, rx in forbidden_memcpy_patterns:
        if re.search(rx, engine_src):
            errors.append(code)

    # 7. Verify spec_logits routes through ensure_logits_stage (never raw `cudaMemcpyAsync(host, I.lg, ...)`).
    if re.search(r"cudaMemcpyAsync\s*\(\s*host\s*,\s*I\.lg\b", spec_logits_body):
        errors.append("PAGEABLE_SPEC_LOGITS_D2H")
    if "ensure_logits_stage" not in spec_logits_body:
        errors.append("MISSING_SPEC_LOGITS_STAGE")

    # 8. Verify copy_selected_logits_d2h routes through ensure_logits_stage.
    if "ensure_logits_stage" not in forward_body:
        errors.append("MISSING_FORWARD_LOGITS_STAGE")

    # 9. Verify spec_commit_keep uses pinned I.h_keep and I.h_next_tok.
    if not re.search(r"cudaMemcpyAsync\s*\(\s*I\.d_keep\s*,\s*I\.h_keep\b", spec_commit_body):
        errors.append("MISSING_PINNED_KEEP_H2D")
    if not re.search(r"cudaMemcpyAsync\s*\(\s*I\.d_argmax\s*\+\s*\(\s*keep\s*-\s*1\s*\)\s*,\s*I\.h_next_tok\b", spec_commit_body):
        errors.append("MISSING_PINNED_NEXT_TOK_H2D")

    # 10. Verify Mixers::batch_prepare_dev receives pinned I.bslot and I.bpos.
    if not re.search(r"I\.mix->batch_prepare_dev\s*\(\s*I\.bslot\s*,\s*I\.bpos\s*,", forward_body):
        errors.append("BATCH_PREPARE_DEV_NOT_PINNED")
    if mixers_src and not re.search(
        r"cudaMemcpyAsync\s*\(\s*d_bslot_\s*,\s*slots_of\b.*cudaMemcpyAsync\s*\(\s*d_bpos_\s*,\s*pos_of\b",
        mixers_src,
        re.DOTALL,
    ):
        errors.append("MISSING_MIXERS_BATCH_PREPARE_DEV_COPIES")

    return errors


class TestQ4LitePinnedDecodeContract(unittest.TestCase):
    def test_repo_sources_satisfy_contract(self) -> None:
        engine_src = Q4_ENGINE_CU.read_text(encoding="utf-8")
        mixers_src = Q4_MIXERS_FN_CU.read_text(encoding="utf-8")
        errors = audit_q4lite_pinned_decode(engine_src, mixers_src)
        self.assertEqual(errors, [], f"Pinned decode contract violations: {errors}")

    def test_catches_reverted_pageable_ids(self) -> None:
        engine_src = Q4_ENGINE_CU.read_text(encoding="utf-8")
        mixers_src = Q4_MIXERS_FN_CU.read_text(encoding="utf-8")
        broken = engine_src.replace(
            "cudaMemcpyAsync(I.d_ids, I.h_ids,",
            "cudaMemcpyAsync(I.d_ids, ids,",
            1,
        )
        self.assertIn("PAGEABLE_IDS_H2D", audit_q4lite_pinned_decode(broken, mixers_src))

    def test_catches_reverted_pageable_argmax(self) -> None:
        engine_src = Q4_ENGINE_CU.read_text(encoding="utf-8")
        mixers_src = Q4_MIXERS_FN_CU.read_text(encoding="utf-8")
        broken = engine_src.replace(
            "cudaMemcpyAsync(I.h_argmax, I.d_argmax,",
            "cudaMemcpyAsync(argmax_out, I.d_argmax,",
            1,
        )
        self.assertIn("PAGEABLE_ARGMAX_D2H", audit_q4lite_pinned_decode(broken, mixers_src))

    def test_catches_reverted_spec_logits_direct_host(self) -> None:
        engine_src = Q4_ENGINE_CU.read_text(encoding="utf-8")
        mixers_src = Q4_MIXERS_FN_CU.read_text(encoding="utf-8")
        broken = engine_src.replace(
            "cudaMemcpyAsync(dst, I.lg, bytes,",
            "cudaMemcpyAsync(host, I.lg, bytes,",
            1,
        )
        self.assertIn("PAGEABLE_SPEC_LOGITS_D2H", audit_q4lite_pinned_decode(broken, mixers_src))

    def test_catches_missing_cuda_free_host(self) -> None:
        engine_src = Q4_ENGINE_CU.read_text(encoding="utf-8")
        mixers_src = Q4_MIXERS_FN_CU.read_text(encoding="utf-8")
        broken = engine_src.replace("cudaFreeHost(I.h_ctrl_slab)", "// leaked", 1)
        self.assertIn(
            "MISSING_FREE_HOST_BEFORE_STREAM_DESTROY:h_ctrl_slab",
            audit_q4lite_pinned_decode(broken, mixers_src),
        )


if __name__ == "__main__":
    unittest.main()
