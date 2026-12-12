"""Qwen3.6-35B-A3B's context against the card's memory (GitHub #5715, strata_control/own_path_fit.py): the per-token figure the engine really
allocates, the formula's inputs where setup, the start and the app read them, and what it says about the field logs it was derived from."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import setup
from strata_control import own_path_fit as F

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT.parent / "engine" / "src" / "qwen35" / "q36_engine.cu"
POLICY = ROOT.parent / "engine" / "include" / "strata" / "qwen35" / "memory_policy.hpp"
Q4 = F.inputs("qwen3.6-35b-a3b", "UD-Q4_K_XL")
Q6 = F.inputs("qwen3.6-35b-a3b", "UD-Q6_K_XL")


class PerToken(unittest.TestCase):
    def test_one_session_takes_its_fp32_cache_and_the_shared_fp16_copy(self):
        fam = setup.OWN_PATH_FAMILIES["qwen36"]
        self.assertEqual(fam["kv_bytes_per_token"], 45056)                 # a session's (a parallel slot's) K / V: unchanged
        self.assertEqual(F.BYTES_PER_TOKEN, fam["kv_bytes_per_token"] + 2048)
        self.assertEqual(F.BYTES_PER_TOKEN, 47104)
        self.assertAlmostEqual(F.cache_gib(32768), 1.4375)

    def test_the_figure_follows_the_engines_allocations(self):
        src = ENGINE.read_text(encoding="utf-8")
        pol = POLICY.read_text(encoding="utf-8")
        # the session's K and V: one push_attn per attention layer and one for the MTP block, each a K and a V of vcells cells
        # per KV head.  vcells is the full context on the default path; only --kv-resident (opt-in) keeps fewer cells on the card,
        # so the figure is the most that path can take.
        self.assertIn("const size_t vcells = (size_t) (kv_stream_on ? kv_vram_cells : ctx);", src)
        self.assertEqual(len(re.findall(r"ss\.([kv])c\.push_back\(kv_alloc_vram\(HKV, vcells, HD, (?:false|true)\)\)", src)), 2)
        self.assertRegex(src, r"if \(L\.attn\) \{\s*push_attn\(\);")
        self.assertIn("if (m->has_mtp) push_attn();", src)
        self.assertEqual(src.count("push_attn();"), 2)
        # the default --kv is fp32 and goes through dalloc (n_head_kv x cells x head_dim floats) with no scale buffers
        self.assertIn("int kv_mode = KV_FP32;", src)
        self.assertIn("if (kv_mode == KV_FP32) return dalloc(n_head_kv * cells * head_dim);", src)
        for fn in ("kv_k_row_bytes", "kv_v_row_bytes"):
            body = pol[pol.index("inline size_t " + fn + "("):]
            self.assertIn("case KV_FP32: return head_dim * 4;", body[:body.index("}\n}")])
        for fn in ("kv_k_scale_bytes", "kv_v_scale_bytes"):
            body = pol[pol.index("inline size_t " + fn + "("):]
            body = body[:body.index("}\n}")]
            self.assertNotIn("KV_FP32", body)
            self.assertIn("default:      return 0;", body)
        # one fp16 copy of K and V at the full context (the streamed tile only under --kv-resident)
        self.assertIn("const size_t k16_cells = (size_t) (kv_stream_on ? kv_tile_cells : ctx);", src)
        self.assertEqual(len(re.findall(r"[kv]16 = dalloc_t<__half>\(\(size_t\) g\.n_head_kv \* k16_cells \* g\.head_dim\)", src)), 2)

    def test_inputs_for_the_sizes_and_nothing_for_other_models(self):
        self.assertEqual(Q4, {"bytes_per_token": 47104, "fixed_gb": round(8.55 + 1256 / 1024 + 0.07e9 / 2 ** 30, 4)})
        self.assertEqual(F.inputs("qwen3.6-35b-a3b", "Q8_0"), Q6)
        self.assertIsNone(F.inputs("qwen3.6-35b-a3b", "UD-Q2_K"))
        self.assertIsNone(F.inputs("some-feed-model", "UD-Q4_K_XL"))
        self.assertEqual(F.from_model_name("qwen3.6-35b-a3b-ud-q4_k_xl"), Q4)
        self.assertEqual(F.from_model_name("qwen3.6-35b-a3b-q8_0"), Q6)
        self.assertIsNone(F.from_model_name("qwen3.8-flash-next-iq3_s"))
        self.assertIsNone(F.from_model_name(None))
        for name in ("qwen36",):
            self.assertEqual(setup.OWN_PATH_FAMILIES[name]["name"], F.FAMILY_NAME)
            self.assertEqual(sorted(setup.OWN_PATH_FAMILIES[name]["models"]), sorted(F.HYBRID_MIN_GIB))


class FieldLogs(unittest.TestCase):
    """The starts the figures were derived from and checked against (card memory as nvidia-smi gives it, GiB)."""

    def test_rtx_5070_12gb_5715(self):
        self.assertTrue(F.fits(Q4, 11.94, 32768))          # ran (VRAM 10.5 / 12 GB)
        self.assertFalse(F.fits(Q4, 11.94, 65536))         # "not enough VRAM left for the hybrid experts' buffers"
        self.assertFalse(F.fits(Q4, 11.94, 131072))        # the bare out-of-memory line

    def test_rtx_5060ti_16gb_3303(self):
        self.assertTrue(F.fits(Q4, 15.93, 100000))         # started, 3.93 GiB free
        self.assertFalse(F.fits(Q4, 15.93, 262144))        # out of memory

    def test_rtx_3060_12gb_q6_3687(self):
        self.assertTrue(F.fits(Q6, 12.0, 32768))           # started
        self.assertFalse(F.fits(Q6, 12.0, 131072))         # 1760 MiB needed, 0 free

    def test_rtx_3080_10gb_q8_2747(self):
        self.assertFalse(F.fits(F.inputs("qwen3.6-35b-a3b", "Q8_0"), 10.0, 32768))   # the staging pair failed


if __name__ == "__main__":
    unittest.main()
