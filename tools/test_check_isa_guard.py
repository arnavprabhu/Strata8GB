"""Tests for tools/check_isa_guard.py's policy (#795): which functions may hold wider-ISA instructions.  No binary, no GPU.

    python -m unittest tools.test_check_isa_guard
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa_guard as G  # noqa: E402


class WideInstruction(unittest.TestCase):
    def test_evex_prefix_is_wide(self):
        self.assertTrue(G.is_wide(0x62, "vmovups", "zmm0, zmmword ptr [rcx]"))
        self.assertTrue(G.is_wide(0x62, "vpmullq", "xmm0, xmm0, xmm6"))      # EVEX with xmm0-15 operands only

    def test_vex_avx2_is_not(self):
        self.assertFalse(G.is_wide(0xC4, "vpinsrd", "xmm1, xmm1, dword ptr [r13 + r9*4 + 0x405fc0], 3"))
        self.assertFalse(G.is_wide(0xC5, "vmovdqu", "ymm0, ymmword ptr [r14]"))

    def test_avx_vnni_and_registers_above_15(self):
        self.assertTrue(G.is_wide(0xC4, "vpdpbusd", "ymm0, ymm1, ymm2"))
        self.assertTrue(G.is_wide(0xC5, "vpxor", "ymm17, ymm17, ymm17"))
        self.assertTrue(G.is_wide(0xC5, "kmovb", "k1, eax"))


class Policy(unittest.TestCase):
    def test_kernel_in_an_anonymous_namespace_of_a_wide_file_is_fine(self):
        self.assertIsNone(G.judge("??$gu_rows@$0BA@$00@?A0xa1d599f5@cpu@kernels@strata@@YAXXZ",
                                  "strata_kernels_cpu:iq_avx512.cpp.obj", "", False, False, False))
        self.assertIsNone(G.judge("strata::kernels::cpu::(anonymous namespace)::gu_rows<18, 1>(int)", None, "", False,
                                  False, True))

    def test_trellis_rows_entry_point_is_fine(self):
        """#3358: tq_avx512.cpp's rows function is behind cpu_avx512_ok() like the other wide kernels."""
        name = "strata::kernels::cpu::tq_detail::tq_rows_avx512(int, unsigned char const*, unsigned long, int)"
        self.assertIsNone(G.judge(name, "tq_avx512.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge(name, "tq_cpu.cpp.o", "", False, False, True))      # the same code elsewhere is not

    def test_listed_public_entry_point_is_fine(self):
        self.assertIsNone(G.judge("?act_quant_q8_1@cpu@kernels@strata@@YAXPEBMHAEAUActQ@123@@Z",
                                  "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))

    def test_the_probe_must_not_be_wide(self):
        self.assertIsNotNone(G.judge("?cpu_features@cpu@kernels@strata@@YA?AUCpuFeatures@123@XZ",
                                     "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::cpu_features()", None, "", False, False, True))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::iq512_supported(int)", None, "", False, False, True))

    def test_weak_symbol_is_a_violation_even_in_a_wide_file(self):
        why = G.judge("std::vector<float, std::allocator<float> >::_M_realloc_insert(float const&)", None, "", False,
                      True, True)
        self.assertIn("weak", why)

    def test_wide_code_in_another_object_is_a_violation(self):
        self.assertIsNotNone(G.judge("?f@@YAXXZ", "strata_kernels_cpu:pool.cpp.obj", "", False, False, False))

    def test_msvc_vectorizer_guard_is_accepted(self):
        self.assertIsNone(G.judge("?bench@@YAHXZ", "iq_avx2_parity.cpp.obj", "", True, False, False))

    def test_strata_quant_avx512_kernels_allowed_only_in_wide_objects(self):
        dot_sym = "strata::quant::avx512::dot_q4_K_q8_K_zmm(int, float*, void const*, void const*)"
        act_sym = "strata::quant::avx512::quantize_q8_K_avx512(float const*, void*, long)"
        sk_sym = "strata::quant::sk::avx512::dot_sk_q8_1_row(unsigned char const*, strata::quant::SkCode, strata::quant::BlockQ8_1_G64 const*, unsigned long)"
        self.assertIsNone(G.judge(dot_sym, "dot_avx512.cpp.o", "", False, False, True))
        self.assertIsNone(G.judge(act_sym, "act_avx512.cpp.o", "", False, False, True))
        self.assertIsNone(G.judge(sk_sym, "sk_codecs_avx512.cpp.o", "", False, False, True))
        # Same kernel names in non-wide quant objects must fail.
        self.assertIsNotNone(G.judge(dot_sym, "dot_avx2.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge(dot_sym, "dot_generic.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge(act_sym, "act_avx2.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge(sk_sym, "sk_codecs_base.cpp.o", "", False, False, True))

    def test_strata_quant_registration_and_weak_symbols_rejected(self):
        self.assertIsNotNone(G.judge("strata::quant::avx512_dot_table()", "dot_avx512.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge("strata::quant::avx512_dot_x4_table()", "dot_avx512.cpp.o", "", False, False, True))
        self.assertIsNotNone(G.judge("strata::quant::avx512_act_table()", "act_avx512.cpp.o", "", False, False, True))
        why = G.judge("strata::quant::Ue4m3Table::Ue4m3Table()", "dot_avx512.cpp.o", "", False, True, True)
        self.assertIn("weak", why)

    def test_strata_quant_x86_tiers_are_init_free(self):
        for obj in ("dot_avx512.cpp", "act_avx512.cpp", "sk_codecs_avx512.cpp",
                    "dot_avx2.cpp", "act_avx2.cpp", "dot_avx.cpp", "act_avx.cpp", "sk_codecs_avx2.cpp"):
            self.assertIn(obj, G.INIT_FREE_OBJECTS)


if __name__ == "__main__":
    unittest.main()
