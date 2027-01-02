#!/usr/bin/env python3
"""Unit tests for tools/quantize_monotonic_catalog.py (family protection, carve-out, M49 monotonicity)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

import quantize_monotonic_catalog as qmc


class TestQuantizeMonotonicCatalog(unittest.TestCase):
    def test_ergo_kimi_carve_out_blocked(self) -> None:
        for bad in ("Ergo-1.1T", "kimi-k3", "Amazon-FMR/Ergo", "moonshotai/Kimi-Linear"):
            with self.assertRaises(ValueError):
                qmc.check_not_deferred(bad)
            with self.assertRaises(ValueError):
                qmc.detect_family({"model_type": bad}, "model")

    def test_deepseek_and_glm_mla_router_shared_expert_protection(self) -> None:
        for fam in ("deepseek_v41", "glm5_next"):
            for k in (
                "model.layers.10.mlp.gate.weight",
                "model.layers.10.mlp.shared_experts.down_proj.weight",
                "model.layers.10.self_attn.kv_a_proj_with_mqa.weight",
                "model.layers.10.self_attn.kv_b_proj.weight",
                "model.layers.10.self_attn.q_a_proj.weight",
                "model.embed_tokens.weight",
                "lm_head.weight",
            ):
                self.assertTrue(qmc.is_protected_tensor(k, fam, 40, 2), f"{fam} must protect {k}")
            # Routed expert middle layer MUST be eligible for monotonic requant
            self.assertFalse(
                qmc.is_protected_tensor("model.layers.10.mlp.experts.4.down_proj.weight", fam, 40, 2)
            )

    def test_qwen4_and_qwen35_gdn_gate_protection(self) -> None:
        for fam in ("qwen4_moe", "qwen3_5"):
            for k in (
                "model.layers.10.linear_attn.in_proj_a.weight",
                "model.layers.10.linear_attn.in_proj_b.weight",
                "model.layers.10.linear_attn.a_log",
            ):
                self.assertTrue(qmc.is_protected_tensor(k, fam, 48, 2), f"{fam} must protect {k}")

    def test_nvfp4_and_fp8_strict_monotonic_non_degrading(self) -> None:
        torch.manual_seed(42)
        w = torch.randn(64, 128, dtype=torch.float32) * 0.5
        acc = {
            "total_blocks": 0.0,
            "improved_blocks": 0.0,
            "zero_flip_improved_blocks": 0.0,
            "baseline_mse_sum": 0.0,
            "redone_mse_sum": 0.0,
        }
        packed, sc, sc2 = qmc.quantize_nvfp4_monotonic(w, stats_acc=acc)
        self.assertEqual(packed.shape, (64, 64))
        self.assertEqual(sc.shape, (64, 8))
        self.assertTrue(torch.isfinite(sc2).all())
        self.assertLessEqual(acc["redone_mse_sum"], acc["baseline_mse_sum"])
        self.assertGreater(acc["improved_blocks"], 0.0)

        acc2 = dict(total_blocks=0.0, improved_blocks=0.0, zero_flip_improved_blocks=0.0, baseline_mse_sum=0.0, redone_mse_sum=0.0)
        q8, sc8 = qmc.quantize_fp8_monotonic(w, stats_acc=acc2)
        self.assertEqual(q8.shape, w.shape)
        self.assertLessEqual(acc2["redone_mse_sum"], acc2["baseline_mse_sum"])

    def test_end_to_end_synthetic_deepseek_checkpoint(self) -> None:
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "DeepSeek-V4.1-Flash-synth"
            dst = Path(td) / "out_ds"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "num_hidden_layers": 10}))
            save_file(
                {
                    "model.layers.5.mlp.gate.weight": torch.randn(16, 64, dtype=torch.bfloat16),
                    "model.layers.5.self_attn.kv_a_proj_with_mqa.weight": torch.randn(64, 64, dtype=torch.bfloat16),
                    "model.layers.5.mlp.experts.0.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
                },
                str(src / "model.safetensors"),
            )
            import sys
            old_argv = sys.argv
            try:
                sys.argv = ["prog", "--src", str(src), "--dst", str(dst), "--device", "cpu"]
                rc = qmc.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 0)
            rec = json.loads((dst / "quant_redo_receipt.json").read_text())
            self.assertEqual(rec["model_family"], "deepseek_v41")
            self.assertEqual(rec["quantized_tensors"], 1)
            self.assertEqual(rec["protected_tensors"], 2)
            self.assertTrue(rec["monotonic_non_degrading"])
            self.assertEqual(rec["stage3_integer_flips"], 0)
            self.assertFalse(rec["certifies_zero_unknowns"])


if __name__ == "__main__":
    unittest.main()
