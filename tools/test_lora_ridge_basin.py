#!/usr/bin/env python3
"""Comprehensive CPU unit tests for Universal Arbitrary-LoRA Ridge & Basin Extractor.

Runs on BOTH bare system Python (NumPy + stdlib only) and full ML virtualenvs.
Tests:
  1. Pure-stdlib safetensors reader/writer across F64/F32/F16/BF16/F8_E4M3/F8_E5M2/I32/U8 + fail-closed corruption checks.
  2. Exact FP64 low-rank QR-SVD, Frobenius inner product, reconstruction error, and principal-angle overlap vs dense reference.
  3. Format auto-detection & exact math across:
       - PEFT LLM LoRA folder (`adapter_model.safetensors` + `adapter_config.json`, `use_rslora`, `alpha_pattern`, named adapter, embeddings)
       - Kohya underscore-flattened DiT LoRA (`lora_unet_blocks_N_*`, `lora_down/up`, `.alpha`)
       - Diffusers UNet LoRA (`down_blocks/mid_block/up_blocks`, heterogeneous conv/linear shapes, `lora.down/up`)
       - Audio Transformer/Conv1D LoRA (`encoder.layers`/`decoder.layers`, Conv1D `lora_down/up`)
       - DoRA (`lora_magnitude_vector` + `dora_scale` preservation & directional SVD honesty)
       - LyCORIS LoCon (Conv2D + Tucker `lora_mid` exact equivalence vs einsum)
       - LyCORIS LoHa (Khatri-Rao zero-dense SVD + Tucker `hada_t1/t2` exact equivalence vs dense)
       - LyCORIS LoKr (Van Loan Kronecker SVD: full, factored, and Tucker `lokr_t2` exact equivalence vs `np.kron`)
       - LyCORIS Full Diff (`*.diff`) + Bias/Steering Diff (`*.diff_b`) + IA3 (`*.on_input` + `*.weight`)
  4. Cross-format alignment: Kohya-format and PEFT-format LoRAs on the same model align identically for interference & overlap!
  5. Dynamic ridge window & cold basin localization + shared-basis heterogeneous-shape grouping.
  6. Ultra-tiny FP16 / BF16 / real packed INT4 / shared-basis exports + matched orthogonal random control + `expand` round-trip.
  7. AtlasCartridge v1 `atlas_anti_cart_v1` export & cross-verification against frozen `cartridge_schema.py` (when present).
  8. Optional `--label-local`: strict loopback-only guard (rejects remote URLs fail-closed) + live local `127.0.0.1` HTTP server test.
  9. CLI subcommands (`inspect`, `analyze`, `expand`), sharded index directory, and offline HF fail-closed guard.
"""
from __future__ import annotations

import decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import lora_ridge_basin as lrb


def _write_raw_fp8_safetensors(path: Path, name: str, raw_u8: np.ndarray, st_dtype: str) -> None:
    raw_bytes = np.ascontiguousarray(raw_u8, dtype=np.uint8).tobytes()
    hdr = {
        name: {
            "dtype": st_dtype,
            "shape": list(raw_u8.shape),
            "data_offsets": [0, len(raw_bytes)],
        }
    }
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(raw_bytes)


class TestSafeTensorsStdlibIO(unittest.TestCase):
    def test_roundtrip_all_dtypes_including_bf16_and_fp8(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "all_dtypes.safetensors"
            rng = np.random.default_rng(101)
            f32 = rng.normal(size=(8, 12)).astype(np.float32)
            f16 = rng.normal(size=(6, 4)).astype(np.float16)
            f64 = rng.normal(size=(4, 4)).astype(np.float64)
            bf16_src = rng.normal(size=(5, 7)).astype(np.float32)
            i32 = np.array([1, -2, 300], dtype=np.int32)
            u8 = np.array([0, 15, 255], dtype=np.uint8)

            lrb.save_safetensors_numpy(
                {"f32": f32, "f16": f16, "f64": f64, "bf16": bf16_src, "i32": i32, "u8": u8},
                p,
                metadata={"format": "unit_test_v1"},
                bf16_keys={"bf16"},
            )
            loaded, meta, dtypes = lrb.load_safetensors_numpy(p)
            self.assertEqual(meta["format"], "unit_test_v1")
            self.assertEqual(dtypes["bf16"], "BF16")
            np.testing.assert_array_equal(loaded["f32"], f32)
            np.testing.assert_array_equal(loaded["f16"], f16)
            np.testing.assert_array_equal(loaded["f64"], f64)
            np.testing.assert_array_equal(loaded["i32"], i32)
            np.testing.assert_array_equal(loaded["u8"], u8)
            # BF16 relative error <= 2^-7
            rel_bf16 = float(np.max(np.abs(loaded["bf16"] - bf16_src) / np.maximum(np.abs(bf16_src), 1e-3)))
            self.assertLess(rel_bf16, 0.01)

            # Verify FP8 E4M3FN and E5M2 LUT decoding on exact canonical bit patterns:
            # E4M3FN: 0x38 = +1.0 (exp=7, mant=0), 0xBC = -1.5 (sign=1, exp=7, mant=4), 0x40 = +2.0
            p_fp8 = Path(td) / "fp8_e4m3.safetensors"
            _write_raw_fp8_safetensors(p_fp8, "w", np.array([0x00, 0x38, 0xBC, 0x40], dtype=np.uint8), "F8_E4M3")
            t_fp8, _, _ = lrb.load_safetensors_numpy(p_fp8)
            np.testing.assert_allclose(t_fp8["w"], np.array([0.0, 1.0, -1.5, 2.0], dtype=np.float32), atol=1e-7)

            # E5M2: 0x3C = +1.0 (exp=15, mant=0), 0xBE = -1.5 (sign=1, exp=15, mant=2), 0x40 = +2.0
            p_fp8_52 = Path(td) / "fp8_e5m2.safetensors"
            _write_raw_fp8_safetensors(p_fp8_52, "w", np.array([0x00, 0x3C, 0xBE, 0x40], dtype=np.uint8), "F8_E5M2")
            t_fp8_52, _, _ = lrb.load_safetensors_numpy(p_fp8_52)
            np.testing.assert_allclose(t_fp8_52["w"], np.array([0.0, 1.0, -1.5, 2.0], dtype=np.float32), atol=1e-7)

            # If safetensors library is installed, confirm cross-library compatibility
            try:
                from safetensors import safe_open

                with safe_open(str(p), framework="numpy") as sf:
                    self.assertIn("f32", sf.keys())
                    np.testing.assert_array_equal(sf.get_tensor("f32"), f32)
            except ImportError:
                pass

    def test_corrupt_safetensors_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "trunc.safetensors"
            bad.write_bytes(b"123")
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.load_safetensors_numpy(bad)


class TestExactMathCore(unittest.TestCase):
    def test_lowrank_qr_svd_and_loha_and_lokr_match_dense(self) -> None:
        rng = np.random.default_rng(2026)

        # 1) Standard low-rank QR-SVD
        B1 = rng.normal(size=(64, 6))
        A1 = rng.normal(size=(6, 48))
        B2 = rng.normal(size=(64, 4))
        A2 = rng.normal(size=(4, 48))
        M1 = 0.75 * (B1 @ A1)
        M2 = 1.25 * (B2 @ A2)
        U1, s1, Vt1 = lrb.exact_lowrank_svd(B1, A1, scale=0.75)
        U2, s2, Vt2 = lrb.exact_lowrank_svd(B2, A2, scale=1.25)
        self.assertLess(float(np.max(np.abs((U1 * s1) @ Vt1 - M1))), 1e-11)
        self.assertAlmostEqual(lrb.lowrank_frobenius_inner(U1, s1, Vt1, U2, s2, Vt2), float(np.sum(M1 * M2)), places=10)
        err_lo, err_hi, ref_n_b, is_ex_b = lrb.lowrank_reconstruction_error_bounds(U1, s1, Vt1, B2, A2, scale_hat=1.25)
        true_err = float(np.linalg.norm(M1 - M2, ord="fro"))
        self.assertTrue(is_ex_b)
        self.assertLessEqual(err_lo, true_err)
        self.assertGreaterEqual(err_hi, true_err)
        self.assertAlmostEqual(ref_n_b, float(np.linalg.norm(M1, ord="fro")), places=10)
        err_sq, ref_e = lrb.lowrank_reconstruction_error_sq(U1, s1, Vt1, B2, A2, scale_hat=1.25)
        self.assertAlmostEqual(ref_e, float(np.sum(M1 ** 2)), places=10)
        np.testing.assert_allclose(err_sq, float(np.sum((M1 - M2) ** 2)), rtol=1e-12, atol=1e-10)

        # 2) LyCORIS LoHa Khatri-Rao (zero dense materialization)
        w1a = rng.normal(size=(48, 3))
        w1b = rng.normal(size=(3, 40))
        w2a = rng.normal(size=(48, 3))
        w2b = rng.normal(size=(3, 40))
        dense_loha = 0.5 * ((w1a @ w1b) * (w2a @ w2b))
        Uh, sh, Vth, full_sh = lrb.exact_loha_svd(w1a, w1b, w2a, w2b, scale=0.5)
        self.assertLess(float(np.max(np.abs((Uh * sh) @ Vth - dense_loha))), 1e-11)
        s_ref = np.linalg.svd(dense_loha, compute_uv=False)
        np.testing.assert_allclose(full_sh[: len(sh)], s_ref[: len(sh)], rtol=1e-10, atol=1e-11)

        # 3) LyCORIS Tucker LoHa
        t1 = rng.normal(size=(3, 3, 3, 3))
        t2 = rng.normal(size=(3, 3, 3, 3))
        tw1a = rng.normal(size=(3, 8))
        tw1b = rng.normal(size=(3, 6))
        tw2a = rng.normal(size=(3, 8))
        tw2b = rng.normal(size=(3, 6))
        m1_ref = np.einsum("ijkl,ip,jr->prkl", t1, tw1a, tw1b).reshape(8, -1)
        m2_ref = np.einsum("ijkl,ip,jr->prkl", t2, tw2a, tw2b).reshape(8, -1)
        dense_tloha = 0.25 * (m1_ref * m2_ref)
        Ut, st, Vtt, _ = lrb.exact_loha_svd(tw1a, tw1b, tw2a, tw2b, t1=t1, t2=t2, scale=0.25)
        self.assertLess(float(np.max(np.abs((Ut * st) @ Vtt - dense_tloha))), 1e-11)

        # 4) LyCORIS LoKr (full W1 x factored W2, Van Loan Kronecker SVD)
        k_w1 = rng.normal(size=(4, 4))
        k_w2a = rng.normal(size=(12, 3))
        k_w2b = rng.normal(size=(3, 10))
        dense_lokr = 1.5 * np.kron(k_w1, k_w2a @ k_w2b)
        Uk, sk, Vtk, full_sk, _ = lrb.exact_lokr_svd(k_w1, None, None, None, k_w2a, k_w2b, scale=1.5)
        self.assertLess(float(np.max(np.abs((Uk * sk) @ Vtk - dense_lokr))), 1e-10)
        sk_ref = np.linalg.svd(dense_lokr, compute_uv=False)
        np.testing.assert_allclose(full_sk[:12], sk_ref[:12], rtol=1e-10, atol=1e-11)

        # 5) Principal-angle subspace overlap sanity
        Q_same, _ = np.linalg.qr(rng.normal(size=(32, 4)))
        m_same, mx_same = lrb.principal_angle_subspace_overlap(Q_same, Q_same)
        self.assertAlmostEqual(m_same, 1.0, places=10)
        self.assertAlmostEqual(mx_same, 1.0, places=10)
        Q_perp = rng.normal(size=(32, 4))
        Q_perp = Q_perp - Q_same @ (Q_same.T @ Q_perp)
        Q_perp, _ = np.linalg.qr(Q_perp)
        m_orth, mx_orth = lrb.principal_angle_subspace_overlap(Q_same, Q_perp)
        self.assertLess(mx_orth, 1e-11)


class TestUniversalFormatDetectionAndCrossAlignment(unittest.TestCase):
    def test_peft_llm_folder_rslora_dora_and_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "my_llm_dora"
            d.mkdir()
            rng = np.random.default_rng(11)
            tensors = {}
            for b in range(8):
                # Hot ridge in layers 4..5
                amp = 4.0 if b in (4, 5) else 0.3
                A = rng.normal(0.0, 0.05, size=(4, 64)).astype(np.float32)
                B = rng.normal(0.0, 0.05, size=(64, 4)).astype(np.float32)
                A[0] *= amp
                B[:, 0] *= amp
                tensors[f"base_model.model.model.layers.{b}.self_attn.q_proj.lora_A.default.weight"] = A
                tensors[f"base_model.model.model.layers.{b}.self_attn.q_proj.lora_B.default.weight"] = B
                tensors[f"base_model.model.model.layers.{b}.self_attn.q_proj.lora_magnitude_vector.default.weight"] = (
                    np.ones(64, dtype=np.float32) + rng.normal(0.0, 0.05, size=(64,)).astype(np.float32)
                )
            # Also add an embedding LoRA
            tensors["base_model.model.model.embed_tokens.lora_embedding_A"] = rng.normal(0.0, 0.01, size=(4, 128)).astype(np.float32)
            tensors["base_model.model.model.embed_tokens.lora_embedding_B"] = rng.normal(0.0, 0.01, size=(64, 4)).astype(np.float32)

            lrb.save_safetensors_numpy(tensors, d / "adapter_model.safetensors")
            (d / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "task_type": "CAUSAL_LM",
                        "base_model_name_or_path": "Qwen/Qwen3-8B",
                        "r": 4,
                        "lora_alpha": 16,
                        "use_rslora": True,
                        "use_dora": True,
                        "alpha_pattern": {"layers.5.self_attn.q_proj": 32},
                    }
                ),
                encoding="utf-8",
            )
            tgts = lrb.resolve_lora_targets([str(d)])
            self.assertEqual(len(tgts), 1)
            ld = lrb.load_arbitrary_lora(tgts[0])
            self.assertEqual(ld.architecture_family, "llm")
            self.assertEqual(ld.primary_adapter_format, "mixed:dora+lora_embedding+peft_lora")
            self.assertEqual(ld.dora_layer_count, 8)
            self.assertEqual(len(ld.matrices), 9)
            # Check rsLoRA scaling: layer 4 has alpha=16 / sqrt(4) = 8.0; layer 5 matches alpha_pattern 32 / sqrt(4) = 16.0
            by_canon = {m.canonical_name: m for m in ld.matrices}
            self.assertAlmostEqual(by_canon["layers.4.self_attn.q_proj"].scale, 8.0, places=6)
            self.assertAlmostEqual(by_canon["layers.5.self_attn.q_proj"].scale, 16.0, places=6)

            prof = lrb.summarize_lora_ridges_and_basins(ld)
            self.assertIsNotNone(prof["dora_summary"])
            self.assertIn("layers.5", prof["ridges"]["top_8_blocks"][0]["block_key"])
            self.assertGreater(prof["basins"]["cold_block_count"], 0)

    def test_kohya_dit_and_peft_dit_cross_format_alignment(self) -> None:
        """Kohya underscore keys and PEFT/ComfyUI dot keys for the same model MUST align for interference!"""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rng = np.random.default_rng(22)
            t_kohya = {}
            t_peft_same = {}
            t_peft_orth = {}
            for b in range(6):
                U_raw, _ = np.linalg.qr(rng.normal(size=(64, 4)))
                V_raw, _ = np.linalg.qr(rng.normal(size=(64, 4)))
                B = (U_raw[:, :2] * np.array([3.0, 0.5])[None, :]).astype(np.float32)
                A = (np.array([3.0, 0.5])[:, None] * V_raw[:, :2].T).astype(np.float32)
                B_orth = (U_raw[:, 2:4] * np.array([3.0, 0.5])[None, :]).astype(np.float32)
                A_orth = (np.array([3.0, 0.5])[:, None] * V_raw[:, 2:4].T).astype(np.float32)

                # Kohya underscore format
                t_kohya[f"lora_unet_blocks_{b}_attn_gate.lora_down.weight"] = A.astype(np.float16)
                t_kohya[f"lora_unet_blocks_{b}_attn_gate.lora_up.weight"] = B.astype(np.float16)
                t_kohya[f"lora_unet_blocks_{b}_attn_gate.alpha"] = np.array(2.0, dtype=np.float32)
                # PEFT/ComfyUI dot format (IDENTICAL delta!)
                t_peft_same[f"diffusion_model.blocks.{b}.attn.gate.lora_A.weight"] = A.astype(np.float16)
                t_peft_same[f"diffusion_model.blocks.{b}.attn.gate.lora_B.weight"] = B.astype(np.float16)
                t_peft_same[f"diffusion_model.blocks.{b}.attn.gate.alpha"] = np.array(2.0, dtype=np.float32)
                # PEFT/ComfyUI dot format (STRICTLY ORTHOGONAL delta!)
                t_peft_orth[f"diffusion_model.blocks.{b}.attn.gate.lora_A.weight"] = A_orth.astype(np.float16)
                t_peft_orth[f"diffusion_model.blocks.{b}.attn.gate.lora_B.weight"] = B_orth.astype(np.float16)
                t_peft_orth[f"diffusion_model.blocks.{b}.attn.gate.alpha"] = np.array(2.0, dtype=np.float32)

            p_k = tdp / "kohya.safetensors"
            p_s = tdp / "peft_same.safetensors"
            p_o = tdp / "peft_orth.safetensors"
            lrb.save_safetensors_numpy(t_kohya, p_k)
            lrb.save_safetensors_numpy(t_peft_same, p_s)
            lrb.save_safetensors_numpy(t_peft_orth, p_o)

            rep = lrb.run_analysis(
                [f"kohya={p_k}", f"peft_same={p_s}", f"peft_orth={p_o}"],
                out_dir=tdp / "out",
                quiet=True,
            )
            inter = rep["cross_lora_interference"]
            # Kohya <-> PEFT_same must have 6/6 matched layers and Frobenius cosine ~ 1.0!
            self.assertEqual(inter["shared_compatible_layer_counts"]["kohya"]["peft_same"], 6)
            self.assertGreater(inter["global_frobenius_cosine_matrix"]["kohya"]["peft_same"], 0.9999)
            self.assertGreater(inter["weighted_subspace_overlap_matrix"]["kohya"]["peft_same"], 0.999)
            # Kohya <-> PEFT_orth must have 6/6 matched layers and Frobenius cosine ~ 0.0!
            self.assertEqual(inter["shared_compatible_layer_counts"]["kohya"]["peft_orth"], 6)
            self.assertLess(abs(inter["global_frobenius_cosine_matrix"]["kohya"]["peft_orth"]), 1e-3)
            self.assertLess(inter["weighted_subspace_overlap_matrix"]["kohya"]["peft_orth"], 1e-2)

    def test_unet_diffusers_audio_locon_loha_lokr_full_diff_and_bias_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rng = np.random.default_rng(33)

            # 1) Heterogeneous UNet (Diffusers legacy + Conv2D LoCon + Tucker LoCon)
            t_unet = {}
            for d_idx, ch in ((0, 16), (1, 32), (2, 48)):
                t_unet[f"unet.down_blocks.{d_idx}.attentions.0.to_q_lora.down.weight"] = rng.normal(size=(4, ch)).astype(np.float32)
                t_unet[f"unet.down_blocks.{d_idx}.attentions.0.to_q_lora.up.weight"] = rng.normal(size=(ch, 4)).astype(np.float32)
                # Conv2D LoCon
                t_unet[f"unet.down_blocks.{d_idx}.resnets.0.conv1.lora_down.weight"] = rng.normal(size=(4, ch, 3, 3)).astype(np.float32)
                t_unet[f"unet.down_blocks.{d_idx}.resnets.0.conv1.lora_up.weight"] = rng.normal(size=(ch, 4, 1, 1)).astype(np.float32)
            # Tucker LoCon in mid_block
            t_mid_down = rng.normal(size=(4, 48, 1, 1)).astype(np.float32)
            t_mid_up = rng.normal(size=(48, 4, 1, 1)).astype(np.float32)
            t_mid_mid = rng.normal(size=(4, 4, 3, 3)).astype(np.float32)
            t_unet["unet.mid_block.resnets.0.conv1.lora_down.weight"] = t_mid_down
            t_unet["unet.mid_block.resnets.0.conv1.lora_up.weight"] = t_mid_up
            t_unet["unet.mid_block.resnets.0.conv1.lora_mid.weight"] = t_mid_mid
            t_unet["unet.mid_block.resnets.0.conv1.alpha"] = np.array(4.0, dtype=np.float32)
            p_unet = tdp / "unet_mixed.safetensors"
            lrb.save_safetensors_numpy(t_unet, p_unet)

            ld_u = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_unet)])[0])
            self.assertEqual(ld_u.architecture_family, "unet")
            self.assertEqual(len(ld_u.matrices), 7)
            # Verify Tucker LoCon exact equivalence vs reference einsum
            mid_mat = [m for m in ld_u.matrices if m.adapter_kind == "locon_tucker"][0]
            ref_tucker = np.einsum(
                "ijkl,jr,pi->prkl",
                t_mid_mid.astype(np.float64),
                t_mid_down.astype(np.float64).reshape(4, 48),
                t_mid_up.astype(np.float64).reshape(48, 4),
            ).reshape(48, -1)
            rec_tucker = (mid_mat.U * mid_mat.s) @ mid_mat.Vt
            self.assertLess(float(np.max(np.abs(rec_tucker - ref_tucker))), 1e-10)
            # Ensure summarize + shared_basis doesn't crash on heterogeneous UNet shapes
            prof_u = lrb.summarize_lora_ridges_and_basins(ld_u)
            self.assertEqual(prof_u["architecture_family"], "unet")

            # 2) Audio Conv1D + Encoder/Decoder LoRA
            t_audio = {}
            for b in range(4):
                t_audio[f"audio_encoder.layers.{b}.self_attn.q_proj.lora_A.weight"] = rng.normal(size=(4, 32)).astype(np.float32)
                t_audio[f"audio_encoder.layers.{b}.self_attn.q_proj.lora_B.weight"] = rng.normal(size=(32, 4)).astype(np.float32)
                t_audio[f"audio_decoder.layers.{b}.conv1.lora_down.weight"] = rng.normal(size=(4, 16, 5)).astype(np.float32)
                t_audio[f"audio_decoder.layers.{b}.conv1.lora_up.weight"] = rng.normal(size=(16, 4, 1)).astype(np.float32)
            p_aud = tdp / "audio_lora.safetensors"
            lrb.save_safetensors_numpy(t_audio, p_aud)
            ld_a = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_aud)])[0])
            self.assertEqual(ld_a.architecture_family, "audio")
            self.assertEqual(len(ld_a.matrices), 8)
            # Encoder block 0 and decoder block 0 must have distinct block_keys
            bkeys = {m.block_key for m in ld_a.matrices}
            self.assertIn("audio_encoder.layers.0", bkeys)
            self.assertIn("audio_decoder.layers.0", bkeys)

            # 3) LyCORIS Mixed: LoHa + LoKr + Full Diff + Bias Diff + IA3
            t_lyc = {
                "diffusion_model.blocks.0.mlp.fc1.hada_w1_a": rng.normal(size=(32, 4)).astype(np.float32),
                "diffusion_model.blocks.0.mlp.fc1.hada_w1_b": rng.normal(size=(4, 32)).astype(np.float32),
                "diffusion_model.blocks.0.mlp.fc1.hada_w2_a": rng.normal(size=(32, 4)).astype(np.float32),
                "diffusion_model.blocks.0.mlp.fc1.hada_w2_b": rng.normal(size=(4, 32)).astype(np.float32),
                "diffusion_model.blocks.0.mlp.fc1.alpha": np.array(4.0, dtype=np.float32),
                "diffusion_model.blocks.1.mlp.fc1.lokr_w1": rng.normal(size=(4, 4)).astype(np.float32),
                "diffusion_model.blocks.1.mlp.fc1.lokr_w2_a": rng.normal(size=(8, 2)).astype(np.float32),
                "diffusion_model.blocks.1.mlp.fc1.lokr_w2_b": rng.normal(size=(2, 8)).astype(np.float32),
                "diffusion_model.blocks.1.mlp.fc1.alpha": np.array(2.0, dtype=np.float32),
                "diffusion_model.blocks.2.mlp.fc1.diff": rng.normal(size=(32, 32)).astype(np.float32),
                "diffusion_model.txtmlp.3.diff_b": rng.normal(size=(32,)).astype(np.float32),
                "diffusion_model.blocks.3.mlp.fc1.on_input": np.array(1, dtype=np.int32),
                "diffusion_model.blocks.3.mlp.fc1.weight": rng.normal(size=(32,)).astype(np.float32),
            }
            p_lyc = tdp / "lycoris_all.safetensors"
            lrb.save_safetensors_numpy(t_lyc, p_lyc)
            ld_l = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lyc)])[0])
            self.assertEqual(len(ld_l.matrices), 3)
            self.assertEqual({m.adapter_kind for m in ld_l.matrices}, {"loha", "lokr", "full_diff"})
            self.assertEqual(len(ld_l.vector_diffs), 2)
            self.assertEqual(len(ld_l.unmatched_tensors), 0)


class TestExportsCartridgesAndLocalLabeling(unittest.TestCase):
    def _make_ridged_lora(self, path: Path, n_blocks: int = 8, rank: int = 8) -> None:
        rng = np.random.default_rng(77)
        out_d, in_d = 1024, 512
        u_shared, _ = np.linalg.qr(rng.normal(size=(out_d, 2)))
        v_shared, _ = np.linalg.qr(rng.normal(size=(in_d, 2)))
        tensors = {}
        for b in range(n_blocks):
            w_blk = 4.0 if b in (4, 5) else 0.35
            B = rng.normal(0.0, 0.01, size=(out_d, rank)).astype(np.float32)
            A = rng.normal(0.0, 0.01, size=(rank, in_d)).astype(np.float32)
            B[:, 0] = (w_blk * u_shared[:, 0]).astype(np.float32)
            A[0, :] = (w_blk * v_shared[:, 0]).astype(np.float32)
            tensors[f"diffusion_model.blocks.{b}.mlp.fc1.lora_A.weight"] = A.astype(np.float16)
            tensors[f"diffusion_model.blocks.{b}.mlp.fc1.lora_B.weight"] = B.astype(np.float16)
            tensors[f"diffusion_model.blocks.{b}.mlp.fc1.alpha"] = np.array(float(rank), dtype=np.float32)
        lrb.save_safetensors_numpy(tensors, path)

    def test_full_export_suite_expand_and_964_cartridge_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "ridged.safetensors"
            self._make_ridged_lora(src)
            out_dir = tdp / "out"
            rep = lrb.run_analysis(
                [str(src)],
                out_dir=out_dir,
                export=True,
                export_anti_cart=True,
                anti_cart_rank=4,
                quiet=True,
            )
            exps = rep["exports"]["ridged"]
            self.assertGreater(exps["rank1_all_fp16"]["exact_frob_energy_retained_pct"], 95.0)
            self.assertGreater(exps["rank1_all_int4"]["exact_frob_energy_retained_pct"], 93.0)
            self.assertLess(exps["rank1_all_int4"]["size_mib"], exps["rank1_all_fp16"]["size_mib"])
            self.assertGreater(exps["shared_basis_90pct_fp16"]["exact_frob_energy_retained_pct"], 95.0)

            # Orthogonal random control MUST have ~0% fidelity & near-zero Frobenius inner product
            ctrl = exps["random_orthogonal_rank1_control_fp16"]
            self.assertTrue(ctrl["is_random_orthogonal_control"])
            self.assertEqual(ctrl["exact_frob_energy_retained_pct"], 0.0)
            self.assertLess(ctrl["control_max_rel_frobenius_inner"], 1e-2)
            # Perturbation parity agrees
            par = rep["activation_perturbation_parity"]["ridged"]
            self.assertGreater(par["rank1_all_fp16"]["global_perturbation_cosine"], 0.97)
            self.assertLess(abs(par["random_orthogonal_rank1_control_fp16"]["global_perturbation_cosine"]), 0.05)

            # Round-trip expand BOTH INT4 and shared_basis back to loadable FP16 LoRAs
            exp_i4 = lrb.expand_packed_artifact(Path(exps["rank1_all_int4"]["path"]), tdp / "exp_i4.safetensors")
            self.assertEqual(exp_i4["num_matrices"], 8)
            exp_sb = lrb.expand_packed_artifact(Path(exps["shared_basis_90pct_int4"]["path"]), tdp / "exp_sb.safetensors", expand_rank=2)
            self.assertEqual(exp_sb["num_matrices"], 8)

            # Verify AtlasCartridge v1 treatment + matched orthogonal random control manifests (unified bridge contract)
            self.assertEqual(rep["profiles"]["ridged"]["routing_tag"], "RIDGE_STEERABLE")
            self.assertEqual(len(rep["profiles"]["ridged"]["ridges"]["per_block_energy_profile"]), 8)
            cinfo = rep["atlas_cartridges_v1"]["ridged"]
            man_path = Path(cinfo["cartridge_manifest_path"])
            ctrl_man_path = Path(cinfo["random_orthogonal_control"]["cartridge_manifest_path"])
            self.assertTrue(man_path.is_file())
            self.assertTrue(ctrl_man_path.is_file())
            man_dict = json.loads(man_path.read_text(encoding="utf-8"))
            ctrl_man_dict = json.loads(ctrl_man_path.read_text(encoding="utf-8"))
            self.assertEqual(man_dict["schema_version"], "atlas-cartridge/v1")
            self.assertEqual(man_dict["cart_kind"], "negative_space_projector")
            self.assertEqual(ctrl_man_dict["anti_cart"]["control_kind"], "random_orthogonal_control")
            self.assertLess(cinfo["max_ortho_err_deployed"], 5e-3)
            self.assertLess(cinfo["random_orthogonal_control"]["max_cross_dot_vs_treatment_deployed"], 5e-3)

            # Cross-verify BOTH treatment AND matched control against frozen cartridge_schema.py when discoverable
            # via explicit env var (`ATLAS_CARTRIDGES_964_DIR` / `ATLAS_CARTRIDGE_SCHEMA_DIR`) or portable repo-relative paths.
            env_schema_dir = os.environ.get("ATLAS_CARTRIDGES_964_DIR") or os.environ.get("ATLAS_CARTRIDGE_SCHEMA_DIR")
            cs964 = None
            if env_schema_dir:
                cart964_dir = Path(env_schema_dir)
                if not (cart964_dir / "cartridge_schema.py").is_file():
                    self.fail(f"Configured cartridge validator dir missing cartridge_schema.py: {cart964_dir}")
                if str(cart964_dir) not in sys.path:
                    sys.path.insert(0, str(cart964_dir))
                import cartridge_schema as cs964  # type: ignore[no-redef]
            else:
                for cand in (_THIS_DIR, _THIS_DIR.parent / "schemas", _THIS_DIR.parent / "tools"):
                    if (cand / "cartridge_schema.py").is_file():
                        if str(cand) not in sys.path:
                            sys.path.insert(0, str(cand))
                        import cartridge_schema as cs964  # type: ignore[no-redef]
                        break
                if cs964 is None and importlib.util.find_spec("cartridge_schema") is not None:
                    import cartridge_schema as cs964  # type: ignore[no-redef]

            if cs964 is not None:
                for md in (man_dict, ctrl_man_dict):
                    m_obj = cs964.CartridgeManifest.from_dict(md)
                    audit = cs964.verify_cartridge_manifest(m_obj)
                    self.assertTrue(audit["verified"])
                    self.assertTrue(audit["anti_cart_audit"]["verified"])

            # Verify FLAT_IRREDUCIBLE routing tag on a flat-spectrum isotropic LoRA
            flat_p = tdp / "flat_lora.safetensors"
            rng_f = np.random.default_rng(88)
            t_flat = {}
            for b in range(6):
                Uf, _ = np.linalg.qr(rng_f.normal(size=(64, 16)))
                Vf, _ = np.linalg.qr(rng_f.normal(size=(64, 16)))
                t_flat[f"model.layers.{b}.mlp.gate_proj.lora_A.weight"] = Vf.T.astype(np.float32)
                t_flat[f"model.layers.{b}.mlp.gate_proj.lora_B.weight"] = Uf.astype(np.float32)
            lrb.save_safetensors_numpy(t_flat, flat_p)
            rep_flat = lrb.run_analysis([str(flat_p)], out_dir=tdp / "flat_out", quiet=True)
            self.assertEqual(rep_flat["profiles"]["flat_lora"]["routing_tag"], "FLAT_IRREDUCIBLE")

    def test_label_local_loopback_guard_and_mock_local_ingine(self) -> None:
        # 1) Non-loopback URLs MUST be rejected fail-closed!
        for bad_url in (
            "https://api.openai.com",
            "http://198.51.100.5:8080",
            "http://192.0.2.1:8080",
            "http://example.com:8080",
            "ftp://127.0.0.1:8080",
        ):
            with self.assertRaises(lrb.NonLocalEndpointError):
                lrb.validate_loopback_url(bad_url)
        for ok_url in ("http://127.0.0.1:8080", "http://localhost:18830/", "http://[::1]:8080"):
            self.assertTrue(lrb.validate_loopback_url(ok_url).startswith("http://"))

        # 2) Spin up an ephemeral loopback mock of local atlas-ingine /v1/chat/completions
        received_payloads = []

        class _MockIngineHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received_payloads.append(body)
                reply_obj = {
                    "capability_domain": "video_motion_physics",
                    "recommended_task_domain": "video_dit_physics",
                    "steering_role": "motion_physics",
                    "capability_tags": ["dit", "rank1_compressible", "mid_block_ridge"],
                    "compression_recommendation": "rank1_all_fp16 retains >95% energy",
                    "conflict_risk_notes": "Low cross-LoRA conflict expected outside blocks 4..5",
                    "summary": "Concentrated mid-depth DiT motion ridge with pruneable cold blocks.",
                }
                resp = {
                    "id": "mock-ingine-1",
                    "model": "atlas-ingine-local-mock",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(reply_obj)}}],
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), _MockIngineHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                src = tdp / "ridged.safetensors"
                self._make_ridged_lora(src)
                rep = lrb.run_analysis(
                    [str(src)],
                    out_dir=tdp / "out",
                    export_anti_cart=True,
                    label_local=True,
                    ingine_url=f"http://127.0.0.1:{port}",
                    quiet=True,
                )
                self.assertEqual(len(received_payloads), 1)
                req = received_payloads[0]
                self.assertEqual(req["temperature"], 0.0)
                self.assertEqual(req["enable_thinking"], False)
                self.assertEqual(req["response_format"]["type"], "json_schema")
                # Confirm local label propagated into report AND cartridge manifest
                lbl = rep["local_semantic_labels"]["ridged"]
                self.assertEqual(lbl["label_source"], "local_atlas_ingine")
                self.assertEqual(lbl["tags"]["steering_role"], "motion_physics")
                man = json.loads(Path(rep["atlas_cartridges_v1"]["ridged"]["cartridge_manifest_path"]).read_text(encoding="utf-8"))
                self.assertEqual(man["task_domain"], "video_dit_physics")
                self.assertIn("mid_block_ridge", man["supported_domains"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cli_subcommands_sharded_dir_and_offline_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Sharded index directory
            sh_dir = tdp / "sharded_lora"
            sh_dir.mkdir()
            rng = np.random.default_rng(55)
            lrb.save_safetensors_numpy(
                {
                    "model.layers.0.self_attn.q_proj.lora_A.weight": rng.normal(size=(4, 32)).astype(np.float16),
                    "model.layers.0.self_attn.q_proj.lora_B.weight": rng.normal(size=(32, 4)).astype(np.float16),
                },
                sh_dir / "adapter_model-00001-of-00002.safetensors",
            )
            lrb.save_safetensors_numpy(
                {
                    "model.layers.1.self_attn.q_proj.lora_A.weight": rng.normal(size=(4, 32)).astype(np.float16),
                    "model.layers.1.self_attn.q_proj.lora_B.weight": rng.normal(size=(32, 4)).astype(np.float16),
                },
                sh_dir / "adapter_model-00002-of-00002.safetensors",
            )
            (sh_dir / "adapter_model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.self_attn.q_proj.lora_A.weight": "adapter_model-00001-of-00002.safetensors",
                            "model.layers.0.self_attn.q_proj.lora_B.weight": "adapter_model-00001-of-00002.safetensors",
                            "model.layers.1.self_attn.q_proj.lora_A.weight": "adapter_model-00002-of-00002.safetensors",
                            "model.layers.1.self_attn.q_proj.lora_B.weight": "adapter_model-00002-of-00002.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(lrb.main(["inspect", str(sh_dir)]), 0)
            self.assertEqual(
                lrb.main(["analyze", str(sh_dir), "--out-dir", str(tdp / "an_out"), "--export", "--export-presets", "rank1_all_int4", "--quiet"]),
                0,
            )
            i4_p = tdp / "an_out" / "exports" / "sharded_lora" / "sharded_lora_rank1_all_int4.safetensors"
            self.assertEqual(lrb.main(["expand", str(i4_p), "--out", str(tdp / "expanded.safetensors")]), 0)
            self.assertTrue((tdp / "expanded.safetensors").is_file())

            # Offline HF spec without cache must fail closed cleanly
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.resolve_lora_targets(["hf:nonexistent-org/nonexistent-repo::adapter.safetensors"], hf_cache_dir=tdp / "hf_empty", offline=True)

            # Fail-closed NaN rejection + exact-zero matrix stability + DoRA export preservation
            nan_p = tdp / "nan_lora.safetensors"
            arr_nan = np.ones((4, 16), dtype=np.float32)
            arr_nan[0, 0] = np.nan
            lrb.save_safetensors_numpy(
                {
                    "model.layers.0.mlp.up_proj.lora_A.weight": arr_nan,
                    "model.layers.0.mlp.up_proj.lora_B.weight": np.ones((16, 4), dtype=np.float32),
                },
                nan_p,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(nan_p)])[0])

            zero_p = tdp / "zero_dora.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "model.layers.0.mlp.up_proj.lora_A.weight": np.zeros((4, 32), dtype=np.float16),
                    "model.layers.0.mlp.up_proj.lora_B.weight": np.zeros((32, 4), dtype=np.float16),
                    "model.layers.0.mlp.up_proj.dora_scale": np.ones((32,), dtype=np.float32) * 1.25,
                },
                zero_p,
            )
            rep_z = lrb.run_analysis(
                [str(zero_p)],
                out_dir=tdp / "zero_out",
                export=True,
                export_presets=("rank1_all_fp16",),
                quiet=True,
            )
            self.assertEqual(rep_z["profiles"]["zero_dora"]["routing_tag"], "FLAT_IRREDUCIBLE")
            self.assertEqual(rep_z["profiles"]["zero_dora"]["total_frob_norm"], 0.0)
            exp_z_tensors, _, _ = lrb.load_safetensors_numpy(
                Path(rep_z["exports"]["zero_dora"]["rank1_all_fp16"]["path"])
            )
            self.assertIn("model.layers.0.mlp.up_proj.lora_magnitude_vector", exp_z_tensors)
            np.testing.assert_allclose(exp_z_tensors["model.layers.0.mlp.up_proj.lora_magnitude_vector"], 1.25)


class TestAstartesReviewRegressions(unittest.TestCase):
    """Dedicated regressions for all 5 independent review findings."""

    # --- Finding 1: Direct loopback transport (no proxies/redirects), bounded read, strict schema, HF redirect auth ---
    def test_finding1_loopback_direct_no_proxy_no_redirect_bounded_and_schema(self) -> None:
        import os
        import urllib.request

        mode = {"behavior": "valid"}

        class _HardeningHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                b = mode["behavior"]
                if b == "redirect":
                    self.send_response(302)
                    self.send_header("Location", "https://example.com/steal")
                    self.end_headers()
                    return
                if b == "oversized":
                    payload = b"x" * 4096
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if b == "extra_key":
                    obj = {
                        "capability_domain": "d",
                        "recommended_task_domain": "t",
                        "steering_role": "motion_physics",
                        "capability_tags": ["a"],
                        "compression_recommendation": "r1",
                        "conflict_risk_notes": "none",
                        "summary": "ok",
                        "unexpected_extra": "boom",
                    }
                elif b == "bad_enum":
                    obj = {
                        "capability_domain": "d",
                        "recommended_task_domain": "t",
                        "steering_role": "not_in_enum",
                        "capability_tags": ["a"],
                        "compression_recommendation": "r1",
                        "conflict_risk_notes": "none",
                        "summary": "ok",
                    }
                elif b == "bad_tags":
                    obj = {
                        "capability_domain": "d",
                        "recommended_task_domain": "t",
                        "steering_role": "motion_physics",
                        "capability_tags": [123],
                        "compression_recommendation": "r1",
                        "conflict_risk_notes": "none",
                        "summary": "ok",
                    }
                else:
                    obj = {
                        "capability_domain": "d",
                        "recommended_task_domain": "t",
                        "steering_role": "motion_physics",
                        "capability_tags": ["tag1"],
                        "compression_recommendation": "r1",
                        "conflict_risk_notes": "none",
                        "summary": "ok",
                    }
                raw = json.dumps({"model": "local", "choices": [{"message": {"content": json.dumps(obj)}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), _HardeningHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        dummy_prof = {"label": "x", "architecture_family": "dit", "primary_adapter_format": "peft_lora"}
        old_proxy = os.environ.get("HTTP_PROXY")
        old_lproxy = os.environ.get("http_proxy")
        try:
            # Must succeed even with hostile HTTP_PROXY set (proving direct http.client loopback bypasses env proxies!)
            os.environ["HTTP_PROXY"] = "http://203.0.113.1:9999"
            os.environ["http_proxy"] = "http://203.0.113.1:9999"
            mode["behavior"] = "valid"
            res = lrb.label_with_local_atlas_ingine(dummy_prof, ingine_url=f"http://127.0.0.1:{port}")
            self.assertEqual(res["tags"]["steering_role"], "motion_physics")

            # Must reject 302 redirect fail-closed
            mode["behavior"] = "redirect"
            with self.assertRaises(lrb.NonLocalEndpointError):
                lrb.label_with_local_atlas_ingine(dummy_prof, ingine_url=f"http://127.0.0.1:{port}")

            # Must reject oversized body fail-closed
            mode["behavior"] = "oversized"
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.label_with_local_atlas_ingine(dummy_prof, ingine_url=f"http://127.0.0.1:{port}", max_response_bytes=512)

            # Must reject schema violations locally
            for bad_mode in ("extra_key", "bad_enum", "bad_tags"):
                mode["behavior"] = bad_mode
                with self.assertRaises(lrb.LoRAExtractorError):
                    lrb.label_with_local_atlas_ingine(dummy_prof, ingine_url=f"http://127.0.0.1:{port}")
        finally:
            if old_proxy is None:
                os.environ.pop("HTTP_PROXY", None)
            else:
                os.environ["HTTP_PROXY"] = old_proxy
            if old_lproxy is None:
                os.environ.pop("http_proxy", None)
            else:
                os.environ["http_proxy"] = old_lproxy
            srv.shutdown()
            srv.server_close()

        # Verify HF fallback redirect handler strips Authorization on cross-origin redirect and blocks HTTPS->HTTP downgrade
        handler = lrb._OriginScopedAuthRedirectHandler()
        orig_req = urllib.request.Request(
            "https://huggingface.co/org/repo/resolve/main/model.safetensors",
            headers={"Authorization": "Bearer secret_tok", "User-Agent": "test"},
        )
        same_req = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://huggingface.co/org/repo/blob/main/model.safetensors")
        self.assertIsNotNone(same_req)
        self.assertEqual(same_req.get_header("Authorization"), "Bearer secret_tok")

        cross_req = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/objects/abc")
        self.assertIsNotNone(cross_req)
        self.assertIsNone(cross_req.get_header("Authorization"))

        with self.assertRaises(lrb.LoRAExtractorError):
            handler.redirect_request(orig_req, None, 302, "Found", {}, "http://huggingface.co/downgrade")

    # --- Finding 2: Shard containment, symlink escape, and HF cache/coord validation ---
    def test_finding2_path_containment_shards_symlinks_and_hf_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            outside = tdp / "outside.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "model.layers.0.mlp.up_proj.lora_A.weight": np.ones((2, 8), dtype=np.float32),
                    "model.layers.0.mlp.up_proj.lora_B.weight": np.ones((8, 2), dtype=np.float32),
                },
                outside,
            )

            # 1) Relative ../ traversal in sharded index
            d1 = tdp / "adapter_rel_escape"
            d1.mkdir()
            (d1 / "adapter_model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"k": "../outside.safetensors"}}), encoding="utf-8"
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.resolve_lora_targets([str(d1)])

            # 2) Absolute path in sharded index
            d2 = tdp / "adapter_abs_escape"
            d2.mkdir()
            (d2 / "adapter_model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"k": str(outside)}}), encoding="utf-8"
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.resolve_lora_targets([str(d2)])

            # 3) Symlink inside adapter root pointing outside root (index AND direct adapter_model)
            d3 = tdp / "adapter_symlink_escape"
            d3.mkdir()
            (d3 / "shard1.safetensors").symlink_to(outside)
            (d3 / "adapter_model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"k": "shard1.safetensors"}}), encoding="utf-8"
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.resolve_lora_targets([str(d3)])

            d4 = tdp / "adapter_direct_symlink"
            d4.mkdir()
            (d4 / "adapter_model.safetensors").symlink_to(outside)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.resolve_lora_targets([str(d4)])

            # 4) Unsafe HF coords / cache path escapes
            for bad_repo, bad_rev, bad_fn in (
                ("../evil/repo", "main", "a.safetensors"),
                ("org/repo", "../main", "a.safetensors"),
                ("org/repo", "main/../../evil", "a.safetensors"),
                ("org/repo", "main", "../../outside.safetensors"),
                ("org/repo", "main", "/etc/passwd"),
                ("org/repo", "main", "sub\\file.safetensors"),
            ):
                with self.assertRaises(lrb.LoRAExtractorError):
                    lrb._validate_hf_coords(bad_repo, bad_rev, bad_fn)

    # --- Finding 3: Strict safetensors spec, single-FD header validation, cross-shard duplicates, dense SVD cap ---
    def test_finding3_safetensors_strict_spec_duplicates_and_dense_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            def _write_raw_st(path: Path, hdr_bytes: bytes, payload: bytes) -> None:
                with path.open("wb") as f:
                    f.write(struct.pack("<Q", len(hdr_bytes)))
                    f.write(hdr_bytes)
                    f.write(payload)

            # 1) Header cap rejection
            p_cap = tdp / "hdr_cap.safetensors"
            _write_raw_st(p_cap, b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', b"\x00" * 4)
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.read_safetensors_header(p_cap, max_header_bytes=16)

            # 2) Duplicate JSON keys rejected in header-only inspect AND full load
            p_dup = tdp / "dup_key.safetensors"
            _write_raw_st(
                p_dup,
                b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
                b"\x00" * 4,
            )
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.read_safetensors_header(p_dup)
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.load_safetensors_numpy(p_dup)

            # 3) Coercive non-int shape / offsets rejected (float, bool, str)
            for bad_hdr in (
                b'{"a":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}}',
                b'{"a":{"dtype":"F32","shape":[true],"data_offsets":[0,4]}}',
                b'{"a":{"dtype":"F32","shape":["1"],"data_offsets":[0,4]}}',
                b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0.0,4]}}',
                b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[false,4]}}',
            ):
                p_bad = tdp / "bad_int.safetensors"
                _write_raw_st(p_bad, bad_hdr, b"\x00" * 4)
                with self.assertRaises(lrb.SafeTensorsFormatError):
                    lrb.read_safetensors_header(p_bad)

            # 4) Overlapping spans, gap in payload, and trailing unreferenced bytes rejected in inspect AND load
            p_ov = tdp / "overlap.safetensors"
            _write_raw_st(
                p_ov,
                b'{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}',
                b"\x00" * 12,
            )
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.read_safetensors_header(p_ov)

            p_gap = tdp / "gap.safetensors"
            _write_raw_st(
                p_gap,
                b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}',
                b"\x00" * 12,
            )
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.read_safetensors_header(p_gap)

            p_trail = tdp / "trail.safetensors"
            _write_raw_st(p_trail, b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', b"\x00" * 8)
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.read_safetensors_header(p_trail)

            # 5) Duplicate tensor key across shards rejected in inspect_lora_target AND load_arbitrary_lora
            sh_dup = tdp / "dup_shards"
            sh_dup.mkdir()
            lrb.save_safetensors_numpy(
                {
                    "model.layers.0.mlp.up_proj.lora_A.weight": np.ones((2, 8), dtype=np.float32),
                    "model.layers.0.mlp.up_proj.lora_B.weight": np.ones((8, 2), dtype=np.float32),
                },
                sh_dup / "s1.safetensors",
            )
            lrb.save_safetensors_numpy(
                {"model.layers.0.mlp.up_proj.lora_A.weight": np.ones((2, 8), dtype=np.float32)},
                sh_dup / "s2.safetensors",
            )
            tgt_dup = lrb.ResolvedTarget(
                label="dup_shards",
                source_spec=str(sh_dup),
                safetensors_files=[sh_dup / "s1.safetensors", sh_dup / "s2.safetensors"],
            )
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.inspect_lora_target(tgt_dup)
            with self.assertRaises(lrb.SafeTensorsFormatError):
                lrb.load_arbitrary_lora(tgt_dup)

            # 6) Dense LoHa / full_diff workspace cap enforced fail-closed
            rng = np.random.default_rng(7)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_loha_svd(
                    rng.normal(size=(32, 8)),
                    rng.normal(size=(8, 32)),
                    rng.normal(size=(32, 8)),
                    rng.normal(size=(8, 32)),
                    max_dense_elements=512,  # 32*32=1024 > 512, and r1*r2=64 >= min(32,32) forces dense fallback
                )
            p_fd = tdp / "big_diff.safetensors"
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": rng.normal(size=(32, 32)).astype(np.float32)}, p_fd)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_fd)])[0], max_dense_elements=512)

    # --- Finding 4: Never emit unverified "orthogonal" control when 2*rank > width ---
    def test_finding4_orthogonal_control_fail_closed_when_rank_exceeds_half_width(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p = tdp / "width4_rank4.safetensors"
            rng = np.random.default_rng(19)
            lrb.save_safetensors_numpy(
                {
                    "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": rng.normal(size=(4, 4)).astype(np.float32),
                    "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": rng.normal(size=(4, 4)).astype(np.float32),
                },
                p,
            )
            ld = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p)])[0])
            rep_dummy = tdp / "rep.json"
            rep_dummy.write_text("{}\n", encoding="utf-8")

            # width=4, rank=4 -> 2*4=8 > 4 MUST FAIL CLOSED (never emit unverified control!)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.export_ridge_anti_cart_v1(
                    ld, tdp / "cart_fail", report_path=rep_dummy, report_sha256=lrb.sha256_file(rep_dummy), rank=4
                )

            # width=4, rank=2 -> 2*2=4 <= 4 MUST SUCCEED with verified FP64 & deployed cross-orthogonality!
            ok = lrb.export_ridge_anti_cart_v1(
                ld, tdp / "cart_ok", report_path=rep_dummy, report_sha256=lrb.sha256_file(rep_dummy), rank=2
            )
            self.assertIsNotNone(ok)
            assert ok is not None
            ctrl_info = ok["random_orthogonal_control"]
            self.assertIsNotNone(ctrl_info["max_cross_dot_vs_treatment_deployed"])
            self.assertLess(ctrl_info["max_cross_dot_vs_treatment_deployed"], 5e-3)
            self.assertLess(ctrl_info["max_cross_spectral_norm_vs_treatment_fp64"], 1e-10)

            # export_ultra_tiny_lora orthogonal control on full-rank 4x4 MUST ALSO fail closed!
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.export_ultra_tiny_lora(
                    ld,
                    tdp / "ctrl_fail.safetensors",
                    rank=1,
                    keep_names={m.name for m in ld.matrices},
                    label="ctrl_fail",
                    orthogonal_random_control_seed=42,
                )

    # --- Finding 5: Truncated stored SVD factors must NOT fake exact cross-LoRA cosine or safe_to_stack ---
    def test_finding5_truncated_svd_cross_lora_cosine_bounded_and_excluded_from_safe_stack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p1 = tdp / "eye_a.safetensors"
            p2 = tdp / "eye_b.safetensors"
            eye4 = np.eye(4, dtype=np.float32)
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": eye4}, p1)
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": eye4}, p2)

            # Truncated max_store_rank=1 on identical 4x4 identity matrices
            rep_trunc = lrb.run_analysis(
                [f"a={p1}", f"b={p2}"],
                out_dir=tdp / "out_trunc",
                max_store_rank=1,
                quiet=True,
            )
            inter_t = rep_trunc["cross_lora_interference"]
            self.assertFalse(inter_t["all_pairs_exact"])
            self.assertIsNone(inter_t["global_frobenius_cosine_matrix"]["a"]["b"])
            pv = inter_t["pairwise_verdicts"][0]
            self.assertFalse(pv["frobenius_cosine_is_exact"])
            self.assertIsNone(pv["frobenius_cosine"])
            self.assertAlmostEqual(pv["frobenius_cosine_stored_approx"], 0.25, places=4)
            # Interval must contain the true cosine 1.0!
            lo, hi = pv["frobenius_cosine_interval"]
            self.assertLessEqual(lo, 1.0)
            self.assertGreaterEqual(hi, 1.0)
            self.assertEqual(pv["deterministic_composition_status"], "indeterminate_truncated_svd")
            self.assertFalse(inter_t["stacked_composition_audit"]["safe_to_stack_all"])
            self.assertEqual(inter_t["stacked_composition_audit"]["num_indeterminate_truncated_pairs"], 1)

            # Full untruncated max_store_rank=4 on identical 4x4 identity matrices -> exact 1.0 high_conflict!
            rep_full = lrb.run_analysis(
                [f"a={p1}", f"b={p2}"],
                out_dir=tdp / "out_full",
                max_store_rank=4,
                quiet=True,
            )
            inter_f = rep_full["cross_lora_interference"]
            self.assertTrue(inter_f["all_pairs_exact"])
            self.assertAlmostEqual(inter_f["global_frobenius_cosine_matrix"]["a"]["b"], 1.0, places=5)
            self.assertEqual(inter_f["pairwise_verdicts"][0]["deterministic_composition_status"], "high_conflict")
            self.assertFalse(inter_f["stacked_composition_audit"]["safe_to_stack_all"])

    # --- Rev2 Catch 1: Truncated reference I4 (max_store_rank=1, seed=42) MUST fail closed on orthogonal random control ---
    def test_rev2_catch1_truncated_i4_orthogonal_control_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_i4 = tdp / "i4.safetensors"
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": np.eye(4, dtype=np.float64)}, p_i4)
            ld_trunc = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_i4)])[0], max_store_rank=1)
            self.assertTrue(ld_trunc.matrices[0].is_truncated)
            # Exact independent review repro: I4 max_store_rank=1 seed=42 rank-1 random control MUST NOT claim 0 inner product!
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.export_ultra_tiny_lora(
                    ld_trunc,
                    tdp / "ctrl_i4_trunc.safetensors",
                    rank=1,
                    keep_names={m.name for m in ld_trunc.matrices},
                    label="ctrl_i4_trunc",
                    orthogonal_random_control_seed=42,
                )

    # --- Rev2 Catch 2: Scale invariance at 1e-16*I4 & 1e-100*I4, genuine zero norm, and conservative outward rounding ---
    def test_rev2_catch2_scale_invariance_tiny_matrices_zero_norm_and_outward_rounding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for scale_lbl, scale_val in (("1e-16", 1e-16), ("1e-100", 1e-100)):
                pa = tdp / f"tiny_a_{scale_lbl}.safetensors"
                pb = tdp / f"tiny_b_{scale_lbl}.safetensors"
                mat = (scale_val * np.eye(4, dtype=np.float64))
                lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": mat}, pa)
                lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": mat}, pb)

                # Truncated max_store_rank=1: MUST detect is_truncated=True, exact=False, interval containing 1.0!
                rep_t = lrb.run_analysis(
                    [f"a={pa}", f"b={pb}"],
                    out_dir=tdp / f"out_t_{scale_lbl}",
                    max_store_rank=1,
                    quiet=True,
                )
                inter_t = rep_t["cross_lora_interference"]
                self.assertFalse(inter_t["all_pairs_exact"], f"Failed exact=False at scale {scale_lbl}")
                pv_t = inter_t["pairwise_verdicts"][0]
                self.assertFalse(pv_t["frobenius_cosine_is_exact"])
                self.assertIsNone(pv_t["frobenius_cosine"])
                self.assertAlmostEqual(pv_t["frobenius_cosine_stored_approx"], 0.25, places=5)
                lo_t, hi_t = pv_t["frobenius_cosine_interval"]
                self.assertLessEqual(lo_t, 1.0)
                self.assertGreaterEqual(hi_t, 1.0)
                self.assertEqual(pv_t["deterministic_composition_status"], "indeterminate_truncated_svd")
                self.assertFalse(inter_t["stacked_composition_audit"]["safe_to_stack_all"])

                # Full untruncated max_store_rank=4: MUST report exact=True, cosine=1.0, interval=[1.0, 1.0]!
                rep_f = lrb.run_analysis(
                    [f"a={pa}", f"b={pb}"],
                    out_dir=tdp / f"out_f_{scale_lbl}",
                    max_store_rank=4,
                    quiet=True,
                )
                inter_f = rep_f["cross_lora_interference"]
                self.assertTrue(inter_f["all_pairs_exact"], f"Failed exact=True at scale {scale_lbl}")
                pv_f = inter_f["pairwise_verdicts"][0]
                self.assertAlmostEqual(pv_f["frobenius_cosine"], 1.0, places=5)
                self.assertEqual(pv_f["frobenius_cosine_interval"], [1.0, 1.0])
                self.assertEqual(pv_f["deterministic_composition_status"], "high_conflict")

            # Genuinely zero-norm pair MUST be handled explicitly without NaN or false truncation
            pz1 = tdp / "zero1.safetensors"
            pz2 = tdp / "zero2.safetensors"
            z4 = np.zeros((4, 4), dtype=np.float64)
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": z4}, pz1)
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": z4}, pz2)
            rep_z = lrb.run_analysis([f"z1={pz1}", f"z2={pz2}"], out_dir=tdp / "out_zero", max_store_rank=1, quiet=True)
            inter_z = rep_z["cross_lora_interference"]
            self.assertTrue(inter_z["all_pairs_exact"])
            self.assertEqual(inter_z["global_frobenius_cosine_matrix"]["z1"]["z2"], 0.0)
            self.assertEqual(inter_z["pairwise_verdicts"][0]["frobenius_cosine_interval"], [0.0, 0.0])

            # Conservative outward rounding check on a narrow truncated interval:
            # Construct diagonal matrices [1.0, 1e-4, 0, 0] and [1.0, -1e-4, 0, 0] truncated to rank 1!
            # Exact cosine = (1 - 1e-8) / (1 + 1e-8) ~= 0.99999998; stored approx = 1 / (1 + 1e-8) ~= 0.99999999;
            # error radius ~= 2e-4 -> outward serialized interval MUST satisfy lo_ser <= c_true <= hi_ser
            # AND lo_ser <= c_lo_exact AND hi_ser >= c_hi_exact!
            pm1 = tdp / "m_narrow1.safetensors"
            pm2 = tdp / "m_narrow2.safetensors"
            d1 = np.diag([1.0, 1.234567e-4, 0.0, 0.0]).astype(np.float64)
            d2 = np.diag([1.0, -1.234567e-4, 0.0, 0.0]).astype(np.float64)
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": d1}, pm1)
            lrb.save_safetensors_numpy({"model.layers.0.mlp.up_proj.diff": d2}, pm2)
            rep_n = lrb.run_analysis([f"m1={pm1}", f"m2={pm2}"], out_dir=tdp / "out_narrow", max_store_rank=1, quiet=True)
            pv_n = rep_n["cross_lora_interference"]["pairwise_verdicts"][0]
            self.assertFalse(pv_n["frobenius_cosine_is_exact"])
            true_cos = float(np.sum(d1 * d2) / (np.linalg.norm(d1) * np.linalg.norm(d2)))
            lo_n, hi_n = pv_n["frobenius_cosine_interval"]
            self.assertLessEqual(lo_n, true_cos)
            self.assertGreaterEqual(hi_n, true_cos)
            # Directly verify outward-rounding helper inequalities on tricky boundary values
            for x in (-0.9999999, -0.1234567, 0.0, 0.1234561, 0.1234569, 0.29, 0.9999999):
                self.assertLessEqual(lrb._round_down_clamped(x, digits=6), x)
                self.assertGreaterEqual(lrb._round_up_clamped(x, digits=6), x)
            for r in (0.0, 1e-12, 0.1234561, 0.9999991):
                self.assertGreaterEqual(lrb._round_up_nonneg(r, digits=6), r)

    # --- Rev3 Blocker: Scale-normalized post-quantization export fidelity vs reloaded factors (1e-16*I4, normal, zero) ---
    def test_rev3_export_fidelity_matches_reloaded_factors_across_all_routes(self) -> None:
        def _reconstruct_ultra_tiny(path: Path, base_names: Sequence[str], shape_map: Dict[str, Tuple[int, int]]) -> Dict[str, np.ndarray]:
            raw, _, _ = lrb.load_safetensors_numpy(path)
            out: Dict[str, np.ndarray] = {}
            for bn in base_names:
                ka, kb, kal = f"{bn}.lora_A.weight", f"{bn}.lora_B.weight", f"{bn}.alpha"
                if ka in raw and kb in raw:
                    A = raw[ka].astype(np.float64)
                    B = raw[kb].astype(np.float64)
                    rk = A.shape[0]
                    alpha = float(raw[kal].reshape(-1)[0]) if kal in raw else float(rk)
                    scale = (alpha / float(rk)) if rk > 0 else 1.0
                    out[bn] = scale * (B @ A)
                else:
                    out[bn] = np.zeros(shape_map[bn], dtype=np.float64)
            return out

        def _reconstruct_int4_packed(path: Path, base_names: Sequence[str], shape_map: Dict[str, Tuple[int, int]]) -> Dict[str, np.ndarray]:
            raw, meta, _ = lrb.load_safetensors_numpy(path)
            gs = int(meta.get("group_size", "64"))
            out: Dict[str, np.ndarray] = {}
            for bn in base_names:
                if f"{bn}.A.qdata" in raw and f"{bn}.B.qdata" in raw:
                    A = lrb.dequantize_group_int4({s: raw[f"{bn}.A.{s}"] for s in ("qdata", "scale", "zero", "shape")}, gs).astype(np.float64)
                    B = lrb.dequantize_group_int4({s: raw[f"{bn}.B.{s}"] for s in ("qdata", "scale", "zero", "shape")}, gs).astype(np.float64)
                    self.assertTrue(np.all(np.isfinite(A)) and np.all(np.isfinite(B)))
                    out[bn] = B @ A
                else:
                    out[bn] = np.zeros(shape_map[bn], dtype=np.float64)
            return out

        def _reconstruct_shared_basis(path: Path, base_names: Sequence[str], shape_map: Dict[str, Tuple[int, int]]) -> Dict[str, np.ndarray]:
            raw, meta, _ = lrb.load_safetensors_numpy(path)
            is_int4 = meta.get("quantize_basis_int4", "False") == "True"
            gs = int(meta.get("group_size", "64"))
            bases_dict: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for gid in sorted({k.split(".")[1] for k in raw if k.startswith("basis.")}):
                if is_int4:
                    qu = lrb.dequantize_group_int4({s: raw[f"basis.{gid}.Qu.{s}"] for s in ("qdata", "scale", "zero", "shape")}, gs).astype(np.float64)
                    qv = lrb.dequantize_group_int4({s: raw[f"basis.{gid}.Qv.{s}"] for s in ("qdata", "scale", "zero", "shape")}, gs).astype(np.float64)
                else:
                    qu = raw[f"basis.{gid}.Qu"].astype(np.float64)
                    qv = raw[f"basis.{gid}.Qv"].astype(np.float64)
                bases_dict[gid] = (qu, qv)
            out: Dict[str, np.ndarray] = {bn: np.zeros(shape_map[bn], dtype=np.float64) for bn in base_names}
            for k, c_arr in raw.items():
                if not k.startswith("core."):
                    continue
                _, gid, bn = k.split(".", 2)
                qu, qv = bases_dict[gid]
                out[bn] = qu @ c_arr.astype(np.float64) @ qv.T
            return out

        def _direct_fidelity(src_map: Dict[str, np.ndarray], hat_map: Dict[str, np.ndarray]) -> Tuple[float, float]:
            ref_n = lrb._vec_norm_f64(np.array([lrb._vec_norm_f64(src_map[k]) for k in sorted(src_map)], dtype=np.float64))
            err_n = lrb._vec_norm_f64(np.array([lrb._vec_norm_f64(src_map[k] - hat_map[k]) for k in sorted(src_map)], dtype=np.float64))
            return lrb._fidelity_from_norms(err_n, ref_n)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1) Exact independent review repro: 1e-16 * I4 saved as F64 (test BOTH full max_store_rank=4 and truncated max_store_rank=1)
            base_i4 = "model.layers.0.mlp.up_proj"
            M_tiny = (1e-16 * np.eye(4, dtype=np.float64))
            p_tiny = tdp / "tiny_i4_f64.safetensors"
            lrb.save_safetensors_numpy({f"{base_i4}.diff": M_tiny}, p_tiny)
            src_tiny = {base_i4: M_tiny}
            shp_tiny = {base_i4: (4, 4)}

            for store_rk in (4, 1):
                ld = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_tiny)])[0], max_store_rank=store_rk)
                keep_all = {m.name for m in ld.matrices}

                # FP16 underflows to exact zero -> measured rel_err=1.0, retained=0.0%
                p_fp16 = tdp / f"tiny_r1_fp16_s{store_rk}.safetensors"
                rec_fp16 = lrb.export_ultra_tiny_lora(ld, p_fp16, rank=1, keep_names=keep_all, label="fp16", save_dtype="float16")
                hat_fp16 = _reconstruct_ultra_tiny(p_fp16, [base_i4], shp_tiny)
                self.assertTrue(np.all(hat_fp16[base_i4] == 0.0))
                dir_ret, dir_err = _direct_fidelity(src_tiny, hat_fp16)
                self.assertAlmostEqual(dir_err, 1.0, places=12)
                self.assertAlmostEqual(dir_ret, 0.0, places=12)
                self.assertEqual(rec_fp16["relative_frob_error"], 1.0)
                self.assertEqual(rec_fp16["exact_frob_energy_retained_pct"], 0.0)

                # FP32 retains exact rank-1 -> measured rel_err=sqrt(3)/2 (~0.86603), retained=25.0%
                p_fp32 = tdp / f"tiny_r1_fp32_s{store_rk}.safetensors"
                rec_fp32 = lrb.export_ultra_tiny_lora(ld, p_fp32, rank=1, keep_names=keep_all, label="fp32", save_dtype="float32")
                hat_fp32 = _reconstruct_ultra_tiny(p_fp32, [base_i4], shp_tiny)
                dir_ret, dir_err = _direct_fidelity(src_tiny, hat_fp32)
                self.assertAlmostEqual(dir_err, math.sqrt(3.0) / 2.0, places=6)
                self.assertAlmostEqual(dir_ret, 25.0, places=4)
                self.assertAlmostEqual(rec_fp32["relative_frob_error"], dir_err, places=4)
                self.assertAlmostEqual(rec_fp32["exact_frob_energy_retained_pct"], dir_ret, places=2)

                # BF16 and FP64 must also match reloaded dense error
                for dt in ("bfloat16", "float64"):
                    p_dt = tdp / f"tiny_r1_{dt}_s{store_rk}.safetensors"
                    rec_dt = lrb.export_ultra_tiny_lora(ld, p_dt, rank=1, keep_names=keep_all, label=dt, save_dtype=dt)
                    hat_dt = _reconstruct_ultra_tiny(p_dt, [base_i4], shp_tiny)
                    dir_ret, dir_err = _direct_fidelity(src_tiny, hat_dt)
                    self.assertAlmostEqual(rec_dt["relative_frob_error"], dir_err, places=4)
                    self.assertAlmostEqual(rec_dt["exact_frob_energy_retained_pct"], dir_ret, places=2)

                # INT4 packed must emit finite tensors and match reloaded dequantized error (1.0 / 0.0% at 1e-16)
                p_i4 = tdp / f"tiny_r1_int4_s{store_rk}.safetensors"
                rec_i4 = lrb.export_lace_int4_packed(ld, p_i4, rank=1, keep_names=keep_all, label="int4")
                hat_i4 = _reconstruct_int4_packed(p_i4, [base_i4], shp_tiny)
                dir_ret, dir_err = _direct_fidelity(src_tiny, hat_i4)
                self.assertAlmostEqual(rec_i4["relative_frob_error"], dir_err, places=4)
                self.assertAlmostEqual(rec_i4["exact_frob_energy_retained_pct"], dir_ret, places=2)

                # Shared basis (FP16 basis AND INT4 basis) must match reloaded reconstruction error (global + per_group)
                for q_b in (False, True):
                    p_sb = tdp / f"tiny_sb_q{int(q_b)}_s{store_rk}.safetensors"
                    rec_sb = lrb.export_shared_basis_lace(ld, p_sb, basis_energy_frac=0.90, label="sb", quantize_basis_int4=q_b)
                    hat_sb = _reconstruct_shared_basis(p_sb, [base_i4], shp_tiny)
                    dir_ret, dir_err = _direct_fidelity(src_tiny, hat_sb)
                    self.assertAlmostEqual(rec_sb["relative_frob_error"], dir_err, places=4)
                    self.assertAlmostEqual(rec_sb["exact_frob_energy_retained_pct"], dir_ret, places=2)
                    grp_rec = next(iter(rec_sb["per_group"].values()))
                    self.assertAlmostEqual(grp_rec["relative_frob_error"], dir_err, places=4)
                    self.assertAlmostEqual(grp_rec["frob_energy_retained_pct"], dir_ret, places=2)

                if store_rk == 4:
                    # Activation perturbation parity at 1e-16 must distinguish FP16 zero vs FP32 rank-1!
                    par = lrb.measure_activation_perturbation_parity(ld, {"fp16": p_fp16, "fp32": p_fp32})
                    self.assertEqual(par["fp16"]["global_perturbation_cosine"], 0.0)
                    self.assertEqual(par["fp16"]["global_perturbation_r2"], 0.0)
                    self.assertGreater(par["fp32"]["global_perturbation_cosine"], 0.25)
                    self.assertGreater(par["fp32"]["global_perturbation_r2"], 0.05)

            # 2) Normal-scale multi-layer LoRA comparing reloaded factors across ALL routes + partial layer pruning
            rng = np.random.default_rng(20261128)
            norm_tensors: Dict[str, np.ndarray] = {}
            src_norm: Dict[str, np.ndarray] = {}
            shp_norm: Dict[str, Tuple[int, int]] = {}
            bases_norm = [f"model.layers.{i}.mlp.up_proj" for i in range(3)]
            for idx, bn in enumerate(bases_norm):
                A = rng.normal(0.0, 0.25, size=(4, 16)).astype(np.float32)
                B = rng.normal(0.0, 0.25 * (idx + 1), size=(12, 4)).astype(np.float32)
                norm_tensors[f"{bn}.lora_A.weight"] = A
                norm_tensors[f"{bn}.lora_B.weight"] = B
                norm_tensors[f"{bn}.alpha"] = np.array(4.0, dtype=np.float32)
                src_norm[bn] = B.astype(np.float64) @ A.astype(np.float64)
                shp_norm[bn] = (12, 16)
            p_norm = tdp / "normal_multi.safetensors"
            lrb.save_safetensors_numpy(norm_tensors, p_norm)
            ld_norm = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_norm)])[0])
            keep_all_n = {m.name for m in ld_norm.matrices}
            keep_sub_n = {bases_norm[0], bases_norm[2]}

            for dt in ("float16", "bfloat16", "float32", "float64"):
                for tag, kn in (("all", keep_all_n), ("sub", keep_sub_n)):
                    p_out = tdp / f"norm_{dt}_{tag}.safetensors"
                    rec = lrb.export_ultra_tiny_lora(ld_norm, p_out, rank=2, keep_names=kn, label=f"{dt}_{tag}", save_dtype=dt)
                    hat = _reconstruct_ultra_tiny(p_out, bases_norm, shp_norm)
                    dir_ret, dir_err = _direct_fidelity(src_norm, hat)
                    self.assertAlmostEqual(rec["relative_frob_error"], dir_err, places=4)
                    self.assertAlmostEqual(rec["exact_frob_energy_retained_pct"], dir_ret, places=2)

            for tag, kn in (("all", keep_all_n), ("sub", keep_sub_n)):
                p_out = tdp / f"norm_int4_{tag}.safetensors"
                rec = lrb.export_lace_int4_packed(ld_norm, p_out, rank=2, keep_names=kn, label=f"int4_{tag}", group_size=16)
                hat = _reconstruct_int4_packed(p_out, bases_norm, shp_norm)
                dir_ret, dir_err = _direct_fidelity(src_norm, hat)
                self.assertAlmostEqual(rec["relative_frob_error"], dir_err, places=4)
                self.assertAlmostEqual(rec["exact_frob_energy_retained_pct"], dir_ret, places=2)

            for q_b in (False, True):
                p_out = tdp / f"norm_sb_q{int(q_b)}.safetensors"
                rec = lrb.export_shared_basis_lace(ld_norm, p_out, basis_energy_frac=0.90, label=f"sb_{int(q_b)}", quantize_basis_int4=q_b, group_size=16)
                hat = _reconstruct_shared_basis(p_out, bases_norm, shp_norm)
                dir_ret, dir_err = _direct_fidelity(src_norm, hat)
                self.assertAlmostEqual(rec["relative_frob_error"], dir_err, places=4)
                self.assertAlmostEqual(rec["exact_frob_energy_retained_pct"], dir_ret, places=2)

            # 3) Genuine zero source (0 * I4): all routes report rel_err=0.0, retained=100.0%, finite zero factors; anti_cart returns None
            p_zero = tdp / "zero_i4_f64.safetensors"
            lrb.save_safetensors_numpy({f"{base_i4}.diff": np.zeros((4, 4), dtype=np.float64)}, p_zero)
            ld_z = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_zero)])[0])
            keep_z = {m.name for m in ld_z.matrices}
            p_z_fp16 = tdp / "zero_fp16.safetensors"
            rec_z_fp16 = lrb.export_ultra_tiny_lora(ld_z, p_z_fp16, rank=1, keep_names=keep_z, label="z_fp16", save_dtype="float16")
            self.assertEqual(rec_z_fp16["relative_frob_error"], 0.0)
            self.assertEqual(rec_z_fp16["exact_frob_energy_retained_pct"], 100.0)
            self.assertTrue(np.all(_reconstruct_ultra_tiny(p_z_fp16, [base_i4], shp_tiny)[base_i4] == 0.0))

            p_z_i4 = tdp / "zero_int4.safetensors"
            rec_z_i4 = lrb.export_lace_int4_packed(ld_z, p_z_i4, rank=1, keep_names=keep_z, label="z_int4")
            self.assertEqual(rec_z_i4["relative_frob_error"], 0.0)
            self.assertEqual(rec_z_i4["exact_frob_energy_retained_pct"], 100.0)
            self.assertTrue(np.all(_reconstruct_int4_packed(p_z_i4, [base_i4], shp_tiny)[base_i4] == 0.0))

            p_z_sb = tdp / "zero_sb.safetensors"
            rec_z_sb = lrb.export_shared_basis_lace(ld_z, p_z_sb, basis_energy_frac=0.90, label="z_sb", quantize_basis_int4=True)
            self.assertEqual(rec_z_sb["relative_frob_error"], 0.0)
            self.assertEqual(rec_z_sb["exact_frob_energy_retained_pct"], 100.0)
            self.assertTrue(np.all(_reconstruct_shared_basis(p_z_sb, [base_i4], shp_tiny)[base_i4] == 0.0))

            par_z = lrb.measure_activation_perturbation_parity(ld_z, {"z_fp16": p_z_fp16})
            self.assertEqual(par_z["z_fp16"]["global_perturbation_cosine"], 1.0)
            self.assertEqual(par_z["z_fp16"]["global_perturbation_r2"], 1.0)

            rep_dummy = tdp / "rep_z.json"
            rep_dummy.write_text("{}\n", encoding="utf-8")
            self.assertIsNone(
                lrb.export_ridge_anti_cart_v1(ld_z, tdp / "cart_z", report_path=rep_dummy, report_sha256=lrb.sha256_file(rep_dummy), rank=2)
            )

            # Anti-cart at 1e-16 scale (8x8 rank-2 -> 2*rank <= 8) must still compute exact variance explained (25% for 2 of 8 equal modes)
            p_tiny8 = tdp / "tiny8_f64.safetensors"
            lrb.save_safetensors_numpy({f"{base_i4}.diff": (1e-16 * np.eye(8, dtype=np.float64))}, p_tiny8)
            ld_t8 = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_tiny8)])[0])
            cart_t8 = lrb.export_ridge_anti_cart_v1(ld_t8, tdp / "cart_t8", report_path=rep_dummy, report_sha256=lrb.sha256_file(rep_dummy), rank=2)
            self.assertIsNotNone(cart_t8)
            assert cart_t8 is not None
            self.assertAlmostEqual(cart_t8["energy_explained_pct"], 50.0, places=2)  # k_take=min(4,8)=4 modes stacked -> top 2 of 4 = 50%

            # Unsupported save_dtype fails closed
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.export_ultra_tiny_lora(ld_z, tdp / "bad_dt.safetensors", rank=1, keep_names=keep_z, label="bad", save_dtype="int8")

    # --- Rev4 Catch 1: Truncated reference + quantized export omitted-tail cross-term MUST emit rigorous bounds (never fake exact!) ---
    def test_rev4_catch1_truncated_reference_export_omitted_tail_cross_term_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"

            for seed in (1, 2, 3):
                M = np.random.default_rng(seed).normal(size=(16, 16)).astype(np.float64)
                p_src = tdp / f"rand16_s{seed}.safetensors"
                lrb.save_safetensors_numpy({f"{base_k}.diff": M}, p_src)
                ref_norm = float(np.linalg.norm(M, ord="fro"))

                # Truncated max_store_rank=2, INT4 rank=2 group_size=16 (exact independent review repro!)
                ld_trunc = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_src)])[0], max_store_rank=2)
                self.assertTrue(ld_trunc.matrices[0].is_truncated)
                keep_all = {m.name for m in ld_trunc.matrices}

                p_i4 = tdp / f"rand16_s{seed}_trunc_int4.safetensors"
                rec_i4 = lrb.export_lace_int4_packed(ld_trunc, p_i4, rank=2, keep_names=keep_all, label="int4_trunc", group_size=16)
                raw_i4, _, _ = lrb.load_safetensors_numpy(p_i4)
                A_deq = lrb.dequantize_group_int4({s: raw_i4[f"{base_k}.A.{s}"] for s in ("qdata", "scale", "zero", "shape")}, 16).astype(np.float64)
                B_deq = lrb.dequantize_group_int4({s: raw_i4[f"{base_k}.B.{s}"] for s in ("qdata", "scale", "zero", "shape")}, 16).astype(np.float64)
                true_rel = float(np.linalg.norm(M - (B_deq @ A_deq), ord="fro")) / ref_norm
                true_ret = 100.0 * max(0.0, 1.0 - true_rel * true_rel)

                self.assertFalse(rec_i4["fidelity_is_exact"], f"seed={seed} must not claim exact on truncated INT4")
                self.assertIsNone(rec_i4["relative_frob_error"])
                self.assertIsNone(rec_i4["exact_frob_energy_retained_pct"])
                self.assertEqual(rec_i4["fidelity_unexact_reason"], "truncated_reference_omitted_tail_cross_term")
                rel_lo, rel_hi = rec_i4["relative_frob_error_interval"]
                ret_lo, ret_hi = rec_i4["frob_energy_retained_pct_interval"]
                self.assertLessEqual(rel_lo, true_rel)
                self.assertGreaterEqual(rel_hi, true_rel)
                self.assertLessEqual(ret_lo, true_ret)
                self.assertGreaterEqual(ret_hi, true_ret)
                self.assertLess(rel_hi - rel_lo, 0.02)

                if seed == 1:
                    # Also verify FP16 ultra_tiny and shared-basis on the truncated seed-1 reference!
                    p_fp16 = tdp / "rand16_s1_trunc_fp16.safetensors"
                    rec_fp16 = lrb.export_ultra_tiny_lora(ld_trunc, p_fp16, rank=2, keep_names=keep_all, label="fp16_trunc", save_dtype="float16")
                    raw_fp = lrb.load_safetensors_numpy(p_fp16)[0]
                    M_hat_fp = raw_fp[f"{base_k}.lora_B.weight"].astype(np.float64) @ raw_fp[f"{base_k}.lora_A.weight"].astype(np.float64)
                    true_rel_fp = float(np.linalg.norm(M - M_hat_fp, ord="fro")) / ref_norm
                    true_ret_fp = 100.0 * max(0.0, 1.0 - true_rel_fp * true_rel_fp)
                    self.assertFalse(rec_fp16["fidelity_is_exact"])
                    self.assertIsNone(rec_fp16["relative_frob_error"])
                    self.assertIsNone(rec_fp16["exact_frob_energy_retained_pct"])
                    self.assertLessEqual(rec_fp16["relative_frob_error_interval"][0], true_rel_fp)
                    self.assertGreaterEqual(rec_fp16["relative_frob_error_interval"][1], true_rel_fp)
                    self.assertLessEqual(rec_fp16["frob_energy_retained_pct_interval"][0], true_ret_fp)
                    self.assertGreaterEqual(rec_fp16["frob_energy_retained_pct_interval"][1], true_ret_fp)

                    p_sb = tdp / "rand16_s1_trunc_sb.safetensors"
                    rec_sb = lrb.export_shared_basis_lace(ld_trunc, p_sb, basis_energy_frac=0.90, label="sb_trunc", quantize_basis_int4=True, group_size=16)
                    raw_sb, _, _ = lrb.load_safetensors_numpy(p_sb)
                    gid = sorted({k.split(".")[1] for k in raw_sb if k.startswith("basis.")})[0]
                    qu = lrb.dequantize_group_int4({s: raw_sb[f"basis.{gid}.Qu.{s}"] for s in ("qdata", "scale", "zero", "shape")}, 16).astype(np.float64)
                    qv = lrb.dequantize_group_int4({s: raw_sb[f"basis.{gid}.Qv.{s}"] for s in ("qdata", "scale", "zero", "shape")}, 16).astype(np.float64)
                    c_arr = raw_sb[f"core.{gid}.{base_k}"].astype(np.float64)
                    true_rel_sb = float(np.linalg.norm(M - (qu @ c_arr @ qv.T), ord="fro")) / ref_norm
                    self.assertFalse(rec_sb["fidelity_is_exact"])
                    self.assertIsNone(rec_sb["relative_frob_error"])
                    self.assertLessEqual(rec_sb["relative_frob_error_interval"][0], true_rel_sb)
                    self.assertGreaterEqual(rec_sb["relative_frob_error_interval"][1], true_rel_sb)
                    grp_r = next(iter(rec_sb["per_group"].values()))
                    self.assertFalse(grp_r["fidelity_is_exact"])
                    self.assertIsNone(grp_r["frob_energy_retained_pct"])

                    # Activation parity on a truncated reference must NOT claim full-matrix parity!
                    par_t = lrb.measure_activation_perturbation_parity(ld_trunc, {"fp16_trunc": p_fp16})
                    self.assertTrue(par_t["fp16_trunc"]["reference_is_truncated"])
                    self.assertIsNone(par_t["fp16_trunc"]["global_perturbation_cosine"])
                    self.assertIsNone(par_t["fp16_trunc"]["global_perturbation_r2"])
                    self.assertIsNotNone(par_t["fp16_trunc"]["stored_subspace_perturbation_cosine"])

                    # Untruncated max_store_rank=16 on seed 1 INT4 MUST report exact=True matching on-disk dense error!
                    ld_full = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_src)])[0], max_store_rank=16)
                    self.assertFalse(ld_full.matrices[0].is_truncated)
                    p_i4_full = tdp / "rand16_s1_full_int4.safetensors"
                    rec_full = lrb.export_lace_int4_packed(ld_full, p_i4_full, rank=2, keep_names={m.name for m in ld_full.matrices}, label="int4_full", group_size=16)
                    self.assertTrue(rec_full["fidelity_is_exact"])
                    self.assertAlmostEqual(rec_full["relative_frob_error"], true_rel, places=4)
                    self.assertAlmostEqual(rec_full["exact_frob_energy_retained_pct"], true_ret, places=2)

    # --- Rev4 Catch 2: Exponent-aware exact_lowrank_svd / exact_lokr_svd / reconstruction error + unrepresentable rejection ---
    def test_rev4_catch2_exponent_aware_svd_mixed_scales_and_unrepresentable_rejection(self) -> None:
        # 1) Exact independent review repros: scalar B=1e200, A=1e-200, scale=1e200 -> 1e200 (not inf!) and reciprocal -> 1e-200 (not 0!)
        U1, s1, Vt1 = lrb.exact_lowrank_svd(np.array([[1e200]]), np.array([[1e-200]]), scale=1e200)
        self.assertTrue(np.all(np.isfinite(s1)))
        self.assertAlmostEqual(float(s1[0]) / 1e200, 1.0, places=12)
        self.assertAlmostEqual(float(U1[0, 0] * Vt1[0, 0]), 1.0, places=12)

        U2, s2, Vt2 = lrb.exact_lowrank_svd(np.array([[1e-200]]), np.array([[1e200]]), scale=1e-200)
        self.assertTrue(np.all(np.isfinite(s2)))
        self.assertAlmostEqual(float(s2[0]) / 1e-200, 1.0, places=12)
        self.assertAlmostEqual(float(U2[0, 0] * Vt2[0, 0]), 1.0, places=12)

        # Additional mixed-exponent representable combinations + negative scale + mixed-column diagonal
        _, s3, _ = lrb.exact_lowrank_svd(np.array([[1e200]]), np.array([[1e200]]), scale=1e-200)
        self.assertAlmostEqual(float(s3[0]) / 1e200, 1.0, places=12)
        _, s4, _ = lrb.exact_lowrank_svd(np.array([[1e-200]]), np.array([[1e-200]]), scale=1e200)
        self.assertAlmostEqual(float(s4[0]) / 1e-200, 1.0, places=12)
        Un, sn, Vtn = lrb.exact_lowrank_svd(np.array([[1e200]]), np.array([[1e-200]]), scale=-1e200)
        self.assertAlmostEqual(float(sn[0]) / 1e200, 1.0, places=12)
        self.assertAlmostEqual(float(Un[0, 0] * Vtn[0, 0]), -1.0, places=12)

        _, sd, _ = lrb.exact_lowrank_svd(np.diag([1e200, 1e-200]), np.diag([1e-200, 1e200]), scale=1.0)
        self.assertTrue(np.allclose(sd, [1.0, 1.0], rtol=1e-12, atol=0.0))

        # Genuinely zero product with huge factors MUST succeed cleanly with s == 0
        _, sz, _ = lrb.exact_lowrank_svd(np.array([[0.0]]), np.array([[1e200]]), scale=1e200)
        self.assertEqual(float(sz[0]), 0.0)

        # Genuinely unrepresentable overflow (1e400) and underflow (1e-400) MUST fail closed!
        with self.assertRaises(lrb.LoRAExtractorError):
            lrb.exact_lowrank_svd(np.array([[1e200]]), np.array([[1e200]]), scale=1.0)
        with self.assertRaises(lrb.LoRAExtractorError):
            lrb.exact_lowrank_svd(np.array([[1e-200]]), np.array([[1e-200]]), scale=1.0)

        # 2) Same exponent-aware checks on exact_lokr_svd
        _, sk1, _, _, _ = lrb.exact_lokr_svd(np.array([[1e200]]), None, None, np.array([[1e-200]]), None, None, scale=1e200)
        self.assertAlmostEqual(float(sk1[0]) / 1e200, 1.0, places=12)
        _, sk2, _, _, _ = lrb.exact_lokr_svd(np.array([[1e-200]]), None, None, np.array([[1e200]]), None, None, scale=1e-200)
        self.assertAlmostEqual(float(sk2[0]) / 1e-200, 1.0, places=12)
        with self.assertRaises(lrb.LoRAExtractorError):
            lrb.exact_lokr_svd(np.array([[1e200]]), None, None, np.array([[1e200]]), None, None, scale=1.0)
        with self.assertRaises(lrb.LoRAExtractorError):
            lrb.exact_lokr_svd(np.array([[1e-200]]), None, None, np.array([[1e-200]]), None, None, scale=1.0)

        # 3) Exponent-balanced reconstruction error bounds at extreme cancelling scales
        # Non-zero upstream FP64 products ALWAYS carry rigorous backward-error bounds even when computed residual == 0.0!
        e_lo_p, e_hi_p, r_np, is_exp = lrb.lowrank_reconstruction_error_bounds(
            np.array([[1.0]]), np.array([float(2 ** 600)]), np.array([[1.0]]),
            np.array([[float(2 ** 600)]]), np.array([[float(2.0 ** -600)]]), scale_hat=float(2 ** 600), tail_norm=0.0,
        )
        self.assertFalse(is_exp)
        self.assertEqual(e_lo_p, 0.0)
        self.assertGreater(e_hi_p, 0.0)
        self.assertLess(e_hi_p / r_np, 1e-12)
        self.assertAlmostEqual(r_np / float(2 ** 600), 1.0, places=12)

        e_lo, e_hi, r_n, is_ed = lrb.lowrank_reconstruction_error_bounds(
            np.array([[1.0]]), np.array([1e200]), np.array([[1.0]]),
            np.array([[1e200]]), np.array([[1e-200]]), scale_hat=1e200, tail_norm=0.0,
        )
        self.assertFalse(is_ed)
        self.assertAlmostEqual(r_n / 1e200, 1.0, places=12)
        self.assertEqual(e_lo, 0.0)
        self.assertLess(e_hi / r_n, 1e-12)

    # --- Rev5 Catch: Extreme exponent dynamic-range spread, catastrophic cancellation, and LoKr exponent-carrying ---
    def test_rev5_catch_extreme_cancellation_dynamic_range_and_lokr_exponent_carry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"

            # 1) Exact independent review repro: v=2**600, B=[[v,-v,1]], A=[[v],[v],[1]] (exact rational BA=1)
            # MUST fail closed through BOTH normal safetensors loader AND lowrank_reconstruction_error_bounds (ref=[[2]])!
            v600 = float(2 ** 600)
            B_canc = np.array([[v600, -v600, 1.0]], dtype=np.float64)
            A_canc = np.array([[v600], [v600], [1.0]], dtype=np.float64)
            p_canc = tdp / "cancel_2p600.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_A.weight": A_canc,
                    f"{base_k}.lora_B.weight": B_canc,
                    f"{base_k}.alpha": np.array(3.0, dtype=np.float64),  # alpha == rank -> scale=1.0
                },
                p_canc,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_canc)])[0])
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.lowrank_reconstruction_error_bounds(
                    np.array([[1.0]]), np.array([2.0]), np.array([[1.0]]), B_canc, A_canc, scale_hat=1.0, tail_norm=0.0
                )

            # In-range spread (v=2**100, spread=200 bits <= 1000) AND zero-spread pure cancellation (B=[[v,-v]], A=[[v],[v]])
            # MUST ALSO fail closed on catastrophic cancellation rather than returning 0 or wiping out ref=[[2]]!
            for v_ex in (float(2 ** 100), v600):
                B_z = np.array([[v_ex, -v_ex]], dtype=np.float64)
                A_z = np.array([[v_ex], [v_ex]], dtype=np.float64)
                with self.assertRaises(lrb.LoRAExtractorError):
                    lrb.exact_lowrank_svd(B_z, A_z, scale=1.0)
                with self.assertRaises(lrb.LoRAExtractorError):
                    lrb.lowrank_reconstruction_error_bounds(
                        np.array([[1.0]]), np.array([2.0]), np.array([[1.0]]), B_z, A_z, scale_hat=1.0, tail_norm=0.0
                    )
            v100 = float(2 ** 100)
            B_c100 = np.array([[v100, -v100, 1.0]], dtype=np.float64)
            A_c100 = np.array([[v100], [v100], [1.0]], dtype=np.float64)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lowrank_svd(B_c100, A_c100, scale=1.0)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.lowrank_reconstruction_error_bounds(
                    np.array([[1.0]]), np.array([2.0]), np.array([[1.0]]), B_c100, A_c100, scale_hat=1.0, tail_norm=0.0
                )

            # 2) Exact independent review repro: B=diag(2**700, 2**-700), A=I (1400-bit spread > 1000)
            # MUST fail closed through loader AND fidelity rather than silently dropping the 2**-700 mode!
            B_sp = np.diag([float(2 ** 700), float(2.0 ** -700)]).astype(np.float64)
            A_sp = np.eye(2, dtype=np.float64)
            p_sp = tdp / "spread_2p700.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_A.weight": A_sp,
                    f"{base_k}.lora_B.weight": B_sp,
                    f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                },
                p_sp,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_sp)])[0])
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.lowrank_reconstruction_error_bounds(
                    np.eye(2), np.array([1.0, 1.0]), np.eye(2), B_sp, A_sp, scale_hat=1.0, tail_norm=0.0
                )

            # Dense full_diff with >1000-bit entry spread MUST ALSO fail closed!
            p_fd_sp = tdp / "diff_spread_2p700.safetensors"
            lrb.save_safetensors_numpy({f"{base_k}.diff": B_sp}, p_fd_sp)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_fd_sp)])[0])

            # Within supported <=1000-bit dynamic range (e.g. diag(2**400, 2**-400), spread=800 bits):
            # BOTH modes MUST be preserved accurately through loader AND fidelity!
            B_ok = np.diag([float(2 ** 400), float(2.0 ** -400)]).astype(np.float64)
            p_ok = tdp / "spread_2p400_ok.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_A.weight": np.eye(2, dtype=np.float64),
                    f"{base_k}.lora_B.weight": B_ok,
                    f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                },
                p_ok,
            )
            ld_ok = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_ok)])[0])
            s_ok = ld_ok.matrices[0].s
            self.assertAlmostEqual(float(s_ok[0]) / float(2 ** 400), 1.0, places=12)
            self.assertAlmostEqual(float(s_ok[1]) / float(2.0 ** -400), 1.0, places=12)

            # 3) Exact independent review LoKr repro: factored W1=(2**600)(2**600), W2=2**-600 -> exact scalar 2**600!
            w1_a = np.array([[v600]], dtype=np.float64)
            w1_b = np.array([[v600]], dtype=np.float64)
            w2 = np.array([[float(2.0 ** -600)]], dtype=np.float64)
            _, s_lk, _, full_s_lk, _ = lrb.exact_lokr_svd(None, w1_a, w1_b, w2, None, None, scale=1.0)
            self.assertTrue(np.all(np.isfinite(full_s_lk)))
            self.assertAlmostEqual(float(s_lk[0]) / v600, 1.0, places=12)

            # Also through normal safetensors loader for factored LoKr!
            p_lk = tdp / "lokr_carry.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lokr_w1_a": w1_a,
                    f"{base_k}.lokr_w1_b": w1_b,
                    f"{base_k}.lokr_w2": w2,
                    f"{base_k}.alpha": np.array(1.0, dtype=np.float64),
                },
                p_lk,
            )
            ld_lk = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lk)])[0])
            self.assertAlmostEqual(float(ld_lk.matrices[0].s[0]) / v600, 1.0, places=12)

            # Factored LoKr whose final scalar IS genuinely unrepresentable (2**600 * 2**600 * 2 = 2**1201) MUST still fail closed!
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lokr_svd(None, w1_a, w1_b, np.array([[2.0]], dtype=np.float64), None, None, scale=1.0)

    # --- Rev6 Catches: Localized block cancellation (v=2^30), LoKr per-pair exponent carry, and scalar LoHa exponent carry ---
    def test_rev6_catches_localized_cancellation_lokr_pair_exp_and_loha_exp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"

            # 1) Exact independent review Catch 1: v=2^30, B=[[v,0,0],[0,v+1,-(v+2)]], A=[[v,0],[0,v+3],[0,v+2]]
            # Exact integer BA = diag(v^2, -1); global Frobenius ratio (~1/3) masks localized cancellation in row 1!
            # MUST fail closed through BOTH normal safetensors loader AND fidelity vs diag(v^2, 0) (both axis-aligned & rotated)!
            v30 = float(2 ** 30)
            B_c1 = np.array([[v30, 0.0, 0.0], [0.0, v30 + 1.0, -(v30 + 2.0)]], dtype=np.float64)
            A_c1 = np.array([[v30, 0.0], [0.0, v30 + 3.0], [0.0, v30 + 2.0]], dtype=np.float64)
            p_c1 = tdp / "catch1_v2p30.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_A.weight": A_c1,
                    f"{base_k}.lora_B.weight": B_c1,
                    f"{base_k}.alpha": np.array(3.0, dtype=np.float64),
                },
                p_c1,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_c1)])[0])
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.lowrank_reconstruction_error_bounds(
                    np.eye(2), np.array([v30 * v30, 0.0]), np.eye(2), B_c1, A_c1, scale_hat=1.0, tail_norm=0.0
                )

            # Rotated version of Catch 1 MUST ALSO fail closed!
            rng = np.random.default_rng(77)
            Q2, _ = np.linalg.qr(rng.normal(size=(2, 2)))
            R2, _ = np.linalg.qr(rng.normal(size=(2, 2)))
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lowrank_svd(Q2 @ B_c1, A_c1 @ R2.T, scale=1.0)

            # Well-conditioned rotated subtraction near FP64 floor (M_ref = Q@diag(2^60,0)@R^T vs M_hat = Q@diag(2^60,-1)@R^T):
            # MUST NOT claim is_exact=True with a wrong point value; interval MUST bracket exact error 1.0!
            B_well = Q2 @ np.diag([v30, 1.0])
            A_well = np.diag([v30, -1.0]) @ R2.T
            elo_w, ehi_w, _, ex_w = lrb.lowrank_reconstruction_error_bounds(
                Q2, np.array([v30 * v30, 0.0]), R2.T, B_well, A_well, scale_hat=1.0, tail_norm=0.0
            )
            self.assertFalse(ex_w)
            self.assertLessEqual(elo_w, 1.0)
            self.assertGreaterEqual(ehi_w, 1.0)

            # 2) Exact independent review Catch 2: LoKr W1=W2=diag(2^400, 2^-400) through normal safetensors loader!
            # MUST preserve ALL FOUR representable singular values [2^800, 1.0, 1.0, 2^-800]!
            D400 = np.diag([float(2 ** 400), float(2.0 ** -400)]).astype(np.float64)
            p_lk2 = tdp / "catch2_lokr_diag400.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lokr_w1": D400,
                    f"{base_k}.lokr_w2": D400,
                    f"{base_k}.alpha": np.array(1.0, dtype=np.float64),
                },
                p_lk2,
            )
            ld_lk2 = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lk2)])[0])
            s_lk2 = ld_lk2.matrices[0].full_s
            self.assertEqual(len(s_lk2), 4)
            self.assertAlmostEqual(float(s_lk2[0]) / float(2 ** 800), 1.0, places=12)
            self.assertAlmostEqual(float(s_lk2[1]), 1.0, places=12)
            self.assertAlmostEqual(float(s_lk2[2]), 1.0, places=12)
            self.assertAlmostEqual(float(s_lk2[3]) / float(2.0 ** -800), 1.0, places=12)

            # LoKr where a genuine Kronecker pair underflows FP64 (diag(2^400, 2^-600) -> 2^-1200) MUST fail closed!
            D400_600 = np.diag([float(2 ** 400), float(2.0 ** -600)]).astype(np.float64)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lokr_svd(D400_600, None, None, D400_600, None, None, scale=1.0)

            # 3) Exact independent review Catch 3: Scalar LoHa hada_w1_a=hada_w1_b=2^-550, hada_w2_a=hada_w2_b=2^500
            # Through normal safetensors loader -> exact [2^-100] (NOT [0]!)
            p_lh3 = tdp / "catch3_loha_scalar.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.hada_w1_a": np.array([[float(2.0 ** -550)]], dtype=np.float64),
                    f"{base_k}.hada_w1_b": np.array([[float(2.0 ** -550)]], dtype=np.float64),
                    f"{base_k}.hada_w2_a": np.array([[float(2 ** 500)]], dtype=np.float64),
                    f"{base_k}.hada_w2_b": np.array([[float(2 ** 500)]], dtype=np.float64),
                    f"{base_k}.alpha": np.array(1.0, dtype=np.float64),
                },
                p_lh3,
            )
            ld_lh3 = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lh3)])[0])
            self.assertEqual(len(ld_lh3.matrices[0].s), 1)
            self.assertAlmostEqual(float(ld_lh3.matrices[0].s[0]) / float(2.0 ** -100), 1.0, places=12)

            # LoHa whose final product genuinely underflows (2^-550^4 = 2^-2200) MUST fail closed!
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_loha_svd(
                    np.array([[float(2.0 ** -550)]]),
                    np.array([[float(2.0 ** -550)]]),
                    np.array([[float(2.0 ** -550)]]),
                    np.array([[float(2.0 ** -550)]]),
                    scale=1.0,
                )

    # --- Rev7 Catches: Scale-free block-masked cancellation (B[0,0]=2^55) & rounded-zero upstream product error ---
    def test_rev7_catches_block_masked_v55_and_rounded_zero_product_residual(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"

            # 1) Exact independent review rev7 repro: B[0,0]=A[0,0]=2^55 masking v=2^30 row-1 cancellation (alpha=3, rank=3)
            # Exact BA = diag(2^110, -1), spectrum [2^110, 1].
            # MUST fail closed through BOTH normal F64 safetensors loader AND fidelity vs U=I, s=[2^110,4], Vt=diag(1,-1)!
            v30 = float(2 ** 30)
            v55 = float(2 ** 55)
            B_55 = np.array([[v55, 0.0, 0.0], [0.0, v30 + 1.0, -(v30 + 2.0)]], dtype=np.float64)
            A_55 = np.array([[v55, 0.0], [0.0, v30 + 3.0], [0.0, v30 + 2.0]], dtype=np.float64)
            p_55 = tdp / "rev7_v55_masked_v30.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_A.weight": A_55,
                    f"{base_k}.lora_B.weight": B_55,
                    f"{base_k}.alpha": np.array(3.0, dtype=np.float64),
                },
                p_55,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_55)])[0])
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.lowrank_reconstruction_error_bounds(
                    np.eye(2),
                    np.array([v55 * v55, 4.0]),
                    np.diag([1.0, -1.0]),
                    B_55,
                    A_55,
                    scale_hat=1.0,
                    tail_norm=0.0,
                )

            # Even extreme 2^200 orthogonal block masking v=2^30 MUST fail closed!
            v200 = float(2 ** 200)
            B_200 = np.array([[v200, 0.0, 0.0], [0.0, v30 + 1.0, -(v30 + 2.0)]], dtype=np.float64)
            A_200 = np.array([[v200, 0.0], [0.0, v30 + 3.0], [0.0, v30 + 2.0]], dtype=np.float64)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lowrank_svd(B_200, A_200, scale=1.0)

            # 2) Exact independent review rev7 scalar repro: B=[[1+2^-52]], A=[[1-2^-52]], unit reference [[1.0]]
            # Exact residual = 2^-104 > 0, while FP64 product rounds to 1.0 (computed residual 0.0).
            # MUST NOT report (0, 0, 1.0, True); bounds MUST cover 2^-104 AND set is_exact=False!
            b_eps = np.array([[1.0 + float(2.0 ** -52)]], dtype=np.float64)
            a_eps = np.array([[1.0 - float(2.0 ** -52)]], dtype=np.float64)
            true_res = float(2.0 ** -104)
            elo, ehi, r_n, is_ex = lrb.lowrank_reconstruction_error_bounds(
                np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]), b_eps, a_eps, scale_hat=1.0, tail_norm=0.0
            )
            self.assertFalse(is_ex)
            self.assertEqual(r_n, 1.0)
            self.assertLessEqual(elo, true_res)
            self.assertGreaterEqual(ehi, true_res)
            self.assertGreater(ehi, 0.0)
            self.assertLess(ehi, 1e-12)

            # Verify full-rank F64 export on 1x1 unit matrix also preserves honest non-exact interval covering 0!
            p_u1 = tdp / "unit1.safetensors"
            lrb.save_safetensors_numpy({f"{base_k}.diff": np.array([[1.0]], dtype=np.float64)}, p_u1)
            ld_u1 = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_u1)])[0])
            rec_u1 = lrb.export_ultra_tiny_lora(
                ld_u1, tdp / "unit1_out.safetensors", rank=1, keep_names={m.name for m in ld_u1.matrices}, label="u1", save_dtype="float64"
            )
            self.assertFalse(rec_u1["fidelity_is_exact"])
            self.assertEqual(rec_u1["fidelity_unexact_reason"], "fp64_backward_error_uncertainty")
            self.assertIsNone(rec_u1["relative_frob_error"])
            self.assertEqual(rec_u1["relative_frob_error_interval"][0], 0.0)
            self.assertGreater(rec_u1["relative_frob_error_interval"][1], 0.0)

            # 3) Subnormal rounded-zero product residual MUST still produce a strictly positive upper bound covering 2^-1144!
            s_sub = np.array([math.ldexp(1.0, -1040)], dtype=np.float64)
            b_sub = np.array([[math.ldexp(1.0 + float(2.0 ** -52), -520)]], dtype=np.float64)
            a_sub = np.array([[math.ldexp(1.0 - float(2.0 ** -52), -520)]], dtype=np.float64)
            elo_s, ehi_s, rn_s, ex_s = lrb.lowrank_reconstruction_error_bounds(
                np.array([[1.0]]), s_sub, np.array([[1.0]]), b_sub, a_sub, scale_hat=1.0, tail_norm=0.0
            )
            self.assertFalse(ex_s)
            self.assertEqual(elo_s, 0.0)
            self.assertGreaterEqual(ehi_s, math.nextafter(0.0, math.inf))
            self.assertEqual(rn_s, float(s_sub[0]))

            # 4) Genuine small mode underflow (diag(2^-400, 2^-700)^2 -> s_1 = 2^-1400) MUST fail closed (not flush to 0)!
            B_uf = np.diag([math.ldexp(1.0, -400), math.ldexp(1.0, -700)])
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lowrank_svd(B_uf, B_uf, scale=1.0)
            W_uf = np.diag([math.ldexp(1.0, -500), math.ldexp(1.0, -800)])
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lokr_svd(W_uf, None, None, W_uf, None, None, scale=1.0)

            # 5) Dense LoHa entrywise cancellation isolated by Hadamard mask MUST fail closed!
            B1_lh = np.array([[v30, 0.0, v30 + 1.0, -(v30 + 2.0)], [0.0, v30, 0.0, 0.0]], dtype=np.float64)
            A1_lh = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, v30 + 3.0], [0.0, v30 + 2.0]], dtype=np.float64)
            B2_lh = np.array([[1.0], [0.0]], dtype=np.float64)
            A2_lh = np.array([[0.0, 1.0]], dtype=np.float64)
            p_lh_canc = tdp / "rev8_loha_entry_cancel.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.hada_w1_a": B1_lh,
                    f"{base_k}.hada_w1_b": A1_lh,
                    f"{base_k}.hada_w2_a": B2_lh,
                    f"{base_k}.hada_w2_b": A2_lh,
                    f"{base_k}.alpha": np.array(4.0, dtype=np.float64),
                },
                p_lh_canc,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lh_canc)])[0])

            # 6) Tucker LoCon extreme exponents (mid=2^-550, down=2^-550, up=2^1000) -> exact 2^-100 via normal loader!
            p_tlc = tdp / "rev8_tucker_locon_exp.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_mid.weight": np.array([[[[math.ldexp(1.0, -550)]]]], dtype=np.float64),
                    f"{base_k}.lora_down.weight": np.array([[[[math.ldexp(1.0, -550)]]]], dtype=np.float64),
                    f"{base_k}.lora_up.weight": np.array([[[[math.ldexp(1.0, 1000)]]]], dtype=np.float64),
                    f"{base_k}.alpha": np.array(1.0, dtype=np.float64),
                },
                p_tlc,
            )
            ld_tlc = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_tlc)])[0])
            np.testing.assert_allclose(ld_tlc.matrices[0].s, np.array([math.ldexp(1.0, -100)]), rtol=1e-12)

    # --- Rev8 Catches: Per-mode QR/SVD resolution certification (det=1 B=[[v,v+1],[v-1,v]]) & published rounding boundary ---
    def test_rev8_catches_det1_ill_conditioned_qr_svd_and_published_rounding_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"

            # 1) Exact independent review rev8 loader repro: rank=alpha=2, A=I, B=[[v,v+1],[v-1,v]] (det(B)=1, s_min=1/s_max)
            # v=2^45 (collapsed to 0.0), v=2^30 (wrong 1.68e-7 vs 4.65e-10), and v=2^20 (rel_err=2.4e-4) MUST fail closed!
            for v_exp in (45, 30, 20):
                v = float(2 ** v_exp)
                B_det = np.array([[v, v + 1.0], [v - 1.0, v]], dtype=np.float64)
                A_id = np.eye(2, dtype=np.float64)
                p_det = tdp / f"rev8_det1_v{v_exp}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lora_A.weight": A_id,
                        f"{base_k}.lora_B.weight": B_det,
                        f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                    },
                    p_det,
                )
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"LoRA B det=1 v=2^{v_exp} must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_det)])[0])

                # Also fail closed when ill-conditioned matrix is in A, in full_diff, in LoKr W1, or masked by 2^55 block!
                p_det_a = tdp / f"rev8_det1_a_v{v_exp}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lora_A.weight": B_det,
                        f"{base_k}.lora_B.weight": A_id,
                        f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                    },
                    p_det_a,
                )
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"LoRA A det=1 v=2^{v_exp} must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_det_a)])[0])

                p_det_fd = tdp / f"rev8_det1_fd_v{v_exp}.safetensors"
                lrb.save_safetensors_numpy({f"{base_k}.diff": B_det}, p_det_fd)
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"full_diff det=1 v=2^{v_exp} must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_det_fd)])[0])

                p_det_lokr = tdp / f"rev8_det1_lokr_v{v_exp}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lokr_w1": B_det,
                        f"{base_k}.lokr_w2": np.array([[1.0]], dtype=np.float64),
                    },
                    p_det_lokr,
                )
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"LoKr W1 det=1 v=2^{v_exp} must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_det_lokr)])[0])

            # 2^55-block-masked det=1 subblock must ALSO fail closed!
            v45 = float(2 ** 45)
            v55 = float(2 ** 55)
            B_mask = np.array([[v55, 0.0, 0.0], [0.0, v45, v45 + 1.0], [0.0, v45 - 1.0, v45]], dtype=np.float64)
            A_mask = np.diag([v55, 1.0, 1.0])
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lowrank_svd(B_mask, A_mask, scale=1.0)

            # Well-resolved positive control: v=2^10 has s_min/comp=2.38e-7 > 1e-8 and rel_err < 1e-11
            v10 = float(2 ** 10)
            B_ok = np.array([[v10, v10 + 1.0], [v10 - 1.0, v10]], dtype=np.float64)
            p_ok = tdp / "rev8_det1_v10_ok.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_A.weight": np.eye(2, dtype=np.float64),
                    f"{base_k}.lora_B.weight": B_ok,
                    f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                },
                p_ok,
            )
            ld_ok = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_ok)])[0])
            s_ok = ld_ok.matrices[0].s
            self.assertAlmostEqual(float(s_ok[0] * s_ok[1]), 1.0, places=9)

            # 2) Exact independent review rev8 rounding boundary repro: scalar B=[[1.123455]], A=I, unit ref [[1.0]]
            # Rigorous interval straddles 0.123455 (endpoints round to 0.12345 vs 0.12346) -> MUST NOT certify exact!
            elo, ehi, rn, is_ex = lrb.lowrank_reconstruction_error_bounds(
                np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]),
                np.array([[1.123455]]), np.array([[1.0]]),
                scale_hat=1.0, tail_norm=0.0,
            )
            self.assertEqual(rn, 1.0)
            self.assertLess(elo, 0.123455)
            self.assertGreater(ehi, 0.123455)
            self.assertFalse(is_ex, "Interval straddling 5-decimal rounding boundary must NOT return is_exact=True")

            # Also confirm _summarize_export_fidelity refuses to certify even if caller passed is_exact=True!
            fid_mid = lrb._summarize_export_fidelity([1.0], [elo], [ehi], is_exact=True)
            self.assertFalse(fid_mid["fidelity_is_exact"])
            self.assertIsNone(fid_mid["relative_frob_error"])
            self.assertIsNone(fid_mid["exact_frob_energy_retained_pct"])
            self.assertEqual(fid_mid["relative_frob_error_interval"], [0.12345, 0.12346])
            self.assertEqual(fid_mid["fidelity_unexact_reason"], "interval_straddles_published_rounding_boundary")

            # Also confirm retained-energy 3-decimal midpoint straddle (e.g. 98.4755%) refuses exact certification!
            err_ret_mid = math.sqrt(1.0 - 0.984755)
            fid_ret = lrb._summarize_export_fidelity(
                [1.0], [err_ret_mid - 1e-13], [err_ret_mid + 1e-13], is_exact=True
            )
            self.assertFalse(fid_ret["fidelity_is_exact"])
            self.assertIsNone(fid_ret["exact_frob_energy_retained_pct"])
            self.assertEqual(fid_ret["fidelity_unexact_reason"], "interval_straddles_published_rounding_boundary")

            # Safe interior value (0.123452 ± 3e-14) rounds identically to 0.12345 -> certified exact!
            elo2, ehi2, _, is_ex2 = lrb.lowrank_reconstruction_error_bounds(
                np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]),
                np.array([[1.123452]]), np.array([[1.0]]),
                scale_hat=1.0, tail_norm=0.0,
            )
            self.assertTrue(is_ex2)
            fid_ok = lrb._summarize_export_fidelity([1.0], [elo2], [ehi2], is_exact=is_ex2)
            self.assertTrue(fid_ok["fidelity_is_exact"])
            self.assertEqual(fid_ok["relative_frob_error"], 0.12345)

    # --- Rev9 Catches: LoHa disjoint-support 2^550 exponent-carrying Hadamard/KR, Decimal precision on 1e24/1e305, & structural ones((2,2)) ---
    def test_rev9_catches_loha_disjoint_exp_decimal_large_range_and_structural_ones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"

            # 1a) Exact independent review rev9 dense LoHa repro: rank=alpha=1, hada_w1_a=[[2^550],[0],[1]],
            # hada_w2_a=[[0],[2^550],[1]], hada_w*_b=[[1]] -> exact Hadamard update [[0],[0],[1]], s=[1.0]!
            v550 = math.ldexp(1.0, 550)
            w1a = np.array([[v550], [0.0], [1.0]], dtype=np.float64)
            w2a = np.array([[0.0], [v550], [1.0]], dtype=np.float64)
            wb_dense = np.array([[1.0]], dtype=np.float64)
            p_lh_d = tdp / "rev9_loha_disjoint_dense.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.hada_w1_a": w1a,
                    f"{base_k}.hada_w1_b": wb_dense,
                    f"{base_k}.hada_w2_a": w2a,
                    f"{base_k}.hada_w2_b": wb_dense,
                    f"{base_k}.alpha": np.array(1.0, dtype=np.float64),
                },
                p_lh_d,
            )
            ld_d = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lh_d)])[0])
            np.testing.assert_allclose(ld_d.matrices[0].s, np.array([1.0]), rtol=1e-12)

            # 1b) Exact independent review rev9 3x3 Khatri-Rao LoHa repro: both row factors [[1, 0, 0]] -> s=[1.0]!
            wb_kr = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
            p_lh_kr = tdp / "rev9_loha_disjoint_kr.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.hada_w1_a": w1a,
                    f"{base_k}.hada_w1_b": wb_kr,
                    f"{base_k}.hada_w2_a": w2a,
                    f"{base_k}.hada_w2_b": wb_kr,
                    f"{base_k}.alpha": np.array(1.0, dtype=np.float64),
                },
                p_lh_kr,
            )
            ld_kr = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lh_kr)])[0])
            np.testing.assert_allclose(ld_kr.matrices[0].s, np.array([1.0]), rtol=1e-12)

            # 1c) Overlapping >1000-bit Hadamard spread ([[2^550],[1]] * [[2^550],[1]] -> [2^1100, 1]) MUST fail closed!
            w_ov = np.array([[v550], [1.0]], dtype=np.float64)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_loha_svd(w_ov, wb_dense, w_ov, wb_dense, scale=1.0)

            # 2) Exact independent review rev9 Decimal / outward-rounding finite-range repros:
            #    (I,[1],I,[[1e24]],I), (I,[1e-24],I,[[1]],I), plus extreme 1e305 without x*10^digits overflow!
            elo_a, ehi_a, rn_a, ex_a = lrb.lowrank_reconstruction_error_bounds(
                np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]),
                np.array([[1e24]]), np.array([[1.0]]),
            )
            self.assertEqual(rn_a, 1.0)
            self.assertFalse(ex_a)
            self.assertLessEqual(elo_a, 1e24 - 1.0)
            self.assertGreaterEqual(ehi_a, 1e24 - 1.0)

            elo_b, ehi_b, rn_b, ex_b = lrb.lowrank_reconstruction_error_bounds(
                np.array([[1.0]]), np.array([1e-24]), np.array([[1.0]]),
                np.array([[1.0]]), np.array([[1.0]]),
            )
            self.assertEqual(rn_b, 1e-24)
            self.assertFalse(ex_b)
            self.assertLessEqual(elo_b, 1.0 - 1e-24)
            self.assertGreaterEqual(ehi_b, 1.0 - 1e-24)

            # Extreme 1e305 outward rounding & fidelity summary MUST NOT overflow x * 10**digits!
            self.assertEqual(lrb._round_down_nonneg(1e305, digits=5), 1e305)
            self.assertEqual(lrb._round_up_nonneg(1e305, digits=5), 1e305)
            fid_305 = lrb._summarize_export_fidelity([1e-305], [1.0], [1.0 + 1e-13], is_exact=False)
            self.assertFalse(fid_305["fidelity_is_exact"])
            self.assertIsNotNone(fid_305["relative_frob_error_interval"][0])
            self.assertIsNotNone(fid_305["relative_frob_error_interval"][1])
            self.assertLessEqual(fid_305["relative_frob_error_interval"][0], 1e305)
            self.assertGreaterEqual(fid_305["relative_frob_error_interval"][1], 1e305)

            # 3) Exact structural rank-1 compatibility: B=ones((2,2)), A=I, alpha=2 reduces bit-exact to rank-1 s=[2.0]!
            p_ones = tdp / "rev9_ones_2x2.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_A.weight": np.eye(2, dtype=np.float64),
                    f"{base_k}.lora_B.weight": np.ones((2, 2), dtype=np.float64),
                    f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                },
                p_ones,
            )
            ld_ones = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_ones)])[0])
            m_ones = ld_ones.matrices[0]
            np.testing.assert_allclose(m_ones.s, np.array([2.0]), rtol=1e-12)
            np.testing.assert_allclose((m_ones.U * m_ones.s) @ m_ones.Vt, np.ones((2, 2)), atol=1e-12)

    # --- Rev10 Catches: Per-entry exponent-preserving Tucker LoHa, Tucker LoKr, and Tucker LoCon contractions ---
    def test_rev10_catches_tucker_loha_tucker_lokr_and_tucker_locon_exponent_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"

            # 1) Exact independent review rev10 Tucker LoHa repro:
            #    t1=t2=ones((1,1,1,1)), alpha=1, w1_a=w1_b=[[2^500, 2^-50]], w2_a=w2_b=[[0, 2^50]]
            #    Dense oracle is diag(0, 1) -> exact singular values [1.0, 0.0]!
            v500 = math.ldexp(1.0, 500)
            vm50 = math.ldexp(1.0, -50)
            v50 = math.ldexp(1.0, 50)
            p_tlh = tdp / "rev10_tucker_loha.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.hada_t1": np.ones((1, 1, 1, 1), dtype=np.float64),
                    f"{base_k}.hada_t2": np.ones((1, 1, 1, 1), dtype=np.float64),
                    f"{base_k}.hada_w1_a": np.array([[v500, vm50]], dtype=np.float64),
                    f"{base_k}.hada_w1_b": np.array([[v500, vm50]], dtype=np.float64),
                    f"{base_k}.hada_w2_a": np.array([[0.0, v50]], dtype=np.float64),
                    f"{base_k}.hada_w2_b": np.array([[0.0, v50]], dtype=np.float64),
                    f"{base_k}.alpha": np.array(1.0, dtype=np.float64),
                },
                p_tlh,
            )
            ld_tlh = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_tlh)])[0])
            m_tlh = ld_tlh.matrices[0]
            np.testing.assert_allclose(m_tlh.s, np.array([1.0, 0.0]), atol=1e-12)
            np.testing.assert_allclose((m_tlh.U * m_tlh.s) @ m_tlh.Vt, np.diag([0.0, 1.0]), atol=1e-12)

            # Overlapping >1000-bit Tucker LoHa output (w2_a=w2_b=[[1, 1]] -> diag/dense spread 1100 bits) MUST fail closed!
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_loha_svd(
                    np.array([[v500, vm50]]),
                    np.array([[v500, vm50]]),
                    np.array([[1.0, 1.0]]),
                    np.array([[1.0, 1.0]]),
                    t1=np.ones((1, 1, 1, 1)),
                    t2=np.ones((1, 1, 1, 1)),
                    scale=1.0,
                )

            # 2) Exact independent review rev10 Tucker LoKr repro:
            #    lokr_w1=[[1]], lokr_w2_a=eye(3), lokr_w2_b=[[0],[2^550],[1]],
            #    lokr_t2=zeros((3,3,1,1)) with t2[0,:,0,0]=[2^550, 0, 1], alpha=3
            #    Oracle is [[1],[0],[0]] -> exact singular value [1.0]!
            v550 = math.ldexp(1.0, 550)
            t2 = np.zeros((3, 3, 1, 1), dtype=np.float64)
            t2[0, :, 0, 0] = np.array([v550, 0.0, 1.0], dtype=np.float64)
            w2_b = np.array([[0.0], [v550], [1.0]], dtype=np.float64)
            p_tlk = tdp / "rev10_tucker_lokr.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lokr_w1": np.array([[1.0]], dtype=np.float64),
                    f"{base_k}.lokr_w2_a": np.eye(3, dtype=np.float64),
                    f"{base_k}.lokr_w2_b": w2_b,
                    f"{base_k}.lokr_t2": t2,
                    f"{base_k}.alpha": np.array(3.0, dtype=np.float64),
                },
                p_tlk,
            )
            ld_tlk = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_tlk)])[0])
            m_tlk = ld_tlk.matrices[0]
            np.testing.assert_allclose(m_tlk.s, np.array([1.0]), rtol=1e-12)
            np.testing.assert_allclose((m_tlk.U * m_tlk.s) @ m_tlk.Vt, np.array([[1.0], [0.0], [0.0]]), atol=1e-12)

            # 3) Symmetric Tucker LoCon repro (same disjoint 2^550 core/down) -> exact singular value [1.0]!
            p_tlc2 = tdp / "rev10_tucker_locon_disjoint.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_mid.weight": t2,
                    f"{base_k}.lora_down.weight": w2_b[:, :, None, None],
                    f"{base_k}.lora_up.weight": np.eye(3, dtype=np.float64)[:, :, None, None],
                    f"{base_k}.alpha": np.array(3.0, dtype=np.float64),
                },
                p_tlc2,
            )
            ld_tlc2 = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_tlc2)])[0])
            m_tlc2 = ld_tlc2.matrices[0]
            np.testing.assert_allclose(m_tlc2.s, np.array([1.0]), rtol=1e-12)
            np.testing.assert_allclose((m_tlc2.U * m_tlc2.s) @ m_tlc2.Vt, np.array([[1.0], [0.0], [0.0]]), atol=1e-12)

    # --- Rev11 Catches: Partial row cancellation (M+1-M -> 0) in BOTH fast (H=0) and wide (H=2^970) Tucker LoCon/LoKr/LoHa ---
    def test_rev11_catches_partial_cancellation_fast_and_wide_tucker_locon_lokr_loha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"
            M = math.ldexp(1.0, 54)
            D = np.diag([1.0 / M, 1.0]).astype(np.float64)
            down = np.array([[1.0], [1.0], [1.0], [0.0]], dtype=np.float64)

            # Test BOTH fast path (H=0) AND wide path (H=2^970) across all three normal F64 safetensors loaders!
            for tag, H in (("fast_H0", 0.0), ("wide_H970", math.ldexp(1.0, 970))):
                T = np.zeros((2, 4, 1, 1), dtype=np.float64)
                T[:, :, 0, 0] = np.array([[M, 0.0, 0.0, H], [M, 1.0, -M, 0.0]], dtype=np.float64)

                # 1) Tucker LoCon: mid=T, up=D (1x1 conv), down (1x1 conv), alpha=4 -> MUST fail closed (not return s=[1]!)
                p_lc = tdp / f"rev11_tucker_locon_{tag}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lora_mid.weight": T,
                        f"{base_k}.lora_up.weight": D[:, :, None, None],
                        f"{base_k}.lora_down.weight": down[:, :, None, None],
                        f"{base_k}.alpha": np.array(4.0, dtype=np.float64),
                    },
                    p_lc,
                )
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"Tucker LoCon {tag} partial cancellation must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lc)])[0])

                # 2) Tucker LoKr: w1=[[1]], w2_a=D, w2_b=down, t2=T, alpha=2 -> MUST fail closed!
                p_lk = tdp / f"rev11_tucker_lokr_{tag}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lokr_w1": np.array([[1.0]], dtype=np.float64),
                        f"{base_k}.lokr_w2_a": D,
                        f"{base_k}.lokr_w2_b": down,
                        f"{base_k}.lokr_t2": T,
                        f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                    },
                    p_lk,
                )
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"Tucker LoKr {tag} partial cancellation must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lk)])[0])

                # 3) Tucker LoHa: t1=T, w1_a=I2, w1_b=down, t2=ones((1,1,1,1)), w2_a=[[1/M,1]], w2_b=[[1]], alpha=2 -> MUST fail closed!
                p_lh = tdp / f"rev11_tucker_loha_{tag}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.hada_t1": T,
                        f"{base_k}.hada_w1_a": np.eye(2, dtype=np.float64),
                        f"{base_k}.hada_w1_b": down,
                        f"{base_k}.hada_t2": np.ones((1, 1, 1, 1), dtype=np.float64),
                        f"{base_k}.hada_w2_a": np.array([[1.0 / M, 1.0]], dtype=np.float64),
                        f"{base_k}.hada_w2_b": np.array([[1.0]], dtype=np.float64),
                        f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                    },
                    p_lh,
                )
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"Tucker LoHa {tag} partial cancellation must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lh)])[0])

                # Positive control for BOTH fast (H=0) and wide (H=2^970): un-cancelled T_ok gives exact [1, 1]^T, s=[sqrt(2)]!
                T_ok = np.zeros((2, 4, 1, 1), dtype=np.float64)
                T_ok[:, :, 0, 0] = np.array([[M, 0.0, 0.0, H], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
                p_lc_ok = tdp / f"rev11_tucker_locon_ok_{tag}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lora_mid.weight": T_ok,
                        f"{base_k}.lora_up.weight": D[:, :, None, None],
                        f"{base_k}.lora_down.weight": down[:, :, None, None],
                        f"{base_k}.alpha": np.array(4.0, dtype=np.float64),
                    },
                    p_lc_ok,
                )
                ld_lc_ok = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lc_ok)])[0])
                m_lc_ok = ld_lc_ok.matrices[0]
                np.testing.assert_allclose(m_lc_ok.s, np.array([math.sqrt(2.0)]), rtol=1e-12)
                np.testing.assert_allclose((m_lc_ok.U * m_lc_ok.s) @ m_lc_ok.Vt, np.array([[1.0], [1.0]]), atol=1e-12)

                p_lk_ok = tdp / f"rev11_tucker_lokr_ok_{tag}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lokr_w1": np.array([[1.0]], dtype=np.float64),
                        f"{base_k}.lokr_w2_a": D,
                        f"{base_k}.lokr_w2_b": down,
                        f"{base_k}.lokr_t2": T_ok,
                        f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                    },
                    p_lk_ok,
                )
                ld_lk_ok = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lk_ok)])[0])
                m_lk_ok = ld_lk_ok.matrices[0]
                np.testing.assert_allclose(m_lk_ok.s, np.array([math.sqrt(2.0)]), rtol=1e-12)
                np.testing.assert_allclose((m_lk_ok.U * m_lk_ok.s) @ m_lk_ok.Vt, np.array([[1.0], [1.0]]), atol=1e-12)

                p_lh_ok = tdp / f"rev11_tucker_loha_ok_{tag}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.hada_t1": T_ok,
                        f"{base_k}.hada_w1_a": np.eye(2, dtype=np.float64),
                        f"{base_k}.hada_w1_b": down,
                        f"{base_k}.hada_t2": np.ones((1, 1, 1, 1), dtype=np.float64),
                        f"{base_k}.hada_w2_a": np.array([[1.0 / M, 1.0]], dtype=np.float64),
                        f"{base_k}.hada_w2_b": np.array([[1.0]], dtype=np.float64),
                        f"{base_k}.alpha": np.array(2.0, dtype=np.float64),
                    },
                    p_lh_ok,
                )
                ld_lh_ok = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lh_ok)])[0])
                m_lh_ok = ld_lh_ok.matrices[0]
                np.testing.assert_allclose(m_lh_ok.s, np.array([math.sqrt(2.0)]), rtol=1e-12)
                np.testing.assert_allclose((m_lh_ok.U * m_lh_ok.s) @ m_lh_ok.Vt, np.array([[1.0], [1.0]]), atol=1e-12)

            # 4) Plain LoRA non-square partial row cancellation masked by 2^100 block MUST also fail closed!
            B_row_c = np.array([[math.ldexp(1.0, 100), 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, M, 1.0, -M]], dtype=np.float64)
            A_row_c = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, M], [0.0, 1.0, 0.0]], dtype=np.float64)
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lowrank_svd(B_row_c, A_row_c, scale=1.0)

    # --- Rev12 Catches: Subnormal alpha / divisor exponent-carrying scale across standard LoRA, PEFT rsLoRA, LoHa, LoKr, Tucker LoCon ---
    def test_rev12_catches_subnormal_alpha_exponent_carrying_standard_and_rslora(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_k = "model.layers.0.mlp.up_proj"
            sub_unit = math.ldexp(1.0, -1074)
            s600 = math.ldexp(1.0, 600)
            s475 = math.ldexp(1.0, 475)

            # 1) Exact independent review rev12 standard LoRA repro:
            #    rank=2, B=2^600 I2, A=2^475 I2, tensor alpha=k*2^-1074 -> exact update k*I2, spectrum [k, k] for k=0..4!
            for k in (0, 1, 2, 3, 4):
                p_std = tdp / f"rev12_sub_std_k{k}.safetensors"
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lora_A.weight": s475 * np.eye(2, dtype=np.float64),
                        f"{base_k}.lora_B.weight": s600 * np.eye(2, dtype=np.float64),
                        f"{base_k}.alpha": np.array(float(k) * sub_unit, dtype=np.float64),
                    },
                    p_std,
                )
                ld_std = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_std)])[0])
                m_std = ld_std.matrices[0]
                np.testing.assert_allclose(m_std.s, np.array([float(k), float(k)]), atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose((m_std.U * m_std.s) @ m_std.Vt, float(k) * np.eye(2), atol=1e-12)

            # 2) Exact independent review rev12 PEFT rsLoRA repro:
            #    rank=4, B=2^600 I4, A=2^475 I4, adapter_config.use_rslora=true, lora_alpha=k*2^-1074 -> spectrum [k,k,k,k]!
            for k in (0, 1, 2, 3, 4):
                rs_dir = tdp / f"rev12_rslora_k{k}"
                rs_dir.mkdir(parents=True, exist_ok=True)
                (rs_dir / "adapter_config.json").write_text(
                    json.dumps({"r": 4, "lora_alpha": float(k) * sub_unit, "use_rslora": True}),
                    encoding="utf-8",
                )
                lrb.save_safetensors_numpy(
                    {
                        f"{base_k}.lora_A.weight": s475 * np.eye(4, dtype=np.float64),
                        f"{base_k}.lora_B.weight": s600 * np.eye(4, dtype=np.float64),
                    },
                    rs_dir / "adapter_model.safetensors",
                )
                ld_rs = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(rs_dir)])[0])
                m_rs = ld_rs.matrices[0]
                np.testing.assert_allclose(m_rs.s, np.full(4, float(k)), atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose((m_rs.U * m_rs.s) @ m_rs.Vt, float(k) * np.eye(4), atol=1e-12)

            # 3) Subnormal alpha=3*2^-1074 across LoHa, LoKr, and Tucker LoCon (rank=2 -> divisor 2.0, exact [3.0, 3.0])!
            p_lh_sub = tdp / "rev12_sub_loha.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.hada_w1_a": s600 * np.eye(2, dtype=np.float64),
                    f"{base_k}.hada_w1_b": s475 * np.eye(2, dtype=np.float64),
                    f"{base_k}.hada_w2_a": np.eye(2, dtype=np.float64),
                    f"{base_k}.hada_w2_b": np.eye(2, dtype=np.float64),
                    f"{base_k}.alpha": np.array(3.0 * sub_unit, dtype=np.float64),
                },
                p_lh_sub,
            )
            ld_lh_sub = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lh_sub)])[0])
            np.testing.assert_allclose(ld_lh_sub.matrices[0].s, np.array([3.0, 3.0]), rtol=1e-12)

            p_lk_sub = tdp / "rev12_sub_lokr.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lokr_w1": np.array([[1.0]], dtype=np.float64),
                    f"{base_k}.lokr_w2_a": s600 * np.eye(2, dtype=np.float64),
                    f"{base_k}.lokr_w2_b": s475 * np.eye(2, dtype=np.float64),
                    f"{base_k}.alpha": np.array(3.0 * sub_unit, dtype=np.float64),
                },
                p_lk_sub,
            )
            ld_lk_sub = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_lk_sub)])[0])
            np.testing.assert_allclose(ld_lk_sub.matrices[0].s, np.array([3.0, 3.0]), rtol=1e-12)

            p_tlc_sub = tdp / "rev12_sub_tucker_locon.safetensors"
            lrb.save_safetensors_numpy(
                {
                    f"{base_k}.lora_mid.weight": np.eye(2, dtype=np.float64)[:, :, None, None],
                    f"{base_k}.lora_up.weight": (s600 * np.eye(2, dtype=np.float64))[:, :, None, None],
                    f"{base_k}.lora_down.weight": (s475 * np.eye(2, dtype=np.float64))[:, :, None, None],
                    f"{base_k}.alpha": np.array(3.0 * sub_unit, dtype=np.float64),
                },
                p_tlc_sub,
            )
            ld_tlc_sub = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_tlc_sub)])[0])
            np.testing.assert_allclose(ld_tlc_sub.matrices[0].s, np.array([3.0, 3.0]), rtol=1e-12)

    # --- Rev13 Catches: PEFT 0.18.1 alpha_pattern regex, ordering, canonical module names, anchors, and fallback ---
    def test_rev13_catches_peft_alpha_pattern_matching_ordering_anchors_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            eye2 = np.eye(2, dtype=np.float64)

            def _load_peft_lora_case(
                subdir: str,
                keys: list[str],
                cfg: dict,
                *,
                adapter_suffix: str = "",
            ) -> dict[str, np.ndarray]:
                d = tdp / subdir
                d.mkdir(parents=True, exist_ok=True)
                (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
                tensors = {}
                for k in keys:
                    if adapter_suffix:
                        tensors[f"{k}.lora_A.{adapter_suffix}.weight"] = eye2
                        tensors[f"{k}.lora_B.{adapter_suffix}.weight"] = eye2
                    else:
                        tensors[f"{k}.lora_A.weight"] = eye2
                        tensors[f"{k}.lora_B.weight"] = eye2
                lrb.save_safetensors_numpy(tensors, d / "adapter_model.safetensors")
                ld = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d)])[0])
                return {m.name: m.s for m in ld.matrices}

            # 1) Exact independent review rev13 repro 1: ordinary-name & near-name controls (proj, up_proj, proj_out)
            #    LoraConfig(r=2, lora_alpha=2, alpha_pattern={'proj': 8}) -> [4,4], [1,1], [1,1]
            s1 = _load_peft_lora_case(
                "repro1_near_names",
                ["base_model.model.proj", "base_model.model.up_proj", "base_model.model.proj_out"],
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"proj": 8}},
            )
            np.testing.assert_allclose(s1["base_model.model.proj"], [4.0, 4.0], rtol=1e-12)
            np.testing.assert_allclose(s1["base_model.model.up_proj"], [1.0, 1.0], rtol=1e-12)
            np.testing.assert_allclose(s1["base_model.model.proj_out"], [1.0, 1.0], rtol=1e-12)

            # 2) Exact independent review rev13 repro 2: anchored ^proj on top-level module -> [4,4]
            s2 = _load_peft_lora_case(
                "repro2_anchored_top",
                ["base_model.model.proj"],
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"^proj": 8}},
            )
            np.testing.assert_allclose(s2["base_model.model.proj"], [4.0, 4.0], rtol=1e-12)

            # 3) Nested model (`self.model.proj`): strip ONLY ONE `base_model.model.` wrapper!
            #    - `{'^proj': 8}` MUST NOT match `model.proj` -> fallback [1,1]
            #    - `{'^model\\.proj': 8, 'proj': 6}` MUST match first key -> [4,4] on model.proj, [1,1] on near-names
            #    - `{'proj': 6, '^model\\.proj': 8}` MUST preserve insertion order -> [3,3] on model.proj
            #    - `{'proj': 8}` matches `model.proj` via `(.*\.)?(proj)$` -> [4,4], near-names -> [1,1]
            nested_keys = [
                "base_model.model.model.proj",
                "base_model.model.model.up_proj",
                "base_model.model.model.proj_out",
            ]
            s3a = _load_peft_lora_case(
                "nested_anchor_miss",
                nested_keys,
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"^proj": 8}},
            )
            for k in nested_keys:
                np.testing.assert_allclose(s3a[k], [1.0, 1.0], rtol=1e-12)

            s3b = _load_peft_lora_case(
                "nested_anchor_hit_order",
                nested_keys,
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {r"^model\.proj": 8, "proj": 6}},
            )
            np.testing.assert_allclose(s3b["base_model.model.model.proj"], [4.0, 4.0], rtol=1e-12)
            np.testing.assert_allclose(s3b["base_model.model.model.up_proj"], [1.0, 1.0], rtol=1e-12)
            np.testing.assert_allclose(s3b["base_model.model.model.proj_out"], [1.0, 1.0], rtol=1e-12)

            s3c = _load_peft_lora_case(
                "nested_order_reversed",
                nested_keys,
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"proj": 6, r"^model\.proj": 8}},
            )
            np.testing.assert_allclose(s3c["base_model.model.model.proj"], [3.0, 3.0], rtol=1e-12)

            s3d = _load_peft_lora_case(
                "nested_dot_delimited",
                nested_keys,
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"proj": 8}},
            )
            np.testing.assert_allclose(s3d["base_model.model.model.proj"], [4.0, 4.0], rtol=1e-12)
            np.testing.assert_allclose(s3d["base_model.model.model.up_proj"], [1.0, 1.0], rtol=1e-12)
            np.testing.assert_allclose(s3d["base_model.model.model.proj_out"], [1.0, 1.0], rtol=1e-12)

            # 4) Insertion-order controls (`.*proj` vs `proj`) + wrapper-prefix non-leakage + named adapter + zero alpha
            top_keys = ["base_model.model.proj", "base_model.model.up_proj", "base_model.model.proj_out"]
            s4a = _load_peft_lora_case(
                "order_wildcard_first",
                top_keys,
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {".*proj": 6, "proj": 8}},
            )
            np.testing.assert_allclose(s4a["base_model.model.proj"], [3.0, 3.0], rtol=1e-12)
            np.testing.assert_allclose(s4a["base_model.model.up_proj"], [3.0, 3.0], rtol=1e-12)
            np.testing.assert_allclose(s4a["base_model.model.proj_out"], [1.0, 1.0], rtol=1e-12)

            s4b = _load_peft_lora_case(
                "order_exact_first",
                top_keys,
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"proj": 8, ".*proj": 6}},
            )
            np.testing.assert_allclose(s4b["base_model.model.proj"], [4.0, 4.0], rtol=1e-12)
            np.testing.assert_allclose(s4b["base_model.model.up_proj"], [3.0, 3.0], rtol=1e-12)
            np.testing.assert_allclose(s4b["base_model.model.proj_out"], [1.0, 1.0], rtol=1e-12)

            # Wrapper prefix `base_model.model.` must NEVER match user alpha_pattern!
            s4c = _load_peft_lora_case(
                "wrapper_prefix_no_leak",
                ["base_model.model.proj"],
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {r"^base_model\.model\.proj": 8}},
            )
            np.testing.assert_allclose(s4c["base_model.model.proj"], [1.0, 1.0], rtol=1e-12)

            # Named non-default PEFT adapter (`::myadp` stripped before matching) + explicit zero alpha
            s4d = _load_peft_lora_case(
                "named_adapter_anchor",
                ["base_model.model.proj", "base_model.model.up_proj"],
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"^proj": 8, "up_proj": 0}},
                adapter_suffix="myadp",
            )
            np.testing.assert_allclose(s4d["base_model.model.proj::myadp"], [4.0, 4.0], rtol=1e-12)
            np.testing.assert_allclose(s4d["base_model.model.up_proj::myadp"], [0.0, 0.0], atol=1e-12)

            # Literal exact-key fallback when regex metacharacters do not regex-match the literal key name
            s4e = _load_peft_lora_case(
                "literal_key_fallback",
                ["base_model.model.mod(0)"],
                {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"mod(0)": 8}},
            )
            np.testing.assert_allclose(s4e["base_model.model.mod(0)"], [4.0, 4.0], rtol=1e-12)

            # 5) Fail-closed on invalid regex, non-mapping alpha_pattern, or boolean alpha
            with self.assertRaises(lrb.LoRAExtractorError):
                _load_peft_lora_case(
                    "bad_regex",
                    ["base_model.model.proj"],
                    {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"[unclosed": 8}},
                )
            with self.assertRaises(lrb.LoRAExtractorError):
                _load_peft_lora_case(
                    "bad_bool_alpha",
                    ["base_model.model.proj"],
                    {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "alpha_pattern": {"proj": True}},
                )

            # 6) PEFT LoHa & full-matrix PEFT LoKr (`adapter_config.alpha` + `alpha_pattern` + `r`)
            d_lh = tdp / "peft_loha_cfg"
            d_lh.mkdir(parents=True, exist_ok=True)
            (d_lh / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LOHA", "r": 2, "alpha": 6, "alpha_pattern": {"proj": 8}}),
                encoding="utf-8",
            )
            t_lh = {}
            for k in top_keys:
                for suf in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"):
                    t_lh[f"{k}.{suf}"] = eye2
            lrb.save_safetensors_numpy(t_lh, d_lh / "adapter_model.safetensors")
            ld_lh = {m.name: m.s for m in lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d_lh)])[0]).matrices}
            np.testing.assert_allclose(ld_lh["base_model.model.proj"], [4.0, 4.0], rtol=1e-12)
            np.testing.assert_allclose(ld_lh["base_model.model.up_proj"], [3.0, 3.0], rtol=1e-12)
            np.testing.assert_allclose(ld_lh["base_model.model.proj_out"], [3.0, 3.0], rtol=1e-12)

            d_lk = tdp / "peft_lokr_cfg"
            d_lk.mkdir(parents=True, exist_ok=True)
            (d_lk / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LOKR", "r": 2, "alpha": 6, "alpha_pattern": {"proj": 8}}),
                encoding="utf-8",
            )
            t_lk = {}
            for k in top_keys:
                t_lk[f"{k}.lokr_w1"] = np.ones((1, 1), dtype=np.float64)
                t_lk[f"{k}.lokr_w2"] = eye2
            lrb.save_safetensors_numpy(t_lk, d_lk / "adapter_model.safetensors")
            ld_lk = {m.name: m.s for m in lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d_lk)])[0]).matrices}
            np.testing.assert_allclose(ld_lk["base_model.model.proj"], [4.0, 4.0], rtol=1e-12)
            np.testing.assert_allclose(ld_lk["base_model.model.up_proj"], [3.0, 3.0], rtol=1e-12)
            np.testing.assert_allclose(ld_lk["base_model.model.proj_out"], [3.0, 3.0], rtol=1e-12)

            # 7) Live PEFT oracle cross-check (runs whenever torch+peft are installed, e.g. ComfyUI .venv):
            #    verifies exact agreement with PEFT's own `get_peft_model`, `save_pretrained`, and `get_delta_weight`!
            try:
                import torch  # type: ignore
                import torch.nn as nn  # type: ignore
                import peft  # type: ignore
            except ImportError:
                return

            class _Tiny(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.proj = nn.Linear(2, 2, bias=False)
                    self.up_proj = nn.Linear(2, 2, bias=False)
                    self.proj_out = nn.Linear(2, 2, bias=False)

            class _Nested(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = _Tiny()

            class _MultiParent(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.a = _Tiny()
                    self.b = _Tiny()

            live_specs = [
                ("live_repro1", _Tiny, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={"proj": 8}), None),
                ("live_repro2_anchor", _Tiny, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj"], alpha_pattern={"^proj": 8}), None),
                ("live_nested_anchor_miss", _Nested, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={"^proj": 8}), None),
                ("live_nested_anchor_hit", _Nested, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={r"^model\.proj": 8, "proj": 6}), None),
                ("live_order_wc_first", _Tiny, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={".*proj": 6, "proj": 8}), None),
                ("live_order_exact_first_sorted", _Tiny, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={"proj": 8, ".*proj": 6}), None),
                ("live_order_exact_first_unsorted", _Tiny, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={"proj": 8, ".*proj": 6}), {"proj": 8, ".*proj": 6}),
                ("live_multiparent", _MultiParent, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={r"^a\.proj": 10, "proj": 6}), None),
                ("live_loha", _Tiny, peft.LoHaConfig(r=2, alpha=6, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={"proj": 8}), None),
                ("live_lokr", _Tiny, peft.LoKrConfig(r=2, alpha=6, target_modules=["proj", "up_proj", "proj_out"], alpha_pattern={"proj": 8}), None),
            ]
            for tag, cls, cfg, override_pattern in live_specs:
                pm = peft.get_peft_model(cls(), cfg)
                with torch.no_grad():
                    for _, mod in pm.base_model.model.named_modules():
                        if hasattr(mod, "get_delta_weight") and hasattr(mod, "scaling"):
                            if hasattr(mod, "lora_A"):
                                mod.lora_A["default"].weight.copy_(torch.eye(2))
                                mod.lora_B["default"].weight.copy_(torch.eye(2))
                            elif hasattr(mod, "hada_w1_a"):
                                mod.hada_w1_a["default"].copy_(torch.eye(2))
                                mod.hada_w1_b["default"].copy_(torch.eye(2))
                                mod.hada_w2_a["default"].copy_(torch.eye(2))
                                mod.hada_w2_b["default"].copy_(torch.eye(2))
                            elif hasattr(mod, "lokr_w1"):
                                mod.lokr_w1["default"].fill_(1.0)
                                mod.lokr_w2["default"].copy_(torch.eye(2))
                out_dir = tdp / tag
                pm.save_pretrained(out_dir)
                if override_pattern is not None:
                    # Preserve explicit unsorted key order on disk (PEFT save_pretrained sorts keys alphabetically)
                    ac_path = out_dir / "adapter_config.json"
                    ac_obj = json.loads(ac_path.read_text(encoding="utf-8"))
                    ac_obj["alpha_pattern"] = override_pattern
                    ac_path.write_text(json.dumps(ac_obj, indent=2, sort_keys=False), encoding="utf-8")
                pm_reloaded = peft.PeftModel.from_pretrained(cls(), out_dir)
                expected: dict[str, np.ndarray] = {}
                with torch.no_grad():
                    for mod_name, mod in pm_reloaded.base_model.model.named_modules():
                        if hasattr(mod, "get_delta_weight") and hasattr(mod, "scaling"):
                            dw = mod.get_delta_weight("default").detach().double().cpu().numpy()
                            expected[f"base_model.model.{mod_name}"] = np.linalg.svd(dw, compute_uv=False)
                ld_live = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(out_dir)])[0])
                got = {m.name: m.s for m in ld_live.matrices}
                self.assertEqual(set(got.keys()), set(expected.keys()), msg=f"key mismatch on {tag}")
                for k_exp, s_exp in expected.items():
                    np.testing.assert_allclose(got[k_exp], s_exp, rtol=1e-6, atol=1e-6, err_msg=f"PEFT mismatch on {tag}:{k_exp}")
                if override_pattern is not None:
                    np.testing.assert_allclose(got["base_model.model.proj"], [4.0, 4.0], rtol=1e-6)
                    np.testing.assert_allclose(got["base_model.model.up_proj"], [3.0, 3.0], rtol=1e-6)
                    np.testing.assert_allclose(got["base_model.model.proj_out"], [1.0, 1.0], rtol=1e-6)

    # --- Rev14 Catches: Tucker LoKr core-rank denominator, canonical vs transposed orientations, & saved/reloaded PEFT Tucker-conv ---
    def test_rev14_catches_tucker_lokr_rank_orientation_and_peft_tucker_conv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1) Exact independent review rev14 repro (pure-NumPy / bare Python3):
            #    Conv2d(16,16,3), LoKrConfig(r=3, alpha=2, rank_pattern={'^proj': 1}, alpha_pattern={'^proj': 6}, use_effective_conv2d=True)
            #    W1=eye(4), W2_a=[1,4], W2_b=[1,4], T2=[1,1,3,3] zero except first flattened entry=1 -> scale=6, s=[6,6,6,6]!
            d_repro = tdp / "rev14_lokr_tucker_repro"
            d_repro.mkdir(parents=True, exist_ok=True)
            (d_repro / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LOKR",
                        "r": 3,
                        "alpha": 2,
                        "rank_pattern": {"^proj": 1},
                        "alpha_pattern": {"^proj": 6},
                        "use_effective_conv2d": True,
                    }
                ),
                encoding="utf-8",
            )
            w1 = np.eye(4, dtype=np.float64)
            w2_a = np.zeros((1, 4), dtype=np.float64)
            w2_a[0, 0] = 1.0
            w2_b = np.zeros((1, 4), dtype=np.float64)
            w2_b[0, 0] = 1.0
            t2 = np.zeros((1, 1, 3, 3), dtype=np.float64)
            t2[0, 0, 0, 0] = 1.0
            lrb.save_safetensors_numpy(
                {
                    "base_model.model.proj.lokr_w1": w1,
                    "base_model.model.proj.lokr_w2_a": w2_a,
                    "base_model.model.proj.lokr_w2_b": w2_b,
                    "base_model.model.proj.lokr_t2": t2,
                },
                d_repro / "adapter_model.safetensors",
            )
            ld_repro = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d_repro)])[0])
            m_repro = ld_repro.matrices[0]
            self.assertAlmostEqual(m_repro.scale, 6.0, places=12)
            np.testing.assert_allclose(m_repro.s, np.array([6.0, 6.0, 6.0, 6.0]), rtol=1e-12)
            w2_ref = np.einsum("ijkl,ip,jr->prkl", t2, w2_a, w2_b).reshape(4, 4 * 9)
            dw_ref = 6.0 * np.kron(w1, w2_ref)
            np.testing.assert_allclose((m_repro.U * m_repro.s) @ m_repro.Vt, dw_ref, atol=1e-12)

            # 2) Full W1/W2 control on same layer with rank_pattern={'^proj': 2}, alpha_pattern={'^proj': 6}, effective_conv2d=False -> scale=3
            d_ctrl = tdp / "rev14_lokr_full_ctrl"
            d_ctrl.mkdir(parents=True, exist_ok=True)
            (d_ctrl / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LOKR",
                        "r": 3,
                        "alpha": 2,
                        "rank_pattern": {"^proj": 2},
                        "alpha_pattern": {"^proj": 6},
                        "use_effective_conv2d": False,
                    }
                ),
                encoding="utf-8",
            )
            w2_full = np.zeros((4, 4, 3, 3), dtype=np.float64)
            w2_full[0, 0, 0, 0] = 1.0
            lrb.save_safetensors_numpy(
                {
                    "base_model.model.proj.lokr_w1": w1,
                    "base_model.model.proj.lokr_w2": w2_full,
                },
                d_ctrl / "adapter_model.safetensors",
            )
            ld_ctrl = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d_ctrl)])[0])
            m_ctrl = ld_ctrl.matrices[0]
            self.assertAlmostEqual(m_ctrl.scale, 3.0, places=12)
            np.testing.assert_allclose(m_ctrl.s, np.array([3.0, 3.0, 3.0, 3.0]), rtol=1e-12)
            np.testing.assert_allclose((m_ctrl.U * m_ctrl.s) @ m_ctrl.Vt, 3.0 * np.kron(w1, w2_full.reshape(4, 36)), atol=1e-12)

            # 3) Supported Tucker factor orientations:
            #    (a) Asymmetric SQUARE canonical (r, out_k) = (4, 4) MUST NOT be transposed (matches PEFT/LyCORIS make_weight_cp!)
            rng = np.random.default_rng(1401)
            t2_sq = rng.normal(size=(4, 4, 3, 3))
            wa_sq = rng.normal(size=(4, 4))  # strictly non-symmetric!
            wb_sq = rng.normal(size=(4, 6))
            w1_sq = rng.normal(size=(2, 2))
            U_sq, s_sq, Vt_sq, _, _ = lrb.exact_lokr_svd(w1_sq, None, None, None, wa_sq, wb_sq, t2=t2_sq, scale=2.5)
            w2_sq_ref = np.einsum("ijkl,ip,jr->prkl", t2_sq, wa_sq, wb_sq).reshape(4, 6 * 9)
            np.testing.assert_allclose((U_sq * s_sq) @ Vt_sq, 2.5 * np.kron(w1_sq, w2_sq_ref), rtol=1e-11, atol=1e-11)

            #    (b) Transposed (out_k, r) and (in_n, r) when only axis 1 matches core rank
            t2_tr = rng.normal(size=(2, 3, 3, 3))
            wa_tr = rng.normal(size=(5, 2))  # transposed (out_k=5, r_i=2)
            wb_tr = rng.normal(size=(7, 3))  # transposed (in_n=7, r_j=3)
            U_tr, s_tr, Vt_tr, _, _ = lrb.exact_lokr_svd(w1_sq, None, None, None, wa_tr, wb_tr, t2=t2_tr, scale=1.5)
            w2_tr_ref = np.einsum("ijkl,pi,rj->prkl", t2_tr, wa_tr, wb_tr).reshape(5, 7 * 9)
            np.testing.assert_allclose((U_tr * s_tr) @ Vt_tr, 1.5 * np.kron(w1_sq, w2_tr_ref), rtol=1e-11, atol=1e-11)

            #    (c) Mismatched factor shape or inconsistent decompose_both rank MUST fail closed
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.exact_lokr_svd(w1_sq, None, None, None, rng.normal(size=(5, 7)), wb_tr, t2=t2_tr, scale=1.0)
            d_bad_r = tdp / "rev14_bad_decompose_both"
            d_bad_r.mkdir(parents=True, exist_ok=True)
            lrb.save_safetensors_numpy(
                {
                    "base_model.model.proj.lokr_w1_a": rng.normal(size=(4, 3)),
                    "base_model.model.proj.lokr_w1_b": rng.normal(size=(3, 4)),
                    "base_model.model.proj.lokr_w2_a": rng.normal(size=(2, 4)),
                    "base_model.model.proj.lokr_w2_b": rng.normal(size=(2, 4)),
                    "base_model.model.proj.lokr_t2": rng.normal(size=(2, 2, 3, 3)),
                },
                d_bad_r / "adapter_model.safetensors",
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d_bad_r)])[0])

            # 4) Structurally low-rank Tucker LoHa (r=1, r=2 on out=16, in=16, k=3 -> r^2 < 16) MUST certify exact rank <= r^2!
            for r_lh in (1, 2):
                t1_lh = rng.normal(size=(r_lh, r_lh, 3, 3))
                t2_lh = rng.normal(size=(r_lh, r_lh, 3, 3))
                w1a_lh = rng.normal(size=(r_lh, 16))
                w1b_lh = rng.normal(size=(r_lh, 16))
                w2a_lh = rng.normal(size=(r_lh, 16))
                w2b_lh = rng.normal(size=(r_lh, 16))
                U_lh, s_lh, Vt_lh, _ = lrb.exact_loha_svd(w1a_lh, w1b_lh, w2a_lh, w2b_lh, t1=t1_lh, t2=t2_lh, scale=3.0)
                self.assertEqual(len(s_lh), 16)
                self.assertGreater(float(s_lh[r_lh * r_lh - 1]), 0.0)
                np.testing.assert_allclose(s_lh[r_lh * r_lh :], 0.0, atol=0.0)
                dw_lh_ref = (
                    3.0
                    * np.einsum("ijkl,ip,jr->prkl", t1_lh, w1a_lh, w1b_lh)
                    * np.einsum("ijkl,ip,jr->prkl", t2_lh, w2a_lh, w2b_lh)
                ).reshape(16, 16 * 9)
                np.testing.assert_allclose((U_lh * s_lh) @ Vt_lh, dw_lh_ref, rtol=1e-11, atol=1e-11)

            # 5) Live saved/reloaded PEFT 0.18.1 Tucker-conv oracle regressions (runs whenever torch+peft installed):
            try:
                import torch  # type: ignore
                import torch.nn as nn  # type: ignore
                import peft  # type: ignore
            except ImportError:
                return

            class _Conv2dMod(nn.Module):
                def __init__(self, ci: int, co: int, k: int = 3) -> None:
                    super().__init__()
                    self.proj = nn.Conv2d(ci, co, k, bias=False)

            class _Conv1dMod(nn.Module):
                def __init__(self, ci: int, co: int, k: int = 3) -> None:
                    super().__init__()
                    self.proj = nn.Conv1d(ci, co, k, bias=False)

            live_conv_specs = [
                (
                    "peft_lokr_tucker_repro",
                    lambda: _Conv2dMod(16, 16, 3),
                    peft.LoKrConfig(
                        r=3,
                        alpha=2,
                        target_modules=["proj"],
                        rank_pattern={"^proj": 1},
                        alpha_pattern={"^proj": 6},
                        use_effective_conv2d=True,
                    ),
                    "repro",
                    6.0,
                ),
                (
                    "peft_lokr_full_ctrl",
                    lambda: _Conv2dMod(16, 16, 3),
                    peft.LoKrConfig(
                        r=3,
                        alpha=2,
                        target_modules=["proj"],
                        rank_pattern={"^proj": 2},
                        alpha_pattern={"^proj": 6},
                        use_effective_conv2d=False,
                    ),
                    "rand",
                    3.0,
                ),
                (
                    "peft_lokr_flat_factored",
                    lambda: _Conv2dMod(16, 16, 3),
                    peft.LoKrConfig(
                        r=3,
                        alpha=2,
                        target_modules=["proj"],
                        rank_pattern={"^proj": 1},
                        alpha_pattern={"^proj": 6},
                        use_effective_conv2d=False,
                    ),
                    "rand",
                    6.0,
                ),
                (
                    "peft_lokr_tucker_square_w2a",
                    lambda: _Conv2dMod(128, 16, 3),
                    peft.LoKrConfig(
                        r=4,
                        alpha=8,
                        target_modules=["proj"],
                        alpha_pattern={"^proj": 12},
                        use_effective_conv2d=True,
                    ),
                    "rand",
                    3.0,
                ),
                (
                    "peft_lokr_tucker_decompose_both",
                    lambda: _Conv2dMod(64, 64, 3),
                    peft.LoKrConfig(
                        r=2,
                        alpha=6,
                        target_modules=["proj"],
                        decompose_both=True,
                        use_effective_conv2d=True,
                    ),
                    "rand",
                    3.0,
                ),
                (
                    "peft_loha_tucker_r1_conv2d",
                    lambda: _Conv2dMod(16, 16, 3),
                    peft.LoHaConfig(
                        r=3,
                        alpha=2,
                        target_modules=["proj"],
                        rank_pattern={"^proj": 1},
                        alpha_pattern={"^proj": 6},
                        use_effective_conv2d=True,
                    ),
                    "rand",
                    6.0,
                ),
                (
                    "peft_loha_tucker_r2_conv2d",
                    lambda: _Conv2dMod(16, 16, 3),
                    peft.LoHaConfig(
                        r=3,
                        alpha=2,
                        target_modules=["proj"],
                        rank_pattern={"^proj": 2},
                        alpha_pattern={"^proj": 6},
                        use_effective_conv2d=True,
                    ),
                    "rand",
                    3.0,
                ),
                (
                    "peft_loha_tucker_square_w1a",
                    lambda: _Conv2dMod(16, 4, 3),
                    peft.LoHaConfig(
                        r=4,
                        alpha=8,
                        target_modules=["proj"],
                        alpha_pattern={"^proj": 12},
                        use_effective_conv2d=True,
                    ),
                    "rand",
                    3.0,
                ),
                (
                    "peft_loha_tucker_conv1d",
                    lambda: _Conv1dMod(16, 16, 3),
                    peft.LoHaConfig(
                        r=3,
                        alpha=2,
                        target_modules=["proj"],
                        rank_pattern={"^proj": 2},
                        alpha_pattern={"^proj": 6},
                        use_effective_conv2d=True,
                    ),
                    "rand",
                    3.0,
                ),
                (
                    "peft_lora_conv2d",
                    lambda: _Conv2dMod(16, 16, 3),
                    peft.LoraConfig(
                        r=3,
                        lora_alpha=2,
                        target_modules=["proj"],
                        rank_pattern={"^proj": 1},
                        alpha_pattern={"^proj": 6},
                    ),
                    "rand",
                    6.0,
                ),
            ]
            for tag, mk, cfg, mode, exp_scale in live_conv_specs:
                pm = peft.get_peft_model(mk(), cfg)
                mod = pm.base_model.model.proj
                with torch.no_grad():
                    for pname, p in mod.named_parameters():
                        if "base_layer" in pname:
                            continue
                        if mode == "repro":
                            if "lokr_w1" in pname:
                                p.copy_(torch.eye(p.shape[0]))
                            else:
                                p.zero_()
                                p.reshape(-1)[0] = 1.0
                        else:
                            p.copy_(torch.from_numpy(rng.normal(size=tuple(p.shape)).astype(np.float32)))
                out_dir = tdp / tag
                pm.save_pretrained(out_dir)
                pm_rel = peft.PeftModel.from_pretrained(mk(), out_dir)
                dw_peft = pm_rel.base_model.model.proj.get_delta_weight("default").detach().double().cpu().numpy()
                dw_peft_2d = dw_peft.reshape(dw_peft.shape[0], -1)
                s_peft = np.linalg.svd(dw_peft_2d, compute_uv=False)

                ld_rel = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(out_dir)])[0])
                self.assertEqual(len(ld_rel.matrices), 1, msg=f"matrix count mismatch on {tag}")
                m_rel = ld_rel.matrices[0]
                self.assertAlmostEqual(m_rel.scale, exp_scale, places=12, msg=f"scale mismatch on {tag}")
                self.assertAlmostEqual(
                    float(pm_rel.base_model.model.proj.scaling["default"]),
                    m_rel.scale,
                    places=12,
                    msg=f"PEFT scaling mismatch on {tag}",
                )
                rec = (m_rel.U * m_rel.s) @ m_rel.Vt
                np.testing.assert_allclose(rec, dw_peft_2d, rtol=1e-4, atol=1e-4, err_msg=f"recon mismatch on {tag}")
                k_cmp = min(len(m_rel.full_s), len(s_peft))
                np.testing.assert_allclose(
                    m_rel.full_s[:k_cmp], s_peft[:k_cmp], rtol=1e-4, atol=1e-4, err_msg=f"spectrum mismatch on {tag}"
                )
                if mode == "repro":
                    self.assertAlmostEqual(float(m_rel.s[0]), 6.0, places=6)
                    np.testing.assert_allclose(rec, dw_peft_2d, atol=1e-6)

    def test_tinker_3d_shared_factor_moe_expert_lora_support(self) -> None:
        """Tinker 3D shared-factor MoE expert LoRA (A=[1,r,in]/B=[E,out,r], A=[E,r,in]/B=[1,out,r], A=[E,r,in]/B=[E,out,r])."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rng = np.random.default_rng(1017)

            # 1) Mixed Tinker checkpoint: 2D attention + 3D MoE w1 (shared A), w2 (shared B), w3 (per-expert A & B),
            #    plus a dual-empty placeholder (e.g. unused projection) and alpha_pattern override on w2!
            E, r, d_in, d_mid = 4, 3, 24, 16
            d_tink = tdp / "tinker_moe_mixed"
            d_tink.mkdir(parents=True, exist_ok=True)
            (d_tink / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "task_type": "CAUSAL_LM",
                        "r": r,
                        "lora_alpha": 12,
                        "alpha_pattern": {"w2": 24},
                        "use_rslora": False,
                    }
                ),
                encoding="utf-8",
            )
            attn_A = rng.normal(0.0, 0.2, size=(r, d_in)).astype(np.float64)
            attn_B = rng.normal(0.0, 0.2, size=(d_in, r)).astype(np.float64)
            w1_A = rng.normal(0.0, 0.2, size=(1, r, d_in)).astype(np.float64)
            w1_B = rng.normal(0.0, 0.2, size=(E, d_mid, r)).astype(np.float64)
            w1_B[2] = 0.0  # sparse zero expert (like step-0 unrouted expert)
            w2_A = rng.normal(0.0, 0.2, size=(E, r, d_mid)).astype(np.float64)
            w2_B = rng.normal(0.0, 0.2, size=(1, d_in, r)).astype(np.float64)
            w3_A = rng.normal(0.0, 0.2, size=(E, r, d_in)).astype(np.float64)
            w3_B = rng.normal(0.0, 0.2, size=(E, d_mid, r)).astype(np.float64)
            empty_A = np.zeros((0, r, d_in), dtype=np.float64)
            empty_B = np.zeros((0, d_mid, r), dtype=np.float64)

            t_tink = {
                "language_model.layers.0.attn.wq_du.lora_A.weight": attn_A,
                "language_model.layers.0.attn.wq_du.lora_B.weight": attn_B,
                "language_model.layers.0.mlp.experts.w1.lora_A.weight": w1_A,
                "language_model.layers.0.mlp.experts.w1.lora_B.weight": w1_B,
                "language_model.layers.0.mlp.experts.w2.lora_A.weight": w2_A,
                "language_model.layers.0.mlp.experts.w2.lora_B.weight": w2_B,
                "language_model.layers.0.mlp.experts.w3.lora_A.weight": w3_A,
                "language_model.layers.0.mlp.experts.w3.lora_B.weight": w3_B,
                "language_model.layers.1.mlp.experts.w3.lora_A.weight": empty_A,
                "language_model.layers.1.mlp.experts.w3.lora_B.weight": empty_B,
            }
            lrb.save_safetensors_numpy(t_tink, d_tink / "adapter_model.safetensors")

            # Header-only inspect detects mixed peft_lora + tinker_moe_lora and counts 3*E expanded experts + 1 empty placeholder
            tgt_tink = lrb.resolve_lora_targets([str(d_tink)])[0]
            insp = lrb.inspect_lora_target(tgt_tink)
            self.assertEqual(insp["architecture_family"], "llm")
            self.assertEqual(insp["adapter_formats_detected"], ["peft_lora", "tinker_moe_lora"])
            self.assertEqual(insp["moe_3d_layer_groups"], 3)
            self.assertEqual(insp["moe_expanded_expert_matrices"], 3 * E)
            self.assertEqual(insp["moe_empty_placeholders_skipped"], 1)

            # Full exact FP64 load matches exact per-expert B[e] @ A[e] * (alpha / r)
            ld = lrb.load_arbitrary_lora(tgt_tink)
            self.assertEqual(ld.architecture_family, "llm")
            self.assertEqual(ld.primary_adapter_format, "mixed:peft_lora+tinker_moe_lora")
            self.assertEqual(len(ld.matrices), 1 + 3 * E)
            by_name = {m.name: m for m in ld.matrices}

            # Verify attention layer (scale = 12/3 = 4.0)
            m_attn = by_name["language_model.layers.0.attn.wq_du"]
            self.assertEqual(m_attn.adapter_kind, "lora")
            self.assertAlmostEqual(m_attn.scale, 4.0, places=12)
            np.testing.assert_allclose((m_attn.U * m_attn.s) @ m_attn.Vt, 4.0 * (attn_B @ attn_A), atol=1e-12)

            # Verify all E expanded experts across w1 (shared A, scale 4), w2 (shared B, alpha_pattern scale 8), w3 (unshared, scale 4)
            for e in range(E):
                m1 = by_name[f"language_model.layers.0.mlp.experts.{e}.w1"]
                self.assertEqual(m1.adapter_kind, "tinker_moe_lora")
                self.assertEqual(m1.block_key, "language_model.layers.0")
                self.assertEqual(m1.module_role, "mlp_up_gate")
                self.assertAlmostEqual(m1.scale, 4.0, places=12)
                np.testing.assert_allclose((m1.U * m1.s) @ m1.Vt, 4.0 * (w1_B[e] @ w1_A[0]), atol=1e-12)
                if e == 2:
                    np.testing.assert_allclose(m1.s, np.zeros(r), atol=0.0)

                m2 = by_name[f"language_model.layers.0.mlp.experts.{e}.w2"]
                self.assertEqual(m2.adapter_kind, "tinker_moe_lora")
                self.assertEqual(m2.module_role, "mlp_down")
                self.assertAlmostEqual(m2.scale, 8.0, places=12)
                np.testing.assert_allclose((m2.U * m2.s) @ m2.Vt, 8.0 * (w2_B[0] @ w2_A[e]), atol=1e-12)

                m3 = by_name[f"language_model.layers.0.mlp.experts.{e}.w3"]
                self.assertEqual(m3.adapter_kind, "tinker_moe_lora")
                self.assertEqual(m3.module_role, "mlp_up_gate")
                self.assertAlmostEqual(m3.scale, 4.0, places=12)
                np.testing.assert_allclose((m3.U * m3.s) @ m3.Vt, 4.0 * (w3_B[e] @ w3_A[e]), atol=1e-12)

            # 2) Exact 1:1 cross-LoRA alignment between 3D Tinker MoE and standard 2D per-expert PEFT LoRA (FrobCos == 1.0!)
            d_2d = tdp / "peft_2d_per_expert_ref"
            d_2d.mkdir(parents=True, exist_ok=True)
            (d_2d / "adapter_config.json").write_text((d_tink / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8")
            t_2d = {
                "language_model.layers.0.attn.wq_du.lora_A.weight": attn_A,
                "language_model.layers.0.attn.wq_du.lora_B.weight": attn_B,
            }
            for e in range(E):
                t_2d[f"language_model.layers.0.mlp.experts.{e}.w1.lora_A.weight"] = w1_A[0]
                t_2d[f"language_model.layers.0.mlp.experts.{e}.w1.lora_B.weight"] = w1_B[e]
                t_2d[f"language_model.layers.0.mlp.experts.{e}.w2.lora_A.weight"] = w2_A[e]
                t_2d[f"language_model.layers.0.mlp.experts.{e}.w2.lora_B.weight"] = w2_B[0]
                t_2d[f"language_model.layers.0.mlp.experts.{e}.w3.lora_A.weight"] = w3_A[e]
                t_2d[f"language_model.layers.0.mlp.experts.{e}.w3.lora_B.weight"] = w3_B[e]
            lrb.save_safetensors_numpy(t_2d, d_2d / "adapter_model.safetensors")
            ld_2d = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d_2d)])[0])
            profs_cmp = {
                "tinker3d": lrb.summarize_lora_ridges_and_basins(ld),
                "peft2d": lrb.summarize_lora_ridges_and_basins(ld_2d),
            }
            interf = lrb.compute_cross_lora_interference({"tinker3d": ld, "peft2d": ld_2d}, profs_cmp)
            self.assertTrue(interf["all_pairs_exact"])
            self.assertEqual(interf["shared_compatible_layer_counts"]["tinker3d"]["peft2d"], 1 + 3 * E)
            self.assertAlmostEqual(interf["global_frobenius_cosine_matrix"]["tinker3d"]["peft2d"], 1.0, places=10)

            # 3) End-to-end analyze + export (incl. orthogonal control + INT4 + anti_cart) on Tinker 3D MoE checkpoint
            rep = lrb.run_analysis(
                [f"tink={d_tink}"],
                out_dir=tdp / "tink_out",
                export=True,
                export_presets=["rank1_all_fp16", "random_orthogonal_rank1_control_fp16", "rank1_all_int4"],
                export_anti_cart=True,
                anti_cart_rank=4,
                quiet=True,
            )
            self.assertEqual(rep["profiles"]["tink"]["num_matrices"], 1 + 3 * E)
            self.assertEqual(rep["profiles"]["tink"]["primary_adapter_format"], "mixed:peft_lora+tinker_moe_lora")
            self.assertTrue(rep["exports"]["tink"]["rank1_all_fp16"]["fidelity_is_exact"])
            self.assertIn("tink", rep["atlas_cartridges_v1"])

            # 4) Ambiguity edge cases:
            #    (a) .experts key at r=1, out=1 (A=[1,1,16], B=[4,1,1]) MUST classify as 4-expert 3D MoE, NOT Conv1D!
            p_r1_moe = tdp / "r1_experts_moe.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((1, 1, 16), dtype=np.float64),
                    "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.arange(1, 5, dtype=np.float64).reshape(4, 1, 1),
                    "language_model.layers.0.mlp.experts.w1.alpha": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
                },
                p_r1_moe,
            )
            ld_r1 = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_r1_moe)])[0])
            self.assertEqual(ld_r1.primary_adapter_format, "tinker_moe_lora")
            self.assertEqual(len(ld_r1.matrices), 4)
            for e in range(4):
                self.assertAlmostEqual(float(ld_r1.matrices[e].s[0]), float((e + 1) * (e + 1) * 4.0), places=12)

            #    (b) Non-expert Conv1D (A=[1,1,5], B=[4,1,1]) MUST remain Conv1D LoCon!
            p_r1_conv = tdp / "r1_conv1d.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "encoder.layers.0.conv.lora_A.weight": np.ones((1, 1, 5), dtype=np.float64),
                    "encoder.layers.0.conv.lora_B.weight": np.ones((4, 1, 1), dtype=np.float64),
                    "encoder.layers.0.conv.alpha": np.array(1.0, dtype=np.float64),
                },
                p_r1_conv,
            )
            ld_conv = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_r1_conv)])[0])
            self.assertEqual(len(ld_conv.matrices), 1)
            self.assertEqual(ld_conv.matrices[0].adapter_kind, "locon")
            self.assertEqual(ld_conv.matrices[0].conv_kernel_shape, (5,))

            #    (c) Subnormal alpha = 3*2^-1074 + rsLoRA on 3D MoE preserves exact exponent-carrying spectrum!
            sub_u = math.ldexp(1.0, -1074)
            s600, s475 = math.ldexp(1.0, 600), math.ldexp(1.0, 475)
            d_sub = tdp / "moe_subnormal_rslora"
            d_sub.mkdir(parents=True, exist_ok=True)
            (d_sub / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 3.0 * sub_u, "use_rslora": True}),
                encoding="utf-8",
            )
            lrb.save_safetensors_numpy(
                {
                    "base_model.model.language_model.layers.0.mlp.experts.w1.lora_A.weight": (s475 * np.eye(4))[None, :, :],
                    "base_model.model.language_model.layers.0.mlp.experts.w1.lora_B.weight": np.stack(
                        [s600 * np.eye(4), 2.0 * s600 * np.eye(4)], axis=0
                    ),
                },
                d_sub / "adapter_model.safetensors",
            )
            ld_sub = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(d_sub)])[0])
            self.assertEqual(len(ld_sub.matrices), 2)
            np.testing.assert_allclose(ld_sub.matrices[0].s, np.full(4, 3.0), rtol=1e-12)
            np.testing.assert_allclose(ld_sub.matrices[1].s, np.full(4, 6.0), rtol=1e-12)

            #    (d) Real-world Step-0 Adam pattern: FP32 near-rank-1 B with bitwise-exact negated duplicate columns
            #        (B[:, 2] == -B[:, 3]) and FP32 Gaussian A (some opposite-sign coordinates, bit-exact in FP64)
            #        MUST merge bit-exactly to rank r-1 and certify residual FP32 modes (~5e-9) cleanly!
            rng_s0 = np.random.default_rng(1018)
            A_s0 = rng_s0.normal(0.0, 0.01, size=(1, 4, 64)).astype(np.float32)
            base_sign = rng_s0.choice([-1.0, 1.0], size=(48, 1)).astype(np.float32) * np.float32(1e-4)
            B_s0_e0 = base_sign + rng_s0.normal(0.0, 2e-11, size=(48, 4)).astype(np.float32)
            B_s0_e0[:, 3] = -B_s0_e0[:, 2]  # bitwise-exact negated duplicate column
            B_s0 = np.stack([B_s0_e0, B_s0_e0 * np.float32(2.0)], axis=0)
            p_s0 = tdp / "step0_adam_dup_col.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "language_model.layers.0.mlp.experts.w1.lora_A.weight": A_s0,
                    "language_model.layers.0.mlp.experts.w1.lora_B.weight": B_s0,
                    "language_model.layers.0.mlp.experts.w1.alpha": np.array(4.0, dtype=np.float32),
                },
                p_s0,
            )
            ld_s0 = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_s0)])[0])
            self.assertEqual(len(ld_s0.matrices), 2)
            self.assertEqual(len(ld_s0.matrices[0].s), 3)  # merged exact col 2 == -col 3 -> rank 3!
            np.testing.assert_allclose(
                (ld_s0.matrices[0].U * ld_s0.matrices[0].s) @ ld_s0.matrices[0].Vt,
                B_s0_e0.astype(np.float64) @ A_s0[0].astype(np.float64),
                atol=1e-15,
            )

            # 5) Fail-closed rejections (exact tinker_cookbook expand_expert_lora_tensors parity + safety guards)
            bad_cases = [
                # Both E=1 forbidden by tinker_cookbook
                ("both_e1", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((1, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((1, 6, 2))}),
                # Expert count mismatch (4 vs 6)
                ("e_mismatch", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((4, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((6, 6, 2))}),
                # Rank mismatch (2 vs 3)
                ("r_mismatch", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((1, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((4, 6, 3))}),
                # Mixed 3D + 2D on .experts
                ("mixed_ndim", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((1, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((6, 2))}),
                # Half-empty placeholder
                ("half_empty", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.zeros((0, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((4, 6, 2))}),
                # Invalid per-expert alpha vector length
                ("bad_alpha_len", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((1, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((4, 6, 2)), "language_model.layers.0.mlp.experts.w1.alpha": np.ones((3,))}),
                # Duplicate expanded expert collision (both 3D experts.w1 and 2D experts.0.w1)
                ("dup_expert", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((1, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((2, 6, 2)), "language_model.layers.0.mlp.experts.0.w1.lora_A.weight": np.ones((2, 8)), "language_model.layers.0.mlp.experts.0.w1.lora_B.weight": np.ones((6, 2))}),
                # DoRA magnitude vector unsupported on 3D batched MoE
                ("moe_dora", {"language_model.layers.0.mlp.experts.w1.lora_A.weight": np.ones((1, 2, 8)), "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.ones((2, 6, 2)), "language_model.layers.0.mlp.experts.w1.lora_magnitude_vector.weight": np.ones((6,))}),
            ]
            for tag, td_bad in bad_cases:
                pb = tdp / f"bad_moe_{tag}.safetensors"
                lrb.save_safetensors_numpy(td_bad, pb)
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"bad MoE case {tag} must fail closed"):
                    lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(pb)])[0])

            # 6) Review regressions for indexed experts on conv path, strict 1e-8 global guard + 106-bit MoE cert,
            #    and dual-empty 1D placeholders before dimensional dispatch:
            #    (a) Already-indexed `mlp.experts.0.conv` Conv1D A=(1,1,5), B=(4,1,1) -> ONE (4,5) Conv1D (NOT 4 experts!)
            p_idx_c1 = tdp / "indexed_expert_conv1d.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "language_model.layers.0.mlp.experts.0.conv.lora_A.weight": np.ones((1, 1, 5), dtype=np.float64),
                    "language_model.layers.0.mlp.experts.0.conv.lora_B.weight": np.ones((4, 1, 1), dtype=np.float64),
                    "language_model.layers.0.mlp.experts.0.conv.alpha": np.array(1.0, dtype=np.float64),
                },
                p_idx_c1,
            )
            t_idx_c1 = lrb.resolve_lora_targets([str(p_idx_c1)])[0]
            insp_c1 = lrb.inspect_lora_target(t_idx_c1)
            self.assertNotIn("tinker_moe_lora", insp_c1["adapter_formats_detected"])
            self.assertNotIn("moe_3d_layer_groups", insp_c1)
            ld_c1 = lrb.load_arbitrary_lora(t_idx_c1)
            self.assertEqual(len(ld_c1.matrices), 1)
            self.assertEqual(ld_c1.matrices[0].name, "language_model.layers.0.mlp.experts.0.conv")
            self.assertEqual(ld_c1.matrices[0].adapter_kind, "locon")
            self.assertEqual((ld_c1.matrices[0].out_dim, ld_c1.matrices[0].in_dim), (4, 5))
            self.assertEqual(ld_c1.matrices[0].conv_kernel_shape, (5,))

            #    (b) Already-indexed `mlp.experts.0.conv` Conv2D A=(2,3,3,3), B=(4,2,1,1) -> ONE (4,27) Conv2D!
            p_idx_c2 = tdp / "indexed_expert_conv2d.safetensors"
            A_c2 = rng.normal(size=(2, 3, 3, 3)).astype(np.float64)
            B_c2 = rng.normal(size=(4, 2, 1, 1)).astype(np.float64)
            lrb.save_safetensors_numpy(
                {
                    "language_model.layers.0.mlp.experts.0.conv.lora_A.weight": A_c2,
                    "language_model.layers.0.mlp.experts.0.conv.lora_B.weight": B_c2,
                    "language_model.layers.0.mlp.experts.0.conv.alpha": np.array(2.0, dtype=np.float64),
                },
                p_idx_c2,
            )
            t_idx_c2 = lrb.resolve_lora_targets([str(p_idx_c2)])[0]
            insp_c2 = lrb.inspect_lora_target(t_idx_c2)
            self.assertNotIn("tinker_moe_lora", insp_c2["adapter_formats_detected"])
            ld_c2 = lrb.load_arbitrary_lora(t_idx_c2)
            self.assertEqual(len(ld_c2.matrices), 1)
            self.assertEqual(ld_c2.matrices[0].adapter_kind, "locon")
            self.assertEqual(ld_c2.matrices[0].conv_kernel_shape, (3, 3))
            np.testing.assert_allclose(
                (ld_c2.matrices[0].U * ld_c2.matrices[0].s) @ ld_c2.matrices[0].Vt,
                B_c2.reshape(4, 2) @ A_c2.reshape(2, 27),
                atol=1e-12,
            )

            #    (c) Strict 1e-8 global guard preserved: B=[[40000,40001],[39999,40000]], A=I MUST fail closed on BOTH
            #        ordinary 2D LoRA AND 3D Tinker MoE (ratio 1.105e-10 < 1e-8 and < 1e-9)!
            B_40k = np.array([[40000.0, 40001.0], [39999.0, 40000.0]], dtype=np.float64)
            p_40k_2d = tdp / "strict_40k_2d.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "model.layers.0.mlp.up_proj.lora_A.weight": np.eye(2, dtype=np.float64),
                    "model.layers.0.mlp.up_proj.lora_B.weight": B_40k,
                    "model.layers.0.mlp.up_proj.alpha": np.array(2.0, dtype=np.float64),
                },
                p_40k_2d,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_40k_2d)])[0])

            p_40k_moe = tdp / "strict_40k_moe.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "language_model.layers.0.mlp.experts.w1.lora_A.weight": np.eye(2, dtype=np.float64)[None, :, :],
                    "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.stack([B_40k, B_40k], axis=0),
                    "language_model.layers.0.mlp.experts.w1.alpha": np.array(2.0, dtype=np.float64),
                },
                p_40k_moe,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_40k_moe)])[0])

            #    (c2) Borderline mode inside [1e-9, 1e-8) (e.g. det=1 B=[[8000,8001],[7999,8000]], ratio ~2.76e-9):
            #         MUST STILL FAIL CLOSED on ordinary 2D LoRA (strict 1e-8 preserved!), while SUCCEEDING with
            #         106-bit refined + Weyl-certified exact s_min on Tinker 3D MoE!
            B_8k = np.array([[8000.0, 8001.0], [7999.0, 8000.0]], dtype=np.float64)
            p_8k_2d = tdp / "strict_8k_2d.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "model.layers.0.mlp.up_proj.lora_A.weight": np.eye(2, dtype=np.float64),
                    "model.layers.0.mlp.up_proj.lora_B.weight": B_8k,
                    "model.layers.0.mlp.up_proj.alpha": np.array(2.0, dtype=np.float64),
                },
                p_8k_2d,
            )
            with self.assertRaises(lrb.LoRAExtractorError):
                lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_8k_2d)])[0])

            p_8k_moe = tdp / "dd_cert_8k_moe.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "language_model.layers.0.mlp.experts.w1.lora_A.weight": np.eye(2, dtype=np.float64)[None, :, :],
                    "language_model.layers.0.mlp.experts.w1.lora_B.weight": np.stack([B_8k, B_8k], axis=0),
                    "language_model.layers.0.mlp.experts.w1.alpha": np.array(2.0, dtype=np.float64),
                },
                p_8k_moe,
            )
            ld_8k_moe = lrb.load_arbitrary_lora(lrb.resolve_lora_targets([str(p_8k_moe)])[0])
            self.assertEqual(len(ld_8k_moe.matrices), 2)
            # Exact det(B_8k) = 8000^2 - 8001*7999 = 1; exact ||B_8k||_F^2 = 4*8000^2 + 2 = 256000002;
            # compute 60-digit exact s_min = 1 / sqrt((256000002 + sqrt(256000002^2 - 4)) / 2)
            with decimal.localcontext() as dctx:
                dctx.prec = 60
                tr = decimal.Decimal(256000002)
                s_max_sq = (tr + (tr * tr - decimal.Decimal(4)).sqrt()) / decimal.Decimal(2)
                s_min_exact_8k = float(decimal.Decimal(1) / s_max_sq.sqrt())
            for m8 in ld_8k_moe.matrices:
                self.assertAlmostEqual(float(m8.s[1]), s_min_exact_8k, delta=1e-18)

            #    (d) Dual-empty 1D placeholders A=B=empty((0,)) on mlp.experts.w3 with valid attention pair MUST skip
            #        cleanly in BOTH inspect and load; half-empty 1D and non-batched-expert empty MUST fail closed!
            p_1d_empty = tdp / "dual_empty_1d_placeholder.safetensors"
            lrb.save_safetensors_numpy(
                {
                    "language_model.layers.0.attn.wq_du.lora_A.weight": attn_A,
                    "language_model.layers.0.attn.wq_du.lora_B.weight": attn_B,
                    "language_model.layers.0.attn.wq_du.alpha": np.array(float(r), dtype=np.float64),
                    "language_model.layers.1.mlp.experts.w3.lora_A.weight": np.empty((0,), dtype=np.float32),
                    "language_model.layers.1.mlp.experts.w3.lora_B.weight": np.empty((0,), dtype=np.float32),
                },
                p_1d_empty,
            )
            t_1d_empty = lrb.resolve_lora_targets([str(p_1d_empty)])[0]
            insp_1d = lrb.inspect_lora_target(t_1d_empty)
            self.assertEqual(insp_1d["moe_empty_placeholders_skipped"], 1)
            self.assertEqual(insp_1d["moe_3d_layer_groups"], 0)
            self.assertEqual(insp_1d["adapter_formats_detected"], ["peft_lora"])
            ld_1d = lrb.load_arbitrary_lora(t_1d_empty)
            self.assertEqual(len(ld_1d.matrices), 1)
            self.assertEqual(ld_1d.matrices[0].name, "language_model.layers.0.attn.wq_du")

            for bad_emp_tag, bad_emp_tensors in (
                (
                    "half_empty_1d_3d",
                    {
                        "language_model.layers.1.mlp.experts.w3.lora_A.weight": np.empty((0,), dtype=np.float32),
                        "language_model.layers.1.mlp.experts.w3.lora_B.weight": np.ones((4, 6, 2), dtype=np.float32),
                    },
                ),
                (
                    "half_empty_1d_2d",
                    {
                        "language_model.layers.1.mlp.experts.w3.lora_A.weight": np.empty((0,), dtype=np.float32),
                        "language_model.layers.1.mlp.experts.w3.lora_B.weight": np.ones((6, 2), dtype=np.float32),
                    },
                ),
                (
                    "non_expert_dual_empty_1d",
                    {
                        "language_model.layers.0.attn.wq_du.lora_A.weight": np.empty((0,), dtype=np.float32),
                        "language_model.layers.0.attn.wq_du.lora_B.weight": np.empty((0,), dtype=np.float32),
                    },
                ),
                (
                    "indexed_expert_dual_empty_1d",
                    {
                        "language_model.layers.0.mlp.experts.0.conv.lora_A.weight": np.empty((0,), dtype=np.float32),
                        "language_model.layers.0.mlp.experts.0.conv.lora_B.weight": np.empty((0,), dtype=np.float32),
                    },
                ),
            ):
                p_be = tdp / f"bad_empty_{bad_emp_tag}.safetensors"
                lrb.save_safetensors_numpy(bad_emp_tensors, p_be)
                t_be = lrb.resolve_lora_targets([str(p_be)])[0]
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"inspect {bad_emp_tag} must fail closed"):
                    lrb.inspect_lora_target(t_be)
                with self.assertRaises(lrb.LoRAExtractorError, msg=f"load {bad_emp_tag} must fail closed"):
                    lrb.load_arbitrary_lora(t_be)

            # 7) Live tinker_cookbook oracle cross-check (runs whenever torch+tinker_cookbook are installed)
            try:
                import torch  # type: ignore
                from tinker_cookbook.weights._merge import expand_expert_lora_tensors, merge_lora_matrices  # type: ignore
            except ImportError:
                return

            for proj, A_raw, B_raw, sc_exp in (
                ("w1", w1_A, w1_B, 4.0),
                ("w2", w2_A, w2_B, 8.0),
                ("w3", w3_A, w3_B, 4.0),
            ):
                Ae_t, Be_t = expand_expert_lora_tensors(
                    torch.from_numpy(A_raw), torch.from_numpy(B_raw) * sc_exp
                )
                for e in range(E):
                    dw_ref = merge_lora_matrices(Ae_t[e], Be_t[e]).numpy()
                    m_got = by_name[f"language_model.layers.0.mlp.experts.{e}.{proj}"]
                    np.testing.assert_allclose((m_got.U * m_got.s) @ m_got.Vt, dw_ref, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
