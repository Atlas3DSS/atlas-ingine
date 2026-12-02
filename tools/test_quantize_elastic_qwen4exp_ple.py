"""CPU regression tests for quantize_elastic_qwen4exp.py PLE formats & reuse guards."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load_file

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import quantize_elastic_qwen4exp as qe  # noqa: E402


def _write_min_qwen4exp_gguf(path: Path, ple_in_features: int, ple_rows: int = 6) -> None:
    rng = np.random.default_rng(20261201)

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[tuple[str, str]] = [
        ("general.architecture", "qwen4exp"),
    ]
    kv_blob = bytearray()
    for k, v in kvs:
        kv_blob += pack_str(k) + struct.pack("<I", 8) + pack_str(v)
    kv_blob += pack_str("qwen4exp.block_count") + struct.pack("<II", 4, 1)

    tensors_spec: list[tuple[str, tuple[int, ...], np.ndarray]] = [
        ("output_hc_norm.weight", (64,), rng.normal(0.0, 0.25, size=(64,)).astype(np.float32)),
        (
            "blk.0.ffn_gate_exps.weight",
            (32, 32, 2),
            rng.normal(0.0, 0.25, size=(2, 32, 32)).astype(np.float32),
        ),
        (
            "blk.0.ffn_up_exps.weight",
            (32, 32, 2),
            rng.normal(0.0, 0.25, size=(2, 32, 32)).astype(np.float32),
        ),
        (
            "blk.0.ffn_down_exps.weight",
            (32, 32, 2),
            rng.normal(0.0, 0.25, size=(2, 32, 32)).astype(np.float32),
        ),
        (
            "per_layer_token_embd.weight",
            (ple_in_features, ple_rows),
            rng.normal(0.0, 0.25, size=(ple_rows, ple_in_features)).astype(np.float32),
        ),
    ]

    info_blob = bytearray()
    data_blob = bytearray()
    for name, dims, arr in tensors_spec:
        raw = arr.tobytes(order="C")
        rel_off = len(data_blob)
        data_blob += raw
        pad = (-len(data_blob)) % 32
        if pad:
            data_blob += b"\x00" * pad
        info_blob += pack_str(name)
        info_blob += struct.pack("<I", len(dims))
        for d in dims:
            info_blob += struct.pack("<Q", d)
        info_blob += struct.pack("<IQ", 0, rel_off)  # GGML_TYPE_F32 = 0

    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors_spec), 2) + kv_blob + info_blob
    pad_hdr = (-len(hdr)) % 32
    with path.open("wb") as f:
        f.write(hdr)
        if pad_hdr:
            f.write(b"\x00" * pad_hdr)
        f.write(data_blob)


def _run_quant(argv: list[str]) -> None:
    with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
        with mock.patch.object(sys, "argv", ["quantize_elastic_qwen4exp.py", *argv]):
            qe.main()


class QuantizeElasticPleTest(unittest.TestCase):
    def test_interleaved_emission_and_split_equivalence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qe_ple_test_") as td:
            root = Path(td)
            gguf_path = root / "mini.gguf"
            _write_min_qwen4exp_gguf(gguf_path, ple_in_features=32, ple_rows=6)

            split_dir = root / "split_out"
            inter_dir = root / "inter_out"
            reused_ok_dir = root / "inter_reused_ok"

            _run_quant([
                "--src", str(gguf_path),
                "--dst", str(split_dir),
                "--profile", "atlas-56g",
                "--ple-format", "nvfp4",
                "--ple-chunk-rows", "4",
                "--device", "cpu",
            ])
            _run_quant([
                "--src", str(gguf_path),
                "--dst", str(inter_dir),
                "--profile", "atlas-56g",
                "--ple-format", "nvfp4_interleaved",
                "--ple-chunk-rows", "4",
                "--device", "cpu",
            ])

            qcfg = json.loads((inter_dir / "hf_quant_config.json").read_text())
            self.assertEqual(qcfg["atlas_elastic"]["ple"]["format"], "nvfp4_interleaved")
            self.assertEqual(qcfg["atlas_elastic"]["ple"]["num_shards"], 2)

            idx = json.loads((inter_dir / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertIn("ple.chunk_0.nvfp4_interleaved", idx)
            self.assertNotIn("ple.chunk_0.weight", idx)
            self.assertIn("ple.chunk_1.nvfp4_interleaved", idx)

            for si in range(2):
                fname = f"ple-{si + 1:05d}-of-00002.safetensors"
                sp = load_file(str(split_dir / fname))
                il = load_file(str(inter_dir / fname))
                expected = torch.cat(
                    [sp[f"ple.chunk_{si}.weight"], sp[f"ple.chunk_{si}.weight_scale"].view(torch.uint8)],
                    dim=1,
                ).contiguous()
                self.assertTrue(torch.equal(il[f"ple.chunk_{si}.nvfp4_interleaved"], expected))
                self.assertTrue(torch.equal(il[f"ple.chunk_{si}.weight_scale_2"], sp[f"ple.chunk_{si}.weight_scale_2"]))

            # Same-format --reuse-ple-dir succeeds and hardlinks cleanly
            _run_quant([
                "--src", str(gguf_path),
                "--dst", str(reused_ok_dir),
                "--profile", "atlas-56g",
                "--ple-format", "nvfp4_interleaved",
                "--reuse-ple-dir", str(inter_dir),
                "--ple-chunk-rows", "4",
                "--device", "cpu",
            ])
            reused_idx = json.loads((reused_ok_dir / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertIn("ple.chunk_0.nvfp4_interleaved", reused_idx)

    def test_reuse_and_resume_format_mismatch_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qe_ple_guard_") as td:
            root = Path(td)
            gguf_path = root / "mini.gguf"
            _write_min_qwen4exp_gguf(gguf_path, ple_in_features=32, ple_rows=4)

            split_dir = root / "split_out"
            _run_quant([
                "--src", str(gguf_path),
                "--dst", str(split_dir),
                "--profile", "atlas-56g",
                "--ple-format", "nvfp4",
                "--ple-chunk-rows", "4",
                "--device", "cpu",
            ])

            bad_reuse_dir = root / "bad_reuse"
            with self.assertRaises(ValueError) as ctx:
                _run_quant([
                    "--src", str(gguf_path),
                    "--dst", str(bad_reuse_dir),
                    "--profile", "atlas-56g",
                    "--ple-format", "nvfp4_interleaved",
                    "--reuse-ple-dir", str(split_dir),
                    "--ple-chunk-rows", "4",
                    "--device", "cpu",
                ])
            self.assertIn("PLE shard key mismatch", str(ctx.exception))
            self.assertFalse((bad_reuse_dir / "ple-00001-of-00001.safetensors").exists())

            with self.assertRaises(ValueError) as ctx_res:
                _run_quant([
                    "--src", str(gguf_path),
                    "--dst", str(split_dir),
                    "--profile", "atlas-56g",
                    "--ple-format", "nvfp4_interleaved",
                    "--resume",
                    "--ple-chunk-rows", "4",
                    "--device", "cpu",
                ])
            self.assertIn("PLE shard key mismatch", str(ctx_res.exception))

    def test_odd_ple_width_falls_back_to_f32_for_nvfp4_interleaved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qe_ple_odd_") as td:
            root = Path(td)
            gguf_path = root / "odd.gguf"
            _write_min_qwen4exp_gguf(gguf_path, ple_in_features=20, ple_rows=4)

            odd_dir = root / "odd_out"
            _run_quant([
                "--src", str(gguf_path),
                "--dst", str(odd_dir),
                "--profile", "atlas-56g",
                "--ple-format", "nvfp4_interleaved",
                "--ple-chunk-rows", "4",
                "--device", "cpu",
            ])
            qcfg = json.loads((odd_dir / "hf_quant_config.json").read_text())
            self.assertEqual(qcfg["atlas_elastic"]["ple"]["format"], "f32")
            f32_sd = load_file(str(odd_dir / "ple-00001-of-00001.safetensors"))
            self.assertIn("ple.chunk_0.f32", f32_sd)
            self.assertEqual(tuple(f32_sd["ple.chunk_0.f32"].shape), (4, 20))


    def test_s640_fiber_sort_swiglu_invariance_and_atlas42g_mse_gain(self) -> None:
        torch.manual_seed(20261202)
        E, H, I = 4, 256, 640
        # Heavy-tailed channel norms mirroring Qwen3.8-Flash-Next SwiGLU experts (10% outlier channels).
        col_scale = torch.full((E, 1, I), 0.12)
        outlier_idx = torch.randperm(I)[: I // 10]
        col_scale[:, :, outlier_idx] = 2.4
        w_down = torch.randn(E, H, I) * col_scale
        w_gate = torch.randn(E, I, H) * 0.15
        w_up = torch.randn(E, I, H) * 0.15
        x = torch.randn(8, H)

        perm = qe.compute_swiglu_fiber_perm(w_down)
        w_down_s = qe.apply_swiglu_fiber_perm(w_down, perm, is_down=True)
        w_gate_s = qe.apply_swiglu_fiber_perm(w_gate, perm, is_down=False)
        w_up_s = qe.apply_swiglu_fiber_perm(w_up, perm, is_down=False)

        # 1. Exact SwiGLU functional invariance (0 extra runtime FLOPs/VRAM).
        for e in range(E):
            y_orig = (torch.nn.functional.silu(x @ w_gate[e].T) * (x @ w_up[e].T)) @ w_down[e].T
            y_sort = (torch.nn.functional.silu(x @ w_gate_s[e].T) * (x @ w_up_s[e].T)) @ w_down_s[e].T
            self.assertLess((y_orig - y_sort).abs().max().item(), 1e-4)

        # 2. Quantization MSE A/B: atlas2/atlas3 (no 0.0 centroid) gain >65% lower MSE from S_640 sort;
        #    all formats round-trip cleanly and benefit from (or match under) per-expert Wiener scale2 fit.
        for fmt in ("atlas2", "atlas3", "nvfp4"):
            c_u, s_u, s2_u = qe.quantize_codebook_nd(w_down, fmt, per_expert=True, wiener_fit=False)
            w_hat_u = qe.dequantize_codebook_nd(c_u, s_u, s2_u, fmt, I, per_expert=True)
            mse_unsorted = float(((w_down - w_hat_u) ** 2).mean().item())

            c_s, s_s, s2_s = qe.quantize_codebook_nd(w_down_s, fmt, per_expert=True, wiener_fit=False)
            w_hat_s = qe.dequantize_codebook_nd(c_s, s_s, s2_s, fmt, I, per_expert=True)
            mse_sorted = float(((w_down_s - w_hat_s) ** 2).mean().item())

            c_w, s_w, s2_w = qe.quantize_codebook_nd(w_down_s, fmt, per_expert=True, wiener_fit=True)
            w_hat_w = qe.dequantize_codebook_nd(c_w, s_w, s2_w, fmt, I, per_expert=True)
            mse_sorted_wiener = float(((w_down_s - w_hat_w) ** 2).mean().item())

            if fmt in ("atlas2", "atlas3"):
                self.assertLess(mse_sorted, mse_unsorted * 0.35, f"{fmt}: expected >65% S_640 MSE drop")
            self.assertLessEqual(mse_sorted_wiener, mse_sorted * 1.0001)

    def test_wiener_beta_closed_form_and_zero_flop_pack_folding(self) -> None:
        torch.manual_seed(20261203)
        # Simulated Paper-2 MoE cleaving: dropping weak experts attenuates layer output energy -> beta_l > 1.
        N, H = 64, 256
        y_kept = torch.randn(N, H)
        y_dropped = 0.25 * y_kept + 0.15 * torch.randn(N, H)
        y_ref = y_kept + y_dropped
        beta_l = qe.compute_wiener_beta(y_ref, y_kept)
        mse_raw = float(((y_ref - y_kept) ** 2).mean().item())
        mse_wiener = float(((y_ref - beta_l * y_kept) ** 2).mean().item())
        self.assertGreater(beta_l, 1.10)
        self.assertLess(mse_wiener, mse_raw * 0.65)

        with tempfile.TemporaryDirectory(prefix="qe_wiener_") as td:
            root = Path(td)
            gguf_path = root / "mini.gguf"
            _write_min_qwen4exp_gguf(gguf_path, ple_in_features=32, ple_rows=4)
            beta_json = root / "betas.json"
            beta_json.write_text(json.dumps({"layers": {"0": beta_l}}) + "\n")

            base_dir = root / "base"
            inline_dir = root / "inline"
            _run_quant([
                "--src", str(gguf_path), "--dst", str(base_dir), "--profile", "atlas-42g",
                "--ple-format", "external", "--device", "cpu",
            ])
            _run_quant([
                "--src", str(gguf_path), "--dst", str(inline_dir), "--profile", "atlas-42g",
                "--ple-format", "external", "--wiener-beta-json", str(beta_json), "--device", "cpu",
            ])

            s_base = load_file(str(base_dir / "model-00002-of-00002.safetensors"))["blk.0.ffn_down_exps.weight_scale_2"]
            s_inline = load_file(str(inline_dir / "model-00002-of-00002.safetensors"))["blk.0.ffn_down_exps.weight_scale_2"]
            self.assertTrue(torch.allclose(s_inline, s_base * beta_l, atol=1e-6, rtol=1e-6))

            # Standalone --fold-wiener-only must match inline fold bit-for-bit and refresh manifest sha256.
            _run_quant([
                "--fold-wiener-only", "--dst", str(base_dir), "--wiener-beta-json", str(beta_json),
            ])
            s_folded = load_file(str(base_dir / "model-00002-of-00002.safetensors"))["blk.0.ffn_down_exps.weight_scale_2"]
            self.assertTrue(torch.equal(s_folded, s_inline))
            man = json.loads((base_dir / "atlas_elastic_manifest.json").read_text())
            sh_row = next(s for s in man["shards"] if s["filename"] == "model-00002-of-00002.safetensors")
            sha_after_first = qe.sha256_file(base_dir / "model-00002-of-00002.safetensors")
            self.assertEqual(sh_row["sha256"], sha_after_first)
            self.assertAlmostEqual(float(man["wiener_beta_folded"]["0"]), beta_l, places=6)

            # [B2] Duplicate fold without --force-refold must fail closed and leave shards untouched.
            with self.assertRaises(ValueError):
                qe.fold_wiener_beta_into_pack(base_dir, {0: 1.05})
            with self.assertRaises(ValueError):
                qe.fold_wiener_beta_into_pack(inline_dir, {0: 1.05})
            self.assertEqual(qe.sha256_file(base_dir / "model-00002-of-00002.safetensors"), sha_after_first)
            s_still = load_file(str(base_dir / "model-00002-of-00002.safetensors"))["blk.0.ffn_down_exps.weight_scale_2"]
            self.assertTrue(torch.equal(s_still, s_folded))

            # Explicit --force-refold applies cumulative scaling and stamps the cumulative product.
            beta_2 = 1.05
            beta2_json = root / "betas2.json"
            beta2_json.write_text(json.dumps({"layers": {"0": beta_2}}) + "\n")
            _run_quant([
                "--fold-wiener-only", "--force-refold", "--dst", str(base_dir), "--wiener-beta-json", str(beta2_json),
            ])
            s_refold = load_file(str(base_dir / "model-00002-of-00002.safetensors"))["blk.0.ffn_down_exps.weight_scale_2"]
            self.assertTrue(torch.allclose(s_refold, s_base * (beta_l * beta_2), atol=1e-6, rtol=1e-6))
            man2 = json.loads((base_dir / "atlas_elastic_manifest.json").read_text())
            qcfg2 = json.loads((base_dir / "hf_quant_config.json").read_text())
            self.assertAlmostEqual(float(man2["wiener_beta_folded"]["0"]), beta_l * beta_2, places=6)
            self.assertAlmostEqual(float(qcfg2["atlas_elastic"]["wiener_beta_folded"]["0"]), beta_l * beta_2, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
