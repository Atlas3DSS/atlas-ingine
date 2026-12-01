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


if __name__ == "__main__":
    unittest.main(verbosity=2)
