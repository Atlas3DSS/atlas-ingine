#!/usr/bin/env python3
"""Unit tests for tools/muse_glimmer_preflight.py (zero network, synthetic GGUF + HF fixtures)."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import jsonschema
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.muse_glimmer_preflight import run_preflight

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "muse-glimmer-telemetry.schema.json"


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(path: Path, arch: str, q4k_heavy_tail: bool) -> None:
    rng = np.random.default_rng(42)
    n_blocks = 256
    # Build Q4_K blocks (144 bytes each)
    blocks = np.zeros((n_blocks, 144), dtype=np.uint8)
    if q4k_heavy_tail:
        # QAD-like heavy tail scales (high kurtosis > 30)
        d = np.full(n_blocks, 0.01, dtype=np.float32)
        d[0] = 2.5
        d[1] = 1.8
    else:
        # Uniform / PTQ-like moderate scales
        d = rng.uniform(0.02, 0.05, size=n_blocks).astype(np.float32)
    blocks[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    blocks[:, 4:16] = 16  # constant 6-bit scales

    kvs = [
        ("general.architecture", 8, _pack_gguf_str(arch)),
        ("muse-glimmer.block_count", 4, struct.pack("<I", 52)),
        ("muse-glimmer.attention.head_count_kv", 4, struct.pack("<I", 2)),
        ("muse-glimmer.attention.key_length", 4, struct.pack("<I", 128)),
        ("muse-glimmer.attention.sliding_window", 4, struct.pack("<I", 2048)),
    ]
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 1, len(kvs))
    for k, vt, raw in kvs:
        buf += _pack_gguf_str(k) + struct.pack("<I", vt) + raw
    buf += _pack_gguf_str("blk.0.attn_q.weight")
    buf += struct.pack("<IQQIQ", 2, 256, n_blocks, 12, 0)  # Q4_K [256, n_blocks]
    rem = len(buf) % 32
    if rem:
        buf += b"\x00" * (32 - rem)
    buf += blocks.tobytes()
    path.write_bytes(buf)


def _write_synthetic_mmproj(path: Path) -> None:
    mat = np.zeros((32, 32), dtype=np.float32)
    mat[0, 0] = 10.0
    mat[1, 1] = 1.0
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 1, 1)
    buf += _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("clip")
    buf += _pack_gguf_str("mm.2.weight")
    buf += struct.pack("<IQQIQ", 2, 32, 32, 0, 0)  # F32
    rem = len(buf) % 32
    if rem:
        buf += b"\x00" * (32 - rem)
    buf += mat.tobytes()
    path.write_bytes(buf)


def _write_synthetic_hf_fractional_q4(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "num_hidden_layers": 52,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "layer_types": ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(52)],
        },
    }), encoding="utf-8")
    (d / "packed_quant_config.json").write_text(json.dumps({"format": "fractional_q4"}), encoding="utf-8")
    scales = np.full(1024, 0.01, dtype=np.float16)
    scales[0] = np.float16(3.0)
    raw = scales.tobytes()
    hdr = json.dumps({
        "model.language_model.layers.0.self_attn.q_proj.weight_scale": {
            "dtype": "F16",
            "shape": [1024],
            "data_offsets": [0, len(raw)],
        }
    }).encode("utf-8")
    (d / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw)


class TestMuseGlimmerPreflight(unittest.TestCase):
    def _validate(self, payload: dict) -> None:
        self.assertIs(payload["certifies_zero_unknowns"], False)
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(payload)

    def test_qad_vs_ptq_gguf_and_mmproj(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            qad_p = root / "qad.gguf"
            ptq_p = root / "ptq.gguf"
            mm_p = root / "mmproj.gguf"
            _write_synthetic_gguf(qad_p, "muse-glimmer", q4k_heavy_tail=True)
            _write_synthetic_gguf(ptq_p, "muse-glimmer", q4k_heavy_tail=False)
            _write_synthetic_mmproj(mm_p)

            out_qad = run_preflight(qad_p, mmproj_path=mm_p, compute_mm2_erank=True, eval_ctx=8192)
            self._validate(out_qad)
            self.assertEqual(out_qad["preflight_quant"]["regime"], "qad")
            self.assertGreater(out_qad["preflight_quant"]["median_eff_kurtosis"], 30.0)
            self.assertTrue(out_qad["vision_mmproj"]["loaded"])
            self.assertLess(out_qad["vision_mmproj"]["mm2_erank"], 0.2)
            self.assertGreater(out_qad["hybrid_kv"]["kv_mem_saved_pct"], 25.0)

            out_ptq = run_preflight(ptq_p, kv_policy="local_q4_global_bf16", eval_ctx=8192)
            self._validate(out_ptq)
            self.assertEqual(out_ptq["preflight_quant"]["regime"], "ptq")
            self.assertEqual(out_ptq["hybrid_kv"]["local_quant"], "q4_1")
            self.assertEqual(out_ptq["hybrid_kv"]["global_quant"], "bf16")

    def test_hf_fractional_q4_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "int4"
            _write_synthetic_hf_fractional_q4(d)
            out = run_preflight(d, kv_policy="global_q4_local_bf16", eval_ctx=16384)
            self._validate(out)
            self.assertEqual(out["preflight_quant"]["format"], "fractional_q4")
            self.assertEqual(out["preflight_quant"]["regime"], "qad")
            self.assertGreater(out["preflight_quant"]["median_eff_kurtosis"], 50.0)
            self.assertEqual(out["hybrid_kv"]["global_layers"], 13)

    def test_ingpack1_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "ingpack_int4"
            _write_synthetic_hf_fractional_q4(d)
            (d / "model-00001-of-00001.safetensors").unlink()
            (d / "model.ingpack").write_bytes(b"INGPACK1" + b"\x00" * 1024)
            out = run_preflight(d, kv_policy="global_q4_local_bf16", eval_ctx=8192)
            self._validate(out)
            self.assertEqual(out["preflight_quant"]["format"], "ingpack1")
            self.assertEqual(out["preflight_quant"]["regime"], "qad")
            self.assertEqual(out["preflight_quant"]["quant_mix"].get("INGPACK1"), 1)


if __name__ == "__main__":
    unittest.main()
