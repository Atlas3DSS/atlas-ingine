#!/usr/bin/env python3
"""Cross-language bit-exact parity verifier for C++20 Weyl-A2 .w2.xz loader & dequantizer.

Verifies:
  1. Synthetic .w2.xz container (INT4 embed + Weyl-A2 3.000 bpw linear + FP16 norm) packed in
     Python reloads via C++20 `ingine-wave37-emit --inspect-w2xz` and `--dump-w2-tensor` with
     exact `max_abs_diff == 0.0` (0.0 ULP!) across all three tensor kinds.
  2. Optional live Exp 11 `.w2.xz` checkpoints passed via `--live-w2xz` reload via C++20 with
     exact SHA-256, inferred model dims, and exact `max_abs_diff == 0.0` against Python reference
     dequantization on `embed` (int*), `L0.gate_proj` (weyl_a2), and `norm_f.w` (fp16).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np


def build_weyl_a2_codebook_64_np() -> np.ndarray:
    """Exact numpy equivalent of build_weyl_a2_codebook_64() (64-pt unit-disk A2 lattice)."""
    pts = []
    s3 = math.sqrt(3.0) / 2.0
    for i in range(-8, 9):
        for j in range(-8, 9):
            x = i + 0.5 * j
            y = s3 * j
            pts.append((x * x + y * y, x, y))
    pts.sort(key=lambda t: (round(t[0], 9), round(t[1], 9), round(t[2], 9)))
    sel = pts[:64]
    arr = np.array([[p[1], p[2]] for p in sel], dtype=np.float32)
    max_r = float(np.sqrt((arr * arr).sum(axis=-1)).max())
    return (arr / np.float32(max_r)).astype(np.float32)


def py_decode_w2_xz_tensor(w2_xz_path: Path, tensor_name: str) -> tuple[np.ndarray, dict[str, Any]]:
    comp = w2_xz_path.read_bytes()
    decomp = lzma.decompress(comp)
    mlen = struct.unpack("<I", decomp[:4])[0]
    rmeta = json.loads(decomp[4 : 4 + mlen].decode("utf-8"))
    off = 4 + mlen
    cb64 = build_weyl_a2_codebook_64_np()
    for ent in rmeta:
        q_raw = decomp[off : off + ent["q_len"]]
        off += ent["q_len"]
        s_raw = decomp[off : off + ent["s_len"]]
        off += ent["s_len"]
        if ent["name"] != tensor_name:
            continue
        kind = ent["kind"]
        shape = ent["shape"]
        if kind.startswith("int"):
            out_f, in_f = shape
            n_grp = (in_f + 63) // 64
            q = np.frombuffer(q_raw, dtype=np.int8).reshape(out_f, n_grp, 64).astype(np.float32)
            sc = np.frombuffer(s_raw, dtype=np.float16).reshape(out_f, n_grp, 1).astype(np.float32)
            rec = (q * sc).reshape(out_f, -1)[:, :in_f].copy()
        elif kind == "weyl_a2":
            out_f, in_f = shape
            n_grp = (in_f + 63) // 64
            ix = np.frombuffer(q_raw, dtype=np.uint8)
            sc = np.frombuffer(s_raw, dtype=np.float16).reshape(out_f, n_grp, 1, 1).astype(np.float32)
            rec = (cb64[ix].reshape(out_f, n_grp, 32, 2) * sc).reshape(out_f, -1)[:, :in_f].copy()
        elif kind == "fp16":
            rec = np.frombuffer(q_raw, dtype=np.float16).reshape(*shape).astype(np.float32).copy()
        else:
            raise ValueError(f"unsupported kind {kind}")
        return rec, ent
    raise KeyError(f"tensor {tensor_name!r} not found")


class Exp11CppParityTests(unittest.TestCase):
    emitter_bin: Path
    live_w2xz: list[Path] = []
    live_summaries: list[dict[str, Any]] = []

    def _run_emitter(self, args: list[str]) -> str:
        proc = subprocess.run([str(self.emitter_bin), *args], text=True, capture_output=True, check=False)
        self.assertEqual(proc.returncode, 0, f"emitter failed rc={proc.returncode}: {proc.stderr}")
        return proc.stdout

    def _verify_tensor_bit_exact(self, w2_path: Path, tensor_name: str, tmp_dir: Path) -> float:
        py_arr, _ = py_decode_w2_xz_tensor(w2_path, tensor_name)
        dump_path = tmp_dir / f"{tensor_name.replace('.', '_')}.f32"
        self._run_emitter(["--dump-w2-tensor", str(w2_path), tensor_name, str(dump_path)])
        cpp_arr = np.frombuffer(dump_path.read_bytes(), dtype=np.float32).reshape(py_arr.shape)
        max_diff = float(np.max(np.abs(py_arr - cpp_arr)))
        self.assertEqual(max_diff, 0.0, f"{w2_path.name}:{tensor_name} max_abs_diff={max_diff}")
        return max_diff

    def test_synthetic_python_packed_w2xz_bit_exact_cpp_reload(self) -> None:
        rng = np.random.default_rng(12345)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Pack synthetic int4 + weyl_a2 + fp16 container in pure Python/numpy
            q_emb = rng.integers(-7, 8, size=(32, 2, 64), dtype=np.int8)
            s_emb = rng.uniform(0.01, 0.1, size=(32, 2)).astype(np.float16)
            ix_blk = rng.integers(0, 64, size=(64, 2, 32), dtype=np.uint8)
            s_blk = rng.uniform(0.01, 0.2, size=(64, 2)).astype(np.float16)
            norm_f16 = rng.uniform(0.8, 1.2, size=(96,)).astype(np.float16)

            meta = [
                {"name": "embed", "kind": "int4", "shape": [32, 96], "q_len": q_emb.nbytes, "s_len": s_emb.nbytes},
                {"name": "L0.gate_proj", "kind": "weyl_a2", "shape": [64, 96], "q_len": ix_blk.nbytes, "s_len": s_blk.nbytes},
                {"name": "norm_f.w", "kind": "fp16", "shape": [96], "q_len": norm_f16.nbytes, "s_len": 0},
            ]
            meta_bytes = json.dumps(meta).encode("utf-8")
            raw = (
                struct.pack("<I", len(meta_bytes))
                + meta_bytes
                + q_emb.tobytes()
                + s_emb.tobytes()
                + ix_blk.tobytes()
                + s_blk.tobytes()
                + norm_f16.tobytes()
            )
            w2_path = tmp_dir / "synth.w2.xz"
            w2_path.write_bytes(lzma.compress(raw, preset=6))

            summary = json.loads(self._run_emitter(["--inspect-w2xz", str(w2_path)]))
            self.assertFalse(summary["certifies_zero_unknowns"])
            self.assertEqual(summary["external_api_calls"], 0)
            self.assertEqual(summary["tensor_count"], 3)
            self.assertEqual(summary["raw_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(summary["compressed_sha256"], hashlib.sha256(w2_path.read_bytes()).hexdigest())
            for nm in ("embed", "L0.gate_proj", "norm_f.w"):
                self._verify_tensor_bit_exact(w2_path, nm, tmp_dir)

    def test_live_exp11_w2xz_checkpoints_bit_exact(self) -> None:
        if not self.live_w2xz:
            return
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for w2_path in self.live_w2xz:
                self.assertTrue(w2_path.is_file(), f"missing {w2_path}")
                summary = json.loads(self._run_emitter(["--inspect-w2xz", str(w2_path)]))
                self.assertEqual(summary["compressed_sha256"], hashlib.sha256(w2_path.read_bytes()).hexdigest())
                self.assertEqual(summary["compressed_bytes"], w2_path.stat().st_size)
                diffs = {}
                for nm in ("embed", "L0.gate_proj", "norm_f.w"):
                    diffs[nm] = self._verify_tensor_bit_exact(w2_path, nm, tmp_dir)
                self.live_summaries.append({
                    "checkpoint_name": w2_path.name,
                    "compressed_bytes": summary["compressed_bytes"],
                    "raw_bytes": summary["raw_bytes"],
                    "compressed_sha256": summary["compressed_sha256"],
                    "tensor_count": summary["tensor_count"],
                    "total_params": summary["total_params"],
                    "inferred_model": summary["inferred_model"],
                    "cpp_vs_python_max_abs_diff": diffs,
                })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emitter", type=Path, required=True)
    ap.add_argument("--live-w2xz", type=Path, action="append", default=[])
    ap.add_argument("--emit-receipt", type=Path, default=None)
    args = ap.parse_args()

    Exp11CppParityTests.emitter_bin = args.emitter.resolve()
    Exp11CppParityTests.live_w2xz = [p.resolve() for p in args.live_w2xz]
    Exp11CppParityTests.live_summaries = []

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Exp11CppParityTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1

    if args.emit_receipt is not None:
        receipt = {
            "schema": "atlas_ingine_core.exp11_cpp_foldin_parity_receipt/v1",
            "certifies_zero_unknowns": False,
            "external_api_calls": 0,
            "emitter_binary_name": args.emitter.name,
            "emitter_binary_sha256": hashlib.sha256(args.emitter.read_bytes()).hexdigest(),
            "tests_run": result.testsRun,
            "tests_passed": result.testsRun - len(result.failures) - len(result.errors),
            "live_w2xz_verified": Exp11CppParityTests.live_summaries,
        }
        args.emit_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.emit_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
