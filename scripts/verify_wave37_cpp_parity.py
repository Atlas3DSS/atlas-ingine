#!/usr/bin/env python3
"""Cross-language parity & Draft 2020-12 schema verifier for C++20 ingine-wave37-emit.

Checks:
  1. C++20 --golden-bundle payloads validate with 0 errors against locked Draft 2020-12
     schemas (schemas/flat-proj-gate.schema.json & schemas/sheet-deck.schema.json) under
     strict allow_nan=False parsing and UX lockstep invariants.
  2. C++20 --flat-proj-stdin matches Python frm-tools@6bf53b1 bit-for-bit across sparse,
     dense auto-bypass, mirror-twin hinge, unseeded Cube Q3 symmetry wall, C5 4D orthogonal
     lift (with rel_l2), pentagram 2D crossing rejection, and ker(Pi) collapsed vertices.
  3. C++20 --inspect-kkvz verifies synthesized 4-dial + tampered .kkvz cartridges (and live
     .kkvz voice file when passed via --live-kkvz) with lossless rank=0 -> null normalization
     and sha256_verified=false -> TIER_3_WALL_TOUCH enforcement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "schemas"
FLAT_PROJ_SCHEMA_PATH = SCHEMAS_DIR / "flat-proj-gate.schema.json"
SHEET_DECK_SCHEMA_PATH = SCHEMAS_DIR / "sheet-deck.schema.json"


def _resolve_frm_tools_root() -> Path:
    env_p = os.environ.get("FRM_TOOLS_ROOT")
    if env_p:
        return Path(env_p)
    for base in (REPO_ROOT.parent, REPO_ROOT.parent.parent, REPO_ROOT.parent.parent.parent):
        cand = base / "frm-tools"
        if (cand / "frm_tools" / "functionals" / "flat_projection_gate.py").is_file():
            return cand
    return REPO_ROOT.parent / "frm-tools"


def _strict_loads(text: str) -> Any:
    def _reject_const(c: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {c}")

    return json.loads(text, parse_constant=_reject_const)


def _assert_ux_lockstep_flat(payload: dict[str, Any]) -> None:
    assert payload["core_vertices_count"] <= payload["n_vertices"], "core_vertices_count > n_vertices"
    is_wall = payload["m39_trigger"] == "GLOBAL_VETO" or payload["belnap"] == "11"
    stmt = payload["wall_touch_statement"]
    if is_wall:
        assert isinstance(stmt, str) and len(stmt.strip()) > 0, "wall_touch_statement empty/whitespace"
    else:
        assert stmt is None, "wall_touch_statement must be null outside wall"


def _make_kkvz_bytes(bits_dial: str, rank: int, mode: str, raw_payload: bytes, corrupt_sha: bool = False) -> bytes:
    sha = hashlib.sha256(raw_payload).hexdigest()
    if corrupt_sha:
        sha = ("b" if sha[0] == "a" else "a") + sha[1:]
    hdr = json.dumps(
        {
            "format": "kkvz",
            "version": 1,
            "bits_dial": bits_dial,
            "mode": mode,
            "rank": rank,
            "shape": [510, 1, 256],
            "payload_sha256": sha,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return b"KKVZ0001" + struct.pack("<I", len(hdr)) + hdr + raw_payload


class Wave37CppParityTests(unittest.TestCase):
    emitter_bin: Path
    live_kkvz: Path | None = None
    v_flat: Draft202012Validator
    v_deck: Draft202012Validator

    @classmethod
    def setUpClass(cls) -> None:
        cls.v_flat = Draft202012Validator(json.loads(FLAT_PROJ_SCHEMA_PATH.read_text(encoding="utf-8")))
        cls.v_deck = Draft202012Validator(json.loads(SHEET_DECK_SCHEMA_PATH.read_text(encoding="utf-8")))
        frm_root = _resolve_frm_tools_root()
        if str(frm_root) not in sys.path:
            sys.path.insert(0, str(frm_root))
        if str(REPO_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "scripts"))

    def _run_emitter(self, args: list[str], stdin_obj: dict[str, Any] | None = None) -> str:
        proc = subprocess.run(
            [str(self.emitter_bin), *args],
            input=None if stdin_obj is None else json.dumps(stdin_obj),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"emitter failed rc={proc.returncode}: {proc.stderr}")
        return proc.stdout

    def test_golden_bundle_validates_against_locked_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self._run_emitter(["--golden-bundle", str(out_dir)])
            files = sorted(out_dir.glob("*.json"))
            self.assertEqual(len(files), 7, f"expected 7 golden artifacts, got {[f.name for f in files]}")
            for f in files:
                obj = _strict_loads(f.read_text(encoding="utf-8"))
                if f.name.startswith("flat_proj_"):
                    self.assertEqual(list(self.v_flat.iter_errors(obj)), [], f"{f.name} schema err")
                    _assert_ux_lockstep_flat(obj)
                elif f.name.startswith("sheet_deck_"):
                    self.assertEqual(list(self.v_deck.iter_errors(obj)), [], f"{f.name} schema err")
                else:
                    self.fail(f"unexpected golden file {f.name}")
            kkvz_norm = _strict_loads((out_dir / "sheet_deck_kkvz_lossless_rank0_norm.json").read_text(encoding="utf-8"))
            self.assertIsNone(kkvz_norm["rank"])

    def test_exact_parity_against_python_frm_tools(self) -> None:
        from frm_tools.functionals import flat_projection_gate as fpg
        import validate_wave37_schemas as vws

        c5_edges = [[i, (i + 1) % 5] for i in range(5)]
        c5_4d = [
            [
                math.cos(2.0 * math.pi * i / 5.0),
                math.sin(2.0 * math.pi * i / 5.0),
                math.cos(4.0 * math.pi * i / 5.0),
                math.sin(4.0 * math.pi * i / 5.0),
            ]
            for i in range(5)
        ]
        star_edges = [[i, (i + 2) % 5] for i in range(5)]
        pentagon_2d = [[math.cos(2.0 * math.pi * i / 5.0), math.sin(2.0 * math.pi * i / 5.0)] for i in range(5)]
        collapsed_4d = [c5_4d[0], c5_4d[0], c5_4d[2], c5_4d[3], c5_4d[4]]

        cases: list[tuple[str, dict[str, Any]]] = [
            (
                "sparse_prune_and_pass_rt",
                {
                    "edges": [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 5]],
                    "n_vertices": 6,
                    "seeds": [0, 1],
                    "rounds": 3,
                    "gate_overhead_ms": 1.19,
                    "roundtrip": {
                        "edges_flat": c5_edges,
                        "coords_projected": c5_4d,
                        "edges_reconstructed": c5_edges,
                        "coords_flat": c5_4d,
                        "coords_reconstructed": c5_4d,
                    },
                },
            ),
            (
                "dense_auto_bypass_full_graph",
                {
                    "edges": [[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]],
                    "n_vertices": 4,
                    "seeds": [0, 1, 2],
                    "rounds": 2,
                    "gate_overhead_ms": 0.12,
                },
            ),
            (
                "mirror_twin_hinge",
                {
                    "edges": [[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]],
                    "n_vertices": 4,
                    "seeds": [0, 1],
                    "rounds": 2,
                    "gate_overhead_ms": 0.31,
                },
            ),
            (
                "pentagram_2d_crossing_reject",
                {
                    "edges": star_edges,
                    "n_vertices": 5,
                    "seeds": [0, 1],
                    "rounds": 2,
                    "gate_overhead_ms": 0.42,
                    "roundtrip": {
                        "edges_flat": star_edges,
                        "coords_projected": pentagon_2d,
                        "edges_reconstructed": c5_edges,
                        "reject_planar_crossings": True,
                    },
                },
            ),
            (
                "ker_pi_vertex_collapse_reject",
                {
                    "edges": c5_edges,
                    "n_vertices": 5,
                    "seeds": [0, 1],
                    "rounds": 2,
                    "gate_overhead_ms": 0.55,
                    "roundtrip": {
                        "edges_flat": c5_edges,
                        "coords_projected": collapsed_4d,
                        "edges_reconstructed": c5_edges,
                    },
                },
            ),
            (
                "q3_unseeded_m39_global_veto",
                {
                    "edges": [
                        [0, 1], [1, 2], [2, 3], [3, 0],
                        [4, 5], [5, 6], [6, 7], [7, 4],
                        [0, 4], [1, 5], [2, 6], [3, 7],
                    ],
                    "n_vertices": 8,
                    "seeds": None,
                    "rounds": 2,
                    "gate_overhead_ms": 0.25,
                    "wall_touch_statement": "Unseeded Q3 symmetry wall.",
                },
            ),
        ]

        for name, req in cases:
            cpp_obj = _strict_loads(self._run_emitter(["--flat-proj-stdin"], stdin_obj=req))
            self.assertEqual(list(self.v_flat.iter_errors(cpp_obj)), [], f"{name} schema err")
            _assert_ux_lockstep_flat(cpp_obj)

            py_gate = fpg.precompute_graph_gate(
                req["edges"],
                seeds=req.get("seeds"),
                rounds=req.get("rounds", 2),
                n_vertices=req.get("n_vertices"),
            )
            py_rt = None
            if req.get("roundtrip") is not None:
                rt = req["roundtrip"]
                py_rt = fpg.verify_projection_roundtrip(
                    rt["edges_flat"],
                    rt["coords_projected"],
                    edges_reconstructed=rt.get("edges_reconstructed"),
                    coords_flat=rt.get("coords_flat"),
                    coords_reconstructed=rt.get("coords_reconstructed"),
                    reject_planar_crossings=rt.get("reject_planar_crossings", False),
                )
            py_obj = vws.build_flat_proj_payload_from_frm(
                py_gate,
                gate_overhead_ms=req.get("gate_overhead_ms"),
                roundtrip=py_rt,
                wall_touch_statement=req.get("wall_touch_statement"),
            )
            self.assertEqual(cpp_obj, py_obj, f"C++ vs Python mismatch on {name}")

    def test_kkvz_inspector_all_dials_and_tamper(self) -> None:
        raw = b"synthetic-kkvz-payload-bytes-for-sha256-check"
        cases = [
            ("00_pocket", "00", 2, "int8", False, 2, True, "TIER_1_LOSSY_MEASURED"),
            ("01_balanced", "01", 4, "int8", False, 4, True, "TIER_1_LOSSY_MEASURED"),
            ("10_studio", "10", 8, "fp16", False, 8, True, "TIER_1_LOSSY_MEASURED"),
            ("11_lossless", "11", 0, "lossless_fp32", False, None, True, "TIER_0_PRUNED"),
            ("tampered", "01", 4, "int8", True, 4, False, "TIER_3_WALL_TOUCH"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, bits, rank, mode, corrupt, exp_rank, exp_ok, exp_badge in cases:
                p = Path(tmp) / f"{name}.kkvz"
                p.write_bytes(_make_kkvz_bytes(bits, rank, mode, raw, corrupt_sha=corrupt))
                obj = _strict_loads(self._run_emitter(["--inspect-kkvz", str(p)]))
                self.assertEqual(list(self.v_deck.iter_errors(obj)), [], f"{name} schema err")
                self.assertEqual(obj["rank"], exp_rank, name)
                self.assertEqual(obj["sha256_verified"], exp_ok, name)
                self.assertEqual(obj["tier_honesty_badge"], exp_badge, name)
                self.assertEqual(obj["payload_sha256"], hashlib.sha256(raw).hexdigest(), name)

        if self.live_kkvz is not None and self.live_kkvz.is_file():
            live_obj = _strict_loads(self._run_emitter(["--inspect-kkvz", str(self.live_kkvz)]))
            self.assertEqual(list(self.v_deck.iter_errors(live_obj)), [], "live kkvz schema err")
            self.assertTrue(live_obj["sha256_verified"], "live kkvz sha256 mismatch")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emitter", type=Path, required=True, help="Path to built ingine-wave37-emit binary")
    ap.add_argument("--live-kkvz", type=Path, default=None, help="Optional live .kkvz cartridge to inspect")
    ap.add_argument("--emit-receipt", type=Path, default=None, help="Optional JSON receipt output path")
    args = ap.parse_args()

    Wave37CppParityTests.emitter_bin = args.emitter.resolve()
    Wave37CppParityTests.live_kkvz = args.live_kkvz.resolve() if args.live_kkvz else None

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Wave37CppParityTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1

    if args.emit_receipt is not None:
        receipt = {
            "schema": "atlas_ingine_core.wave37_cpp_emitter_parity_receipt/v1",
            "certifies_zero_unknowns": False,
            "external_api_calls": 0,
            "emitter_binary_name": args.emitter.name,
            "emitter_binary_sha256": hashlib.sha256(args.emitter.read_bytes()).hexdigest(),
            "schemas": {
                "flat_proj_gate/v1": hashlib.sha256(FLAT_PROJ_SCHEMA_PATH.read_bytes()).hexdigest(),
                "sheet_deck/v1": hashlib.sha256(SHEET_DECK_SCHEMA_PATH.read_bytes()).hexdigest(),
            },
            "tests_run": result.testsRun,
            "tests_passed": result.testsRun - len(result.failures) - len(result.errors),
            "live_kkvz_checked": bool(args.live_kkvz and args.live_kkvz.is_file()),
        }
        args.emit_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.emit_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
