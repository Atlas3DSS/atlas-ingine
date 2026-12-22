#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib tests for Phase 1 Alpha Stage a3 Python contracts (A3.1, A3.3, A3.4)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from m43_ville_head import CollarOpcode  # noqa: E402
from telescoping_spec_collar import (  # noqa: E402
    KVarNKvPolicy,
    TelescopingSeedSpreaderSpecCollar,
    TelescopingSpecCollarConfig,
    ZeroSumMiddleCollarConfig,
    select_zerosum_middle_collar_plan,
    validate_kvarn_kv_policy,
)

SCHEMA_PATH = _REPO_ROOT / "schemas" / "phase1-alpha-layer-gate.schema.json"


class TestStageA3Contracts(unittest.TestCase):
    def test_a3_1_duoattention_ban_on_3to1_hybrid(self) -> None:
        with self.assertRaises(ValueError):
            validate_kvarn_kv_policy(
                KVarNKvPolicy(enabled=True, is_3to1_hybrid_arch=True, duoattention_head_pruning=True)
            )
        # Valid KVarN on 3:1 hybrid passes cleanly
        validate_kvarn_kv_policy(
            KVarNKvPolicy(enabled=True, is_3to1_hybrid_arch=True, duoattention_head_pruning=False)
        )

    def test_a3_3_middle_layer_skip_lock_and_zero_kv_holes(self) -> None:
        cfg_on = ZeroSumMiddleCollarConfig(enabled=True)
        for forbidden in (0, 1, 6, 7):
            p = select_zerosum_middle_collar_plan(cfg_on, forbidden, 0.99, 0.2, False, 0)
            self.assertEqual(p.opcode, CollarOpcode.PASS)
            self.assertTrue(p.run_ffn and p.kv_write_required)
        for mid in (2, 3, 4, 5):
            p = select_zerosum_middle_collar_plan(cfg_on, mid, 0.85, 0.2, False, 0)
            self.assertEqual(p.opcode, CollarOpcode.SKIP_FFN_LEAF)
            self.assertFalse(p.run_ffn)
            self.assertTrue(p.kv_write_required)

    def test_a3_4_telescoping_spec_collar_lossless_and_hybrid_clamp(self) -> None:
        hist = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1, 2, 3, 10, 20, 30, 40]
        off = TelescopingSeedSpreaderSpecCollar(TelescopingSpecCollarConfig(enabled=False))
        self.assertEqual(off.propose(hist).draft_tokens, ())

        hyb = TelescopingSeedSpreaderSpecCollar(
            TelescopingSpecCollarConfig(enabled=True, is_3to1_hybrid_arch=True)
        )
        prop = hyb.propose(hist)
        self.assertEqual(prop.rung_k, 5)  # W3.5-B calibrated {5, 8, 12} hybrid ladder!
        self.assertEqual(prop.draft_tokens, (50, 60, 70, 80, 90))

        v_ok = hyb.verify_and_advance(prop, [50, 60, 70, 80, 90, 100])
        self.assertEqual(v_ok.committed_tokens, (50, 60, 70, 80, 90, 100))
        self.assertEqual(v_ok.accepted_count, 5)
        self.assertEqual(hyb.propose(hist).rung_k, 8)

        v_miss = hyb.verify_and_advance(prop, [50, 777, 70, 80, 90, 100])
        self.assertEqual(v_miss.committed_tokens, (50, 777))
        self.assertEqual(v_miss.accepted_count, 1)

        # Validate all 4 new Stage a3 primitive IDs in Draft 2020-12 schema
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        v = Draft202012Validator(schema)
        sha = hashlib.sha256(b"a3_toggle_off").hexdigest()
        for prim, stg in [
            ("a3_kvarn_3bit_kv", "a0_bottom_prefill"),
            ("a3_wht64_8gon_ptq", "a0_bottom_prefill"),
            ("a3_zerosum_middle_collar", "a1_middle_loop"),
            ("a3_telescoping_spec_collar", "a2_top_head"),
        ]:
            doc = {
                "schema_version": "phase1_alpha_layer_gate/v1",
                "stage": stg,
                "primitive_id": prim,
                "certifies_zero_unknowns": False,
                "external_api_calls": 0,
                "zero_pickle": True,
                "toggle_off_parity": {
                    "enabled_default": False,
                    "toggle_off_kld": 0.0,
                    "toggle_off_bit_exact": True,
                    "baseline_sha256": sha,
                    "toggle_off_sha256": sha,
                },
                "sensor_wall": {
                    "metric_name": "parity_check",
                    "direction": "lte",
                    "observed_value": 0.0,
                    "threshold_value": 0.05,
                    "wall_pass": True,
                    "real_weights_verified": True,
                    "notes": "Wave-3 9-GPU survivor verified.",
                },
                "roofline_wall": {
                    "metric_name": "ratio",
                    "direction": "gte",
                    "observed_value": 1.5,
                    "baseline_value": 1.0,
                    "threshold_value": 1.0,
                    "speedup_or_ratio": 1.5,
                    "vram_bytes_saved": 1024,
                    "gpu_arch": "sm_120",
                    "wall_pass": True,
                    "notes": "Wave-3 9-GPU survivor verified.",
                },
                "gate_verdict": "PASS",
                "provenance": {
                    "source_commit": "a512d71cba6e038ec58f7556467e899e464a17d6",
                    "evidence_sha256": sha,
                    "fixed_lag_det_sha256": None,
                },
            }
            self.assertEqual(list(v.iter_errors(doc)), [], f"schema failed for {prim}")


if __name__ == "__main__":
    unittest.main()
