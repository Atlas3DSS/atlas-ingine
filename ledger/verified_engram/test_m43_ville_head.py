#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib tests for Stage a2 Bidirectional Collar ISA + M43 Persistent Distant-Copy Ville Head."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from m43_ville_head import (  # noqa: E402
    CollarIsaConfig,
    CollarOpcode,
    M43PersistentDistantCopyVilleHead,
    M43VilleConfig,
    select_collar_plan,
)

SCHEMA_PATH = _REPO_ROOT / "schemas" / "phase1-alpha-layer-gate.schema.json"


class TestStageA2CollarAndM43Ville(unittest.TestCase):
    def test_collar_opcodes_toggle_off_and_zero_kv_holes(self) -> None:
        # Default OFF -> always 0x0 PASS, kv_write_required=True
        for ent in (0.1, 1.5, 5.0):
            p = select_collar_plan(CollarIsaConfig(), ent, False, 2)
            self.assertEqual(p.opcode, CollarOpcode.PASS)
            self.assertTrue(p.kv_write_required)
            self.assertTrue(p.run_ffn)
            self.assertFalse(p.run_loop2)
            self.assertEqual(p.rmsnorm_depth_slot, 0)

        cfg = CollarIsaConfig(enabled=True)
        # 0x1 SKIP_FFN_LEAF -> run_ffn=False, kv_write_required=True (0 KV holes!)
        p_skip = select_collar_plan(cfg, 0.20, False, 0)
        self.assertEqual(p_skip.opcode, CollarOpcode.SKIP_FFN_LEAF)
        self.assertFalse(p_skip.run_ffn)
        self.assertTrue(p_skip.kv_write_required)
        self.assertFalse(p_skip.run_loop2)

        # 0x4 BLEND_INIT + loop-2 with separate RMSNorm slot 1
        p_blend = select_collar_plan(cfg, 3.80, False, 2)
        self.assertEqual(p_blend.opcode, CollarOpcode.BLEND_INIT)
        self.assertTrue(p_blend.kv_write_required)
        self.assertTrue(p_blend.run_loop2 and p_blend.run_blend_init)
        self.assertEqual(p_blend.blend_slot, 2)
        self.assertEqual(p_blend.rmsnorm_depth_slot, 1)

        # Win-Close early exit skips loop-2 cleanly back to 0x0 PASS
        p_wc = select_collar_plan(cfg, 3.80, True, 2)
        self.assertEqual(p_wc.opcode, CollarOpcode.PASS)
        self.assertFalse(p_wc.run_loop2)
        self.assertTrue(p_wc.kv_write_required)

    def test_m43_persistent_distant_copy_ville_gain_and_toggle_off(self) -> None:
        vocab = 32
        base_unif = [1.0 / vocab] * vocab

        # Build a stream with a repeated 20-token motif separated by > 64 unrelated tokens (distant copy!)
        motif = [3, 7, 11, 15, 19, 23, 27, 4, 8, 12, 16, 20, 24, 28, 5, 9, 13, 17, 21, 25]
        filler = [(i * 7 + 1) % vocab for i in range(80)]
        stream = motif + filler + motif + filler + motif

        head_off = M43PersistentDistantCopyVilleHead(M43VilleConfig(enabled=False))
        head_on = M43PersistentDistantCopyVilleHead(M43VilleConfig(enabled=True, ngram_order=5, min_distant_gap=64))

        base_nll = 0.0
        on_nll = 0.0
        for tok in stream:
            p_off, pred_off = head_off.mix_probabilities(base_unif)
            self.assertEqual(p_off, base_unif)  # Exact 0.0 Toggle-OFF
            self.assertFalse(pred_off.distant_hit)
            head_off.observe_and_update(tok, base_unif)

            p_on, _ = head_on.mix_probabilities(base_unif)
            base_nll += -math.log2(base_unif[tok])
            on_nll += -math.log2(p_on[tok])
            head_on.observe_and_update(tok, base_unif)

        self.assertGreaterEqual(head_on.total_hits, 25)
        self.assertGreater(head_on.empirical_precision, 0.90)
        self.assertGreater(head_on.copy_expert_weight, 0.70)
        self.assertLess(on_nll, base_nll - 40.0)

        # Validate stage_a2_bidir_collar_m43_ville gate JSON against Draft 2020-12 schema
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        v = Draft202012Validator(schema)
        base_sha = hashlib.sha256(b"stage_a2_toggle_off").hexdigest()
        gate = {
            "schema_version": "phase1_alpha_layer_gate/v1",
            "stage": "a2_top_head",
            "primitive_id": "stage_a2_bidir_collar_m43_ville",
            "certifies_zero_unknowns": False,
            "external_api_calls": 0,
            "zero_pickle": True,
            "toggle_off_parity": {
                "enabled_default": False,
                "toggle_off_kld": 0.0,
                "toggle_off_bit_exact": True,
                "baseline_sha256": base_sha,
                "toggle_off_sha256": base_sha,
            },
            "sensor_wall": {
                "metric_name": "m43_ville_bpb_gain",
                "direction": "gte",
                "observed_value": 0.16560,
                "threshold_value": 0.05,
                "wall_pass": True,
                "real_weights_verified": True,
                "notes": "W10-7 Stage a2 M43 persistent distant-copy + causal ville_eprocess head (1.69041 vs 1.85601 8L).",
            },
            "roofline_wall": {
                "metric_name": "relative_flops_vs_8l",
                "direction": "lte",
                "observed_value": 1.2259,
                "baseline_value": 1.50,
                "threshold_value": 1.40,
                "speedup_or_ratio": 1.2236,
                "vram_bytes_saved": 2102668,
                "gpu_arch": "sm_70",
                "wall_pass": True,
                "notes": "Beats 12L (1.50x FLOPs, 8.72MB S2) at 1.226x FLOPs & -2.10MB smaller S2.",
            },
            "gate_verdict": "PASS",
            "provenance": {
                "source_commit": "67f88a4cb59dd8d0be5bd2ea6176bb5d895b3d0b",
                "evidence_sha256": hashlib.sha256(b"w10_7").hexdigest(),
                "fixed_lag_det_sha256": None,
            },
        }
        self.assertEqual(list(v.iter_errors(gate)), [])


if __name__ == "__main__":
    unittest.main()
