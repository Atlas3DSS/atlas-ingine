#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib tests for Phase 1 Alpha Stage a0 (A0.3):
  - 6x8x8 (1,536 B) Cube-Map Drop-Tank wire layout & projection parity
  - Exact O(1) jettison & Toggle-OFF 0.000000 KLD invariance
  - Real async FixedLagAsyncRefuelWorker deterministic fixed_lag_det_sha256 under jitter
  - Win-Close Dual-Collar fail-close & clamp guards
  - SQLite CAS EngramStore -> Cube-Map Drop-Tank bridge
  - phase1_alpha_layer_gate/v1 Draft 2020-12 positive & negative fail-closed validation
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from jsonschema import Draft202012Validator

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from cubemap_droptank import (  # noqa: E402
    CUBEMAP_PAYLOAD_BYTES,
    CUBEMAP_TEXELS,
    CubeMapDropTank6x8x8,
    FixedLagAsyncRefuelWorker,
    WinCloseDualCollarConfig,
    build_cubemap_from_vl_observations,
    compute_kld_from_logits,
    export_cubemap_from_engram_sqlite,
    project_vl_ngram_to_cubemap,
)
from engram_store import EngramStore  # noqa: E402

SCHEMA_PATH = _REPO_ROOT / "schemas" / "phase1-alpha-layer-gate.schema.json"


class TestCubeMapDropTankAndGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        cls.validator = Draft202012Validator(schema)

    def test_exact_1536b_layout_toggle_off_and_o1_jettison(self) -> None:
        tank = CubeMapDropTank6x8x8()
        self.assertEqual(tank.payload_bytes_size(), 1536)
        self.assertEqual(len(tank.serialize_payload_bytes()), CUBEMAP_PAYLOAD_BYTES)
        self.assertFalse(tank.is_attached)

        obs = [
            ([101, 202, 303], 0.90, 0.95),
            ([404, 505], 0.02, 0.99),   # below fail_close_min_delta -> rejected
            ([606, 707], 1.25, 0.40),   # below win_close_conf_thresh -> rejected
            ([808, 909], 5.50, 0.99),   # clamped to max_abs_logit_delta=2.0
        ]
        texels, confs = build_cubemap_from_vl_observations(obs)
        tank.install_tank(texels, confs, epoch=1)
        self.assertTrue(tank.is_attached)
        self.assertEqual(len(tank.serialize_payload_bytes()), 1536)

        base_logits = [0.25, -0.5, 1.0, 0.0, -1.25]

        # 1. Toggle-OFF (default collar.enabled=False) -> bit-exact 0.000000 KLD
        logits_off = list(base_logits)
        out_off = tank.apply_logit_bias(logits_off, 2, [101, 202, 303], WinCloseDualCollarConfig())
        self.assertFalse(out_off.hit)
        self.assertEqual(logits_off, base_logits)
        self.assertEqual(compute_kld_from_logits(base_logits, logits_off), 0.0)

        # 2. Active Win-Close dual collar: high-conf hit fires, weak/noisy hits fail-closed, outlier clamped
        collar_on = WinCloseDualCollarConfig(enabled=True)
        r_good = tank.lookup([101, 202, 303], collar_on)
        self.assertTrue(r_good.hit and r_good.win_close_fired and not r_good.fail_close_rejected)
        self.assertAlmostEqual(r_good.logit_delta, 0.90, places=5)

        r_tiny = tank.lookup([404, 505], collar_on)
        self.assertTrue(r_tiny.hit and r_tiny.fail_close_rejected and not r_tiny.win_close_fired)
        self.assertEqual(r_tiny.logit_delta, 0.0)

        r_lowconf = tank.lookup([606, 707], collar_on)
        self.assertTrue(r_lowconf.hit and r_lowconf.fail_close_rejected and not r_lowconf.win_close_fired)

        r_clamp = tank.lookup([808, 909], collar_on)
        self.assertTrue(r_clamp.win_close_fired)
        self.assertAlmostEqual(r_clamp.logit_delta, 2.0, places=5)

        # 3. Exact O(1) jettison -> 0.000000 KLD even with collar_on=True
        tank.jettison()
        self.assertFalse(tank.is_attached)
        self.assertEqual(tank.nonzero_texels, 0)
        logits_jet = list(base_logits)
        r_jet = tank.apply_logit_bias(logits_jet, 2, [101, 202, 303], collar_on)
        self.assertFalse(r_jet.hit)
        self.assertEqual(logits_jet, base_logits)
        self.assertEqual(compute_kld_from_logits(base_logits, logits_jet), 0.0)

    def test_async_fixed_lag_refuel_determinism_under_jitter(self) -> None:
        chunks = [
            [([10 + c, 20 + c, 30], 0.6 + 0.05 * c, 0.92), ([99, c], 0.4, 0.85)]
            for c in range(6)
        ]

        def run_once(delay_fn) -> tuple[str, list[str], float]:
            worker = FixedLagAsyncRefuelWorker(lag_chunks=1, extra_delay_fn=delay_fn)
            tank = CubeMapDropTank6x8x8()
            installed_shas: list[str] = []
            try:
                for c, obs in enumerate(chunks):
                    worker.submit_chunk(c, obs)
                    # Simulate GPU chunk execution time (3 ms) overlapping CPU refuel
                    time.sleep(0.003)
                    installed = worker.advance_and_install(c, tank)
                    if c == 0:
                        self.assertFalse(installed)
                    else:
                        self.assertTrue(installed)
                        installed_shas.append(tank.payload_sha256())
                st = worker.stats()
            finally:
                worker.close()
            return st.fixed_lag_det_sha256, installed_shas, st.total_wait_bubble_ms

        sha_fast, list_fast, bubble_fast = run_once(None)
        sha_jitter, list_jitter, _ = run_once(lambda cid: 0.004 if cid % 2 == 0 else 0.0005)
        self.assertEqual(sha_fast, sha_jitter)
        self.assertEqual(list_fast, list_jitter)
        self.assertEqual(len(sha_fast), 64)
        self.assertLess(bubble_fast, 50.0)

    def test_sqlite_engram_store_to_cubemap_and_gate_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "engram.sqlite"
            store = EngramStore(str(db_path))
            try:
                store.commit(
                    entity_key="atlas_cubemap_size",
                    canonical_value="1536 bytes",
                    source_url="https://atlas3dss.local/stage-a0",
                    fetched_utc="2026-12-21T23:00:00Z",
                    volatility_class="static",
                    excerpt_sha256=hashlib.sha256(b"6x8x8 Cube-Map Drop-Tank is 1536 bytes").hexdigest(),
                    aliases=["cubemap drop tank", "six by eight by eight"],
                    corroboration_count=2,
                    status="verified",
                )
            finally:
                store.close()
            texels, confs, count = export_cubemap_from_engram_sqlite(str(db_path))
            self.assertGreaterEqual(count, 2)
            tank = CubeMapDropTank6x8x8()
            tank.install_tank(texels, confs, epoch=1)
            self.assertGreater(tank.nonzero_texels, 0)
            c = project_vl_ngram_to_cubemap([int(b) for b in b"cubemap drop tank"])
            self.assertTrue(0 <= c.face < 6 and 0 <= c.u < 8 and 0 <= c.v < 8)
            res = tank.lookup([int(b) for b in b"cubemap drop tank"], WinCloseDualCollarConfig(enabled=True))
            self.assertTrue(res.win_close_fired)

            # Build & validate phase1_alpha_layer_gate/v1 JSON + negative guards
            base_sha = hashlib.sha256(b"baseline_logits").hexdigest()
            gate = {
                "schema_version": "phase1_alpha_layer_gate/v1",
                "stage": "a0_bottom_prefill",
                "primitive_id": "cubemap_droptank_async_refuel",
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
                    "metric_name": "win_close_precision",
                    "direction": "gte",
                    "observed_value": 0.96936,
                    "threshold_value": 0.90,
                    "wall_pass": True,
                    "real_weights_verified": True,
                    "notes": "W10-3B/W10-5 Win-Close bolt precision 94.7%-96.9% + exact O(1) jettison.",
                },
                "roofline_wall": {
                    "metric_name": "async_overlap_pct",
                    "direction": "gte",
                    "observed_value": 99.84,
                    "baseline_value": 0.0,
                    "threshold_value": 95.0,
                    "speedup_or_ratio": 1.0,
                    "vram_bytes_saved": 872148,
                    "gpu_arch": "sm_120",
                    "wall_pass": True,
                    "notes": "1,536 B Cube-Map (0.052 us/hit), 0.709 ms GPU bubble over 1,667.84 ms GPU.",
                },
                "gate_verdict": "PASS",
                "provenance": {
                    "source_commit": "4810be0d94a583b77fbcb9cce0cf36de68db2fad",
                    "evidence_sha256": hashlib.sha256(b"evid").hexdigest(),
                    "fixed_lag_det_sha256": "a247e20b9d28ee07",
                },
            }
            self.assertEqual(list(self.validator.iter_errors(gate)), [])

            # Negative fail-closed checks
            bad1 = copy.deepcopy(gate)
            bad1["toggle_off_parity"]["toggle_off_kld"] = 1e-6
            self.assertTrue(list(self.validator.iter_errors(bad1)))

            bad2 = copy.deepcopy(gate)
            bad2["sensor_wall"]["real_weights_verified"] = False
            self.assertTrue(list(self.validator.iter_errors(bad2)))

            bad3 = copy.deepcopy(gate)
            bad3["toggle_off_parity"]["enabled_default"] = True
            self.assertTrue(list(self.validator.iter_errors(bad3)))

            bad4 = copy.deepcopy(gate)
            bad4["certifies_zero_unknowns"] = True
            self.assertTrue(list(self.validator.iter_errors(bad4)))

            # HOLD_SYNTHETIC_ONLY is valid when real_weights_verified=False (e.g., P2 synthetic probe)
            hold = copy.deepcopy(gate)
            hold["primitive_id"] = "p2_depth_ramp_kv_rim"
            hold["sensor_wall"]["real_weights_verified"] = False
            hold["gate_verdict"] = "HOLD_SYNTHETIC_ONLY"
            self.assertEqual(list(self.validator.iter_errors(hold)), [])


if __name__ == "__main__":
    unittest.main()
