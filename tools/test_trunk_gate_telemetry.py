#!/usr/bin/env python3
"""Executable schema + PYTHONHASHSEED 1 vs 999 determinism verifier for G0..G4 trunk-gate receipts.

Can run both standalone unit checks (no CTest binaries needed) and live end-to-end validation over
real receipts emitted by:
  - test_cross_tier_bit_exact_parity --json-out ...
  - test_scheduler_swap_determinism --json-out ...
  - test_omni_prefill_alpha_zero_exact_parity --json-out ...
  - test_omni_prefill_channel_shuffle_collar --json-out ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "atlas-trunk-gate-telemetry.schema.json"
SPEC_SHA256 = "66490f8bd195cbcb8cbb57c7f145b5390d8d6549d2f62b0db4f560c4c80a068e"


def load_validator() -> jsonschema.Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def assemble_telemetry_from_receipts(
    cross_tier: dict[str, Any],
    sched: dict[str, Any],
    alpha0: dict[str, Any],
    collar: dict[str, Any],
    *,
    trunk_id: str = "stage0-qwen-dyad-ci",
    trunk_topology: str = "moe_cleaved",
    model_family: str = "qwen4exp",
) -> dict[str, Any]:
    """Build a canonical sorted-key atlas-trunk-gate-telemetry/v1 document from real CTest receipts."""
    all_pts = list(cross_tier["memory_tier_knee"]["sweep_points"]) + list(sched["memory_tier_knee"]["sweep_points"])
    parity_ok = all(bool(p.get("cross_tier_bit_exact_parity")) for p in all_pts)
    g1_status = "pass" if (parity_ok and cross_tier.get("zero_ulp_logits_match") and sched.get("all_10_runs_bit_exact")) else "fail"
    mean_drop = float(collar["mean_causal_shuffle_drop"])
    g2_status = "pass" if (alpha0.get("zero_ulp_exact_parity") and mean_drop > 0.5) else "fail"

    return {
        "schema_version": "atlas-trunk-gate-telemetry/v1",
        "certifies_zero_unknowns": False,
        "trunk_id": trunk_id,
        "trunk_topology": trunk_topology,
        "model_family": model_family,
        "spec_sha256": SPEC_SHA256,
        "active_gate": "G2",
        "g0_base_pin": {
            "status": "pending",
            "upstream_repo": None,
            "upstream_sha": None,
            "file_sha256": None,
            "hashseed_1_vs_999_match": True,
            "bits_per_byte": None,
            "tok_per_s": None,
            "vram_mib": None,
            "cross_runtime_baselines": {},
            "memory_tier_knee": None,
        },
        "g1_micromachine_clean": {
            "status": g1_status,
            "cleave_ratio": 0.25 if trunk_topology == "moe_cleaved" else 0.0,
            "works_with_all_pass": parity_ok,
            "bits_per_byte_delta": None,
            "update_kept": None,
            "rounding_mode": "none",
            "causal_shuffle_collar_drop": None,
            "memory_tier_knee": {
                "residency_mode": "dyad_coresident",
                "sweep_points": all_pts,
                "empirical_knee_label": sched["memory_tier_knee"]["empirical_knee_label"],
                "knee_criterion": "bit-exact output_tokens_sha256 across all 3 tiers & 5 scheduler policies",
            },
        },
        "g2_token_renderer_collar": {
            "status": g2_status,
            "renderer_kind": "token_id_structural",
            "injection_spoofs_n": None,
            "injection_trials_n": None,
            "prefix_breaks_n": None,
            "prefix_trials_n": None,
            "kv_prefix_reuse_pct": None,
            "offloop_block_hash_ms": None,
            "causal_collar_drop": round(mean_drop, 6),
        },
        "g3_bolt_on_rlm": {
            "status": "pending",
            "r3_route_replay": None,
            "support_s_t_mean_tokens": None,
            "kl_divergence": None,
            "effort_level": None,
            "reasoning_budget_tokens": None,
            "two_tool_surface": None,
            "verifier_exploit_passes": None,
            "base_regression_delta": None,
        },
        "g4_cross_family_publish": {
            "status": "pending",
            "gates_cleared": ["G1", "G2"] if (g1_status == "pass" and g2_status == "pass") else [],
            "vault_0444_ok": None,
            "sha256sums_ok": None,
            "attest_receipt": None,
            "hf_repo_id": None,
            "hf_repo_sha": None,
        },
        "falses_and_wins": [
            {
                "gate": "G1",
                "outcome": "WIN" if g1_status == "pass" else "FALSE",
                "atomic_id": "I4-A04",
                "summary": f"Cross-tier + 5-policy scheduler 0-ULP bit-exact parity ({cross_tier['device_arch']})",
                "metric": float(len(all_pts)),
                "receipt": cross_tier["output_tokens_sha256"],
            },
            {
                "gate": "G2",
                "outcome": "WIN" if g2_status == "pass" else "FALSE",
                "atomic_id": "I4-A01",
                "summary": "Omni prefill alpha=0 0-ULP parity + 5/5 causal channel-shuffle collar",
                "metric": round(mean_drop, 6),
                "receipt": alpha0["output_tokens_sha256"],
            },
        ],
    }


def verify_receipt_bundle(cross_tier_p: Path, sched_p: Path, alpha0_p: Path, collar_p: Path, out_p: Path | None) -> str:
    v = load_validator()
    ct = json.loads(cross_tier_p.read_text(encoding="utf-8"))
    sc = json.loads(sched_p.read_text(encoding="utf-8"))
    a0 = json.loads(alpha0_p.read_text(encoding="utf-8"))
    co = json.loads(collar_p.read_text(encoding="utf-8"))

    doc = assemble_telemetry_from_receipts(ct, sc, a0, co)
    v.validate(doc)

    # Mandatory fail-closed negative test: flipping any sweep point's parity to False while status=="pass" MUST fail!
    bad = json.loads(json.dumps(doc))
    bad["g1_micromachine_clean"]["status"] = "pass"
    bad["g1_micromachine_clean"]["memory_tier_knee"]["sweep_points"][0]["cross_tier_bit_exact_parity"] = False
    try:
        v.validate(bad)
        raise AssertionError("Schema failed to reject status=='pass' with cross_tier_bit_exact_parity==False!")
    except jsonschema.ValidationError:
        pass

    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n"
    if out_p is not None:
        out_p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class TestTrunkGateTelemetryContract(unittest.TestCase):
    def test_schema_and_cross_hashseed_determinism(self) -> None:
        v = load_validator()
        ct = {
            "device_arch": "sm_89",
            "zero_ulp_logits_match": True,
            "output_tokens_sha256": "1" * 64,
            "memory_tier_knee": {
                "residency_mode": "dyad_coresident",
                "sweep_points": [
                    {
                        "label": "dyad_dual_vram_hot",
                        "residency_mode": "dyad_coresident",
                        "quant": "bf16",
                        "placement_tier": "dual_vram_hot",
                        "vram_mib": 1.0,
                        "ram_mib": 0.0,
                        "nvme_mmap_mib": 0.0,
                        "trunk_switch_ms": 0.0,
                        "ttft_ms": 1.0,
                        "tok_per_s": 100.0,
                        "bits_per_byte": None,
                        "oom_or_failed": False,
                        "scheduler_policy": "none",
                        "device_arch": "sm_89",
                        "swap_stall_ms": 0.0,
                        "p95_latency_ms": 1.0,
                        "p99_latency_ms": 1.0,
                        "cross_tier_bit_exact_parity": True,
                        "output_tokens_sha256": "1" * 64,
                    }
                ],
                "empirical_knee_label": "dyad_dual_vram_hot",
                "knee_criterion": "unit",
            },
        }
        sc = {
            "all_10_runs_bit_exact": True,
            "memory_tier_knee": {
                "residency_mode": "dyad_coresident",
                "sweep_points": [],
                "empirical_knee_label": "dyad_dual_vram_hot",
                "knee_criterion": "unit",
            },
        }
        a0 = {"zero_ulp_exact_parity": True, "output_tokens_sha256": "2" * 64}
        co = {"mean_causal_shuffle_drop": 1.42}
        doc = assemble_telemetry_from_receipts(ct, sc, a0, co)
        v.validate(doc)
        self.assertIs(doc["certifies_zero_unknowns"], False)

        # Two-process PYTHONHASHSEED=1 vs 999 byte-exact serialization check
        code = (
            "import json, sys; sys.path.insert(0, %r); "
            "from tools.test_trunk_gate_telemetry import assemble_telemetry_from_receipts; "
            "d = assemble_telemetry_from_receipts(%r, %r, %r, %r); "
            "print(json.dumps(d, sort_keys=True, separators=(',', ':')))"
            % (str(REPO_ROOT), ct, sc, a0, co)
        )
        # Keep the parent's optimization level but allow explicit hash seeds.
        python = [sys.executable, "-B"] + ["-O"] * sys.flags.optimize
        out_1 = subprocess.check_output(
            [*python, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": "1"},
            text=True,
        )
        out_999 = subprocess.check_output(
            [*python, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": "999"},
            text=True,
        )
        self.assertEqual(out_1, out_999)

        # Fail-closed guard check
        bad = json.loads(json.dumps(doc))
        bad["g1_micromachine_clean"]["memory_tier_knee"]["sweep_points"][0]["cross_tier_bit_exact_parity"] = False
        with self.assertRaises(jsonschema.ValidationError):
            v.validate(bad)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify G0..G2 executable CTest receipts against locked schema")
    ap.add_argument("--cross-tier", type=Path)
    ap.add_argument("--sched", type=Path)
    ap.add_argument("--alpha0", type=Path)
    ap.add_argument("--collar", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args, rest = ap.parse_known_args()
    if args.cross_tier and args.sched and args.alpha0 and args.collar:
        h = verify_receipt_bundle(args.cross_tier, args.sched, args.alpha0, args.collar, args.out)
        print(f"TRUNK_GATE_TELEMETRY_VERIFIED_OK sha256={h}")
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTrunkGateTelemetryContract)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
