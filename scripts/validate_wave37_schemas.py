#!/usr/bin/env python3
"""Draft 2020-12 contract verification for flat_proj_gate/v1 and sheet_deck/v1.

Validates:
  1. Both schemas are valid Draft 2020-12 meta-schemas.
  2. Live positive payloads emitted directly from frm-tools@6bf53b1 (when available
     on PYTHONPATH or --frm-tools-root) plus golden Slide Deck / Microfiche / KKVZ
     payloads pass with 0 errors.
  3. Negative/adversarial payloads fail closed on every invariant guard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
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


DEFAULT_FRM_TOOLS_ROOT = _resolve_frm_tools_root()


def load_validator(path: Path) -> Draft202012Validator:
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_flat_proj_payload_from_frm(
    gate: dict[str, Any],
    *,
    gate_overhead_ms: float | None = 1.25,
    roundtrip: dict[str, Any] | None = None,
    wall_touch_statement: str | None = None,
) -> dict[str, Any]:
    """Adapt frm-tools precompute_graph_gate() + optional verify_projection_roundtrip() to flat_proj_gate/v1."""
    is_wall = gate["m39_trigger"] == "GLOBAL_VETO" or gate["belnap"] == "11"
    if is_wall and not wall_touch_statement:
        wall_touch_statement = "M39 symmetry wall reached: unseeded local refinement stalled; exact escalation required."
    if not is_wall:
        wall_touch_statement = None

    return {
        "schema_version": "flat_proj_gate/v1",
        "certifies_zero_unknowns": False,
        "n_vertices": gate["n_vertices"],
        "core_vertices_count": gate["core_vertices_count"],
        "peel_ratio": gate["peel_ratio"],
        "peel_worthwhile": gate["peel_worthwhile"],
        "compute_ratio_remaining": gate["compute_ratio_remaining"],
        "gate_overhead_ms": gate_overhead_ms,
        "recommended_action": gate["recommended_action"],
        "roundtrip_verdict": None if roundtrip is None else roundtrip["verdict"],
        "phantom_edge_rate": None if roundtrip is None else roundtrip["phantom_edge_rate"],
        "edge_loss_rate": None if roundtrip is None else roundtrip["edge_loss_rate"],
        "planar_crossing_artifacts": None if roundtrip is None else roundtrip["planar_crossing_artifacts"],
        "collapsed_pairs": None if roundtrip is None else roundtrip["collapsed_pairs"],
        "rel_l2": None if roundtrip is None else roundtrip.get("rel_l2"),
        "failure_reasons": [] if roundtrip is None else list(roundtrip["failure_reasons"]),
        "stall_ratio": gate["stall_ratio"],
        "mirror_twin_pairs": list(gate["mirror_twin_pairs"])[:64],
        "stalled_classes_count": gate["stalled_classes_count"],
        "next_probe_candidates": list(gate["next_probe_candidates"])[:16],
        "belnap": gate["belnap"],
        "hole_option": gate["hole_option"],
        "m39_trigger": gate["m39_trigger"],
        "wall_touch_statement": wall_touch_statement,
    }


def make_golden_flat_proj_examples(frm_tools_root: Path) -> dict[str, dict[str, Any]]:
    if str(frm_tools_root) not in sys.path:
        sys.path.insert(0, str(frm_tools_root))
    from frm_tools.functionals import flat_projection_gate as fpg

    # 1. Tier-0 sparse graph: 2-core leaf peeling worthwhile + C5 4D orthogonal lift passes roundtrip
    sparse_edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5)]
    gate_sparse = fpg.precompute_graph_gate(sparse_edges, seeds=[0, 1], rounds=3, n_vertices=6)
    c5_edges = [(i, (i + 1) % 5) for i in range(5)]
    c5_4d = [
        [
            math.cos(2.0 * math.pi * i / 5.0),
            math.sin(2.0 * math.pi * i / 5.0),
            math.cos(4.0 * math.pi * i / 5.0),
            math.sin(4.0 * math.pi * i / 5.0),
        ]
        for i in range(5)
    ]
    rt_pass = fpg.verify_projection_roundtrip(
        c5_edges,
        c5_4d,
        edges_reconstructed=c5_edges,
        coords_flat=c5_4d,
        coords_reconstructed=c5_4d,
    )
    ex_tier0_pass = build_flat_proj_payload_from_frm(gate_sparse, gate_overhead_ms=1.19, roundtrip=rt_pass)

    # 2. Tier-1 crossing artifact rejection: pentagram edges plotted on convex k=1 pentagon
    star_edges = [(i, (i + 2) % 5) for i in range(5)]
    pentagon_2d = [[math.cos(2.0 * math.pi * i / 5.0), math.sin(2.0 * math.pi * i / 5.0)] for i in range(5)]
    gate_c5 = fpg.precompute_graph_gate(star_edges, seeds=[0, 1], rounds=2, n_vertices=5)
    rt_reject = fpg.verify_projection_roundtrip(
        star_edges,
        pentagon_2d,
        edges_reconstructed=c5_edges,
        reject_planar_crossings=True,
    )
    ex_tier1_reject = build_flat_proj_payload_from_frm(gate_c5, gate_overhead_ms=0.42, roundtrip=rt_reject)

    # 3. Tier-2 dense mirror-twin probe (peel_worthwhile=False auto-bypass)
    hinge_edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    gate_twin = fpg.precompute_graph_gate(hinge_edges, seeds=[0, 1], rounds=2, n_vertices=4)
    ex_tier2_twin = build_flat_proj_payload_from_frm(gate_twin, gate_overhead_ms=0.31, roundtrip=None)

    # 4. Tier-3 M39 global veto symmetry wall (unseeded Cube Q3)
    q3_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    gate_q3 = fpg.precompute_graph_gate(q3_edges, seeds=None, rounds=2, n_vertices=8)
    ex_tier3_wall = build_flat_proj_payload_from_frm(
        gate_q3,
        gate_overhead_ms=0.25,
        roundtrip=None,
        wall_touch_statement="Unseeded 3-regular symmetry wall (Q3 vs M8 class): 1-WL stalled at 100%; bounded_symmetry_break required.",
    )

    return {
        "tier0_prune_and_pass_roundtrip": ex_tier0_pass,
        "tier1_crossing_artifact_reject": ex_tier1_reject,
        "tier2_mirror_twin_probe": ex_tier2_twin,
        "tier3_m39_global_veto": ex_tier3_wall,
    }


def make_golden_sheet_deck_examples() -> dict[str, dict[str, Any]]:
    z_sha = "a" * 64
    p_sha = "b" * 64
    return {
        "int4_bullion_slide_deck_r2": {
            "schema_version": "sheet_deck/v1",
            "certifies_zero_unknowns": False,
            "deck_kind": "int4_bullion_slide_deck",
            "quality_dial_bits": "10",
            "rank": 2,
            "card_bytes": 94240,
            "payload_sha256": z_sha,
            "sha256_verified": True,
            "rel_l2": 0.0412,
            "mean_cosine": 0.0412,
            "external_api_calls": 0,
            "pronunciation_ledger_sha256": None,
            "tier_honesty_badge": "TIER_1_LOSSY_MEASURED",
        },
        "branchless_rank6_microfiche_r1": {
            "schema_version": "sheet_deck/v1",
            "certifies_zero_unknowns": False,
            "deck_kind": "branchless_rank6_microfiche",
            "quality_dial_bits": "11",
            "rank": 1,
            "card_bytes": 26656,
            "payload_sha256": z_sha,
            "sha256_verified": True,
            "rel_l2": None,
            "mean_cosine": 0.0,
            "external_api_calls": 0,
            "pronunciation_ledger_sha256": p_sha,
            "tier_honesty_badge": "TIER_0_PRUNED",
        },
        "kkvz_voice_cartridge_unverified_wall_touch": {
            "schema_version": "sheet_deck/v1",
            "certifies_zero_unknowns": False,
            "deck_kind": "kkvz_voice_cartridge",
            "quality_dial_bits": "00",
            "rank": 8,
            "card_bytes": 16384,
            "payload_sha256": z_sha,
            "sha256_verified": False,
            "rel_l2": 0.0001,
            "mean_cosine": 0.9999,
            "external_api_calls": 0,
            "pronunciation_ledger_sha256": p_sha,
            "tier_honesty_badge": "TIER_3_WALL_TOUCH",
        },
    }


class TestWave37Schemas(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v_flat = load_validator(FLAT_PROJ_SCHEMA_PATH)
        cls.v_deck = load_validator(SHEET_DECK_SCHEMA_PATH)
        cls.flat_examples = make_golden_flat_proj_examples(DEFAULT_FRM_TOOLS_ROOT)
        cls.deck_examples = make_golden_sheet_deck_examples()

    def test_golden_flat_proj_examples_pass(self) -> None:
        for name, payload in self.flat_examples.items():
            errs = list(self.v_flat.iter_errors(payload))
            self.assertEqual(errs, [], f"{name} failed: {errs}")

    def test_golden_sheet_deck_examples_pass(self) -> None:
        for name, payload in self.deck_examples.items():
            errs = list(self.v_deck.iter_errors(payload))
            self.assertEqual(errs, [], f"{name} failed: {errs}")

    def test_flat_proj_string_node_ids_pass(self) -> None:
        p = dict(self.flat_examples["tier2_mirror_twin_probe"])
        p["mirror_twin_pairs"] = [["PRM-AUD-002", "PRM-VER-001"]]
        p["next_probe_candidates"] = ["PRM-AUD-002"]
        self.assertEqual(list(self.v_flat.iter_errors(p)), [])

    def test_flat_proj_negative_guards_fail_closed(self) -> None:
        base = self.flat_examples["tier0_prune_and_pass_roundtrip"]
        wall = self.flat_examples["tier3_m39_global_veto"]

        bad_cases: list[tuple[str, dict[str, Any]]] = []

        # 1. additionalProperties rejected
        c = dict(base, extra_sneaky_field=1)
        bad_cases.append(("additionalProperties", c))

        # 2. certifies_zero_unknowns=True rejected
        c = dict(base, certifies_zero_unknowns=True)
        bad_cases.append(("certifies_zero_unknowns_true", c))

        # 3. GLOBAL_VETO with null wall_touch_statement rejected
        c = dict(wall, wall_touch_statement=None)
        bad_cases.append(("global_veto_null_statement", c))

        # 4. GLOBAL_VETO with empty wall_touch_statement rejected
        c = dict(wall, wall_touch_statement="")
        bad_cases.append(("global_veto_empty_statement", c))

        # 5. Non-wall state with non-null wall_touch_statement rejected
        c = dict(base, wall_touch_statement="should be null")
        bad_cases.append(("non_wall_non_null_statement", c))

        # 6. PRUNE_TO_2CORE with peel_worthwhile=False rejected
        c = dict(base, peel_worthwhile=False)
        bad_cases.append(("prune_without_worthwhile", c))

        # 7. PRUNE_TO_2CORE with peel_ratio < 0.15 rejected
        c = dict(base, peel_ratio=0.068)
        bad_cases.append(("prune_below_0p15", c))

        # 8. PASS_ROUNDTRIP with non-empty failure_reasons rejected
        c = dict(base, failure_reasons=["PLANAR_CROSSING_ARTIFACT"])
        bad_cases.append(("pass_roundtrip_with_reasons", c))

        # 9. PASS_ROUNDTRIP with collapsed_pairs > 0 rejected
        c = dict(base, collapsed_pairs=1)
        bad_cases.append(("pass_roundtrip_with_collapse", c))

        # 10. REJECT_PROJECTION_ARTIFACT with empty failure_reasons rejected
        c = dict(self.flat_examples["tier1_crossing_artifact_reject"], failure_reasons=[])
        bad_cases.append(("reject_without_reasons", c))

        # 11. null roundtrip_verdict with non-null rel_l2 rejected
        c = dict(self.flat_examples["tier2_mirror_twin_probe"], rel_l2=0.01)
        bad_cases.append(("null_roundtrip_with_rel_l2", c))

        # 12. mirror_twin_pairs > 64 rejected
        c = dict(self.flat_examples["tier2_mirror_twin_probe"], mirror_twin_pairs=[[0, 1]] * 65)
        bad_cases.append(("mirror_twins_over_64", c))

        # 13. next_probe_candidates > 16 rejected
        c = dict(self.flat_examples["tier2_mirror_twin_probe"], next_probe_candidates=list(range(17)))
        bad_cases.append(("probe_candidates_over_16", c))

        for label, bad in bad_cases:
            errs = list(self.v_flat.iter_errors(bad))
            self.assertTrue(len(errs) > 0, f"expected failure for {label}")

    def test_sheet_deck_negative_guards_fail_closed(self) -> None:
        base = self.deck_examples["int4_bullion_slide_deck_r2"]
        bad_cases: list[tuple[str, dict[str, Any]]] = [
            ("additionalProperties", dict(base, unexpected=True)),
            ("certifies_zero_unknowns_true", dict(base, certifies_zero_unknowns=True)),
            ("external_api_calls_nonzero", dict(base, external_api_calls=1)),
            ("unverified_non_wall_badge", dict(base, sha256_verified=False, tier_honesty_badge="TIER_1_LOSSY_MEASURED")),
            ("bad_payload_sha", dict(base, payload_sha256="not-a-sha")),
            ("bad_deck_kind", dict(base, deck_kind="cloud_api_deck")),
            ("cosine_out_of_range", dict(base, mean_cosine=1.5)),
        ]
        for label, bad in bad_cases:
            errs = list(self.v_deck.iter_errors(bad))
            self.assertTrue(len(errs) > 0, f"expected failure for {label}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-receipt", type=Path, default=None, help="Optional path to write JSON validation receipt")
    args, rest = ap.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWave37Schemas)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1

    if args.emit_receipt is not None:
        receipt = {
            "schema": "atlas_ingine_core.wave37_schema_lock_receipt/v1",
            "certifies_zero_unknowns": False,
            "frm_tools_ref": "main@6bf53b17a9d0b68764447877bcf1f64ebd47376c",
            "schemas": {
                "flat_proj_gate/v1": {
                    "path": "schemas/flat-proj-gate.schema.json",
                    "sha256": sha256_file(FLAT_PROJ_SCHEMA_PATH),
                },
                "sheet_deck/v1": {
                    "path": "schemas/sheet-deck.schema.json",
                    "sha256": sha256_file(SHEET_DECK_SCHEMA_PATH),
                },
            },
            "tests_run": result.testsRun,
            "tests_passed": result.testsRun - len(result.failures) - len(result.errors),
            "golden_flat_proj_examples": make_golden_flat_proj_examples(DEFAULT_FRM_TOOLS_ROOT),
            "golden_sheet_deck_examples": make_golden_sheet_deck_examples(),
        }
        args.emit_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.emit_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
