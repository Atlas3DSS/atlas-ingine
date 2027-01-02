#!/usr/bin/env python3
"""Standardized M83 Smash-to-Pass Flea-Bitten Twin Gym (schema: atlas.flea_twin_gym.v1).

General, domain-agnostic falsification framework combining:
  - M83 Flea-Bitten Mirror Twin Darkly (2x2 mutually-blind belief W+/W- x operator polarity)
  - Smash-to-Pass Feasibility Envelope (exact hard IS-invariants filter every candidate;
    anything breaking an invariant is BRINED, never admitted to the plausible range)
  - Mode vs Tail Bracketing:
      * MP (Most-Probable Flea): high-prior-density typical point inside feasible manifold
      * HS (Highest-Surprise Feasible Flea): least-probable / extremal tail point that STILL
        passes every hard IS-invariant (bounds fat-tail upside & downside risk!)
  - Strict S=0 Default Crap discipline:
      * Zero unverified conclusions; emits ONLY verified envelopes, nogoods, fat-tail ratios,
        and the cheapest missing 1-bit observable that splits the remaining interval.
      * Always sets certifies_zero_unknowns = False.

Reusable across compression, LLM/diffusion training, speech/audio, geometry, and hardware tuning.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_VERSION = "atlas.flea_twin_gym.v1"
VALID_BELIEFS = ("W+", "W-")
VALID_OPERATORS = ("MP", "HS")


@dataclass
class InvariantResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class FleaCell:
    belief: str          # "W+" (steelman / favorable) or "W-" (adversarial / unfavorable)
    operator: str        # "MP" (most probable mode) or "HS" (least probable / highest-surprise tail)
    label: str
    mechanism: str
    metric_value: Optional[float]
    surprise_bits: float = 0.0   # -log2(prior_prob) or empirical tail surprise
    invariants: List[InvariantResult] = field(default_factory=list)
    evidence_ref: str = ""
    raw_metrics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.belief not in VALID_BELIEFS:
            raise ValueError(f"Invalid belief {self.belief!r}; expected one of {VALID_BELIEFS}")
        if self.operator not in VALID_OPERATORS:
            raise ValueError(f"Invalid operator {self.operator!r}; expected one of {VALID_OPERATORS}")

    @property
    def all_invariants_pass(self) -> bool:
        # Fail closed (S=0): an untested cell with zero invariants never passes vacuously.
        return bool(self.invariants) and all(inv.passed for inv in self.invariants)

    @property
    def status(self) -> str:
        if self.metric_value is None:
            return "PENDING_MEASUREMENT"
        if not self.all_invariants_pass:
            return "BRINED_INVARIANT_FAIL"
        return "FEASIBLE_PASS"

    @property
    def failed_invariants(self) -> List[str]:
        return [f"{inv.name}: {inv.detail}".strip(": ") for inv in self.invariants if not inv.passed]


@dataclass
class TwinGymCategory:
    category_id: str
    title: str
    prior_uncertainty_share: float   # fraction in [0, 1] of remaining delta
    metric_name: str
    metric_unit: str
    lower_is_better: bool = True
    missing_1bit_observable: str = ""
    cells: List[FleaCell] = field(default_factory=list)

    def summarize(self) -> Dict[str, Any]:
        seen_quads = set()
        for c in self.cells:
            q = (c.belief, c.operator)
            if q in seen_quads:
                raise ValueError(f"Duplicate quad {c.belief}/{c.operator} in category {self.category_id}")
            seen_quads.add(q)
        present_quads = seen_quads
        expected_quads = {(b, o) for b in VALID_BELIEFS for o in VALID_OPERATORS}
        missing_quads = sorted(f"{b}/{o}" for (b, o) in (expected_quads - present_quads))

        feasible = [c for c in self.cells if c.status == "FEASIBLE_PASS"]
        brined = [c for c in self.cells if c.status == "BRINED_INVARIANT_FAIL"]
        pending = [c for c in self.cells if c.status == "PENDING_MEASUREMENT"]

        mp_vals = [float(c.metric_value) for c in feasible if c.operator == "MP" and c.metric_value is not None]
        hs_vals = [float(c.metric_value) for c in feasible if c.operator == "HS" and c.metric_value is not None]
        all_vals = [float(c.metric_value) for c in feasible if c.metric_value is not None]

        mp_band: Optional[Tuple[float, float]] = (min(mp_vals), max(mp_vals)) if mp_vals else None
        full_band: Optional[Tuple[float, float]] = (min(all_vals), max(all_vals)) if all_vals else None
        mp_width = (mp_band[1] - mp_band[0]) if mp_band else None
        full_width = (full_band[1] - full_band[0]) if full_band else None
        fat_tail_ratio = (
            round(full_width / max(mp_width, 1e-9), 3)
            if (full_width is not None and mp_width is not None and mp_width > 0)
            else None
        )

        # Ordered [worst_plausible, mp_conservative, mp_favorable, best_plausible]
        if full_band is not None:
            if self.lower_is_better:
                best_plausible, worst_plausible = full_band[0], full_band[1]
                mp_fav = mp_band[0] if mp_band else None
                mp_cons = mp_band[1] if mp_band else None
            else:
                best_plausible, worst_plausible = full_band[1], full_band[0]
                mp_fav = mp_band[1] if mp_band else None
                mp_cons = mp_band[0] if mp_band else None
        else:
            best_plausible = worst_plausible = mp_fav = mp_cons = None

        nogoods = [
            {
                "quad": f"{c.belief}/{c.operator}",
                "label": c.label,
                "failed_invariants": c.failed_invariants,
                "evidence_ref": c.evidence_ref,
            }
            for c in brined
        ]

        return {
            "category_id": self.category_id,
            "title": self.title,
            "prior_uncertainty_share": round(self.prior_uncertainty_share, 4),
            "metric_name": self.metric_name,
            "metric_unit": self.metric_unit,
            "lower_is_better": self.lower_is_better,
            "quad_completeness": f"{len(present_quads)}/4",
            "missing_quads": missing_quads,
            "counts": {
                "feasible": len(feasible),
                "brined": len(brined),
                "pending": len(pending),
            },
            "envelope": {
                "worst_plausible": worst_plausible,
                "mp_conservative": mp_cons,
                "mp_favorable": mp_fav,
                "best_plausible": best_plausible,
                "mp_width": round(mp_width, 6) if mp_width is not None else None,
                "full_width": round(full_width, 6) if full_width is not None else None,
                "fat_tail_ratio": fat_tail_ratio,
            },
            "max_feasible_surprise_bits": max((c.surprise_bits for c in feasible), default=0.0),
            "nogoods": nogoods,
            "missing_1bit_observable": self.missing_1bit_observable,
            "cells": [
                {
                    "quad": f"{c.belief}/{c.operator}",
                    "label": c.label,
                    "mechanism": c.mechanism,
                    "status": c.status,
                    "metric_value": c.metric_value,
                    "surprise_bits": c.surprise_bits,
                    "invariants": [asdict(i) for i in c.invariants],
                    "evidence_ref": c.evidence_ref,
                    "raw_metrics": c.raw_metrics,
                }
                for c in self.cells
            ],
        }


@dataclass
class TwinGymReport:
    experiment_id: str
    objective: str
    categories: List[TwinGymCategory]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def build(self) -> Dict[str, Any]:
        cat_summaries = [c.summarize() for c in self.categories]
        n_useful = sum(
            1
            for s in cat_summaries
            if s["counts"]["feasible"] >= 2 or s["counts"]["brined"] >= 1
        )
        return {
            "schema": SCHEMA_VERSION,
            "certifies_zero_unknowns": False,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "experiment_id": self.experiment_id,
            "objective": self.objective,
            "summary": {
                "categories_total": len(cat_summaries),
                "categories_with_useful_bounds": n_useful,
                "total_feasible_cells": sum(s["counts"]["feasible"] for s in cat_summaries),
                "total_brined_nogoods": sum(s["counts"]["brined"] for s in cat_summaries),
                "total_pending_cells": sum(s["counts"]["pending"] for s in cat_summaries),
                "graduate_method_criterion_met": n_useful >= 1,
            },
            "categories": cat_summaries,
            "metadata": self.metadata,
        }

    def save(self, out_path: Path) -> Dict[str, Any]:
        obj = self.build()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        return obj


def _self_test() -> None:
    cat = TwinGymCategory(
        category_id="TEST_CAT",
        title="Self-Test Toy Category",
        prior_uncertainty_share=1.0,
        metric_name="delta_kb",
        metric_unit="KB",
        lower_is_better=True,
        missing_1bit_observable="Run full holdout eval",
        cells=[
            FleaCell("W+", "MP", "mode_up", "typical favorable", -200.0, 1.0, [InvariantResult("bit_exact", True)]),
            FleaCell("W-", "MP", "mode_dn", "typical adverse", -80.0, 1.0, [InvariantResult("bit_exact", True)]),
            FleaCell("W+", "HS", "tail_up", "high-surprise upside", -420.0, 4.5, [InvariantResult("bit_exact", True)]),
            FleaCell("W-", "HS", "tail_bad", "violates zero-leak", -999.0, 6.0, [InvariantResult("zero_leak", False, "label peek")]),
        ],
    )
    rep = TwinGymReport("self_test", "verify M83 schema", [cat]).build()
    if rep["certifies_zero_unknowns"] is not False:
        raise AssertionError
    if rep["summary"]["categories_with_useful_bounds"] != 1:
        raise AssertionError
    if rep["summary"]["total_brined_nogoods"] != 1:
        raise AssertionError
    env = rep["categories"][0]["envelope"]
    if env["best_plausible"] != -420.0:
        raise AssertionError
    if env["worst_plausible"] != -80.0:
        raise AssertionError
    if env["mp_favorable"] != -200.0:
        raise AssertionError
    if env["mp_conservative"] != -80.0:
        raise AssertionError
    print("ATLAS_FLEA_TWIN_GYM_SELF_TEST_OK")


if __name__ == "__main__":
    _self_test()
