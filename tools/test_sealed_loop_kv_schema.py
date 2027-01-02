# SPDX-License-Identifier: Apache-2.0
"""CPU-only Draft 2020-12 schema and immutable-schema check for atlas_sealed_loop_kv/v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import jsonschema

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schemas" / "sealed-loop-kv.schema.json"

IMMUTABLE_PRIOR_SCHEMAS = {
    "schemas/belief-isa.schema.json": "2c45f0da3674",
    "schemas/flat-proj-gate.schema.json": "7b356ec6c865",
    "schemas/lfg-brine-seam.schema.json": "4a747423f13b",
    "schemas/persona-spec.schema.json": "6b1c89fb843c",
    "schemas/phase1-alpha-layer-gate.schema.json": "d6b17d863201",
    "schemas/platonic-catalog.schema.json": "225a0f5241f6",
    "schemas/platonic-controls.schema.json": "fdc004d31719",
    "schemas/residual-lattice-gate.schema.json": "7fb3402571cc",
    "schemas/robot-glass-gate.schema.json": "9b8f42865ca5",
    "schemas/sheet-deck.schema.json": "e769fbbf4e72",
    "schemas/visual-diphthongs.schema.json": "8cd2f01dceef",
}


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def main(argv: list[str]) -> int:
    for rel, expected in IMMUTABLE_PRIOR_SCHEMAS.items():
        got = sha12(REPO_ROOT / rel)
        if got != expected:
            raise AssertionError(f"Prior schema mutated: {rel} got={got} expected={expected}")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    val = jsonschema.Draft202012Validator(schema)

    off_vec = {
        "schema_version": "atlas_sealed_loop_kv/v1",
        "certifies_zero_unknowns": False,
        "external_api_calls": 0,
        "zero_pickle": True,
        "toggle_enable": False,
        "effective_mode": "FP16_EXACT",
        "per_pass_stats_isolated": True,
        "keep_sliding_rings_exact": True,
        "kv_write_required": True,
        "spec_draft_enabled": True,
        "context_tokens": 131072,
        "full_slots": 8,
        "sink_tokens": 64,
        "recent_tokens": 1024,
        "block_tokens": 256,
        "projected_total_kv_bytes": 4462739456,
        "fp16_baseline_total_bytes": 4462739456,
        "compression_ratio_vs_fp16": 1.0,
        "toggle_off_max_abs_diff": 0.0,
    }
    if list(val.iter_errors(off_vec)) != []:
        raise AssertionError

    # Must reject Toggle-OFF with non-FP16 mode, Toggle-OFF with nonzero diff, certifies=True, extra prop
    for bad in (
        dict(off_vec, effective_mode="COMPACT_2BIT"),
        dict(off_vec, toggle_off_max_abs_diff=1e-6),
        dict(off_vec, certifies_zero_unknowns=True),
        dict(off_vec, kv_write_required=False),
        dict(off_vec, unexpected_key=1),
    ):
        if not (list(val.iter_errors(bad))):
            raise AssertionError(f"Expected schema rejection for {bad}")

    if len(argv) >= 2:
        receipt = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        errs = list(val.iter_errors(receipt))
        if errs:
            raise AssertionError(f"Receipt failed schema validation: {errs}")

    print("test_sealed_loop_kv_schema: PASS (11/11 prior schemas intact, Draft 2020-12 schema PASS)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
