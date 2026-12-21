#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Draft 2020-12 schema, locked-schema immutability, and live silicon gate verifier
for Phase 1 Alpha Stage a0 (feat/phase1-alpha-stage-a0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "schemas"
GATE_SCHEMA_PATH = SCHEMAS_DIR / "phase1-alpha-layer-gate.schema.json"

LOCKED_PRIOR_SCHEMAS: dict[str, str] = {
    "flat-proj-gate.schema.json": "7b356ec6c865a2a0a714e94e0e1ec5af12fb3b18e429c291d0d957aca4b4e670",
    "sheet-deck.schema.json": "e769fbbf4e728d02ac37096476769a0e9f32ba3c8c4577a272ece6b3cff65b6e",
    "platonic-catalog.schema.json": "225a0f5241f66186477a7d55b1c35093d7b4586caa6f4089890ffe4d4f63423f",
    "platonic-controls.schema.json": "fdc004d31719773f043fb9230e6fbdb2c341391f77ac26bb7080d3ef944aab0c",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-json", type=Path, action="append", default=[])
    args = ap.parse_args()

    # 1. Verify all prior locked schemas are byte-exact untouched
    for fn, exp_sha in sorted(LOCKED_PRIOR_SCHEMAS.items()):
        p = SCHEMAS_DIR / fn
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != exp_sha:
            raise SystemExit(f"LOCKED SCHEMA MUTATED: {fn} got={got} exp={exp_sha}")
    print(f"PRIOR_LOCKED_SCHEMAS_UNTOUCHED: {len(LOCKED_PRIOR_SCHEMAS)}/{len(LOCKED_PRIOR_SCHEMAS)} OK")

    # 2. Validate new phase1-alpha-layer-gate.schema.json as valid Draft 2020-12
    schema = json.loads(GATE_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    v = Draft202012Validator(schema)
    gate_schema_sha = hashlib.sha256(GATE_SCHEMA_PATH.read_bytes()).hexdigest()
    print(f"PHASE1_ALPHA_GATE_SCHEMA_OK: sha256={gate_schema_sha}")

    # 3. Validate any supplied live silicon gate JSON files under strict parse_constant rejection
    def _reject(c: str) -> None:
        raise ValueError(f"Non-finite JSON constant rejected: {c}")

    for gp in args.gate_json:
        obj = json.loads(gp.read_text(encoding="utf-8"), parse_constant=_reject)
        errs = list(v.iter_errors(obj))
        if errs:
            raise SystemExit(f"GATE JSON FAILED SCHEMA ({gp}): {errs[0]}")
        top = obj["toggle_off_parity"]
        if obj["gate_verdict"] == "PASS":
            if top["baseline_sha256"] != top["toggle_off_sha256"]:
                raise SystemExit(f"GATE JSON SHA MISMATCH ({gp})")
        print(
            f"GATE_JSON_OK {gp.name}: primitive={obj['primitive_id']} verdict={obj['gate_verdict']} "
            f"gpu={obj['roofline_wall']['gpu_arch']} speedup={obj['roofline_wall']['speedup_or_ratio']:.3f}x "
            f"vram_saved={obj['roofline_wall']['vram_bytes_saved']}B"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
