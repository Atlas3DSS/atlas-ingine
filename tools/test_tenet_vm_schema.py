#!/usr/bin/env python3
"""S=0 Draft 2020-12 schema, zero-float RTL header, Twin-Gym, CLI, and immutability verifier
for schemas/tenet-vm.schema.json (tenet_vm/v1).

CPU-only (0 GPUs), zero external API calls, zero pickle.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import re
import subprocess
import sys

import jsonschema

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "tenet-vm.schema.json"
VM_HEADER = REPO_ROOT / "native" / "include" / "ingine" / "atlas_tenet_vm.h"
TWIN_GYM_PY = REPO_ROOT / "tools" / "atlas_flea_twin_gym.py"

LOCKED_PRIOR_SCHEMAS = {
    "belief-isa.schema.json": "2c45f0da3674",
    "flat-proj-gate.schema.json": "7b356ec6c865",
    "lfg-brine-seam.schema.json": "4a747423f13b",
    "persona-spec.schema.json": "6b1c89fb843c",
    "phase1-alpha-layer-gate.schema.json": "d6b17d863201",
    "platonic-catalog.schema.json": "225a0f5241f6",
    "platonic-controls.schema.json": "fdc004d31719",
    "residual-lattice-gate.schema.json": "7fb3402571cc",
    "robot-glass-gate.schema.json": "9b8f42865ca5",
    "sheet-deck.schema.json": "e769fbbf4e72",
    "visual-diphthongs.schema.json": "8cd2f01dceef",
}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_zero_float_header() -> None:
    lines = VM_HEADER.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines, 1):
        code = line.split("//", 1)[0]
        if re.search(r"\b(float|double)\b|math\.h|cmath", code):
            raise AssertionError(f"Zero-float RTL violation at {VM_HEADER.name}:{idx}: {line}")


def verify_prior_schemas_untouched() -> None:
    schemas_dir = REPO_ROOT / "schemas"
    for name, expected_prefix in LOCKED_PRIOR_SCHEMAS.items():
        p = schemas_dir / name
        assert p.is_file(), f"Missing prior locked schema: {name}"
        got = sha256_file(p)
        assert got.startswith(expected_prefix), f"Locked schema mutated: {name} got={got[:12]} exp={expected_prefix}"


def check_cross_field_invariants(doc: dict) -> None:
    assert doc["schema_version"] == "tenet_vm/v1"
    assert doc["certifies_zero_unknowns"] is False
    assert doc["external_api_calls"] == 0
    assert doc["zero_pickle"] is True
    assert doc["zero_float_rtl"] is True
    assert doc["gpu_count"] == 0
    assert doc["default_off"] is True
    assert doc["sizeof_vm_bytes"] == 1000
    assert doc["sizeof_insn_bytes"] == 8
    assert doc["toggle_off_exact_diff"] == 0.0

    vt = doc["vm_telemetry"]
    assert vt["audit_invariants_ok"] == (vt["invariant_faults"] == 0)
    assert vt["bytecode_memcmp_zero"] is True
    assert vt["is2_fsm_guard_verified"] is True
    assert len(vt["quads"]) == 4
    expected_labels = ["W-/MP", "W-/HS", "W+/MP", "W+/HS"]
    for i, q in enumerate(vt["quads"]):
        assert q["quad_id"] == i
        assert q["quad_label"] == expected_labels[i]
        assert -32768 <= q["regret_q12"] <= 65535
        if q["witness_state"] == "CRAP":
            assert q["gain_q8"] == 0 and q["gated_p_q8"] == 128
        if not doc["enabled"]:
            assert q["witness_state"] == "CRAP" and q["gain_q8"] == 0 and q["gated_p_q8"] == 128

    tg = doc["twin_gym"]
    assert tg["schema"] == "atlas.flea_twin_gym.v1"
    assert tg["certifies_zero_unknowns"] is False
    assert tg["summary"]["total_brined_nogoods"] >= 1
    for cat in tg["categories"]:
        seen_quads = set()
        exp_feas = exp_brined = exp_pend = 0
        for cell in cat["cells"]:
            assert cell["quad"] not in seen_quads, f"duplicate quad: {cell['quad']}"
            seen_quads.add(cell["quad"])
            invs = cell["invariants"]
            all_ok = bool(invs) and all(i["passed"] for i in invs)
            if cell["metric_value"] is None:
                exp_status = "PENDING_MEASUREMENT"
                exp_pend += 1
            elif all_ok:
                exp_status = "FEASIBLE_PASS"
                exp_feas += 1
            else:
                exp_status = "BRINED_INVARIANT_FAIL"
                exp_brined += 1
            assert cell["status"] == exp_status, (
                f"cell {cell['quad']} status={cell['status']} != derived {exp_status}"
            )
        assert cat["counts"]["feasible"] == exp_feas
        assert cat["counts"]["brined"] == exp_brined
        assert cat["counts"]["pending"] == exp_pend
        assert len(cat["nogoods"]) == exp_brined


def run_cli(emitter: pathlib.Path, args: list[str], expect_ok: bool = True) -> dict | None:
    proc = subprocess.run([str(emitter), "--tenet-vm", *args], capture_output=True, text=True, check=False)
    if expect_ok:
        assert proc.returncode == 0, f"CLI failed ({args}): rc={proc.returncode} stderr={proc.stderr}"
        return json.loads(proc.stdout)
    assert proc.returncode != 0, f"Expected CLI failure for {args}, got rc=0"
    return None


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: test_tenet_vm_schema.py <path-to-ingine-wave37-emit> [emit_out_dir]", file=sys.stderr)
        return 2
    emitter = pathlib.Path(sys.argv[1]).resolve()
    out_dir = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) >= 3 else None

    verify_zero_float_header()
    verify_prior_schemas_untouched()

    # Run companion Python atlas_flea_twin_gym.py self-test
    tg_proc = subprocess.run([sys.executable, "-B", "-W", "error", str(TWIN_GYM_PY)], capture_output=True, text=True, check=True)
    assert "ATLAS_FLEA_TWIN_GYM_SELF_TEST_OK" in tg_proc.stdout

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    scenarios: list[tuple[str, list[str]]] = [
        ("default_off", []),
        ("regime_split_rehab", ["--enabled", "1", "--scenario", "regime_split_rehab"]),
        ("toggle_off_flag", ["--scenario", "regime_split_rehab", "--enabled", "0"]),
        ("toggle_off_scenario", ["--enabled", "1", "--scenario", "toggle_off"]),
        ("is2_fsm_fault_probe", ["--enabled", "1", "--scenario", "is2_fsm_fault_probe"]),
        ("seam_decay_stress", ["--enabled", "1", "--scenario", "seam_decay_stress", "--seam-decay-shift", "3"]),
    ]

    valid_sample: dict | None = None
    for name, cli_args in scenarios:
        doc = run_cli(emitter, cli_args, expect_ok=True)
        assert doc is not None
        validator.validate(doc)
        assert doc["enabled"] is (name not in ("default_off", "toggle_off_flag", "toggle_off_scenario"))
        check_cross_field_invariants(doc)
        if name == "regime_split_rehab":
            valid_sample = doc
            assert doc["vm_telemetry"]["seam_rehab_ticks"] == 47
            assert doc["vm_telemetry"]["brines_q0"] == 3997
            assert doc["vm_telemetry"]["q0_zero_dilution_bleed_bits"] == 0.0
            assert doc["vm_telemetry"]["q0_gated_bleed_bits"] < 0.25
            assert doc["vm_telemetry"]["audit_invariants_ok"] is True
        elif name in ("default_off", "toggle_off_flag", "toggle_off_scenario"):
            assert doc["enabled"] is False
        elif name == "is2_fsm_fault_probe":
            assert doc["vm_telemetry"]["invariant_faults"] == 3
            assert doc["vm_telemetry"]["audit_invariants_ok"] is False
            cat0 = doc["twin_gym"]["categories"][0]
            assert cat0["counts"]["feasible"] == 2
            assert cat0["counts"]["brined"] == 2
            assert len(cat0["nogoods"]) == 2
            assert "47-tick" not in cat0["cells"][2]["mechanism"]
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"tenet_vm_{name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # Fail-closed CLI invalid inputs
    run_cli(emitter, ["--enabled", "maybe"], expect_ok=False)
    run_cli(emitter, ["--enabled", "1", "--enabled", "0"], expect_ok=False)
    run_cli(emitter, ["--scenario", "bogus"], expect_ok=False)
    run_cli(emitter, ["--seam-decay-shift", "0"], expect_ok=False)
    run_cli(emitter, ["--seam-decay-shift", "99"], expect_ok=False)
    run_cli(emitter, ["--ticks-phase-a", "5"], expect_ok=False)

    # Mutations must be rejected by the schema itself.
    assert valid_sample is not None
    neg_cases: list[tuple[str, callable]] = [
        ("default_on", lambda d: d.__setitem__("default_off", False)),
        ("sizeof_vm_wrong", lambda d: d.__setitem__("sizeof_vm_bytes", 1024)),
        ("zero_float_rtl_false", lambda d: d.__setitem__("zero_float_rtl", False)),
        ("certifies_zero_unknowns_true", lambda d: d.__setitem__("certifies_zero_unknowns", True)),
        ("audit_ok_with_faults", lambda d: d["vm_telemetry"].__setitem__("invariant_faults", 1)),
        (
            "crap_with_nonzero_gain",
            lambda d: (
                d["vm_telemetry"]["quads"][0].__setitem__("witness_state", "CRAP"),
                d["vm_telemetry"]["quads"][0].__setitem__("gain_q8", 128),
            ),
        ),
        (
            "crap_with_nonneutral_gated_p",
            lambda d: (
                d["vm_telemetry"]["quads"][0].__setitem__("witness_state", "CRAP"),
                d["vm_telemetry"]["quads"][0].__setitem__("gain_q8", 0),
                d["vm_telemetry"]["quads"][0].__setitem__("gated_p_q8", 200),
            ),
        ),
        ("regret_q12_out_of_range", lambda d: d["vm_telemetry"]["quads"][0].__setitem__("regret_q12", 70000)),
        ("toggle_off_nonzero_diff", lambda d: d.__setitem__("toggle_off_exact_diff", 1.0)),
        ("gpu_count_nonzero", lambda d: d.__setitem__("gpu_count", 1)),
        ("extra_field_rejected", lambda d: d.__setitem__("unknown_key", "boom")),
        (
            "feasible_pass_with_failed_invariant_rejected",
            lambda d: d["twin_gym"]["categories"][0]["cells"][2]["invariants"][2].__setitem__("passed", False),
        ),
        (
            "feasible_pass_with_empty_invariants_rejected",
            lambda d: d["twin_gym"]["categories"][0]["cells"][0].__setitem__("invariants", []),
        ),
    ]

    for label, mutator in neg_cases:
        bad = copy.deepcopy(valid_sample)
        mutator(bad)
        errs = list(validator.iter_errors(bad))
        assert errs, f"Negative schema vector unexpectedly PASSED: {label}"

    print(
        f"PASS: tenet_vm/v1 schema ({len(scenarios)}/{len(scenarios)} live CLI scenarios, "
        f"6/6 fail-closed CLI errors, {len(neg_cases)}/{len(neg_cases)} negative schema vectors, "
        f"zero_float_rtl=OK, twin_gym_self_test=OK, 11/11 prior schemas untouched, "
        f"schema_sha={sha256_file(SCHEMA_PATH)[:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
