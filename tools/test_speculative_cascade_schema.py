#!/usr/bin/env python3
"""S=0 Draft 2020-12 schema, CLI live-emitter, cross-field, and immutability verifier
for schemas/speculative-cascade.schema.json (speculative_cascade/v1).

CPU-only (0 GPUs), zero external API calls, zero pickle.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import subprocess
import sys

import jsonschema

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "speculative-cascade.schema.json"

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


def verify_prior_schemas_untouched() -> None:
    schemas_dir = REPO_ROOT / "schemas"
    for name, expected_prefix in LOCKED_PRIOR_SCHEMAS.items():
        p = schemas_dir / name
        if not (p.is_file()):
            raise AssertionError(f"Missing prior locked schema: {name}")
        got = sha256_file(p)
        if not (got.startswith(expected_prefix)):
            raise AssertionError(f"Locked schema mutated: {name} got={got[:12]} expected={expected_prefix}")


def check_cross_field_invariants(doc: dict) -> None:
    if doc["schema_version"] != "speculative_cascade/v1":
        raise AssertionError
    if doc["certifies_zero_unknowns"] is not False:
        raise AssertionError
    if doc["external_api_calls"] != 0:
        raise AssertionError
    if doc["zero_pickle"] is not True:
        raise AssertionError
    if doc["gpu_count"] != 0:
        raise AssertionError
    if doc["default_off"] is not True:
        raise AssertionError
    if doc["toggle_off_exact_diff"] != 0.0:
        raise AssertionError

    sc = doc["speculative_cascade"]
    if sc["cpu_tree_t8_accepted"] + sc["c_bar_escalated"] != sc["tokens_total"]:
        raise AssertionError
    if not (sc["exact_parity_verified"] == (sc["r_to_w_violations"] == 0)):
        raise AssertionError
    if sc["r_to_w_violations"] != 0:
        raise AssertionError
    if sc["m92_state"] == "ABSTAIN_OOD" or not doc["enabled"]:
        if sc["final_alpha"] != 0.0:
            raise AssertionError
        if sc["cpu_tree_t8_accepted"] != 0:
            raise AssertionError
        if sc["delta_bits"] != 0.0:
            raise AssertionError
        if sc["delta_bpt"] != 0.0:
            raise AssertionError
        if sc["r_to_w_violations"] != 0:
            raise AssertionError

    for row in sc["benchmark_matrix"]:
        if row["cpu_tree_t8_accepted"] + row["c_bar_escalated"] != row["tokens_total"]:
            raise AssertionError
        if not (row["exact_parity_verified"] == (row["r_to_w_violations"] == 0)):
            raise AssertionError
        if row["r_to_w_violations"] != 0:
            raise AssertionError

    bdi = doc["brine_domain_index"]
    if bdi["version_space_fences"]["all_type2_still_blocked"] is not True:
        raise AssertionError
    slot_ids = {s["slot_id"] for s in bdi["s0_unverified_slots"]}
    for req_id in (
        "SLOT_META_XR_GLASS_SPATIAL",
        "SLOT_BIOACOUSTIC_SPEECH_DIPHTHONG",
        "SLOT_CBAR_POST_SPRINT_GPU_DRAFTER",
    ):
        if req_id not in slot_ids:
            raise AssertionError(f"Missing locked S0_UNVERIFIED_SLOT: {req_id}")
    for t8 in bdi["smash_t8_slots"]:
        if not (0 <= t8["rent_bytes"] <= 256):
            raise AssertionError
        if t8["template_id"] == "REJECTED_NO_SIMPLE_TEMPLATE":
            if not (t8["admitted"] is False and t8["rent_bytes"] == 0):
                raise AssertionError

    dvm = doc["dominator_vm_and_knees"]
    if not (len(dvm["nodes"]) <= 64):
        raise AssertionError
    if not (dvm["cost_saved_pct"] >= 74.0):
        raise AssertionError
    for nd in dvm["nodes"]:
        if nd["is_proven_law"] or not nd["has_m08_verifier"]:
            if nd["hunt_score"] != 0.0:
                raise AssertionError


def run_cli(emitter: pathlib.Path, args: list[str], expect_ok: bool = True) -> dict | None:
    proc = subprocess.run([str(emitter), "--speculative-cascade", *args], capture_output=True, text=True, check=False)
    if expect_ok:
        if proc.returncode != 0:
            raise AssertionError(f"CLI failed ({args}): rc={proc.returncode} stderr={proc.stderr}")
        return json.loads(proc.stdout)
    if proc.returncode == 0:
        raise AssertionError(f"Expected CLI failure for {args}, got rc=0")
    return None


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: test_speculative_cascade_schema.py <path-to-ingine-wave37-emit> [emit_out_dir]", file=sys.stderr)
        return 2
    emitter = pathlib.Path(sys.argv[1]).resolve()
    out_dir = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) >= 3 else None

    verify_prior_schemas_untouched()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    scenarios: list[tuple[str, list[str]]] = [
        ("default_off", []),
        ("code_enabled", ["--profile", "code"]),
        ("prose_default", ["--profile", "prose"]),
        ("structured_json", ["--profile", "structured_json"]),
        ("ood_white_noise", ["--profile", "ood_white_noise"]),
        ("ood_stealth_scrambled", ["--profile", "ood_stealth_scrambled"]),
        ("diphthong_seam", ["--profile", "diphthong_seam"]),
        ("toggle_off_code", ["--profile", "code", "--enabled", "0"]),
        (
            "custom_knees",
            [
                "--profile",
                "code",
                "--warm-rel-bpt-thresh",
                "0.05",
                "--recal-lr",
                "0.0",
                "--type4-min-mi-bits",
                "3.9",
                "--max-draft-k",
                "6",
            ],
        ),
    ]

    valid_sample: dict | None = None
    for name, cli_args in scenarios:
        if name not in ("default_off", "toggle_off_code"):
            cli_args = ["--enabled", "1", *cli_args]
        doc = run_cli(emitter, cli_args, expect_ok=True)
        if doc is None:
            raise AssertionError
        validator.validate(doc)
        if not (doc["enabled"] is (name not in ("default_off", "toggle_off_code"))):
            raise AssertionError
        check_cross_field_invariants(doc)
        if name == "code_enabled":
            valid_sample = doc
            if doc["speculative_cascade"]["m92_state"] != "IN_DOMAIN":
                raise AssertionError
        elif name in ("default_off", "ood_white_noise", "ood_stealth_scrambled", "toggle_off_code"):
            if doc["speculative_cascade"]["m92_state"] != "ABSTAIN_OOD":
                raise AssertionError
        elif name == "custom_knees":
            kd = doc["dominator_vm_and_knees"]["knee_dials"]
            if kd["warm_rel_bpt_thresh"] != 0.05:
                raise AssertionError
            if kd["recal_lr"] != 0.0:
                raise AssertionError
            if kd["type4_min_mi_bits"] != 3.9:
                raise AssertionError
            if doc["speculative_cascade"]["final_alpha"] != 0.5:
                raise AssertionError
            if doc["brine_domain_index"]["brine_bins"]["type4_diphthong_seam"][0]["status"] != "BRINED_FAKE_SEAM":
                raise AssertionError
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"speculative_cascade_{name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # Fail-closed CLI invalid inputs
    run_cli(emitter, ["--enabled", "maybe"], expect_ok=False)
    run_cli(emitter, ["--enabled", "1", "--enabled", "0"], expect_ok=False)
    run_cli(emitter, ["--profile", "invalid_xyz"], expect_ok=False)
    run_cli(emitter, ["--recal-lr", "2.5"], expect_ok=False)
    run_cli(emitter, ["--warm-rel-bpt-thresh", "9.9"], expect_ok=False)
    run_cli(emitter, ["--type4-min-mi-bits", "-0.5"], expect_ok=False)
    run_cli(emitter, ["--max-draft-k", "64"], expect_ok=False)

    # Mutations must be rejected by the schema itself.
    if valid_sample is None:
        raise AssertionError
    neg_cases: list[tuple[str, callable]] = [
        ("default_on", lambda d: d.__setitem__("default_off", False)),
        ("r_to_w_1_with_exact_true", lambda d: d["speculative_cascade"].__setitem__("r_to_w_violations", 1)),
        (
            "abstain_with_nonzero_alpha",
            lambda d: (
                d["speculative_cascade"].__setitem__("m92_state", "ABSTAIN_OOD"),
                d["speculative_cascade"].__setitem__("final_alpha", 0.25),
            ),
        ),
        (
            "abstain_with_accepted_tokens",
            lambda d: (
                d["speculative_cascade"].__setitem__("m92_state", "ABSTAIN_OOD"),
                d["speculative_cascade"].__setitem__("final_alpha", 0.0),
                d["speculative_cascade"].__setitem__("delta_bits", 0.0),
                d["speculative_cascade"].__setitem__("delta_bpt", 0.0),
                d["speculative_cascade"].__setitem__("cpu_tree_t8_accepted", 7),
            ),
        ),
        ("toggle_off_nonzero_delta", lambda d: d.__setitem__("enabled", False)),
        ("rent_exceeds_256b", lambda d: d["brine_domain_index"]["smash_t8_slots"][0].__setitem__("rent_bytes", 512)),
        (
            "rejected_t8_marked_admitted",
            lambda d: (
                d["brine_domain_index"]["smash_t8_slots"][-1].__setitem__("template_id", "REJECTED_NO_SIMPLE_TEMPLATE"),
                d["brine_domain_index"]["smash_t8_slots"][-1].__setitem__("admitted", True),
            ),
        ),
        (
            "proven_law_nonzero_score",
            lambda d: d["dominator_vm_and_knees"]["nodes"][0].__setitem__("hunt_score", 0.42),
        ),
        ("certifies_zero_unknowns_true", lambda d: d.__setitem__("certifies_zero_unknowns", True)),
        ("gpu_count_nonzero", lambda d: d.__setitem__("gpu_count", 1)),
        ("additional_property_rejected", lambda d: d.__setitem__("unexpected_field", 123)),
    ]

    for label, mutator in neg_cases:
        bad = copy.deepcopy(valid_sample)
        mutator(bad)
        errs = list(validator.iter_errors(bad))
        if not (errs):
            raise AssertionError(f"Negative schema vector unexpectedly PASSED: {label}")

    print(
        f"PASS: speculative_cascade/v1 schema ({len(scenarios)}/{len(scenarios)} live CLI scenarios, "
        f"7/7 fail-closed CLI errors, {len(neg_cases)}/{len(neg_cases)} negative schema vectors, "
        f"11/11 prior schemas byte-exact untouched, schema_sha={sha256_file(SCHEMA_PATH)[:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
