#!/usr/bin/env python3
"""S=0 Draft 2020-12 schema, verbatim Chemistry reference parity, live C++20 CLI parity,
hostile negative mutation, and locked-schema immutability verifier for atlas.learner.v1.

CPU-only (0 GPUs), zero external API calls, zero pickle, zero live traffic activation.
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
SCHEMA_PATH = REPO_ROOT / "schemas" / "atlas-learner.schema.json"
REF_DIR = REPO_ROOT / "tools" / "atlas_learner_ref"

sys.path.insert(0, str(REF_DIR))
import atlas_learner  # noqa: E402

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

EXPECTED_SNAPSHOT_SHA256 = "1a915cf4fa71028ec32830252ec7b8fcc1361096d91c408c8bc6363a35f5b34d"
EXPECTED_REF_SHA256 = {
    "README.md": "a49450fa5b150390dcd3ba2b52b4847edace3d400f6ad0dc37b1eaa55f80e26f",
    "atlas_learner.py": "6f6206d1a40f2bb441cd975f2a2a0ba859255e4159102b466c08f541709927b2",
    "fixtures.json": "ae11ead36959b7e0bfadfaf7a2fd88e8695ad4e3fdc7178b1ca8b839c23e1bb6",
    "test_learner.py": "095fe75349d62c4716b733fc0468015fa0811681f55009de8019219b48618bf8",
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
            raise AssertionError(f"Locked schema mutated: {name} got={got[:12]} exp={expected_prefix}")


def verify_verbatim_chemistry_reference() -> None:
    for name, exp_sha in EXPECTED_REF_SHA256.items():
        p = REF_DIR / name
        if not (p.is_file()):
            raise AssertionError(f"Missing verbatim chemistry reference: {name}")
        got = sha256_file(p)
        if got != exp_sha:
            raise AssertionError(f"Reference mismatch on {name}: got={got} exp={exp_sha}")
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-m", "unittest", "discover", "-s", str(REF_DIR), "-p", "test_*.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Upstream test_learner.py failed: {proc.stderr}")
    if not ("Ran 10 tests" in proc.stderr and "OK" in proc.stderr):
        raise AssertionError


def run_cli(emitter: pathlib.Path, args: list[str], stdin_data: str | None = None, expect_ok: bool = True) -> str:
    proc = subprocess.run(
        [str(emitter), *args],
        input=stdin_data,
        capture_output=True,
        text=True,
        check=False,
    )
    if expect_ok:
        if proc.returncode != 0:
            raise AssertionError(f"CLI failed ({args}): rc={proc.returncode} stderr={proc.stderr}")
        return proc.stdout
    if proc.returncode == 0:
        raise AssertionError(f"Expected CLI failure for {args}, got rc=0 stdout={proc.stdout[:200]}")
    return proc.stderr


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: test_atlas_learner_schema.py <path-to-ingine-wave37-emit> [emit_out_dir]", file=sys.stderr)
        return 2
    emitter = pathlib.Path(sys.argv[1]).resolve()
    out_dir = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) >= 3 else None

    verify_prior_schemas_untouched()
    verify_verbatim_chemistry_reference()

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    ref_fixtures = json.loads((REF_DIR / "fixtures.json").read_text(encoding="utf-8"))
    if len(ref_fixtures) != 6:
        raise AssertionError

    # 1. C++20 CLI --atlas-learner-fixtures MUST match chemistry fixtures.json identically.
    cpp_fixtures_raw = run_cli(emitter, ["--atlas-learner-fixtures"], expect_ok=True)
    cpp_fixtures = json.loads(cpp_fixtures_raw)
    if cpp_fixtures != ref_fixtures:
        raise AssertionError("C++ fixtures diverge from the pinned reference")

    for idx, fix in enumerate(cpp_fixtures):
        validator.validate(fix)
        # Strict literal bool check (preflight compatibility catch)
        for bk in ("support", "opposition", "all_positive", "certifies_zero_unknowns"):
            if type(fix[bk]) is not bool:
                raise AssertionError(f"Fixture {idx} field {bk} is not literal bool")
        # Python decode() parity
        if atlas_learner.decode(json.dumps(fix)) != fix:
            raise AssertionError
        # C++ decode-stdin parity
        cpp_dec = json.loads(run_cli(emitter, ["--atlas-learner-decode-stdin"], stdin_data=json.dumps(fix)))
        if cpp_dec != fix:
            raise AssertionError
        # C++ cell-stdin parity from raw {scope, samples}
        raw_in = {
            "scope": fix["scope"],
            "samples": [{"seed": r["seed"], "x": r["x"], "y": r["y"]} for r in fix["samples"]],
        }
        cpp_built = json.loads(run_cli(emitter, ["--atlas-learner-cell-stdin"], stdin_data=json.dumps(raw_in)))
        if cpp_built != fix:
            raise AssertionError
        if atlas_learner.cell(raw_in) != fix:
            raise AssertionError

    # 2. Pivot-vs-straight multi-step path_delta parity (no 45-degree slope cutoff).
    scope0 = ref_fixtures[0]["scope"]
    pivot_steps = [{"dx": 1, "dy": 4}, {"dx": 7, "dy": 2}]
    for steps in (pivot_steps[:1], pivot_steps, pivot_steps + [{"dx": 0, "dy": 2}]):
        py_res = atlas_learner.path_delta(scope0, 1, steps)
        cpp_res = json.loads(
            run_cli(
                emitter,
                ["--atlas-learner-path-delta-stdin"],
                stdin_data=json.dumps({"scope": scope0, "seed": 1, "steps": steps}),
            )
        )
        if cpp_res != py_res:
            raise AssertionError
        validator.validate(cpp_res)
        if atlas_learner.decode(json.dumps(cpp_res)) != cpp_res:
            raise AssertionError

    # Overflow path_delta rejected by both Python and C++.
    run_cli(
        emitter,
        ["--atlas-learner-path-delta-stdin"],
        stdin_data=json.dumps({"scope": scope0, "seed": 1, "steps": [{"dx": atlas_learner.MAX, "dy": 0}] * 2}),
        expect_ok=False,
    )

    # 3. Consumer ephemeral runtime probes: Ingine, Omni by Atlas, ZeroChrome (OFF default + opt-in ON).
    for consumer in ("ingine", "omni", "zerochrome"):
        for enabled_flag in ("0", "1"):
            probe_raw = run_cli(
                emitter,
                ["--atlas-learner-ephemeral-probe", "--consumer", consumer, "--enabled", enabled_flag],
            )
            probe = json.loads(probe_raw)
            if probe["wire_schema"] != "atlas.learner.v1":
                raise AssertionError
            if hashlib.sha256(probe["upstream_snapshot"].encode()).hexdigest() != EXPECTED_SNAPSHOT_SHA256:
                raise AssertionError("Learner provenance differs from the pinned reference")
            if probe["default_enabled"] is not False:
                raise AssertionError
            if probe["live_traffic_activation"] is not False:
                raise AssertionError
            if probe["persistence"] != "none":
                raise AssertionError
            if probe["certifies_zero_unknowns"] is not False:
                raise AssertionError
            if probe["gpu_count"] != 0:
                raise AssertionError
            if probe["external_api_calls"] != 0:
                raise AssertionError
            for cell_key in ("step1_pivot_cell", "full_pivot_cell"):
                validator.validate(probe[cell_key])
                if atlas_learner.decode(json.dumps(probe[cell_key])) != probe[cell_key]:
                    raise AssertionError
            if enabled_flag == "0":
                if probe["trace"]["tick0_observed"] is not False:
                    raise AssertionError
                if probe["trace"]["retained_signs_at_tick2"] != 0:
                    raise AssertionError
            else:
                if probe["trace"]["tick0_observed"] is not True:
                    raise AssertionError
                if probe["trace"]["tick1_observed"] is not True:
                    raise AssertionError
                if probe["trace"]["retained_signs_at_tick2"] != 2:
                    raise AssertionError
                if probe["trace"]["post_disconnect_enabled"] is not False:
                    raise AssertionError
                if probe["trace"]["post_disconnect_retained_signs"] != 0:
                    raise AssertionError
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"atlas_learner_probe_{consumer}_en{enabled_flag}.json").write_text(
                    json.dumps(probe, indent=2) + "\n", encoding="utf-8"
                )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "atlas_learner_fixtures.json").write_text(
            json.dumps(cpp_fixtures, indent=2) + "\n", encoding="utf-8"
        )

    # 4. Hostile negative Draft 2020-12 schema vectors (MUST reject!).
    valid_s0 = ref_fixtures[0]
    schema_neg_cases: list[tuple[str, callable]] = [
        ("support_int_not_bool", lambda d: d.__setitem__("support", 1)),
        ("opposition_int_not_bool", lambda d: d.__setitem__("opposition", 0)),
        ("certifies_zero_unknowns_true", lambda d: d.__setitem__("certifies_zero_unknowns", True)),
        ("wrong_schema_id", lambda d: d.__setitem__("schema", "atlas.learner.v2")),
        ("extra_root_key", lambda d: d.__setitem__("extra", "boom")),
        ("missing_scope_key", lambda d: d["scope"].pop("anchor")),
        ("bad_scope_ascii_id", lambda d: d["scope"].__setitem__("task", "a/b")),
        ("scope_id_65_chars", lambda d: d["scope"].__setitem__("task", "x" * 65)),
        ("sample_x_overflow", lambda d: d["samples"][0].__setitem__("x", atlas_learner.MAX + 1)),
        ("sample_seed_negative", lambda d: d["samples"][0].__setitem__("seed", -1)),
        ("state_mismatch_T_to_F", lambda d: d.__setitem__("state", "F")),
        ("empty_samples_nonnull_floor", lambda d: (d.__setitem__("samples", []), d.__setitem__("floor", 0))),
        ("floor_zero_with_all_positive_true", lambda d: (d.__setitem__("floor", 0), d.__setitem__("all_positive", True))),
        ("floor_pos_with_all_positive_false", lambda d: d.__setitem__("all_positive", False)),
    ]
    for label, mutator in schema_neg_cases:
        bad = copy.deepcopy(valid_s0)
        mutator(bad)
        errs = list(validator.iter_errors(bad))
        if not (errs):
            raise AssertionError(f"Negative schema vector unexpectedly PASSED: {label}")
        # C++ decode-stdin MUST also reject every single one!
        run_cli(emitter, ["--atlas-learner-decode-stdin"], stdin_data=json.dumps(bad), expect_ok=False)

    # 5. Wire-level hostile payloads rejected by BOTH Python decode() AND C++ --atlas-learner-decode-stdin.
    raw_s0 = json.dumps(valid_s0)
    wire_neg_cases = [
        ("dup_scope_key", raw_s0.replace('"scope":', '"scope":0,"scope":')),
        ("support_1_raw", raw_s0.replace('"support": true', '"support": 1')),
        ("floor_float_2_0", raw_s0.replace('"floor": 2', '"floor": 2.0')),
        ("truncated", raw_s0[:-1]),
        ("trailing_array", raw_s0 + "[]"),
        ("ref_equals_challenger", json.dumps(dict(valid_s0, scope=dict(valid_s0["scope"], reference="B")))),
        (
            "duplicate_seeds",
            json.dumps(
                dict(
                    valid_s0,
                    samples=[valid_s0["samples"][0], dict(valid_s0["samples"][0])],
                )
            ),
        ),
        ("over_131072_bytes", " " * 131073),
    ]
    for label, raw_bad in wire_neg_cases:
        try:
            atlas_learner.decode(raw_bad)
            raise AssertionError(f"Python decode unexpectedly accepted: {label}")
        except ValueError:
            pass
        run_cli(emitter, ["--atlas-learner-decode-stdin"], stdin_data=raw_bad, expect_ok=False)

    # Fail-closed CLI flag errors
    run_cli(emitter, ["--atlas-learner-ephemeral-probe", "--consumer", "bogus"], expect_ok=False)
    run_cli(emitter, ["--atlas-learner-ephemeral-probe", "--enabled", "maybe"], expect_ok=False)

    print(
        f"PASS: atlas.learner.v1 schema & C++20/Python cross-parity "
        f"(6/6 sealed fixtures exact, 3/3 pivot path_delta exact, 6/6 consumer ephemeral probes [ingine,omni,zerochrome] OK, "
        f"{len(schema_neg_cases)}/{len(schema_neg_cases)} negative schema vectors + "
        f"{len(wire_neg_cases)}/{len(wire_neg_cases)} hostile wire payloads rejected, "
        f"10/10 upstream test_learner.py OK, 11/11 prior schemas untouched, "
        f"schema_sha={sha256_file(SCHEMA_PATH)[:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
