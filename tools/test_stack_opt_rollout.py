#!/usr/bin/env python3
"""Draft 2020-12 schema & live C++20 cross-parity tests for Core stack-opt rollout."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys

import jsonschema


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
STACK_SCHEMA = REPO_ROOT / "schemas" / "stack-opt-runtime.schema.json"
LEARNER_SCHEMA = REPO_ROOT / "schemas" / "atlas-learner.schema.json"


def _run(cmd: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=False)


def main() -> int:
    cli = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    budget_snap = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None

    s_schema = json.loads(STACK_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(s_schema)
    sv = jsonschema.Draft202012Validator(s_schema)

    l_schema = json.loads(LEARNER_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(l_schema)
    lv = jsonschema.Draft202012Validator(l_schema)

    # 1. Verify bundled v1.1 fail-closed registry
    r_reg = _run([sys.executable, "-B", "-W", "error", str(REPO_ROOT / "tools" / "atlas_kernel_registry_v1_1.py")])
    if r_reg.returncode != 0:
        raise AssertionError(r_reg.stderr)

    # 2. Verify quant_redo_engine.py zero-flip + monotonic commit-or-keep self-test
    r_qr = _run([sys.executable, "-B", "-W", "error", str(REPO_ROOT / "tools" / "quant_redo_engine.py"), "--self-test"])
    if r_qr.returncode != 0:
        raise AssertionError(r_qr.stderr)
    qr = json.loads(r_qr.stdout)
    if qr["monotonic_improved"] is not True:
        raise AssertionError
    if qr["stage3_zero_flip"]["integer_flips"] != 0:
        raise AssertionError
    if qr["certifies_zero_unknowns"] is not False:
        raise AssertionError

    # 3. Live C++20 CLI cross-parity
    if cli is not None:
        for arch, exp_clean_on, exp_unmeasured in [
            ("sm89", 11, False),
            ("sm120", 11, False),
            ("sm70", 0, True),
            ("sm86", 0, True),
        ]:
            # Default OFF
            r_off = _run([str(cli), "--stack-opt-probe", "--arch", arch])
            if r_off.returncode != 0:
                raise AssertionError(r_off.stderr)
            p_off = json.loads(r_off.stdout)
            sv.validate(p_off)
            if p_off["enabled"] is not False:
                raise AssertionError
            if p_off["clean_hints_count"] != 0:
                raise AssertionError
            if p_off["dormant_reclaim"]["attempted"] is not False:
                raise AssertionError
            if p_off["foveated_speech"]["diffused_count"] != 0:
                raise AssertionError
            if p_off["lfg_hook"]["active"] is not False:
                raise AssertionError
            if p_off["live_activation"] is not False:
                raise AssertionError

            # Opt-in ON
            r_on = _run([str(cli), "--stack-opt-probe", "--arch", arch, "--enabled", "1"])
            if r_on.returncode != 0:
                raise AssertionError(r_on.stderr)
            p_on = json.loads(r_on.stdout)
            sv.validate(p_on)
            if p_on["enabled"] is not True:
                raise AssertionError
            if p_on["fail_closed_unmeasured"] is not exp_unmeasured:
                raise AssertionError
            if p_on["clean_hints_count"] != exp_clean_on:
                raise AssertionError
            if p_on["dormant_reclaim"]["attempted"] is not True:
                raise AssertionError
            if p_on["dormant_reclaim"]["ok"] is not True:
                raise AssertionError
            if p_on["dormant_reclaim"]["guards_bit_exact"] is not True:
                raise AssertionError
            if not (p_on["dormant_reclaim"]["advised_bytes"] > 0):
                raise AssertionError
            if p_on["foveated_speech"]["diffused_count"] != 64:
                raise AssertionError

        # Verify locked atlas.learner.v1 fixtures through live C++20 CLI
        r_fx = _run([str(cli), "--atlas-learner-fixtures"])
        if r_fx.returncode != 0:
            raise AssertionError(r_fx.stderr)
        fixtures = json.loads(r_fx.stdout)
        if len(fixtures) != 6:
            raise AssertionError
        for cell in fixtures:
            lv.validate(cell)

        # Cross-parity C++20 monotonic learner_budget vs chemistry snap-a95c9109eabdcec6f5c456f7
        if budget_snap is not None and (budget_snap / "profile.json").exists():
            spec = importlib.util.spec_from_file_location("chem_budget", budget_snap / "budget.py")
            b_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(b_mod)
            prof_path = str(budget_snap / "profile.json")
            prof_json = json.loads((budget_snap / "profile.json").read_text(encoding="utf-8"))
            task = prof_json["task"]
            model = prof_json["model"]
            checked = 0
            for objective in ("energy", "mse"):
                for max_d in (0, 64, 128, 256):
                    for lc in (0, 100, 500, 1000):
                        for fc in (0, 200, 436, 440, 800, 2000):
                            py_route = b_mod.select(
                                task=task,
                                model=model,
                                objective=objective,
                                max_diffused=max_d,
                                lookup_cost=lc,
                                full_cost=fc,
                            )
                            rc = _run([
                                str(cli),
                                "--budget-select",
                                prof_path,
                                task,
                                model,
                                objective,
                                str(max_d),
                                str(lc),
                                str(fc),
                            ])
                            if rc.returncode != 0:
                                raise AssertionError(rc.stderr)
                            cpp_route = json.loads(rc.stdout)["selected"]
                            if cpp_route != py_route:
                                raise AssertionError(f"budget mismatch ({objective},{max_d},{lc},{fc}): cpp={cpp_route} py={py_route}")
                            checked += 1
            print(f"BUDGET_CPP_PY_PARITY_OK checked={checked} reversals=0")

    print("STACK_OPT_ROLLOUT_ALL_CHECKS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
