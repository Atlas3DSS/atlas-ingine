#!/usr/bin/env python3
"""Draft 2020-12 JSON Schema & live C++20 CLI cross-parity tests for native JEPA seam."""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import tempfile

import jsonschema


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "jepa-seam.schema.json"


def _load_validator() -> jsonschema.Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _run_cli(cli: pathlib.Path, args: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(cli), *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    cli = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    validator = _load_validator()

    # 1. Validate canonical synthetic payloads against Draft 2020-12 schema
    model_sha = "1" * 64
    receipt_sha = "2" * 64
    valid_decision = {
        "schema": "atlas.jepa.v1",
        "modality": "image",
        "architecture": "looped_ternary",
        "task": "masked_prediction",
        "reference": "ingine_dense_ref",
        "challenger": "jepa_lt_v1",
        "evidence": "T",
        "selected": "jepa_lt_v1",
        "model_sha256": model_sha,
        "receipt_sha256": receipt_sha,
        "live_activation": False,
    }
    validator.validate(valid_decision)

    valid_context = {
        "schema": "atlas.jepa.context.v1",
        "model_sha256": model_sha,
        "visible": list(range(28)),
        "query": list(range(28, 64)),
        "pixels": [[((i * 7 + k * 3) & 0xFF) for k in range(48)] for i in range(28)],
    }
    validator.validate(valid_context)

    # Exact Python reference SHA-256 matching C++20 probe predictor (exact dyadic FP32)
    ctx_f32 = []
    for i in range(28):
        base = valid_context["pixels"][i][0] / 256.0
        for d in range(192):
            ctx_f32.append(base + d / 1024.0)
    pred_f32 = []
    for q in range(36):
        base = valid_context["query"][q] / 64.0
        for d in range(192):
            pred_f32.append(base - d / 1024.0)

    ctx_bytes = struct.pack(f"<{len(ctx_f32)}f", *ctx_f32)
    pred_bytes = struct.pack(f"<{len(pred_f32)}f", *pred_f32)
    ctx_sha = hashlib.sha256(ctx_bytes).hexdigest()
    pred_sha = hashlib.sha256(pred_bytes).hexdigest()

    valid_prediction = {
        "schema": "atlas.jepa.prediction.v1",
        "model_sha256": model_sha,
        "context_shape": [28, 192],
        "prediction_shape": [36, 192],
        "dtype": "float32",
        "context_sha256": ctx_sha,
        "prediction_sha256": pred_sha,
    }
    validator.validate(valid_prediction)

    # 2. Negative schema checks
    bad_live = dict(valid_decision, live_activation=True)
    try:
        validator.validate(bad_live)
        raise AssertionError("live_activation=True must fail schema")
    except jsonschema.ValidationError:
        pass

    bad_extra = dict(valid_prediction, raw_tensor=[0.0])
    try:
        validator.validate(bad_extra)
        raise AssertionError("raw_tensor key must fail schema")
    except jsonschema.ValidationError:
        pass

    # 3. Live C++20 CLI parity checks
    jepa_gym_snap = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if cli is not None:
        # Default OFF probe
        r_off = _run_cli(cli, ["--jepa-seam-probe"])
        if r_off.returncode != 0:
            raise AssertionError(r_off.stderr)
        p_off = json.loads(r_off.stdout)
        if not (p_off["default_off"] is True and p_off["toggle_off_exact_diff"] == 0.0):
            raise AssertionError
        if p_off["private_eval_enabled"] is not False:
            raise AssertionError
        if p_off["live_activation"] is not False:
            raise AssertionError
        if p_off["default_off_identity_preserved"] is not True:
            raise AssertionError
        if p_off["predictor_invoked"] is not False:
            raise AssertionError
        if p_off["prediction"] is not None:
            raise AssertionError
        if p_off["raw_tensors_on_telemetry"] is not False:
            raise AssertionError
        for item in p_off["decisions"]:
            validator.validate(item["wire_decision"])
            if item["effective_selected"] != item["wire_decision"]["reference"]:
                raise AssertionError
            if item["used_challenger"] is not False:
                raise AssertionError

        for flags in (["--enabled", "maybe"], ["--enabled", "1", "--enabled", "0"]):
            if _run_cli(cli, ["--jepa-seam-probe", *flags]).returncode == 0:
                raise AssertionError(f"Ambiguous activation accepted: {flags}")

        # Opt-in eval probe + exact byte-for-byte LE float32 SHA-256 cross-parity
        r_on = _run_cli(cli, ["--jepa-seam-probe", "--enabled", "1"])
        if r_on.returncode != 0:
            raise AssertionError(r_on.stderr)
        p_on = json.loads(r_on.stdout)
        if p_on["private_eval_enabled"] is not True:
            raise AssertionError
        if p_on["live_activation"] is not False:
            raise AssertionError
        if p_on["predictor_invoked"] is not True:
            raise AssertionError
        validator.validate(p_on["prediction"])
        if p_on["prediction"]["context_sha256"] != ctx_sha:
            raise AssertionError(f"context_sha256 mismatch: cpp={p_on['prediction']['context_sha256']} py={ctx_sha}")
        if p_on["prediction"]["prediction_sha256"] != pred_sha:
            raise AssertionError(f"prediction_sha256 mismatch: cpp={p_on['prediction']['prediction_sha256']} py={pred_sha}")

        # Decode stdin roundtrip + negative rejection
        r_dec = _run_cli(cli, ["--jepa-decision-decode-stdin"], json.dumps(valid_decision))
        if r_dec.returncode != 0:
            raise AssertionError(r_dec.stderr)
        if json.loads(r_dec.stdout) != valid_decision:
            raise AssertionError

        r_bad = _run_cli(cli, ["--jepa-decision-decode-stdin"], json.dumps(bad_live))
        if r_bad.returncode == 0:
            raise AssertionError("C++20 CLI must reject live_activation=True")

        r_ctx = _run_cli(cli, ["--jepa-context-decode-stdin"], json.dumps(valid_context))
        if r_ctx.returncode != 0:
            raise AssertionError(r_ctx.stderr)
        if json.loads(r_ctx.stdout) != valid_context:
            raise AssertionError

        # Hash raw LE float32 binary files via CLI and verify exact match
        with tempfile.TemporaryDirectory() as td:
            c_path = pathlib.Path(td) / "ctx.f32"
            p_path = pathlib.Path(td) / "pred.f32"
            c_path.write_bytes(ctx_bytes)
            p_path.write_bytes(pred_bytes)
            r_hash = _run_cli(
                cli, ["--jepa-hash-f32-buffers", model_sha, str(c_path), str(p_path)]
            )
            if r_hash.returncode != 0:
                raise AssertionError(r_hash.stderr)
            out_pred = json.loads(r_hash.stdout)
            validator.validate(out_pred)
            if out_pred != valid_prediction:
                raise AssertionError

        # 4. Optional cross-parity against official immutable atlas-jepa/jepa-gym snapshot
        if jepa_gym_snap is not None:
            import os

            decisions = json.loads((jepa_gym_snap / "decisions.json").read_text(encoding="utf-8"))
            parity = json.loads((jepa_gym_snap / "parity.json").read_text(encoding="utf-8"))
            contexts = json.loads((jepa_gym_snap / "contexts.json").read_text(encoding="utf-8"))
            predictions = json.loads((jepa_gym_snap / "predictions.json").read_text(encoding="utf-8"))
            cost_cells = json.loads((jepa_gym_snap / "cost_cells.json").read_text(encoding="utf-8"))

            pinned_model = "fa41da08820ea01a19d9dcdd1a0699d22e75b6fb7dfe0df3c61bc9bdf3fadbda"
            if not (len(decisions) == 4 and len(parity["decision_pins"]) == 4):
                raise AssertionError
            if not (len(contexts) == 4 and len(predictions) == 4 and len(cost_cells) == 4):
                raise AssertionError

            for dec, pin in zip(decisions, parity["decision_pins"]):
                validator.validate(dec)
                canon = json.dumps(dec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                if hashlib.sha256(canon).hexdigest() != pin:
                    raise AssertionError
                r = _run_cli(
                    cli,
                    ["--jepa-decision-decode-stdin", "--pin-model", pinned_model, "--pin-decision", pin],
                    json.dumps(dec),
                )
                if r.returncode != 0:
                    raise AssertionError(f"decision pin check failed: {r.stderr}")
                if json.loads(r.stdout) != dec:
                    raise AssertionError
                # Wrong decision pin MUST fail closed
                r_bad_pin = _run_cli(
                    cli,
                    ["--jepa-decision-decode-stdin", "--pin-model", pinned_model, "--pin-decision", "0" * 64],
                    json.dumps(dec),
                )
                if r_bad_pin.returncode == 0:
                    raise AssertionError("wrong decision pin must fail closed")

            env = dict(os.environ)
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for idx, (ctx, exp_pred) in enumerate(zip(contexts, predictions)):
                validator.validate(ctx)
                validator.validate(exp_pred)
                rc = _run_cli(cli, ["--jepa-context-decode-stdin", "--pin-model", pinned_model], json.dumps(ctx))
                if rc.returncode != 0:
                    raise AssertionError(f"context {idx} C++ decode failed: {rc.stderr}")
                if json.loads(rc.stdout) != ctx:
                    raise AssertionError

                # Pipe context through pinned CPU jepa_gym.py stdin -> validate with C++20 prediction decoder!
                rg = subprocess.run(
                    [sys.executable, "-B", str(jepa_gym_snap / "jepa_gym.py")],
                    input=json.dumps(ctx),
                    text=True,
                    capture_output=True,
                    env=env,
                    check=False,
                )
                if rg.returncode != 0:
                    raise AssertionError(f"jepa_gym.py row {idx} failed: {rg.stderr}")
                got_pred = json.loads(rg.stdout)
                if got_pred != exp_pred:
                    raise AssertionError(f"row {idx} prediction mismatch")

                rp = _run_cli(cli, ["--jepa-prediction-decode-stdin", "--pin-model", pinned_model], rg.stdout)
                if rp.returncode != 0:
                    raise AssertionError(f"prediction {idx} C++ decode failed: {rp.stderr}")
                if json.loads(rp.stdout) != exp_pred:
                    raise AssertionError

            # Cross-validate cost_cells.json against locked atlas.learner.v1 schema if present in sibling worktree
            learner_schema = REPO_ROOT.parent / "atlas-learner-v1" / "schemas" / "atlas-learner.schema.json"
            if learner_schema.exists():
                lv = jsonschema.Draft202012Validator(json.loads(learner_schema.read_text(encoding="utf-8")))
                for cell in cost_cells:
                    lv.validate(cell)
                    if cell["scope"]["unit"] != "microseconds":
                        raise AssertionError
                    if cell["certifies_zero_unknowns"] is not False:
                        raise AssertionError

            # 5. Live C-ABI ctypes callback verification using yan's REAL Predictor().tensors()!
            lib_path = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
            if lib_path is not None:
                import ctypes
                import importlib.util
                import numpy as np

                os.environ["OPENBLAS_NUM_THREADS"] = "1"
                spec = importlib.util.spec_from_file_location("jepa_gym_real", jepa_gym_snap / "jepa_gym.py")
                jg_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(jg_mod)
                real_predictor = jg_mod.Predictor()

                lib = ctypes.CDLL(str(lib_path))
                CB_TYPE = ctypes.CFUNCTYPE(
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                )
                lib.ingine_jepa_execute_cpu_seam_c.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    CB_TYPE,
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                ]
                lib.ingine_jepa_execute_cpu_seam_c.restype = ctypes.c_int

                lib.ingine_jepa_resolve_decision_c.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                ]
                lib.ingine_jepa_resolve_decision_c.restype = ctypes.c_int

                calls = {"n": 0}

                @CB_TYPE
                def real_cb(ctx_ptr, ctx_len, out_ctx, ctx_cap, out_pred, pred_cap, _ud):
                    calls["n"] += 1
                    raw = ctypes.string_at(ctx_ptr, ctx_len)
                    c_arr, p_arr = real_predictor.tensors(raw)
                    c_flat = np.ascontiguousarray(c_arr, dtype="<f4").ravel()
                    p_flat = np.ascontiguousarray(p_arr, dtype="<f4").ravel()
                    if c_flat.size != ctx_cap or p_flat.size != pred_cap:
                        return 10
                    ctypes.memmove(out_ctx, c_flat.ctypes.data, c_flat.nbytes)
                    ctypes.memmove(out_pred, p_flat.ctypes.data, p_flat.nbytes)
                    return 0

                out_buf = ctypes.create_string_buffer(4096)
                pin_bytes = pinned_model.encode("ascii")

                # Verify OFF (callback NEVER invoked) and ON (real Predictor.tensors matches 4/4 exact SHA-256 pairs!)
                for idx, (ctx, exp_pred) in enumerate(zip(contexts, predictions)):
                    raw_ctx = json.dumps(ctx, separators=(",", ":")).encode("utf-8")
                    before = calls["n"]
                    rc_off = lib.ingine_jepa_execute_cpu_seam_c(
                        raw_ctx, len(raw_ctx), pin_bytes, 0, real_cb, None, out_buf, len(out_buf)
                    )
                    if not (rc_off == 0 and out_buf.value == b"null" and calls["n"] == before):
                        raise AssertionError(f"row {idx} OFF must not invoke real callback")

                    rc_on = lib.ingine_jepa_execute_cpu_seam_c(
                        raw_ctx, len(raw_ctx), pin_bytes, 1, real_cb, None, out_buf, len(out_buf)
                    )
                    if not (rc_on == 0 and calls["n"] == before + 1):
                        raise AssertionError(f"row {idx} ON failed rc={rc_on}")
                    got = json.loads(out_buf.value.decode("utf-8"))
                    validator.validate(got)
                    if got != exp_pred:
                        raise AssertionError(f"row {idx} C-ABI real callback hash mismatch: {got} != {exp_pred}")

                # Verify C-ABI outer decision resolver (OFF always reference; ON matches 4/4 T/F/B/U; wrong pin fails)
                sel_buf = ctypes.create_string_buffer(128)
                for dec, pin in zip(decisions, parity["decision_pins"]):
                    raw_dec = json.dumps(dec, separators=(",", ":")).encode("utf-8")
                    rc_off = lib.ingine_jepa_resolve_decision_c(
                        raw_dec, len(raw_dec), pin_bytes, pin.encode("ascii"), 0, sel_buf, len(sel_buf)
                    )
                    if not (rc_off == 0 and sel_buf.value.decode("utf-8") == dec["reference"]):
                        raise AssertionError
                    rc_on = lib.ingine_jepa_resolve_decision_c(
                        raw_dec, len(raw_dec), pin_bytes, pin.encode("ascii"), 1, sel_buf, len(sel_buf)
                    )
                    if not (rc_on == 0 and sel_buf.value.decode("utf-8") == dec["selected"]):
                        raise AssertionError
                    rc_bad = lib.ingine_jepa_resolve_decision_c(
                        raw_dec, len(raw_dec), pin_bytes, (b"0" * 64), 1, sel_buf, len(sel_buf)
                    )
                    if rc_bad == 0:
                        raise AssertionError("wrong decision pin must fail in C ABI")

                print(f"JEPA_C_ABI_REAL_PREDICTOR_PARITY_OK calls={calls['n']} rows=4/4 off_invocations=0")

            print(f"JEPA_GYM_SNAPSHOT_PARITY_OK rows={len(decisions)} model={pinned_model[:12]}")

    print("JEPA_SEAM_SCHEMA_AND_PARITY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
