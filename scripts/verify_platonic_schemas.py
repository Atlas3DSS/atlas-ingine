#!/usr/bin/env python3
"""Draft 2020-12 schema & C++20 emitter parity verifier for platonic_catalog/v1 & platonic_controls/v1.

Validates:
  1. Both schemas are valid Draft 2020-12 meta-schemas (zero mutations to sealed schemas).
  2. Live C++20 `ingine-wave37-emit --platonic-catalog` and `--platonic-controls` outputs
     pass Draft 2020-12 validation across hardware profiles, FM stations, Monkey-Ball modes,
     and tokenizer options under strict allow_nan=False parsing.
  3. Hostile negative payloads fail closed on every guard (full_weight_verified without SHA,
     queued pack with default_download_ready=true, belnap_bits != monkey_ball_mode prefix,
     flips_count==0 with non-null reason, ddb_revisit_violations>0 without REVISIT_VIOLATION_WALL,
     external_api_calls!=0, certifies_zero_unknowns=true, additionalProperties).
  4. Optional live Wave-2 multiscript tokenizer (`platonic_multiscript_v2_fixed.json`) inspects
     cleanly with exact SHA-256 and zero byte errors.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import unittest
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "schemas"
CATALOG_SCHEMA_PATH = SCHEMAS_DIR / "platonic-catalog.schema.json"
CONTROLS_SCHEMA_PATH = SCHEMAS_DIR / "platonic-controls.schema.json"


def _strict_loads(text: str) -> Any:
    def _reject(c: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {c}")

    return json.loads(text, parse_constant=_reject)


def _load_validator(path: Path) -> Draft202012Validator:
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


class TestPlatonicSchemasAndCppEmitters(unittest.TestCase):
    emitter_bin: Path
    live_multiscript_tok: Path | None = None
    v_cat: Draft202012Validator
    v_ctl: Draft202012Validator

    @classmethod
    def setUpClass(cls) -> None:
        cls.v_cat = _load_validator(CATALOG_SCHEMA_PATH)
        cls.v_ctl = _load_validator(CONTROLS_SCHEMA_PATH)

    def _run_emitter(self, args: list[str]) -> dict[str, Any]:
        proc = subprocess.run([str(self.emitter_bin), *args], text=True, capture_output=True, check=False)
        self.assertEqual(proc.returncode, 0, f"emitter failed rc={proc.returncode}: {proc.stderr}")
        return _strict_loads(proc.stdout)

    def test_cpp_platonic_catalog_profiles_pass_schema(self) -> None:
        queries = [
            ["--platonic-catalog"],
            ["--platonic-catalog", "--vram-gb", "6", "--sm", "86", "--family", "gemma4"],
            ["--platonic-catalog", "--vram-gb", "32", "--sm", "70", "--family", "qwen3_5", "--multiscript"],
            ["--platonic-catalog", "--vram-gb", "96", "--sm", "120", "--static-params-m", "20.5"],
        ]
        for q in queries:
            obj = self._run_emitter(q)
            self.assertEqual(list(self.v_cat.iter_errors(obj)), [], f"catalog failed for {q}")

        g4 = self._run_emitter(["--platonic-catalog", "--vram-gb", "6", "--sm", "86", "--family", "gemma4"])
        self.assertEqual(g4["suggestions"][0]["recommended_quant"], "balanced_awq_int4_g64")
        self.assertEqual(g4["suggestions"][0]["belnap"], "00")

        q35_ada = self._run_emitter(["--platonic-catalog", "--vram-gb", "24", "--sm", "89", "--family", "qwen3_5"])
        self.assertEqual(q35_ada["suggestions"][0]["recommended_quant"], "fp8_e4m3")

        dino = self._run_emitter(["--platonic-catalog", "--vram-gb", "24", "--sm", "89", "--family", "vit_dinov3"])
        self.assertEqual(dino["suggestions"][0]["pack_status"], "full_weight_verified")
        self.assertEqual(dino["suggestions"][0]["belnap"], "10")

        ms = self._run_emitter(["--platonic-catalog", "--vram-gb", "32", "--sm", "70", "--family", "qwen3_5", "--multiscript"])
        self.assertEqual(ms["suggestions"][0]["recommended_tokenizer"], "platonic_multiscript_v2")

    def test_cpp_platonic_controls_presets_pass_schema(self) -> None:
        cases = [
            ["--platonic-controls", "--frequency-mhz", "88.1", "--monkey-ball-mode", "00_neither",
             "--model-size", "nano", "--quant-tier", "weyl_a2_3bpw", "--tokenizer-id", "quotient_v3_static_lt25m"],
            ["--platonic-controls", "--frequency-mhz", "95.3", "--monkey-ball-mode", "01_nogood_flea",
             "--model-size", "small", "--quant-tier", "balanced_awq_int4_g64", "--tokenizer-id", "platonic_multiscript_v2"],
            ["--platonic-controls", "--frequency-mhz", "101.7", "--monkey-ball-mode", "11_both_ratchet",
             "--model-size", "base", "--quant-tier", "fp8_e4m3", "--tokenizer-id", "flat_bpe_default"],
            ["--platonic-controls", "--frequency-mhz", "107.7", "--monkey-ball-mode", "10_greedy_flea",
             "--model-size", "base", "--quant-tier", "bf16_mixed", "--tokenizer-id", "gutenbergs_manifold_hzx0"],
        ]
        for c in cases:
            obj = self._run_emitter(c)
            self.assertEqual(list(self.v_ctl.iter_errors(obj)), [], f"controls failed for {c}")

    def test_catalog_negative_guards_fail_closed(self) -> None:
        base = self._run_emitter(["--platonic-catalog", "--family", "qwen3_5"])
        bad_cases: list[tuple[str, dict[str, Any]]] = []

        c = copy.deepcopy(base); c["extra"] = 1
        bad_cases.append(("additionalProperties", c))
        c = copy.deepcopy(base); c["certifies_zero_unknowns"] = True
        bad_cases.append(("certifies_zero_unknowns_true", c))
        c = copy.deepcopy(base); c["external_api_calls"] = 1
        bad_cases.append(("external_api_calls_nonzero", c))
        c = copy.deepcopy(base); c["zero_pickle"] = False
        bad_cases.append(("zero_pickle_false", c))
        c = copy.deepcopy(base); c["families"][0]["variants"][0]["default_download_ready"] = True
        bad_cases.append(("queued_pack_marked_ready", c))
        c = copy.deepcopy(base)
        c["families"][0]["variants"][0]["pack_status"] = "full_weight_verified"
        c["families"][0]["variants"][0]["sha256_verified"] = False
        bad_cases.append(("full_weight_unverified", c))

        for label, bad in bad_cases:
            self.assertTrue(list(self.v_cat.iter_errors(bad)), f"expected catalog rejection for {label}")

    def test_controls_negative_guards_fail_closed(self) -> None:
        base = self._run_emitter(["--platonic-controls"])
        bad_cases: list[tuple[str, dict[str, Any]]] = []

        c = copy.deepcopy(base); c["extra"] = 1
        bad_cases.append(("additionalProperties", c))
        c = copy.deepcopy(base); c["certifies_zero_unknowns"] = True
        bad_cases.append(("certifies_zero_unknowns_true", c))
        c = copy.deepcopy(base); c["external_api_calls"] = 1
        bad_cases.append(("external_api_calls_nonzero", c))
        c = copy.deepcopy(base); c["radio_tuner"]["frequency_mhz"] = 109.5
        bad_cases.append(("freq_out_of_band", c))
        c = copy.deepcopy(base); c["monkey_ball_ratchet"]["belnap_bits"] = "00"
        bad_cases.append(("belnap_mode_mismatch", c))
        c = copy.deepcopy(base)
        c["monkey_ball_ratchet"]["schmitt"]["flips_count"] = 0
        c["monkey_ball_ratchet"]["schmitt"]["last_flip_reason"] = "1bit_pop_knee"
        bad_cases.append(("zero_flips_non_null_reason", c))
        c = copy.deepcopy(base)
        c["broadcast_delay_buffer"]["ddb_revisit_violations"] = 1
        c["broadcast_delay_buffer"]["badge_state"] = "CLEAN_NO_POP"
        bad_cases.append(("revisit_violation_wrong_badge", c))
        c = copy.deepcopy(base)
        c["broadcast_delay_buffer"]["causal_invariant_ok"] = False
        bad_cases.append(("causal_invariant_false", c))

        for label, bad in bad_cases:
            self.assertTrue(list(self.v_ctl.iter_errors(bad)), f"expected controls rejection for {label}")

    def test_live_multiscript_tokenizer_inspect(self) -> None:
        if self.live_multiscript_tok is None or not self.live_multiscript_tok.is_file():
            return
        obj = self._run_emitter(["--inspect-multiscript-tok", str(self.live_multiscript_tok)])
        self.assertEqual(obj["n_roots"], 467)
        self.assertTrue(obj["zero_byte_bijection"])
        self.assertEqual(obj["file_sha256"], hashlib.sha256(self.live_multiscript_tok.read_bytes()).hexdigest())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emitter", type=Path, required=True)
    ap.add_argument("--live-multiscript-tok", type=Path, default=None)
    ap.add_argument("--emit-receipt", type=Path, default=None)
    args = ap.parse_args()

    TestPlatonicSchemasAndCppEmitters.emitter_bin = args.emitter.resolve()
    TestPlatonicSchemasAndCppEmitters.live_multiscript_tok = (
        args.live_multiscript_tok.resolve() if args.live_multiscript_tok else None
    )

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPlatonicSchemasAndCppEmitters)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1

    if args.emit_receipt is not None:
        receipt = {
            "schema": "atlas_ingine_core.platonic_contracts_lock_receipt/v1",
            "certifies_zero_unknowns": False,
            "external_api_calls": 0,
            "zero_pickle": True,
            "emitter_binary_name": args.emitter.name,
            "emitter_binary_sha256": hashlib.sha256(args.emitter.read_bytes()).hexdigest(),
            "schemas": {
                "platonic_catalog/v1": {
                    "path": "schemas/platonic-catalog.schema.json",
                    "sha256": hashlib.sha256(CATALOG_SCHEMA_PATH.read_bytes()).hexdigest(),
                },
                "platonic_controls/v1": {
                    "path": "schemas/platonic-controls.schema.json",
                    "sha256": hashlib.sha256(CONTROLS_SCHEMA_PATH.read_bytes()).hexdigest(),
                },
            },
            "tests_run": result.testsRun,
            "tests_passed": result.testsRun - len(result.failures) - len(result.errors),
            "live_multiscript_tok_checked": bool(args.live_multiscript_tok and args.live_multiscript_tok.is_file()),
        }
        args.emit_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.emit_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
