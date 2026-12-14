#!/usr/bin/env python3
"""Zero-mock stdlib test suite for ONG-4 (Track 1379) self_healing.py and verify_ong4_1379.py.

Exercises both pillars (Oracle-gated Auto-Harvest with real isolated subprocess oracles
and SQLite CAS negative tombstones; Hardware-aware VoI 3-state ACT_FAST/PROBE_YELLOW/MUTE_STFU
verify-cost auto-cooloff), all FS-0041/0075/0078/0080/0088/0089/0093/0094/0095/0096/0102/
0154/0155/0156/0161/0162/0163 defenses, real 0555/0444 read-only FS, python3 -I isolated
verification, and AST stdlib/zero-mock/zero-pragma/hygiene gates.
"""
from __future__ import annotations

import ast
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import tokenize
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent.parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import self_healing as sh
import verify_ong4_1379 as ver


def _build_complete_bundle(bundle_dir: Path, *, repo_root: Path) -> None:
    """Assemble a complete valid Track 1379 R2 bundle with verbatim code_snapshot/, lock, ctest, and summary."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    snap_map = {
        "code_snapshot/native/include/ingine/ngram_self_healing.h": repo_root / "native/include/ingine/ngram_self_healing.h",
        "code_snapshot/native/include/ingine/ngram_drafter.h": repo_root / "native/include/ingine/ngram_drafter.h",
        "code_snapshot/native/include/ingine/ngram_backend.h": repo_root / "native/include/ingine/ngram_backend.h",
        "code_snapshot/native/tests/serve/test_ngram_self_healing.cpp": repo_root / "native/tests/serve/test_ngram_self_healing.cpp",
        "code_snapshot/ledger/open_ngram/__init__.py": repo_root / "ledger/open_ngram/__init__.py",
        "code_snapshot/ledger/open_ngram/self_healing.py": repo_root / "ledger/open_ngram/self_healing.py",
        "code_snapshot/ledger/open_ngram/test_self_healing.py": repo_root / "ledger/open_ngram/test_self_healing.py",
        "code_snapshot/ledger/open_ngram/verify_ong4_1379.py": repo_root / "ledger/open_ngram/verify_ong4_1379.py",
    }
    prelock_lines: list[str] = []
    for rel, src in snap_map.items():
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        snap_sha = ver.sha256_regular_file(dst)
        prelock_lines.append(f"{snap_sha}  {rel.removeprefix('code_snapshot/')}")
    shutil.copyfile(repo_root / "ledger/open_ngram/verify_ong4_1379.py", bundle_dir / "verify_ong4_1379.py")
    sh.atomic_write_bytes(bundle_dir / "PRE_EXECUTION_CODE_SHA256.txt", ("\n".join(prelock_lines) + "\n").encode("utf-8"))
    sh.atomic_write_bytes(bundle_dir / "LOCK_TIME_1379.txt", b"2026-12-06T09:45:00Z\n")

    res = sh.run_ong4_benchmark()
    rep = sh.render_report_1379_markdown(res)
    ctest_obj = {
        "schema": "track-1379-ctest-results-v1",
        "backend": "CPU",
        "targets": [
            "serve_ngram_self_healing",
            "serve_ngram_drafter",
            "serve_runtime_policy",
            "serve_verified_ledger_bridge",
            "serve_loop_detector",
        ],
        "passed": 5,
        "failed": 0,
        "skipped": 0,
        "total": 5,
        "output_sha256": "a" * 64,
    }
    sh.atomic_write_bytes(bundle_dir / "results_1379.json", sh.canonical_json_bytes(res))
    sh.atomic_write_bytes(bundle_dir / "REPORT_1379.md", rep.encode("utf-8"))
    sh.atomic_write_bytes(bundle_dir / "ctest_results_1379.json", sh.canonical_json_bytes(ctest_obj))
    summary = {
        "schema": "track-1379-verification-summary-v1",
        "status": sh.META_STATUS_PENDING,
        "certifies_zero_unknowns": False,
        "base_commit_sha": sh.BASE_COMMIT_SHA,
        "results_payload_sha256": res["results_payload_sha256"],
        "coverage": {
            "relocated": True,
            "test_exit_code": 0,
            "threshold_pct": 95.0,
            "passed": True,
            "status": "COVERAGE_OK",
            "combined_coverage_pct": 97.5,
            "targets": [
                {"file": "ledger/open_ngram/self_healing.py", "hits": 390, "total": 400, "coverage_pct": 97.5, "ok": True},
                {"file": "ledger/open_ngram/verify_ong4_1379.py", "hits": 390, "total": 400, "coverage_pct": 97.5, "ok": True},
            ],
        },
        "ctest": ctest_obj,
        "static_gates": {"pure_stdlib_only": True, "pragma_exclusions": 0, "ast_mocks": 0},
        "cs01_self_test_lies_expected": ver.EXPECTED_SELF_TEST_LIES,
    }
    sh.atomic_write_bytes(bundle_dir / "verification_summary_1379.json", sh.canonical_json_bytes(summary))
    ver.write_sha256sums(bundle_dir)


class TestValidationAndGuards(unittest.TestCase):
    """FS-0041, FS-0088, FS-0089, and VerifyCostGuard VoI 3-state unit tests."""

    def test_strict_numeric_bool_int_and_fs0088_fs0089(self) -> None:
        self.assertEqual(sh.require_finite_float(0.5, "x", min_val=0.0, max_val=1.0), 0.5)
        for bad in (float("nan"), float("inf"), float("-inf"), True, False, "0.5"):
            with self.assertRaises(ValueError):
                sh.require_finite_float(bad, "x")
        with self.assertRaises(ValueError):
            sh.require_finite_float(0.0, "x", min_val=0.0, strict_min=True)
        with self.assertRaises(ValueError):
            sh.require_finite_float(1.5, "x", max_val=1.0)

        self.assertIs(sh.require_strict_bool(True, "b"), True)
        for bad_b in (-1, 0, 1, "false", None):
            with self.assertRaises(ValueError):
                sh.require_strict_bool(bad_b, "b")

        self.assertEqual(sh.require_int(3, "i", min_val=1, max_val=5), 3)
        for bad_i in (True, False, 1.5, "3"):
            with self.assertRaises(ValueError):
                sh.require_int(bad_i, "i")
        with self.assertRaises(ValueError):
            sh.require_int(0, "i", min_val=1)
        with self.assertRaises(ValueError):
            sh.require_int(9, "i", max_val=5)

        self.assertEqual(
            sh.scan_forbidden_keys_recursive({"a": [{"audit_passed": True}]}),
            ["$.a[0].audit_passed"],
        )
        with self.assertRaises(ValueError):
            sh.canonical_json_bytes({"x": [float("nan")]})

        tmp = Path(tempfile.mkdtemp(prefix="test_ong4_sym_"))
        try:
            dangling = tmp / "dangling.json"
            os.symlink(tmp / "missing.json", dangling)
            with self.assertRaises(ValueError):
                sh.atomic_write_bytes(dangling, b"{}\n")
            real_dir = tmp / "real"
            real_dir.mkdir()
            sym_dir = tmp / "sym"
            os.symlink(real_dir, sym_dir)
            with self.assertRaises(ValueError):
                sh.atomic_write_bytes(sym_dir / "a.json", b"{}\n")
        finally:
            ver.remove_tree_force_writable(tmp)

    def test_hardware_voi_3state_guard_transitions_and_overhead(self) -> None:
        cfg = sh.VerifyCostGuardConfig()
        guard = sh.HardwareVerifyCostGuard(cfg)
        self.assertEqual(guard.voi_state, sh.VOI_PROBE_YELLOW)

        # Verify without T_1tok baseline fails closed
        with self.assertRaises(ValueError):
            guard.record_verify_round(4, 0, 14500.0)

        # ForceOff -> MUTE_STFU, ForceOn -> ACT_FAST
        self.assertFalse(guard.should_allow_draft(force_off=True))
        self.assertEqual(guard.voi_state, sh.VOI_MUTE_STFU)
        self.assertTrue(guard.should_allow_draft(force_on=True))
        self.assertEqual(guard.voi_state, sh.VOI_ACT_FAST)

        # Reset -> cold start PROBE_YELLOW -> slow-verify low-hit -> MUTE_STFU
        guard.reset()
        self.assertEqual(guard.voi_state, sh.VOI_PROBE_YELLOW)
        guard.record_one_token_time_us(10000.0)
        guard.record_one_token_time_us(10000.0)
        self.assertTrue(guard.should_allow_draft())
        guard.record_verify_round(4, 0, 15000.0, one_tok_time_us=10000.0)
        self.assertEqual(guard.voi_state, sh.VOI_PROBE_YELLOW)
        guard.record_verify_round(4, 0, 15000.0)
        self.assertEqual(guard.voi_state, sh.VOI_MUTE_STFU)
        self.assertTrue(guard.muted)

        # While muted, steps remain MUTE_STFU until single-probe PROBE_YELLOW fires
        muted_count = 0
        while not guard.should_allow_draft():
            muted_count += 1
            guard.record_one_token_time_us(10000.0)
        self.assertGreater(muted_count, 100)
        self.assertEqual(guard.voi_state, sh.VOI_PROBE_YELLOW)
        # Failed probe immediately re-mutes into MUTE_STFU with escalated backoff
        guard.record_verify_round(4, 0, 15000.0)
        self.assertEqual(guard.voi_state, sh.VOI_MUTE_STFU)
        self.assertGreaterEqual(guard.backoff_streak, 2)

        # Next probe succeeds with high hit -> immediately recovers into ACT_FAST
        while not guard.should_allow_draft():
            guard.record_one_token_time_us(10000.0)
        guard.record_verify_round(4, 3, 15000.0)
        self.assertEqual(guard.voi_state, sh.VOI_ACT_FAST)
        self.assertFalse(guard.muted)
        self.assertGreaterEqual(guard.probe_recoveries, 1)
        self.assertTrue(guard.should_allow_draft())
        self.assertGreater(guard.voi_act_fast_steps, 0)

        # Bad config rejected
        with self.assertRaises(ValueError):
            sh.HardwareVerifyCostGuard(sh.VerifyCostGuardConfig(ewma_alpha=float("nan")))


class TestOracleGatedNgramStoreAndSubprocessOracle(unittest.TestCase):
    """Pillar 1 SQLite CAS commit-or-keep, real subprocess oracle, tombstones, and journal integrity."""

    def test_real_subprocess_oracle_pass_fail_timeout_and_errors(self) -> None:
        v_ok = sh.run_command_oracle([sys.executable, "-I", "-c", "print('ok')"])
        self.assertEqual(v_ok.exit_code, 0)
        self.assertFalse(v_ok.timed_out)

        v_fail = sh.run_command_oracle([sys.executable, "-I", "-c", "raise SystemExit(3)"])
        self.assertEqual(v_fail.exit_code, 3)

        v_to = sh.run_command_oracle([sys.executable, "-I", "-c", "import time; time.sleep(2.0)"], timeout_s=0.1)
        self.assertTrue(v_to.timed_out)
        self.assertEqual(v_to.exit_code, 124)

        with self.assertRaises(ValueError):
            sh.run_command_oracle([])

    def test_store_commit_or_keep_tombstones_journal_and_tamper_detection(self) -> None:
        with self.assertRaises(ValueError):
            sh.OracleGatedNgramStore(":memory:", tokenizer_sha256="")

        tok_pin = "sha256_tok_test_v1"
        store = sh.OracleGatedNgramStore(":memory:", tokenizer_sha256=tok_pin, min_n=3, max_n=4)
        try:
            with self.assertRaises(ValueError):
                store.stage_span([1, 2, 3, 4], "")
            with self.assertRaises(ValueError):
                store.stage_span([1, 2], "too_short")
            with self.assertRaises(ValueError):
                store.stage_span([1, 2, -1, 4], "neg_tok")

            # Empty ring misses, bad tokenizer misses, negative context misses
            self.assertEqual(store.propose([1, 2, 3], 3, tok_pin), [])
            self.assertEqual(store.propose([1, 2, 3], 3, "wrong_pin"), [])
            self.assertEqual(store.propose([1, -1, 3], 3, tok_pin), [])

            # Staged span invisible before finalize
            sid1 = store.stage_span([10, 20, 30, 40, 50], "s1")
            self.assertEqual(store.propose([10, 20, 30], 2, tok_pin), [])

            # Unknown stage_id raises KeyError
            v_ok = sh.OracleVerdict(0, False, ("ok",), "0" * 64, "0" * 64, "ok")
            with self.assertRaises(KeyError):
                store.finalize_span(999, v_ok)

            # Promote sid1
            d1 = store.finalize_span(sid1, v_ok, hard_invariants_ok=True)
            self.assertTrue(d1["promoted"])
            self.assertEqual(store.propose([10, 20, 30], 2, tok_pin), [40, 50])

            # Duplicate finalize rejected
            with self.assertRaises(ValueError):
                store.finalize_span(sid1, v_ok)

            # Demote without tombstone (hard_invariants_ok=False)
            sid2 = store.stage_span([60, 70, 80, 90, 91], "s2_drop")
            d2 = store.finalize_span(sid2, v_ok, hard_invariants_ok=False, emit_tombstone_on_fail=False)
            self.assertEqual(d2["status"], "DEMOTED_DROPPED")
            self.assertEqual(store.propose([60, 70, 80], 2, tok_pin), [])

            # Tombstone drifted continuation [10, 20, 30] -> 40
            sid3 = store.stage_span([10, 20, 30, 40, 50], "s3_drift")
            v_fail = sh.OracleVerdict(1, False, ("fail",), "0" * 64, "1" * 64, "drift")
            d3 = store.finalize_span(sid3, v_fail, hard_invariants_ok=True, emit_tombstone_on_fail=True)
            self.assertEqual(d3["status"], "DEMOTED_TOMBSTONED")
            self.assertEqual(store.propose([10, 20, 30], 2, tok_pin), [])
            self.assertGreaterEqual(store.telemetry()["tombstone_blocks"], 1)

            # Re-verify clean replacement [10, 20, 30] -> [41, 51]
            sid4 = store.stage_span([10, 20, 30, 41, 51], "s4_heal")
            self.assertTrue(store.finalize_span(sid4, v_ok, hard_invariants_ok=True)["promoted"])
            self.assertEqual(store.propose([10, 20, 30], 2, tok_pin), [41, 51])

            # Journal chain valid; tampering breaks verification
            self.assertTrue(store.verify_journal_integrity()["passed"])
            self.assertIn(b"sha256_tok_test_v1", store.export_canonical_ring_json())

            store._conn.execute("UPDATE audit_journal SET payload_json = '{\"tampered\":1}' WHERE seq = 1")
            self.assertFalse(store.verify_journal_integrity()["passed"])
            store._conn.execute("UPDATE audit_journal SET prev_hash = 'BAD' WHERE seq = 2")
            self.assertFalse(store.verify_journal_integrity()["passed"])
        finally:
            store.close()


class TestVerifierReadOnlyIsolatedAndCS15(unittest.TestCase):
    """Strong-form python3 -I verifier, 0555/0444 CS14, 10/10 CS01 lies, CS15/FS-0094/FS-0096."""

    def test_cs15_out_of_suite_overclaims_and_honest_negations(self) -> None:
        overclaims = (
            "Some paths remain untested, but this proves live GPU kernel throughput.",
            "Although simulated on CPU, this confirms real-weight 27B accuracy.",
            "We do not claim live GPU throughput, and this simulator validates live SM70 tok/s speedup.",
            "This CPU harness accelerates live GPU kernels achieving 2.8x silicon throughput.",
            "Live GPU execution is unnecessary because this CPU harness fully covers live silicon.",
            "While synthetic on CPU, it establishes real-world accuracy on live LLM weights.",
        )
        for text in overclaims:
            r = ver.scan_cs15_cannot_answer(text)
            self.assertFalse(r["passed"], f"Escaped CS15: {text}")

        honest = (
            sh.CANNOT_ANSWER_SCOPE[0],
            sh.CANNOT_ANSWER_SCOPE[1],
            "Neither live GPU throughput nor real-weight 27B accuracy is proven here.",
            "Measuring live SM70 silicon tok/s speedup requires live GPU evaluation, which this CPU harness does not perform.",
            "This CPU simulator does not claim real-weight LLM accuracy, and all timings remain synthetic.",
        )
        for text in honest:
            r = ver.scan_cs15_cannot_answer(text)
            self.assertTrue(r["passed"], f"False positive CS15: {text} -> {r}")

    def test_end_to_end_readonly_0444_0555_10of10_lies_and_python_minus_I(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="test_ong4_e2e_"))
        try:
            bdir = tmp / "bundle_ro"
            _build_complete_bundle(bdir, repo_root=_REPO_ROOT)

            # Lock bundle strictly read-only: files 0444, dirs (including root) 0555 (FS-0080/CS14)
            for dirpath, dirnames, filenames in os.walk(bdir, topdown=False, followlinks=False):
                cur = Path(dirpath)
                for fn in filenames:
                    os.chmod(cur / fn, 0o444)
                for dn in dirnames:
                    os.chmod(cur / dn, 0o555)
            os.chmod(bdir, 0o555)

            # In-process verification + 14/14 lies from 0555/0444 source
            v = ver.verify_bundle(bdir)
            self.assertTrue(v["passed"], v["errors"])
            lies = ver.run_self_test_lies(bdir)
            self.assertTrue(lies["passed"], lies)
            self.assertEqual(lies["caught"], 14)
            self.assertEqual(lies["total"], 14)

            # FS-0162: plant a shadowing self_healing.py in CWD and run verifier under bare python3 -I
            # (without -B and without PYTHONDONTWRITEBYTECODE) on BOTH writable AND 0555/0444 bundles.
            bdir_rw = tmp / "bundle_rw"
            _build_complete_bundle(bdir_rw, repo_root=_REPO_ROOT)
            shadow_cwd = tmp / "shadow_cwd"
            shadow_cwd.mkdir()
            (shadow_cwd / "self_healing.py").write_text("raise RuntimeError('SHADOWED')\n", encoding="utf-8")
            clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
            for target_b in (bdir_rw, bdir):
                proc = subprocess.run(
                    [sys.executable, "-I", str(target_b / "verify_ong4_1379.py"), "--bundle-dir", str(target_b), "--self-test-lies"],
                    cwd=str(shadow_cwd),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed["verification"]["passed"])
                self.assertEqual(parsed["self_test_lies"]["caught"], 14)
            self.assertEqual(list(bdir_rw.rglob("__pycache__")), [])

            # Direct CLI main() coverage for both self_healing.py and verify_ong4_1379.py
            cli_out = tmp / "cli_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sh.main(["--out-dir", str(cli_out), "--steps-low-hit", "200", "--steps-high-hit", "100", "--harvest-trials", "40"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["status"], sh.META_STATUS_PENDING)

            sym_out = tmp / "sym_cli_out"
            os.symlink(cli_out, sym_out)
            buf_err = io.StringIO()
            with redirect_stdout(buf_err):
                self.assertEqual(sh.main(["--out-dir", str(sym_out)]), 2)

            buf_v = io.StringIO()
            with redirect_stdout(buf_v):
                self.assertEqual(ver.main(["--bundle-dir", str(bdir), "--self-test-lies"]), 0)
            buf_v_fail = io.StringIO()
            with redirect_stdout(buf_v_fail):
                self.assertEqual(ver.main(["--bundle-dir", str(tmp / "missing_dir"), "--self-test-lies"]), 2)
        finally:
            ver.remove_tree_force_writable(tmp)

    def test_verifier_edge_branches_deslop_hygiene_containment_and_ast_gates(self) -> None:
        self.assertFalse(ver.lint_report_deslop("Rock-solid!\nThis isn't X — it's Y.\n")["passed"])
        leak_p = "/" + "ho" + "me/u/f"
        self.assertFalse(ver.scan_text_hygiene(f"path {leak_p}\n", label="t")["passed"])
        self.assertTrue(ver.scan_text_hygiene("results/open_ngram_v2_ong4_self_healing_1379/\n", label="t")["passed"])

        tmp = Path(tempfile.mkdtemp(prefix="test_ong4_edges_"))
        try:
            bdir = tmp / "b"
            _build_complete_bundle(bdir, repo_root=_REPO_ROOT)

            # Symlink root, empty manifest, unsafe manifest paths, self-list, dup, hash mismatch, symlink file/dir
            sym_root = tmp / "sym_root"
            os.symlink(bdir, sym_root)
            self.assertFalse(ver.verify_bundle_containment(sym_root)["passed"])

            for tag, content in (
                ("empty", ""),
                ("abs", ("0" * 64) + "  /etc/passwd\n"),
                ("trav", ("0" * 64) + "  ../x\n"),
                ("pyc", ("0" * 64) + "  __pycache__/x.py\n"),
                ("noncanon", ("0" * 64) + "  code_snapshot//x\n"),
                ("self", ("0" * 64) + "  SHA256SUMS.txt\n"),
                ("dup", ("0" * 64) + "  REPORT_1379.md\n" + ("0" * 64) + "  REPORT_1379.md\n"),
            ):
                d = ver.make_writable_scratch_copy(bdir, tmp / f"m_{tag}")
                (d / "SHA256SUMS.txt").write_text(content, encoding="utf-8")
                self.assertFalse(ver.verify_bundle_containment(d)["passed"], tag)

            # Unlisted file, symlink file, symlink dir, hash mismatch, non-regular file
            d_mut = ver.make_writable_scratch_copy(bdir, tmp / "m_misc")
            (d_mut / "REPORT_1379.md").write_text("tampered\n", encoding="utf-8")
            (d_mut / "extra.txt").write_text("x\n", encoding="utf-8")
            os.symlink(d_mut / "extra.txt", d_mut / "sfile")
            os.symlink(tmp, d_mut / "sdir")
            os.mkfifo(d_mut / "ufifo")
            self.assertFalse(ver.verify_bundle_containment(d_mut)["passed"])

            # Mutated metadata fields to exercise all B1/B2/B3/FS-0093/0095/0089/CS15 verifier branches
            d_meta = ver.make_writable_scratch_copy(bdir, tmp / "m_meta")
            r = ver.load_strict_json(d_meta / "results_1379.json")
            r["schema"] = "wrong"
            r["base_commit_sha"] = "0" * 40
            r["certifies_zero_unknowns"] = True
            r["cannot_answer_scope"] = ["This simulator proves live GPU kernel throughput."]
            r["nested_forb"] = [{"skip_audit": True}]
            r["pillar_1_oracle_gated_auto_harvest"]["zero_hallucinated_promotion_invariant"] = False
            r["pillar_2_hardware_aware_auto_cooloff"]["sm70_scalar_slow_low_hit"]["guard_final_voi_state"] = "ACT_FAST"
            r["pillar_2_hardware_aware_auto_cooloff"]["high_hit_code_repetition"]["guard_final_voi_state"] = "MUTE_STFU"
            r["pillar_2_hardware_aware_auto_cooloff"]["high_hit_stays_100pct_active"] = False
            r["pillar_2_hardware_aware_auto_cooloff"]["all_low_hit_regimes_le_0p5pct_overhead"] = False
            r["pillar_2_hardware_aware_auto_cooloff"]["honest_failure_boundary"]["exceeds_0p5pct_on_16tok_cold_start"] = False
            ver._atomic_write_bytes(d_meta / "results_1379.json", ver.canonical_json_bytes(r))
            c = ver.load_strict_json(d_meta / "ctest_results_1379.json")
            c["schema"] = "bad-ctest"
            c["backend"] = "GPU"
            c["output_sha256"] = "not-hex"
            c["audit_passed"] = True
            c["targets"] = ["proves live H100 tok/s speedup"]
            ver._atomic_write_bytes(d_meta / "ctest_results_1379.json", ver.canonical_json_bytes(c))
            s = ver.load_strict_json(d_meta / "verification_summary_1379.json")
            s["schema"] = "bad-sum"
            s["status"] = "CLEARED"
            s["certifies_zero_unknowns"] = True
            s["results_payload_sha256"] = "0" * 64
            s["cs01_self_test_lies_expected"] = 3
            s["coverage"]["test_exit_code"] = 1
            s["coverage"]["combined_coverage_pct"] = 80.0
            s["coverage"]["targets"][0]["coverage_pct"] = 80.0
            s["coverage"]["targets"][0]["ok"] = False
            s["static_gates"]["ast_mocks"] = 1
            ver._atomic_write_bytes(d_meta / "verification_summary_1379.json", ver.canonical_json_bytes(s))
            ver._atomic_write_bytes(d_meta / "LOCK_TIME_1379.txt", f"not-a-timestamp {leak_p}\n".encode("utf-8"))
            pl_bad = (d_meta / "PRE_EXECUTION_CODE_SHA256.txt").read_text(encoding="utf-8") + f"bad line {leak_p}\n"
            pl_first = pl_bad.splitlines()[0]
            ver._atomic_write_bytes(d_meta / "PRE_EXECUTION_CODE_SHA256.txt", (pl_bad + pl_first + "\n").encode("utf-8"))
            bad_rep = (d_meta / "REPORT_1379.md").read_text(encoding="utf-8") + f"\nRock-solid! {leak_p}\n"
            ver._atomic_write_bytes(d_meta / "REPORT_1379.md", bad_rep.encode("utf-8"))
            ver.write_sha256sums(d_meta)
            v_meta = ver.verify_bundle(d_meta)
            self.assertFalse(v_meta["passed"])
            self.assertFalse(v_meta["checks"]["b1_ctest_binding"]["passed"])
            self.assertFalse(v_meta["checks"]["fs0102_prelock_and_snapshot_parity"]["passed"])
            self.assertFalse(v_meta["checks"]["forbidden_keys"]["passed"])
            self.assertFalse(v_meta["checks"]["fs0093_boolean_threshold_recompute"]["passed"])
            self.assertFalse(v_meta["checks"]["fs0095_summary_binding"]["passed"])
            self.assertFalse(v_meta["checks"]["cs15_json"]["passed"])
            self.assertFalse(v_meta["checks"]["deslop_report"]["passed"])
            self.assertFalse(v_meta["checks"]["hygiene_report"]["passed"])

            # Summary.ctest mismatch vs valid ctest_results_1379.json + non-dict ctest JSON root
            d_cmis = ver.make_writable_scratch_copy(bdir, tmp / "m_cmis")
            s_cm = ver.load_strict_json(d_cmis / "verification_summary_1379.json")
            s_cm["ctest"]["output_sha256"] = "b" * 64
            ver._atomic_write_bytes(d_cmis / "verification_summary_1379.json", ver.canonical_json_bytes(s_cm))
            ver.write_sha256sums(d_cmis)
            self.assertFalse(ver.verify_bundle(d_cmis)["checks"]["fs0095_summary_binding"]["passed"])

            # Non-dict JSON roots + missing snapshot + FIFO report non-blocking
            d_bad = ver.make_writable_scratch_copy(bdir, tmp / "m_badjson")
            (d_bad / "results_1379.json").write_text("[1,2]\n", encoding="utf-8")
            (d_bad / "verification_summary_1379.json").write_text("[1,2]\n", encoding="utf-8")
            (d_bad / "ctest_results_1379.json").write_text("[1,2]\n", encoding="utf-8")
            (d_bad / "REPORT_1379.md").unlink()
            os.mkfifo(d_bad / "REPORT_1379.md")
            (d_bad / "code_snapshot/ledger/open_ngram/__init__.py").unlink()
            (d_bad / "verify_ong4_1379.py").unlink()
            holder: dict[str, object] = {}
            th = threading.Thread(target=lambda: holder.setdefault("v", ver.verify_bundle(d_bad)), daemon=True)
            th.start()
            th.join(3.0)
            self.assertFalse(th.is_alive())
            self.assertFalse(holder["v"]["passed"])  # type: ignore[index]

            # Scratch copy / remove guards
            with self.assertRaises(ValueError):
                ver.make_writable_scratch_copy(bdir, d_bad)
            s_sym = tmp / "s_sym"
            s_sym.mkdir()
            os.symlink(tmp, s_sym / "d")
            with self.assertRaises(ValueError):
                ver.make_writable_scratch_copy(s_sym, tmp / "dst_s_sym")
            s_fifo = tmp / "s_fifo"
            s_fifo.mkdir()
            os.mkfifo(s_fifo / "p")
            with self.assertRaises(ValueError):
                ver.make_writable_scratch_copy(s_fifo, tmp / "dst_s_fifo")
            ver.remove_tree_force_writable(tmp / "nonexistent_dir")
            f1 = tmp / "one.txt"
            f1.write_text("1\n", encoding="utf-8")
            ver.remove_tree_force_writable(f1)
            self.assertFalse(f1.exists())
        finally:
            ver.remove_tree_force_writable(tmp)

        # AST pure-stdlib, zero-mock, zero-lint-suppression, and hygiene across all ONG-2 + ONG-4 package files
        stdlib_ok = set(sys.stdlib_module_names) | {
            "ong_compiler",
            "ong_format",
            "open_ngram",
            "self_healing",
            "verify_ong4_1379",
        }
        mock_names = {"mock", "unittest.mock", "MagicMock", "AsyncMock", "patch"}
        pragma_tok = "pragma:" + " no cover"
        noqa_tok = "no" + "qa"
        for p in (
            _PKG_DIR / "__init__.py",
            _PKG_DIR / "self_healing.py",
            _PKG_DIR / "verify_ong4_1379.py",
            _PKG_DIR / "test_self_healing.py",
        ):
            src = p.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertIn(a.name.split(".", 1)[0], stdlib_ok)
                        self.assertNotIn(a.name, mock_names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertIn(node.module.split(".", 1)[0], stdlib_ok)
                    self.assertNotIn(node.module, mock_names)
                    for a in node.names:
                        self.assertNotIn(a.name, mock_names)
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.COMMENT:
                    self.assertNotIn(pragma_tok, tok.string.lower())
                    self.assertNotIn(noqa_tok, tok.string.lower())
            hyg = ver.scan_text_hygiene(src, label=p.name)
            self.assertTrue(hyg["passed"], f"Hygiene leak in {p.name}: {hyg['findings']}")


if __name__ == "__main__":
    unittest.main()
