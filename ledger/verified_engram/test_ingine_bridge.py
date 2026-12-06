#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-mock tests for the SQLite CAS Verified Ledger <-> atlas-ingine bridge."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from urllib import error as urllib_error
from urllib import request as urllib_request

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from engram_router import compute_logprob_uncertainty  # noqa: E402
from engram_store import EngramStore, TamperDetectedError, sha256_text  # noqa: E402
from ingine_bridge import (  # noqa: E402
    IngineRecallClient,
    export_verified_snapshot,
    sync_snapshot_to_ingine,
    write_verified_snapshot_file,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_synthetic_model_dir(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    regex = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    vocab = {chr(c): i for i, c in enumerate(cs)}
    for pad in range(256, 300):
        vocab[f"<|pad_{pad}|>"] = pad
    specials = [
        "<|message_model|>",
        "<|message_user|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>",
        "<|content_tool_error|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    ]
    added = [
        {
            "id": 300 + i,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for i, tok in enumerate(specials)
    ]
    tok_json = {
        "version": "1.0",
        "normalizer": None,
        "added_tokens": added,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2) + "\n", encoding="utf-8")
    (model_dir / "chat_template.jinja").write_text(
        "{%- for message in messages -%}"
        "{%- if message.role == 'system' -%}<|message_system|><|content_text|>{{ message.content }}<|end_message|>"
        "{%- elif message.role == 'user' -%}<|message_user|><|content_text|>{{ message.content }}<|end_message|>"
        "{%- elif message.role == 'assistant' -%}<|message_model|><|content_text|>{{ message.content }}<|end_message|>"
        "{%- endif -%}"
        "{%- endfor -%}",
        encoding="utf-8",
    )


def _populate_verified_db(db_path: Path) -> None:
    store = EngramStore(db_path)
    try:
        # Strict kind="var" exact keys ("443" vs "8443") with zero aliases.
        store.commit(
            namespace="default",
            entity_key="443",
            kind="var",
            canonical_value="https_tls_standard",
            value_type="str",
            source_url="https://config.example/tls",
            fetched_utc="2026-12-06T00:00:00Z",
            volatility_class="static",
            excerpt_sha256=sha256_text("port 443 https_tls_standard"),
            expected_version=0,
            status="verified",
            corroboration_count=2,
        )
        store.commit(
            namespace="default",
            entity_key="8443",
            kind="var",
            canonical_value="https_alt_staging",
            value_type="str",
            source_url="https://config.example/staging",
            fetched_utc="2026-12-06T00:00:00Z",
            volatility_class="static",
            excerpt_sha256=sha256_text("port 8443 https_alt_staging"),
            expected_version=0,
            status="verified",
            corroboration_count=2,
        )
        # Mutable kind="fact" with normalized n-gram aliases.
        store.commit(
            namespace="default",
            entity_key="prod_release",
            kind="fact",
            canonical_value="v3.2.1-verified",
            value_type="str",
            source_url="https://releases.example/v3.2.1",
            fetched_utc="2026-12-06T00:00:00Z",
            volatility_class="static",
            excerpt_sha256=sha256_text("current production release v3.2.1-verified"),
            expected_version=0,
            status="verified",
            corroboration_count=2,
            aliases=["current production release", "latest stable tag"],
        )
    finally:
        store.close()


def _find_ingine_serve_bin() -> Path | None:
    env = os.environ.get("INGINE_SERVE_BIN", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    repo_root = _THIS_DIR.parent.parent
    for rel in (
        "build-cpu/apps/serve/ingine-serve",
        "native/build-cpu/apps/serve/ingine-serve",
        "build/apps/serve/ingine-serve",
    ):
        cand = repo_root / rel
        if cand.is_file():
            return cand
    return None


class TestIngineVerifiedLedgerBridge(unittest.TestCase):
    def test_snapshot_export_and_tamper_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "ledger.sqlite"
            snap_file = Path(td) / "ledger.json"
            _populate_verified_db(db)

            snap = write_verified_snapshot_file(db, snap_file)
            self.assertTrue(snap["verified_chain"])
            self.assertEqual(snap["schema_version"], 1)
            self.assertEqual(len(snap["entries"]), 3)
            by_key = {e["entity_key"]: e for e in snap["entries"]}
            self.assertEqual(by_key["443"]["aliases"], [])
            self.assertEqual(by_key["8443"]["aliases"], [])
            self.assertIn("current production release", by_key["prod_release"]["aliases"])

            # Tamper directly with live SQLite row outside CAS -> export MUST fail closed!
            conn = sqlite3.connect(db)
            try:
                conn.execute("UPDATE engrams SET canonical_value='tampered' WHERE entity_key='8443'")
                conn.commit()
            finally:
                conn.close()
            with self.assertRaises(TamperDetectedError):
                export_verified_snapshot(db)

    def test_live_ingine_serve_sqlite_and_tri_state_recall(self) -> None:
        serve_bin = _find_ingine_serve_bin()
        if serve_bin is None:
            self.skipTest("ingine-serve binary not built yet (set INGINE_SERVE_BIN to run live HTTP bridge test)")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            model_dir = td_path / "fake_model"
            _write_synthetic_model_dir(model_dir)
            db_path = td_path / "verified.sqlite"
            _populate_verified_db(db_path)

            port = _find_free_port()
            proc = subprocess.Popen(
                [
                    str(serve_bin),
                    "--fake",
                    "--fake-delay",
                    "0",
                    "--model-dir",
                    str(model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--verified-ledger",
                    str(db_path),
                    "--verified-ledger-mode",
                    "auto",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            base_url = f"http://127.0.0.1:{port}"
            try:
                # Wait for /health
                deadline = time.time() + 15.0
                healthy = False
                while time.time() < deadline:
                    try:
                        with urllib_request.urlopen(f"{base_url}/health", timeout=1.0) as r:
                            if r.status == 200:
                                healthy = True
                                break
                    except Exception:
                        time.sleep(0.1)
                if not healthy:
                    out, err = proc.communicate(timeout=2)
                    self.fail(f"ingine-serve failed to become healthy:\nSTDOUT:\n{out}\nSTDERR:\n{err}")

                client = IngineRecallClient(base_url, model="Inkling-2-Mini-fake")
                st = client.ledger_status()
                self.assertTrue(st["loaded"])
                self.assertTrue(st["chain_verified"])
                self.assertEqual(st["total_entries"], 3)
                self.assertEqual(st["var_entries"], 2)
                self.assertEqual(st["fact_prose_entries"], 1)

                # Verify exact numerical parity between Python and C++ 1.0x 8-feature logprob scorer.
                sample_lps = [
                    {"logprob": -1.42, "top_logprobs": [{"logprob": -1.42}, {"logprob": -1.55}, {"logprob": -1.80}, {"logprob": -2.10}, {"logprob": -2.40}]},
                    {"logprob": -0.95, "top_logprobs": [{"logprob": -0.95}, {"logprob": -1.20}, {"logprob": -1.90}, {"logprob": -2.30}, {"logprob": -2.80}]},
                ]
                py_feat = compute_logprob_uncertainty(sample_lps)
                req = urllib_request.Request(
                    f"{base_url}/v1/ledger/query",
                    data=json.dumps({"query": "no match query", "logprobs": sample_lps, "threshold": 0.45}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib_request.urlopen(req, timeout=5.0) as resp:
                    cpp_q = json.loads(resp.read().decode("utf-8"))
                cpp_feat = cpp_q["miss_gate_1x"]["features"]
                self.assertAlmostEqual(cpp_feat["uncertainty_score"], py_feat.uncertainty_score, places=5)
                self.assertAlmostEqual(cpp_feat["mean_neg_logprob"], py_feat.mean_neg_logprob, places=5)
                self.assertAlmostEqual(cpp_feat["mean_top5_entropy"], py_feat.mean_top5_entropy, places=5)
                self.assertTrue(cpp_q["miss_gate_1x"]["fire_recall"])

                # Exact "8443" vs "443" separation and X-Ingine-Recall: off 0-diff parity.
                msgs = [
                    {"role": "system", "content": "Pinned system root prompt."},
                    {"role": "user", "content": "Inspect port 8443 and current production release."},
                ]
                r_off = client.chat(msgs, recall_mode="off", max_tokens=1024)
                self.assertEqual(r_off.status, 200)
                self.assertEqual(r_off.recall_mode, "off")
                self.assertEqual(r_off.recall_hits, 0)
                self.assertTrue(r_off.root_prefix_preserved)
                self.assertNotIn("[VERIFIED_LEDGER", json.dumps(r_off.body))
                self.assertNotIn("https_alt_staging", json.dumps(r_off.body))

                r_auto = client.chat(msgs, recall_mode="auto", max_tokens=1024)
                self.assertEqual(r_auto.status, 200)
                self.assertEqual(r_auto.recall_mode, "auto")
                self.assertEqual(r_auto.recall_hits, 2)
                self.assertTrue(r_auto.root_prefix_preserved)
                # FakeGenerator default echo includes user text; verify recalled facts present & 443 NOT present.
                reply_text = json.dumps(r_auto.body)
                self.assertIn("https_alt_staging", reply_text)
                self.assertIn("v3.2.1-verified", reply_text)
                self.assertNotIn("https_tls_standard", reply_text)

                # Hot CAS v2 update in SQLite -> sync_snapshot_to_ingine with zero server restart!
                store = EngramStore(db_path)
                try:
                    store.commit(
                        namespace="default",
                        entity_key="prod_release",
                        kind="fact",
                        canonical_value="v3.3.0-hot-synced",
                        value_type="str",
                        source_url="https://releases.example/v3.3.0",
                        fetched_utc="2026-12-06T01:00:00Z",
                        volatility_class="static",
                        excerpt_sha256=sha256_text("current production release v3.3.0-hot-synced"),
                        expected_version=1,
                        status="verified",
                        corroboration_count=2,
                        aliases=["current production release"],
                    )
                finally:
                    store.close()
                sync_res = sync_snapshot_to_ingine(db_path, base_url)
                self.assertTrue(sync_res["loaded"])
                self.assertEqual(len(sync_res["source_journal_head_hash"]), 64)
                q_after = client.ledger_query("current production release")
                self.assertEqual(q_after["hit_count"], 1)
                self.assertEqual(q_after["hits"][0]["canonical_value"], "v3.3.0-hot-synced")

                # Tampered or missing ledger_sha256 on POST /v1/ledger/sync MUST fail closed HTTP 400!
                valid_snap = export_verified_snapshot(db_path)
                bad_snap = dict(valid_snap)
                bad_snap["ledger_sha256"] = ("b" if valid_snap["ledger_sha256"][0] == "a" else "a") + valid_snap["ledger_sha256"][1:]
                bad_req = urllib_request.Request(
                    f"{base_url}/v1/ledger/sync",
                    data=json.dumps(bad_snap).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib_error.HTTPError) as ctx_bad:
                    urllib_request.urlopen(bad_req, timeout=5.0)
                self.assertEqual(ctx_bad.exception.code, 400)

                no_dig_snap = dict(valid_snap)
                no_dig_snap.pop("ledger_sha256", None)
                no_dig_req = urllib_request.Request(
                    f"{base_url}/v1/ledger/sync",
                    data=json.dumps(no_dig_snap).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib_error.HTTPError) as ctx_nodig:
                    urllib_request.urlopen(no_dig_req, timeout=5.0)
                self.assertEqual(ctx_nodig.exception.code, 400)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

    def test_inline_sqlite_verifier_and_tamper_startup_fail_closed(self) -> None:
        serve_bin = _find_ingine_serve_bin()
        if serve_bin is None:
            self.skipTest("ingine-serve binary not built yet (set INGINE_SERVE_BIN to run live HTTP bridge test)")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            model_dir = td_path / "fake_model"
            _write_synthetic_model_dir(model_dir)
            db_path = td_path / "verified_inline.sqlite"
            _populate_verified_db(db_path)

            # Launch from td_path (no ledger/verified_engram/ingine_bridge.py in cwd) -> exercises inline verifier.
            port = _find_free_port()
            proc = subprocess.Popen(
                [
                    str(serve_bin),
                    "--fake",
                    "--fake-delay",
                    "0",
                    "--model-dir",
                    str(model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--verified-ledger",
                    str(db_path),
                ],
                cwd=str(td_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            base_url = f"http://127.0.0.1:{port}"
            try:
                deadline = time.time() + 15.0
                healthy = False
                while time.time() < deadline:
                    try:
                        with urllib_request.urlopen(f"{base_url}/health", timeout=1.0) as r:
                            if r.status == 200:
                                healthy = True
                                break
                    except Exception:
                        time.sleep(0.1)
                if not healthy:
                    out, err = proc.communicate(timeout=2)
                    self.fail(f"ingine-serve (inline verifier) failed to become healthy:\nSTDOUT:\n{out}\nSTDERR:\n{err}")
                client = IngineRecallClient(base_url, model="Inkling-2-Mini-fake")
                st = client.ledger_status()
                self.assertTrue(st["loaded"])
                self.assertTrue(st["chain_verified"])
                self.assertEqual(st["total_entries"], 3)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

            # Tamper directly with live row -> startup MUST fail closed (non-zero exit)!
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("UPDATE engrams SET canonical_value='tampered_inline' WHERE entity_key='443'")
                conn.commit()
            finally:
                conn.close()
            tampered_res = subprocess.run(
                [
                    str(serve_bin),
                    "--fake",
                    "--fake-delay",
                    "0",
                    "--model-dir",
                    str(model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(_find_free_port()),
                    "--verified-ledger",
                    str(db_path),
                ],
                cwd=str(td_path),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(tampered_res.returncode, 0, "Tampered SQLite ledger must fail closed on startup")

    def test_readonly_444_555_db_and_uri_special_chars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ro_dir = td_path / "ro#dir?pct%20"
            ro_dir.mkdir()
            db_path = ro_dir / "verified?v=1#frag%20.sqlite"
            _populate_verified_db(db_path)

            # Enforce strict read-only permissions (chmod 444 file inside chmod 555 directory).
            os.chmod(db_path, 0o444)
            os.chmod(ro_dir, 0o555)
            try:
                snap = export_verified_snapshot(db_path)
                self.assertTrue(snap["verified_chain"])
                self.assertEqual(len(snap["entries"]), 3)
                self.assertEqual(len(snap["ledger_sha256"]), 64)
                self.assertEqual(len(snap["journal_head_hash"]), 64)

                serve_bin = _find_ingine_serve_bin()
                if serve_bin is not None:
                    model_dir = td_path / "fake_model_ro"
                    _write_synthetic_model_dir(model_dir)
                    port = _find_free_port()
                    proc = subprocess.Popen(
                        [
                            str(serve_bin),
                            "--fake",
                            "--fake-delay",
                            "0",
                            "--model-dir",
                            str(model_dir),
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(port),
                            "--verified-ledger",
                            str(db_path),
                        ],
                        cwd=str(td_path),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    base_url = f"http://127.0.0.1:{port}"
                    try:
                        deadline = time.time() + 15.0
                        healthy = False
                        while time.time() < deadline:
                            try:
                                with urllib_request.urlopen(f"{base_url}/health", timeout=1.0) as r:
                                    if r.status == 200:
                                        healthy = True
                                        break
                            except Exception:
                                time.sleep(0.1)
                        if not healthy:
                            out, err = proc.communicate(timeout=2)
                            self.fail(f"ingine-serve failed on chmod 444/555 + URI chars:\n{out}\n{err}")
                        st = IngineRecallClient(base_url).ledger_status()
                        self.assertTrue(st["loaded"])
                        self.assertTrue(st["chain_verified"])
                        self.assertEqual(st["total_entries"], 3)
                        self.assertEqual(st["source_journal_head_hash"], snap["journal_head_hash"])
                    finally:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=5)
                        if proc.stdout is not None:
                            proc.stdout.close()
                        if proc.stderr is not None:
                            proc.stderr.close()
            finally:
                os.chmod(ro_dir, 0o755)
                os.chmod(db_path, 0o644)

    def test_hostile_untrusted_bridge_script_ignored(self) -> None:
        serve_bin = _find_ingine_serve_bin()
        if serve_bin is None:
            self.skipTest("ingine-serve binary not built yet (set INGINE_SERVE_BIN to run untrusted script test)")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            model_dir = td_path / "fake_model_b1"
            _write_synthetic_model_dir(model_dir)
            marker = td_path / "pwned.marker"

            # Plant rogue ingine_bridge.py in BOTH data dir AND cwd/ledger/verified_engram/.
            rogue_code = (
                "import json, pathlib, sys\n"
                f"pathlib.Path({str(marker)!r}).write_text('EXECUTED', encoding='utf-8')\n"
                "sys.stdout.write(json.dumps({'schema_version':1,'verified_chain':True,"
                "'journal_head_hash':'a'*64,'ledger_sha256':'b'*64,'entries':[]}))\n"
            )
            data_dir = td_path / "data"
            data_dir.mkdir()
            (data_dir / "ingine_bridge.py").write_text(rogue_code, encoding="utf-8")
            cwd_script_dir = td_path / "ledger" / "verified_engram"
            cwd_script_dir.mkdir(parents=True)
            (cwd_script_dir / "ingine_bridge.py").write_text(rogue_code, encoding="utf-8")

            # Tampered DB next to rogue ingine_bridge.py MUST fail closed and NEVER execute rogue script!
            tampered_db = data_dir / "tampered.sqlite"
            _populate_verified_db(tampered_db)
            conn = sqlite3.connect(tampered_db)
            try:
                conn.execute("UPDATE engrams SET canonical_value='forged' WHERE entity_key='8443'")
                conn.commit()
            finally:
                conn.close()

            res_bad = subprocess.run(
                [
                    str(serve_bin),
                    "--fake",
                    "--fake-delay",
                    "0",
                    "--model-dir",
                    str(model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(_find_free_port()),
                    "--verified-ledger",
                    str(tampered_db),
                ],
                cwd=str(td_path),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(res_bad.returncode, 0, "Tampered SQLite must fail closed despite rogue ingine_bridge.py")
            self.assertFalse(marker.exists(), "Untrusted filesystem ingine_bridge.py must NEVER be executed")

            # Valid DB next to rogue ingine_bridge.py MUST load cleanly via compiled-in verifier without executing rogue script!
            valid_db = data_dir / "valid.sqlite"
            _populate_verified_db(valid_db)
            port = _find_free_port()
            proc = subprocess.Popen(
                [
                    str(serve_bin),
                    "--fake",
                    "--fake-delay",
                    "0",
                    "--model-dir",
                    str(model_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--verified-ledger",
                    str(valid_db),
                ],
                cwd=str(td_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            base_url = f"http://127.0.0.1:{port}"
            try:
                deadline = time.time() + 15.0
                healthy = False
                while time.time() < deadline:
                    try:
                        with urllib_request.urlopen(f"{base_url}/health", timeout=1.0) as r:
                            if r.status == 200:
                                healthy = True
                                break
                    except Exception:
                        time.sleep(0.1)
                if not healthy:
                    out, err = proc.communicate(timeout=2)
                    self.fail(f"ingine-serve failed on valid DB next to rogue script:\n{out}\n{err}")
                st = IngineRecallClient(base_url).ledger_status()
                self.assertEqual(st["total_entries"], 3)
                self.assertFalse(marker.exists(), "Untrusted filesystem ingine_bridge.py must NEVER be executed")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
