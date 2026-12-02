#!/usr/bin/env python3
"""Unit and live-mock integration tests for tools/strix_halo_full_parity.py (3-Strix Full Parity Pack)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import strix_halo_full_parity as sfp  # noqa: E402
import strix_halo_verify as shv  # noqa: E402


def _write_full_parity_mock_serve(path: Path, sha256_hex: str) -> None:
    """Write a stdlib Python HTTP mock server supporting all 7 full-parity endpoints & contracts."""
    script = f"""#!{sys.executable}
import argparse, http.server, json, re, socketserver, sys, time

SHA = "{sha256_hex}"

p = argparse.ArgumentParser()
p.add_argument("--model-dir")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, required=True)
p.add_argument("--engine", action="store_true")
p.add_argument("--fake", action="store_true")
p.add_argument("--spec", action="store_true")
p.add_argument("--dense-fp8", action="store_true")
p.add_argument("--kv-fp8", action="store_true")
p.add_argument("--max-ctx", type=int, default=65536)
p.add_argument("--park-host-mb", type=int, default=0)
a, _ = p.parse_known_args()

# Emit authoritative runtime identity log just like ingine-serve main.cpp.
if not a.fake:
    sys.stderr.write(f"runtime identity: backend=hip selected_device_arch=gfx1151 content_sha256={{SHA}}\\n")
    sys.stderr.flush()

STATE = {{
    "elastic_parked": [],   # list of (prefix_words_tuple, needle)
    "anthropic_prefixes": set(),
    "openai_prefixes": set(),
}}

NEEDLE_RE = re.compile(r"STRIX-PARITY-[0-9A-F]+")


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        return

    def _send_json(self, code, obj, extra_headers=None):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        elastic_on = not a.fake
        if self.path == "/health":
            obj = {{
                "status": "ok",
                "model": "inkling-2-mini-abliterated",
                "max_model_len": 2097152 if elastic_on else a.max_ctx,
                "dense_max_model_len": a.max_ctx,
                "elastic_kv_enabled": elastic_on,
                "elastic_kv_mode": "elastic-arm3" if elastic_on else "dense",
            }}
            if not a.fake:
                obj["backend"] = "hip"
                obj["selected_device_arch"] = "gfx1151"
                obj["content_sha256"] = SHA
            self._send_json(200, obj)
            return
        if self.path == "/v1/models":
            card = {{
                "id": "inkling-2-mini-abliterated",
                "object": "model",
                "max_model_len": 2097152 if elastic_on else a.max_ctx,
            }}
            if not a.fake:
                card["backend"] = "hip"
                card["selected_device_arch"] = "gfx1151"
                card["content_sha256"] = SHA
            self._send_json(200, {{"object": "list", "data": [card]}})
            return
        self._send_json(404, {{"error": "not found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/v1/messages/count_tokens":
            sys_txt = str(req.get("system") or "")
            msg_txt = " ".join(str(m.get("content") or "") for m in req.get("messages", []))
            toks = max(1, len((sys_txt + " " + msg_txt).split()))
            self._send_json(200, {{"input_tokens": toks}})
            return

        if self.path == "/v1/messages":
            sys_txt = str(req.get("system") or "")
            msgs = req.get("messages") or []
            inline_sys = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")
            user_txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") != "system")
            prefix_key = sys_txt + "\\n" + inline_sys
            prefix_toks = max(1, len(prefix_key.split()))
            total_in = max(1, len((prefix_key + " " + user_txt).split()))
            cached = prefix_toks if prefix_key in STATE["anthropic_prefixes"] else 0
            STATE["anthropic_prefixes"].add(prefix_key)
            if not req.get("stream", False):
                self._send_json(
                    200,
                    {{
                        "id": "msg_mock_1",
                        "type": "message",
                        "role": "assistant",
                        "model": req.get("model") or "inkling-2-mini-abliterated",
                        "content": [{{"type": "text", "text": "READY verified."}}],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {{
                            "input_tokens": total_in,
                            "output_tokens": 4,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": cached,
                        }},
                    }},
                    extra_headers={{"X-Ingine-Kv-Mode": "dense"}},
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Ingine-Kv-Mode", "dense")
            self.end_headers()
            evs = [
                ("message_start", {{"type": "message_start", "message": {{"id": "msg_mock_2", "type": "message", "role": "assistant", "content": [], "usage": {{"input_tokens": total_in, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}}}}}),
                ("content_block_start", {{"type": "content_block_start", "index": 0, "content_block": {{"type": "text", "text": ""}}}}),
                ("content_block_delta", {{"type": "content_block_delta", "index": 0, "delta": {{"type": "text_delta", "text": "Confirmed."}}}}),
                ("content_block_stop", {{"type": "content_block_stop", "index": 0}}),
                ("message_delta", {{"type": "message_delta", "delta": {{"stop_reason": "end_turn", "stop_sequence": None}}, "usage": {{"input_tokens": total_in, "output_tokens": 3, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached}}}}),
                ("message_stop", {{"type": "message_stop"}}),
            ]
            for ev_name, payload in evs:
                self.wfile.write(f"event: {{ev_name}}\\ndata: {{json.dumps(payload)}}\\n\\n".encode("utf-8"))
                self.wfile.flush()
            return

        if self.path != "/v1/chat/completions":
            self._send_json(404, {{"error": "not found"}})
            return

        msgs = req.get("messages") or []
        max_toks = int(req.get("max_completion_tokens") or req.get("max_tokens") or 16)
        ignore_eos = bool(req.get("ignore_eos", False))
        full_text = " ".join(str(m.get("content") or "") for m in msgs)
        words = full_text.split()
        prompt_tokens = max(1, len(words))

        is_elastic = (not a.fake) and (prompt_tokens > a.max_ctx)
        kv_mode = "elastic-arm3" if is_elastic else "dense"
        cached_tokens = 0

        if is_elastic and a.park_host_mb > 0:
            # Check persistent ElasticParked prefix match (up to first 80% of words)
            for parked_prefix in STATE["elastic_parked"]:
                n_cmp = len(parked_prefix)
                if len(words) >= n_cmp and words[:n_cmp] == parked_prefix:
                    cached_tokens = n_cmp
                    break
            snap_len = max(1, int(len(words) * 0.90))
            if cached_tokens == 0:
                STATE["elastic_parked"].append(words[:snap_len])
        elif len(msgs) >= 4:
            key = str(msgs[1].get("content") or "")
            if key in STATE["openai_prefixes"]:
                cached_tokens = max(1, len(key.split()))
        elif len(msgs) >= 2:
            STATE["openai_prefixes"].add(str(msgs[1].get("content") or ""))

        # Simulate faster decode when --spec is active and faster TTFT when ElasticParked hits.
        delay_prefill = 0.002 if cached_tokens > 0 else (0.02 if is_elastic else 0.003)
        delay_tok = 0.0004 if a.spec else 0.0012

        needle_m = NEEDLE_RE.search(full_text)
        if ignore_eos:
            n_emit = max_toks
            finish_reason = "length"
            out_pieces = [f"t{{i}} " for i in range(n_emit)]
        elif max_toks == 1:
            # Emit pre-prefill role chunk, then sleep, then hidden control token (no text delta!) to test total_s fallback.
            n_emit = 1
            finish_reason = "length"
            out_pieces = []
        elif needle_m is not None:
            n_emit = 3
            finish_reason = "stop"
            out_pieces = [needle_m.group(0), " ", "verified"]
        elif "single word OK" in full_text:
            n_emit = 2
            finish_reason = "stop"
            out_pieces = ["OK", "."]
        else:
            n_emit = min(max_toks, 8)
            finish_reason = "stop" if n_emit < max_toks else "length"
            out_pieces = [f"w{{i}} " for i in range(n_emit)]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("X-Ingine-Kv-Mode", kv_mode)
        self.end_headers()

        # Pre-prefill role chunk (matches chat_server.cpp)
        role_chunk = {{
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [{{"index": 0, "delta": {{"role": "assistant", "content": ""}}, "finish_reason": None}}],
            "usage": None,
        }}
        self.wfile.write(f"data: {{json.dumps(role_chunk)}}\\n\\n".encode("utf-8"))
        self.wfile.flush()

        time.sleep(delay_prefill)
        for piece in out_pieces:
            chunk = {{
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "choices": [{{"index": 0, "delta": {{"content": piece}}, "finish_reason": None}}],
                "usage": None,
            }}
            self.wfile.write(f"data: {{json.dumps(chunk)}}\\n\\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(delay_tok)

        fin_chunk = {{
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [{{"index": 0, "delta": {{}}, "finish_reason": finish_reason}}],
            "usage": None,
        }}
        usage_chunk = {{
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": {{
                "prompt_tokens": prompt_tokens,
                "completion_tokens": n_emit,
                "total_tokens": prompt_tokens + n_emit,
                "prompt_tokens_details": {{"cached_tokens": cached_tokens}},
            }},
        }}
        self.wfile.write(f"data: {{json.dumps(fin_chunk)}}\\n\\n".encode("utf-8"))
        self.wfile.write(f"data: {{json.dumps(usage_chunk)}}\\n\\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


Server((a.host, a.port), Handler).serve_forever()
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class TestStrixHaloFullParity(unittest.TestCase):
    def test_end_to_end_full_parity_pack_and_sha256sums(self) -> None:
        sha_hex = "c" * 64
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            serve_bin = td_path / "mock_ingine_serve.py"
            model_dir = td_path / "Inkling-2-Mini-ingine"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type": "inkling2"}\n', encoding="utf-8")
            out_dir = td_path / "parity_out"
            _write_full_parity_mock_serve(serve_bin, sha_hex)

            rc = sfp.main(
                [
                    "--repo-root",
                    str(REPO_ROOT),
                    "--model-dir",
                    str(model_dir),
                    "--out-dir",
                    str(out_dir),
                    "--node-label",
                    "strix-unit-1",
                    "--preset",
                    "cpu-dev",
                    "--skip-build",
                    "--serve-bin",
                    str(serve_bin),
                    "--dense-fp8",
                    "--kv-fp8",
                    "--decode-max-tokens",
                    "8",
                    "--prefill-lengths",
                    "128,256",
                    "--spec-prefill-lengths",
                    "128",
                    "--agent-lengths",
                    "128",
                    "--cold-tokens",
                    "128",
                    "--elastic-dense-ctx",
                    "256",
                    "--elastic-target-tokens",
                    "512",
                    "--elastic-park-host-mb",
                    "1024",
                    "--ignore-eos-max-tokens",
                    "16",
                    "--anthropic-prefix-words",
                    "120",
                    "--startup-timeout-s",
                    "15",
                ]
            )
            self.assertEqual(rc, 0)

            report = json.loads((out_dir / "full_parity_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["all_gates_pass"])
            self.assertTrue(report["gates"]["preflight"])
            self.assertTrue(report["gates"]["build_ctest_zero_cuda"])
            self.assertTrue(report["gates"]["runtime_identity"])
            self.assertTrue(report["gates"]["plain_and_spec_bench"])
            self.assertTrue(report["gates"]["floor_model_refusal_guard"])
            self.assertTrue(report["gates"]["ignore_eos"])
            self.assertTrue(report["gates"]["anthropic_messages"])
            self.assertTrue(report["gates"]["elastic_qtail24_and_parked"])

            # Verify exact CLI args persisted for both plain and --spec benches.
            plain_flags = report["bench_plain"]["serve_config"]["flags"]
            spec_flags = report["bench_spec"]["serve_config"]["flags"]
            self.assertFalse(plain_flags["spec"])
            self.assertTrue(plain_flags["dense_fp8"])
            self.assertTrue(plain_flags["kv_fp8"])
            self.assertTrue(spec_flags["spec"])
            self.assertTrue(spec_flags["dense_fp8"])
            self.assertTrue(spec_flags["kv_fp8"])

            # Verify Qwen3.8-Flash-Next floor refused Inkling-2-Mini while auto recorded unpinned baseline.
            self.assertEqual(report["qwen_floor_refusal_check"]["verdict"], "REFUSED_MODEL_FLOOR_MISMATCH")
            self.assertEqual(report["score_plain"]["verdict"], "UNSCORED_NO_PINNED_FLOOR")

            # Verify 1-token prefill probes used real total_s (no bogus multi-million tok/s from role chunk).
            p128 = report["bench_plain"]["prefill_runs"]["128"]
            self.assertEqual(p128["ttft_s"], p128["total_s"])
            self.assertEqual(p128["decode_tok_s"], 0.0)

            # Verify runtime identity fields populated.
            rt_id = report["feature_parity"]["runtime_identity"]
            self.assertEqual(rt_id["backend"], "hip")
            self.assertEqual(rt_id["selected_device_arch"], "gfx1151")
            self.assertEqual(rt_id["content_sha256"], sha_hex)

            # Verify ignore_eos contract (false stopped early, true hit exact max_tokens=16 with finish_reason=length).
            ieos = report["feature_parity"]["ignore_eos"]
            self.assertTrue(ieos["ok"])
            self.assertTrue(ieos["control_stopped_earlier"])
            self.assertEqual(ieos["test_ignore_eos_true"]["completion_tokens"], 16)
            self.assertEqual(ieos["test_ignore_eos_true"]["finish_reason"], "length")

            # Verify Anthropic /v1/messages + count_tokens + prefix cache hit on Turn 2 SSE.
            anth = report["feature_parity"]["anthropic_messages"]
            self.assertTrue(anth["ok"])
            self.assertGreater(anth["count_tokens"]["input_tokens"], 100)
            self.assertGreater(anth["turn2_stream_prefix_cache"]["cache_read_input_tokens"], 100)

            # Verify Arm3 q_tail=24 elastic smoke + persistent ElasticParked multi-session restore.
            el = report["feature_parity"]["elastic_qtail24_and_parked"]
            self.assertTrue(el["ok"])
            self.assertEqual(el["turn1_cold_64k"]["kv_mode"], "elastic-arm3")
            self.assertEqual(el["turn1_cold_64k"]["cached_tokens"], 0)
            self.assertTrue(el["turn1_cold_64k"]["needle_found"])
            self.assertEqual(el["turn2_warm_parked_64k"]["kv_mode"], "elastic-arm3")
            self.assertGreater(el["turn2_warm_parked_64k"]["cached_tokens"], 400)
            self.assertTrue(el["turn2_warm_parked_64k"]["needle_found"])

            # Verify SHA256SUMS manifest matches every output file cleanly and catches tampering.
            sums_check = sfp.verify_sha256sums(out_dir)
            self.assertTrue(sums_check["ok"])
            self.assertGreaterEqual(sums_check["checked"], 9)
            self.assertEqual(sums_check["mismatches"], [])

            # Also verify `sha256sum -c SHA256SUMS` exits 0!
            chk = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(out_dir), capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

            # Tamper one artifact -> verify_sha256sums fails closed.
            (out_dir / "bench_plain.json").write_text("{}\n", encoding="utf-8")
            bad_check = sfp.verify_sha256sums(out_dir)
            self.assertFalse(bad_check["ok"])
            self.assertTrue(any("bench_plain.json" in m for m in bad_check["mismatches"]))

    def test_shell_wrapper_syntax_and_executable_bit(self) -> None:
        wrapper = TOOLS_DIR / "run_strix_full_parity.sh"
        self.assertTrue(wrapper.exists())
        res = subprocess.run(["bash", "-n", str(wrapper)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        help_res = subprocess.run([str(wrapper), "--help"], capture_output=True, text=True)
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("Usage:", help_res.stdout)
        self.assertIn("--elastic-max-tokens", help_res.stdout)

    def test_skip_build_expands_tilde_serve_bin_and_early_fail_seals_sha256sums(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = root / "home"
            fake_home.mkdir()
            tilde_bin = fake_home / "ingine-serve-mock"
            tilde_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            tilde_bin.chmod(0o755)

            model_dir = root / "Inkling-2-Mini-ingine"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type": "inkling2"}\n', encoding="utf-8")

            # Early-fail path 1: preflight fails (require_gfx1151=True with no gfx1151 detected) -> Gate 8 still sealed.
            out_pre = root / "out_preflight_fail"
            with mock.patch.object(shv, "parse_gfx_targets_from_rocminfo", return_value=[]):
                rep_pre = sfp.run_full_parity(
                    repo_root=REPO_ROOT,
                    model_dir=model_dir,
                    out_dir=out_pre,
                    preset="cpu-dev",
                    require_gfx1151=True,
                    skip_build=True,
                    serve_bin_override=Path("~/ingine-serve-mock"),
                    node_label="early-fail-preflight",
                )
            self.assertFalse(rep_pre["all_gates_pass"])
            self.assertFalse(rep_pre["gates"]["preflight"])
            self.assertTrue(rep_pre["sha256sums"]["ok"])
            disk_pre = json.loads((out_pre / "full_parity_report.json").read_text(encoding="utf-8"))
            self.assertIn("sha256sums", disk_pre)
            self.assertTrue(disk_pre["sha256sums"]["ok"])
            summary_pre = (out_pre / "FULL_PARITY_SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("| 8. `SHA256SUMS` Manifest | **PASS** |", summary_pre)
            chk_pre = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(out_pre), capture_output=True, text=True)
            self.assertEqual(chk_pre.returncode, 0, chk_pre.stdout + chk_pre.stderr)

            # Early-fail path 2: --skip-build with `~/...` expands tilde before .exists(); mock dirty ldd -> build gate fails,
            # proving tilde expansion succeeded (no ValueError) AND build early-fail path seals SHA256SUMS accurately.
            out_bt = root / "out_build_fail"
            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}), mock.patch.object(
                shv,
                "check_zero_cuda_linkage",
                return_value={"zero_cuda_clean": False, "checked": [{"binary": str(tilde_bin), "cuda_libs": ["libcudart.so"]}]},
            ):
                rep_bt = sfp.run_full_parity(
                    repo_root=REPO_ROOT,
                    model_dir=model_dir,
                    out_dir=out_bt,
                    preset="cpu-dev",
                    require_gfx1151=False,
                    skip_build=True,
                    serve_bin_override=Path("~/ingine-serve-mock"),
                    node_label="early-fail-build",
                )
            self.assertFalse(rep_bt["all_gates_pass"])
            self.assertTrue(rep_bt["gates"]["preflight"])
            self.assertFalse(rep_bt["gates"]["build_ctest_zero_cuda"])
            self.assertEqual(rep_bt["build_test"]["serve_bin"], str(tilde_bin.resolve()))
            self.assertTrue(rep_bt["sha256sums"]["ok"])
            disk_bt = json.loads((out_bt / "full_parity_report.json").read_text(encoding="utf-8"))
            self.assertTrue(disk_bt["sha256sums"]["ok"])
            summary_bt = (out_bt / "FULL_PARITY_SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("| 8. `SHA256SUMS` Manifest | **PASS** |", summary_bt)
            chk_bt = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=str(out_bt), capture_output=True, text=True)
            self.assertEqual(chk_bt.returncode, 0, chk_bt.stdout + chk_bt.stderr)


if __name__ == "__main__":
    unittest.main()
