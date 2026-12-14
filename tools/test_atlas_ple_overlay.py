#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-mock unit, adversarial security, and loopback HTTP tests for atlas_ple_overlay.py."""
from __future__ import annotations

import http.server
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any

import atlas_ple_overlay as cli


class _MockIngineState:
    """In-memory replica of main@af0ea3cd Qwen4ExpGpuBackend PLE overlay state."""

    def __init__(self, ple_head_dim: int = 8, ple_table_rows: int = 4096) -> None:
        self.ple_head_dim = ple_head_dim
        self.ple_table_rows = ple_table_rows
        self.supported = True
        self.rows: dict[int, tuple[float, ...]] = {}
        self.overlay_hits = 0
        self.base_ple_edits = 0
        self.ple_cache_evictions = 39277
        self.prefix_cache_invalidations = 0
        self.last_headers: dict[str, str] = {}
        self.seen_origin_header = False
        # Fault injection knobs for adversarial client tests.
        self.fault_mode: str = ""
        self.redirect_target: str = ""

    def status_dict(self) -> dict[str, Any]:
        active = bool(self.rows)
        overlay_bytes = len(self.rows) * self.ple_head_dim * 4
        serialized_bytes = (
            cli.HEADER_BYTES + len(self.rows) * (8 + self.ple_head_dim * 4) if active else 0
        )
        return {
            "supported": self.supported,
            "active": active,
            "entry_count": len(self.rows),
            "overlay_bytes": overlay_bytes,
            "serialized_bytes": serialized_bytes,
            "overlay_hits": self.overlay_hits,
            "base_ple_edits": self.base_ple_edits,
            "ple_cache_hits": 1200,
            "ple_cache_misses": 53162,
            "ple_cache_evictions": self.ple_cache_evictions,
            "ple_cache_bytes": 1048576,
            "ple_cache_slots": 2012,
            "ple_mmap_bytes": 21045339750,
            "ple_table_rows": self.ple_table_rows,
            "ple_head_dim": self.ple_head_dim,
            "ple_n_heads": 16,
            "prefix_cache_invalidations": self.prefix_cache_invalidations,
        }


class _LoopbackServer:
    def __init__(self, state: _MockIngineState) -> None:
        self.state = state
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        st = self.state

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _record(self) -> None:
                st.last_headers = {k.lower(): v for k, v in self.headers.items()}
                if "origin" in st.last_headers:
                    st.seen_origin_header = True

            def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _send_json(self, code: int, obj: Any) -> None:
                self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

            def do_GET(self) -> None:
                self._record()
                if st.fault_mode == "redirect":
                    self._send(302, b"", "text/plain", {"Location": st.redirect_target})
                    return
                if st.fault_mode == "redirect_once":
                    st.fault_mode = ""
                    self._send(302, b"", "text/plain", {"Location": st.redirect_target})
                    return
                if st.fault_mode == "bad_cl":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "not-a-number")
                    self.end_headers()
                    return
                if st.fault_mode == "huge_cl":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(cli.MAX_OVERLAY_BYTES + 1))
                    self.end_headers()
                    return
                if st.fault_mode == "stream_overflow":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self.wfile.write(b"A" * 2048)
                    self.close_connection = True
                    return
                if st.fault_mode == "bad_status_schema":
                    self._send_json(200, {"hello": "world"})
                    return
                if st.fault_mode == "http_500_huge_err":
                    self.send_response(500)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(cli.MAX_OVERLAY_BYTES + 5))
                    self.end_headers()
                    return

                if self.path == "/v1/ple-overlay":
                    if not st.supported:
                        self._send_json(400, {"error": "ple_overlay is not supported by this model backend"})
                        return
                    self._send_json(200, st.status_dict())
                elif self.path == "/v1/ple-overlay/export":
                    if "origin" in st.last_headers:
                        self._send_json(403, {"error": "cross-origin requests are forbidden"})
                        return
                    if st.fault_mode == "corrupt_export":
                        self._send(200, b"NOT_PLOVL_HTML_PAGE", "application/octet-stream")
                        return
                    if st.fault_mode == "tamper_export_row":
                        bad_rows = {
                            k: tuple(v + 1.0 for v in vec) for k, vec in st.rows.items()
                        }
                        payload = cli.serialize_ple_overlay_binary(bad_rows, st.ple_head_dim)
                        self._send(200, payload, "application/octet-stream")
                        return
                    if not st.rows:
                        self._send_json(404, {"error": "no active ple_overlay to export"})
                        return
                    payload = cli.serialize_ple_overlay_binary(st.rows, st.ple_head_dim)
                    self._send(200, payload, "application/octet-stream")
                else:
                    self._send_json(404, {"error": f"no route for GET {self.path}"})

            def do_POST(self) -> None:
                self._record()
                if st.fault_mode == "redirect":
                    self._send(302, b"", "text/plain", {"Location": st.redirect_target})
                    return
                if self.path != "/v1/ple-overlay":
                    self._send_json(404, {"error": f"no route for POST {self.path}"})
                    return
                if "origin" in st.last_headers:
                    self._send_json(403, {"error": "cross-origin requests are forbidden"})
                    return
                if "content-length" not in st.last_headers:
                    self._send_json(411, {"error": "Content-Length required"})
                    return
                length = int(st.last_headers["content-length"])
                body = self.rfile.read(length)
                ctype = st.last_headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype == "application/octet-stream":
                    try:
                        parsed = cli.parse_ple_overlay_binary(body, max_rows=st.ple_table_rows)
                    except cli.OverlayError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    if parsed.ple_head_dim != st.ple_head_dim:
                        self._send_json(400, {"error": "ple_head_dim mismatch"})
                        return
                    st.rows = dict(parsed.rows)
                    st.prefix_cache_invalidations += 1
                    resp_st = st.status_dict()
                    if st.fault_mode == "apply_wrong_count":
                        resp_st["entry_count"] = 999
                    elif st.fault_mode == "apply_nonzero_base_edits":
                        resp_st["base_ple_edits"] = 1
                    self._send_json(200, resp_st)
                elif ctype == "application/json":
                    try:
                        obj = cli.parse_strict_json_bytes(body)
                        val = cli.validate_overlay_json(obj, require_rows_only=False)
                    except cli.OverlayError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                    if val["rows"]:
                        st.rows = dict(val["rows"])
                    else:
                        # Simulate server-side donor edit materializing 2 rows.
                        st.rows = {
                            10: tuple(0.25 for _ in range(st.ple_head_dim)),
                            20: tuple(-0.25 for _ in range(st.ple_head_dim)),
                        }
                    st.prefix_cache_invalidations += 1
                    self._send_json(200, st.status_dict())
                else:
                    self._send_json(415, {"error": "unsupported Content-Type"})

            def do_DELETE(self) -> None:
                self._record()
                if self.path != "/v1/ple-overlay":
                    self._send_json(404, {"error": f"no route for DELETE {self.path}"})
                    return
                if "origin" in st.last_headers:
                    self._send_json(403, {"error": "cross-origin requests are forbidden"})
                    return
                if st.fault_mode == "clear_stays_active":
                    self._send_json(200, st.status_dict())
                    return
                st.rows.clear()
                st.prefix_cache_invalidations += 1
                resp_st = st.status_dict()
                if st.fault_mode == "clear_nonzero_base_edits":
                    resp_st["base_ple_edits"] = 2
                self._send_json(200, resp_st)

        return Handler

    def __enter__(self) -> _LoopbackServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)


def _sample_rows(count: int, dim: int) -> dict[int, tuple[float, ...]]:
    return {
        (i * 7 + 3): tuple(float((i + j) % 5) * 0.25 - 0.5 for j in range(dim))
        for i in range(count)
    }


class TestAtlasPleOverlay(unittest.TestCase):
    def test_exact_plovl01_wire_sizes_and_dtypes(self) -> None:
        # Exact byte sizes published in docs/QWEN4_QUICKSTART.md for dim=128 f32.
        for n_rows, expected_bytes in ((32, 16664), (64, 33304), (128, 66584)):
            raw = cli.serialize_ple_overlay_binary(_sample_rows(n_rows, 128), 128, cli.DTYPE_F32)
            self.assertEqual(len(raw), expected_bytes)
            parsed = cli.parse_ple_overlay_binary(raw)
            self.assertEqual(parsed.row_count, n_rows)
            self.assertEqual(parsed.ple_head_dim, 128)
            self.assertEqual(parsed.dtype, cli.DTYPE_F32)
            self.assertTrue(parsed.is_sorted)

        # BF16 pack and unpack roundtrip + odd/even rounding edge.
        rows = {5: (0.0, 1.0, -2.5, 0.125), 2: (3.0, -0.5, 0.25, 4.0)}
        raw_bf16 = cli.serialize_ple_overlay_binary(rows, 4, cli.DTYPE_BF16)
        parsed_bf16 = cli.parse_ple_overlay_binary(raw_bf16)
        self.assertEqual(parsed_bf16.dtype, cli.DTYPE_BF16)
        self.assertEqual(parsed_bf16.rows[2], (3.0, -0.5, 0.25, 4.0))
        self.assertEqual(parsed_bf16.rows[5], (0.0, 1.0, -2.5, 0.125))
        self.assertEqual(parsed_bf16.min_row_idx, 2)
        self.assertEqual(parsed_bf16.max_row_idx, 5)

        # Unsorted binary still parses cleanly and reports sorted_row_idx=False.
        unsorted = bytearray(cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 2, cli.DTYPE_F32, 2))
        unsorted += struct.pack("<Q2f", 10, 1.0, 2.0)
        unsorted += struct.pack("<Q2f", 4, -1.0, 0.5)
        parsed_u = cli.parse_ple_overlay_binary(bytes(unsorted))
        self.assertFalse(parsed_u.is_sorted)

    def test_malformed_binary_and_serializer_fail_closed(self) -> None:
        with self.assertRaises(cli.OverlayError):
            cli.bf16_u16_to_f32(0x7FC0)
        with self.assertRaises(cli.OverlayError):
            cli.f32_to_bf16_u16(math.nan)
        with self.assertRaises(cli.OverlayError):
            cli.f32_to_bf16_u16(3.4028234e38)  # rounds up to bf16 +Inf

        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(b"short")
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(b"X" * (cli.MAX_OVERLAY_BYTES + 1))
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(cli.HEADER_STRUCT.pack(b"BADMAG00", 4, 1, 1))
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 0, 1, 1))
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 4, 9, 1))
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 4, 1, 0))
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 128, 1, 200000))
        # bf16 serialized fits in 64 MiB (row_count=120000, dim=128 -> ~31.7 MiB) but unpacked f32 is ~61.4 MiB;
        # row_count=140000, dim=128 -> bf16 ~36.9 MiB <= 64 MiB, unpacked f32 ~71.7 MiB > 64 MiB!
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 128, 2, 140000))
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 2, 1, 1) + b"\x00" * 4)

        # Duplicate row_idx, max_rows bound, and NaN f32.
        dup = cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 2, 1, 2) + struct.pack("<Q2fQ2f", 7, 1.0, 2.0, 7, 3.0, 4.0)
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(dup)
        oob = cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 2, 1, 1) + struct.pack("<Q2f", 100, 1.0, 2.0)
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(oob, max_rows=50)
        nan_row = cli.HEADER_STRUCT.pack(cli.PLE_OVERLAY_MAGIC, 2, 1, 1) + struct.pack("<Q2f", 1, math.nan, 0.0)
        with self.assertRaises(cli.OverlayError):
            cli.parse_ple_overlay_binary(nan_row)

        # Serializer validation errors.
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({0: (1.0,)}, 0)
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({0: (1.0,)}, 1, dtype_code=9)
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({}, 4)
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({0: (1.0,)}, 20_000_000)
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({-1: (1.0,)}, 1)
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({0: (1.0, 2.0)}, 1)
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({0: (math.inf,)}, 1)
        with self.assertRaises(cli.OverlayError):
            cli.serialize_ple_overlay_binary({0: (1e300,)}, 1)

    def test_json_validation_rows_and_edits(self) -> None:
        # Valid rows (values + bf16) and valid edits (text + tokens).
        v_rows = cli.validate_overlay_json(
            {
                "ple_head_dim": 2,
                "rows": [
                    {"row_idx": 1, "values": [0.5, -1.25]},
                    {"row_idx": 2, "bf16": [0x3F80, 0xBF80]},
                ],
            },
            require_rows_only=True,
        )
        self.assertEqual(v_rows["row_count"], 2)
        self.assertEqual(v_rows["rows"][2], (1.0, -1.0))

        v_edits = cli.validate_overlay_json(
            {
                "edits": [
                    {"target_text": "alpha beta", "donor_text": "gamma delta", "scale": 1.5, "heads": "bigram"},
                    {"target_tokens": [10, 20, 30], "donor_tokens": [40, 50, 60], "heads": "all"},
                ]
            },
            require_rows_only=False,
        )
        self.assertEqual(v_edits["edit_count"], 2)

        # Strict JSON parser failures (empty, invalid UTF-8, NaN constant, non-object).
        for bad_raw in (b"", b"\xff\xfe", b"{bad", b'{"a": NaN}', b"[1, 2]"):
            with self.assertRaises(cli.OverlayError):
                cli.parse_strict_json_bytes(bad_raw)

        # Fail-closed JSON schema violations.
        bad_payloads: list[tuple[dict[str, Any], bool]] = [
            ({"path": "/etc/passwd", "rows": []}, False),
            ({"save_path": "/tmp/x", "rows": []}, False),
            ({}, False),
            ({"edits": [{"target_text": "a b", "donor_text": "c d"}]}, True),
            ({"ple_head_dim": 0, "rows": [{"row_idx": 0, "values": [1.0]}]}, True),
            ({"rows": []}, True),
            ({"rows": ["not-obj"]}, True),
            ({"rows": [{"row_idx": True, "values": [1.0]}]}, True),
            ({"rows": [{"row_idx": 1, "values": [1.0]}, {"row_idx": 1, "values": [2.0]}]}, True),
            ({"rows": [{"row_idx": 1}]}, True),
            ({"rows": [{"row_idx": 1, "values": [1.0], "bf16": [0x3F80]}]}, True),
            ({"rows": [{"row_idx": 1, "values": []}]}, True),
            ({"ple_head_dim": 3, "rows": [{"row_idx": 1, "values": [1.0, 2.0]}]}, True),
            ({"rows": [{"row_idx": 1, "values": [True]}]}, True),
            ({"rows": [{"row_idx": 1, "values": [math.nan]}]}, True),
            ({"rows": [{"row_idx": 1, "values": [1e300]}]}, True),
            ({"rows": [{"row_idx": 1, "bf16": []}]}, True),
            ({"ple_head_dim": 3, "rows": [{"row_idx": 1, "bf16": [0x3F80]}]}, True),
            ({"rows": [{"row_idx": 1, "bf16": [70000]}]}, True),
            ({"edits": []}, False),
            ({"edits": ["bad"]}, False),
            ({"edits": [{"target_text": "a", "target_tokens": [1, 2], "donor_text": "b"}]}, False),
            ({"edits": [{"target_text": "", "donor_text": "b"}]}, False),
            ({"edits": [{"target_tokens": [1], "donor_tokens": [2, 3]}]}, False),
            ({"edits": [{"target_tokens": [1, -2], "donor_tokens": [2, 3]}]}, False),
            ({"edits": [{"target_text": "a b", "donor_text": "c d", "scale": 150.0}]}, False),
            ({"edits": [{"target_text": "a b", "donor_text": "c d", "heads": "quadgram"}]}, False),
        ]
        for payload, rows_only in bad_payloads:
            with self.assertRaises(cli.OverlayError, msg=f"should fail: {payload}"):
                cli.validate_overlay_json(payload, require_rows_only=rows_only)

    def test_security_urls_timeouts_env_and_files(self) -> None:
        self.assertEqual(cli.validate_http_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080")
        self.assertEqual(cli.validate_http_url("https://example.com/api"), "https://example.com/api")
        for bad_url in (
            "",
            "http://a/" + "x" * 2050,
            "http://127.0.0.1:8080\r\nX-Injected: 1",
            "http://127.0.0.1:8080/ bad",
            "file:///etc/passwd",
            "ftp://127.0.0.1/file",
            "gopher://127.0.0.1:70/1",
            "data:text/plain,hello",
            "http://user:pass@127.0.0.1:8080",
            "http:///no-host",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:0",
            "http://127.0.0.1:8080#frag",
            "http://127.0.0.1:8080?q=1",
        ):
            with self.assertRaises(cli.OverlayError, msg=f"bad_url={bad_url!r}"):
                cli.validate_http_url(bad_url)

        self.assertEqual(cli.validate_timeout(15), 15.0)
        for bad_t in (True, 0, -1.0, math.nan, math.inf, 301.0):
            with self.assertRaises(cli.OverlayError):
                cli.validate_timeout(bad_t)  # type: ignore[arg-type]

        old_key = os.environ.get(cli.API_KEY_ENV_VAR)
        try:
            os.environ.pop(cli.API_KEY_ENV_VAR, None)
            self.assertIsNone(cli.read_api_key_from_env())
            os.environ[cli.API_KEY_ENV_VAR] = "bad\r\nkey"
            with self.assertRaises(cli.OverlayError):
                cli.read_api_key_from_env()
            os.environ[cli.API_KEY_ENV_VAR] = "valid-secret-key"
            self.assertEqual(cli.read_api_key_from_env(), "valid-secret-key")
        finally:
            if old_key is None:
                os.environ.pop(cli.API_KEY_ENV_VAR, None)
            else:
                os.environ[cli.API_KEY_ENV_VAR] = old_key

        # Bounded file read + atomic write safety checks (incl. symlink & sparse >64 MiB file).
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            with self.assertRaises(cli.OverlayError):
                cli.read_file_bounded("bad\x00path")
            with self.assertRaises(cli.OverlayError):
                cli.read_file_bounded(tdir / "missing.pleovl")
            with self.assertRaises(cli.OverlayError):
                cli.read_file_bounded(tdir)
            empty_f = tdir / "empty.pleovl"
            empty_f.write_bytes(b"")
            with self.assertRaises(cli.OverlayError):
                cli.read_file_bounded(empty_f)

            # Sparse file strictly > 64 MiB (instant, 0 disk blocks allocated).
            oversize_f = tdir / "oversize.pleovl"
            with oversize_f.open("wb") as fh:
                fh.truncate(cli.MAX_OVERLAY_BYTES + 1)
            with self.assertRaises(cli.OverlayError):
                cli.read_file_bounded(oversize_f)

            real_f = tdir / "real.bin"
            real_f.write_bytes(b"hello")
            sym_f = tdir / "link.bin"
            sym_f.symlink_to(real_f)
            with self.assertRaises(cli.OverlayError):
                cli.read_file_bounded(sym_f)

            dangling = tdir / "dangling.pleovl"
            dangling.symlink_to(tdir / "nonexistent_target")
            with self.assertRaises(cli.OverlayError):
                cli.atomic_write_bytes(dangling, b"abc")
            with self.assertRaises(cli.OverlayError):
                cli.atomic_write_bytes(tdir, b"abc")
            with self.assertRaises(cli.OverlayError):
                cli.atomic_write_bytes("bad\x00out", b"abc")
            with self.assertRaises(cli.OverlayError):
                cli.atomic_write_bytes(tdir / "too_big.bin", b"A" * (cli.MAX_OVERLAY_BYTES + 1))

            # Clean atomic write leaves zero .tmp siblings.
            written = cli.atomic_write_bytes(tdir / "sub" / "ok.bin", b"payload123")
            self.assertEqual(written.read_bytes(), b"payload123")
            self.assertEqual(list((tdir / "sub").glob("*.tmp")), [])

    def test_redirect_and_http_adversarial_hardening(self) -> None:
        st1 = _MockIngineState(ple_head_dim=4)
        st2 = _MockIngineState(ple_head_dim=4)
        with _LoopbackServer(st1) as srv1, _LoopbackServer(st2) as srv2:
            old_key = os.environ.get(cli.API_KEY_ENV_VAR)
            os.environ[cli.API_KEY_ENV_VAR] = "super-secret-api-token"
            try:
                # Forbidden redirect schemes & CRLF & POST redirects.
                for bad_loc in (
                    "file:///etc/passwd",
                    "ftp://127.0.0.1/secret",
                    "gopher://127.0.0.1:70/",
                    "data:text/plain,evil",
                    "http://127.0.0.1:80/bad space",
                ):
                    st1.fault_mode = "redirect"
                    st1.redirect_target = bad_loc
                    with self.assertRaises(cli.OverlayError, msg=f"location={bad_loc}"):
                        cli.http_request("GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0)

                # Redirect loop exceeding MAX_REDIRECTS.
                st1.fault_mode = "redirect"
                st1.redirect_target = f"{srv1.base_url}/v1/ple-overlay"
                with self.assertRaises(cli.OverlayError):
                    cli.http_request("GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0)

                # Mutating POST redirect must be refused.
                st1.fault_mode = "redirect"
                st1.redirect_target = f"{srv1.base_url}/v1/ple-overlay"
                with self.assertRaises(cli.OverlayError):
                    cli.http_request(
                        "POST",
                        srv1.base_url,
                        "/v1/ple-overlay",
                        body=b"{}",
                        content_type="application/json",
                        timeout=5.0,
                    )

                # Same-origin GET redirect preserves Authorization; cross-origin GET redirect strips it.
                st1.fault_mode = "redirect_once"
                st1.redirect_target = f"{srv1.base_url}/v1/ple-overlay"
                code_same, _, _ = cli.http_request("GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0)
                self.assertEqual(code_same, 200)
                self.assertEqual(st1.last_headers.get("authorization"), "Bearer super-secret-api-token")
                self.assertFalse(st1.seen_origin_header)

                st1.fault_mode = "redirect_once"
                st1.redirect_target = f"{srv2.base_url}/v1/ple-overlay"
                code_cross, _, _ = cli.http_request("GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0)
                self.assertEqual(code_cross, 200)
                self.assertNotIn("authorization", st2.last_headers)

                # HTTPS -> HTTP downgrade and CRLF Location refused directly by _SafeRedirectHandler.
                handler = cli._SafeRedirectHandler()
                https_req = urllib.request.Request("https://example.com/v1/ple-overlay", method="GET")
                with self.assertRaises(cli.OverlayError):
                    handler.redirect_request(https_req, None, 302, "Found", {}, "http://example.com/v1/ple-overlay")
                with self.assertRaises(cli.OverlayError):
                    handler.redirect_request(
                        https_req, None, 302, "Found", {}, "https://example.com/v1\r\nX-Injected: 1"
                    )

                # Oversize Content-Length, invalid Content-Length, stream overflow, bad status, HTTP 500 error.
                st1.fault_mode = "bad_cl"
                with self.assertRaises(cli.OverlayError):
                    cli.http_request("GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0)
                st1.fault_mode = "huge_cl"
                with self.assertRaises(cli.OverlayError):
                    cli.http_request("GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0)
                st1.fault_mode = "stream_overflow"
                with self.assertRaises(cli.OverlayError):
                    cli.http_request(
                        "GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0, max_response_bytes=512
                    )
                st1.fault_mode = "http_500_huge_err"
                with self.assertRaises(cli.OverlayError):
                    cli.http_request("GET", srv1.base_url, "/v1/ple-overlay", timeout=5.0)
                st1.fault_mode = "bad_status_schema"
                with self.assertRaises(cli.OverlayError):
                    cli.cmd_status(cli.build_parser().parse_args(["status", "--url", srv1.base_url]))

                # Oversize POST body rejected before network I/O.
                st1.fault_mode = ""
                with self.assertRaises(cli.OverlayError):
                    cli.http_request(
                        "POST",
                        srv1.base_url,
                        "/v1/ple-overlay",
                        body=b"0" * (cli.MAX_OVERLAY_BYTES + 1),
                        content_type="application/octet-stream",
                        timeout=5.0,
                    )

                # Connection refused raises clean OverlayError.
                with self.assertRaises(cli.OverlayError):
                    cli.http_request("GET", "http://127.0.0.1:1", "/v1/ple-overlay", timeout=2.0)
            finally:
                if old_key is None:
                    os.environ.pop(cli.API_KEY_ENV_VAR, None)
                else:
                    os.environ[cli.API_KEY_ENV_VAR] = old_key

    def test_all_seven_subcommands_roundtrip_and_subprocess_cli(self) -> None:
        st = _MockIngineState(ple_head_dim=8)
        with _LoopbackServer(st) as srv, tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            in_json = tdir / "overlay_rows.json"
            in_json.write_text(
                json.dumps(
                    {
                        "ple_head_dim": 8,
                        "rows": [
                            {"row_idx": 42, "values": [0.25, -0.5, 0.75, 1.0, 0.0, -0.25, 0.5, -1.0]},
                            {"row_idx": 7, "values": [1.0, 0.5, -0.25, 0.0, 0.25, -0.5, 0.75, 0.125]},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            edits_json = tdir / "overlay_edits.json"
            edits_json.write_text(
                json.dumps(
                    {
                        "edits": [
                            {"target_text": "hello world", "donor_text": "alpha beta", "scale": 1.0, "heads": "bigram"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_f32 = tdir / "demo.pleovl"
            out_bf16 = tdir / "demo_bf16.pleovl"
            exported = tdir / "backup.pleovl"

            old_key = os.environ.get(cli.API_KEY_ENV_VAR)
            os.environ[cli.API_KEY_ENV_VAR] = "never-leak-this-secret-value"
            try:
                # 1. build (f32 + bf16) & 2. inspect (human + --json + error on --max-rows <= 0).
                rc, res_bld = cli.run_cli(["build", "--from-json", str(in_json), "--out", str(out_f32)])
                self.assertEqual(rc, 0)
                assert res_bld is not None
                self.assertEqual(res_bld["row_count"], 2)

                rc_bf, res_bf = cli.run_cli(
                    ["build", "--from-json", str(in_json), "--out", str(out_bf16), "--dtype", "bf16", "--json"]
                )
                self.assertEqual(rc_bf, 0)
                assert res_bf is not None
                self.assertEqual(res_bf["dtype"], "bf16")

                rc_ins, res_ins = cli.run_cli(["inspect", str(out_f32), "--max-rows", "100"])
                self.assertEqual(rc_ins, 0)
                assert res_ins is not None
                self.assertEqual(res_ins["sha256"], res_bld["sha256"])

                rc_bad_mr, _ = cli.run_cli(["inspect", str(out_f32), "--max-rows", "0"])
                self.assertEqual(rc_bad_mr, 2)

                # 3. status (inactive)
                rc_st, res_st = cli.run_cli(["status", "--url", srv.base_url])
                self.assertEqual(rc_st, 0)
                assert res_st is not None
                self.assertFalse(res_st["status"]["active"])
                self.assertEqual(st.last_headers.get("authorization"), "Bearer never-leak-this-secret-value")
                self.assertNotIn("never-leak-this-secret-value", json.dumps(res_st))

                # 4. apply (--dry-run binary, --dry-run json, bad URL on dry-run, live binary, live json edits)
                rc_dry, res_dry = cli.run_cli(
                    ["apply", "--url", srv.base_url, "--overlay", str(out_f32), "--dry-run"]
                )
                self.assertEqual(rc_dry, 0)
                assert res_dry is not None
                self.assertTrue(res_dry["dry_run"])
                self.assertFalse(st.rows)

                rc_dry_bad, _ = cli.run_cli(
                    ["apply", "--url", "file:///etc/passwd", "--overlay", str(out_f32), "--dry-run"]
                )
                self.assertEqual(rc_dry_bad, 2)

                rc_app_j, res_app_j = cli.run_cli(
                    ["apply", "--url", srv.base_url, "--from-json", str(edits_json)]
                )
                self.assertEqual(rc_app_j, 0)
                assert res_app_j is not None
                self.assertTrue(res_app_j["status"]["active"])

                rc_app_b, res_app_b = cli.run_cli(
                    ["apply", "--url", srv.base_url, "--overlay", str(out_f32)]
                )
                self.assertEqual(rc_app_b, 0)
                assert res_app_b is not None
                self.assertEqual(res_app_b["status"]["entry_count"], 2)

                # 5. export (corrupt server export fails closed without creating file; valid export matches disk)
                st.fault_mode = "corrupt_export"
                rc_corrupt, _ = cli.run_cli(["export", "--url", srv.base_url, "--out", str(exported)])
                self.assertEqual(rc_corrupt, 2)
                self.assertFalse(exported.exists())

                st.fault_mode = ""
                rc_exp, res_exp = cli.run_cli(["export", "--url", srv.base_url, "--out", str(exported)])
                self.assertEqual(rc_exp, 0)
                assert res_exp is not None
                self.assertEqual(res_exp["sha256"], res_bld["sha256"])
                self.assertEqual(exported.read_bytes(), out_f32.read_bytes())

                # 6. clear (error paths + clean peel-off)
                st.fault_mode = "clear_stays_active"
                self.assertEqual(cli.main(["clear", "--url", srv.base_url]), 2)
                st.fault_mode = "clear_nonzero_base_edits"
                self.assertEqual(cli.main(["clear", "--url", srv.base_url]), 2)
                st.fault_mode = ""
                rc_clr, res_clr = cli.run_cli(["clear", "--url", srv.base_url])
                self.assertEqual(rc_clr, 0)
                assert res_clr is not None
                self.assertFalse(res_clr["status"]["active"])

                # 7. demo-roundtrip (f32 exact parity + bf16 canonical parity + fault detection)
                rc_rt, res_rt = cli.run_cli(
                    ["demo-roundtrip", "--url", srv.base_url, "--overlay", str(out_f32)]
                )
                self.assertEqual(rc_rt, 0)
                assert res_rt is not None
                self.assertTrue(res_rt["disk_exact_sha256_parity"])
                self.assertTrue(res_rt["canonical_f32_sha256_parity"])
                self.assertFalse(res_rt["after_active"])
                self.assertEqual(res_rt["base_ple_edits"], 0)

                rc_rt_bf, res_rt_bf = cli.run_cli(
                    ["demo-roundtrip", "--url", srv.base_url, "--overlay", str(out_bf16), "--json"]
                )
                self.assertEqual(rc_rt_bf, 0)
                assert res_rt_bf is not None
                self.assertTrue(res_rt_bf["canonical_f32_sha256_parity"])

                # Roundtrip catches server-side count/base_edit/tamper/clear faults cleanly.
                for fault in (
                    "apply_wrong_count",
                    "apply_nonzero_base_edits",
                    "tamper_export_row",
                    "clear_stays_active",
                ):
                    st.fault_mode = fault
                    self.assertEqual(
                        cli.main(["demo-roundtrip", "--url", srv.base_url, "--overlay", str(out_f32)]),
                        2,
                        msg=f"fault={fault}",
                    )
                st.fault_mode = ""
                st.base_ple_edits = 1
                self.assertEqual(
                    cli.main(["demo-roundtrip", "--url", srv.base_url, "--overlay", str(out_f32)]), 2
                )
                st.base_ple_edits = 0
                st.rows.clear()

                # Real subprocess CLI end-to-end check (verifies exit codes + zero secret leak on stdout/stderr).
                script = Path(cli.__file__).resolve()
                p_ok = subprocess.run(
                    [sys.executable, "-B", str(script), "demo-roundtrip", "--url", srv.base_url, "--overlay", str(out_f32)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_ok.returncode, 0, msg=p_ok.stderr)
                self.assertIn("PLEO_ROUNDTRIP_OK", p_ok.stdout)
                self.assertNotIn("never-leak-this-secret-value", p_ok.stdout + p_ok.stderr)

                p_bad = subprocess.run(
                    [sys.executable, "-B", str(script), "status", "--url", "gopher://127.0.0.1:70/"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_bad.returncode, 2)
                self.assertIn("forbidden", p_bad.stderr)
                self.assertFalse(st.seen_origin_header)
            finally:
                if old_key is None:
                    os.environ.pop(cli.API_KEY_ENV_VAR, None)
                else:
                    os.environ[cli.API_KEY_ENV_VAR] = old_key


if __name__ == "__main__":
    unittest.main()
