#!/usr/bin/env python3
"""Unit tests for dashboard/server.py live /v1/policy proxy, /metrics live loop_guard, and UI pills."""
from __future__ import annotations

import importlib.util
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DASH_DIR = Path(__file__).resolve().parent


def _load_dash_server():
    spec = importlib.util.spec_from_file_location("dash_server_under_test", DASH_DIR / "server.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dash_server = _load_dash_server()


class MockEngineState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.overrides: dict[str, str | None] = {
            "ngram_draft": None,
            "verified_ledger": None,
            "ple_overlay": None,
            "loop_guard": None,
            "kv_fork": None,
        }
        self.loop_action = "ban"
        self.capabilities = {
            "ngram_draft": False,
            "verified_ledger": False,
            "ple_overlay": False,
            "ple_overlay_loaded": False,
            "loop_guard": True,
            "kv_fork": True,
        }
        self.seen_origin_on_policy = False

    def policy_json(self) -> dict:
        eff = {}
        for feat in ("ngram_draft", "verified_ledger", "ple_overlay", "loop_guard", "kv_fork"):
            ov = self.overrides[feat]
            req = ov or "auto"
            sup = self.capabilities[feat]
            if req == "force_off":
                mode, enabled = "forced_off", False
            elif req == "force_on":
                mode, enabled = "forced_on", True
            else:
                enabled = sup and feat in ("loop_guard", "kv_fork")
                mode = "auto_active" if enabled else "auto_idle"
            eff[feat] = {
                "feature": feat,
                "requested_policy": req,
                "requested_short": {"auto": "auto", "force_on": "on", "force_off": "off"}[req],
                "effective_mode": mode,
                "effective_enabled": enabled,
                "human_override": req != "auto",
                "supported": sup,
                "source": "runtime_policy" if ov else "built_in_auto",
                "reason": "mock",
            }
        lg_on = eff["loop_guard"]["effective_enabled"]
        lg_stats = {
            "on": lg_on,
            "mode": eff["loop_guard"]["requested_policy"],
            "mode_short": eff["loop_guard"]["requested_short"],
            "effective_mode": eff["loop_guard"]["effective_mode"],
            "action": self.loop_action,
            "max_period": 512,
            "detected": 4,
            "bans_applied": 2,
            "rollbacks_applied": 1,
            "stopped": 1,
            "tool_blocked": 1,
            "tokens_saved_estimate": 320,
        }
        return {
            "model": "Qwen3.8-27B-NVFP4",
            "model_family": "qwen3_5",
            "capabilities": dict(self.capabilities),
            "cli_defaults": {k: None for k in self.overrides},
            "runtime_overrides": dict(self.overrides),
            "effective": eff,
            "loop_guard_config": {
                "mode": eff["loop_guard"]["requested_policy"],
                "effective_mode": eff["loop_guard"]["effective_mode"],
                "action": self.loop_action,
                "max_period": 512,
                "strict_5gram": False,
                "enable_latent_simhash": False,
                "backend_supports_rollback": self.capabilities["kv_fork"],
            },
            "loop_guard_stats": lg_stats,
        }


def make_mock_engine_handler(state: MockEngineState):
    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            with state.lock:
                pol = state.policy_json()
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": "Qwen3.8-27B-NVFP4",
                    "model_family": "qwen3_5",
                    "max_context": 32768,
                    "input_modalities": ["text"],
                    "loop_guard": pol["loop_guard_stats"],
                    "policy": pol,
                })
                return
            if self.path == "/stats":
                self._send_json(200, {
                    "requests": [],
                    "totals": {"requests": 2, "prompt_tokens": 100, "output_tokens": 50},
                    "loop_guard": pol["loop_guard_stats"],
                    "policy": pol,
                })
                return
            if self.path == "/v1/policy":
                self._send_json(200, pol)
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path != "/v1/policy":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            if self.headers.get("Origin"):
                state.seen_origin_on_policy = True
                self._send_json(403, {"error": {"message": "cross-origin requests are forbidden for /v1/policy"}})
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n))
            with state.lock:
                if body.get("reset"):
                    for k in state.overrides:
                        state.overrides[k] = None
                    state.loop_action = "ban"
                for k, v in body.items():
                    if k in state.overrides:
                        norm = {"on": "force_on", "off": "force_off"}.get(v, v)
                        if norm == "force_on" and not state.capabilities[k]:
                            self._send_json(400, {"error": {"message": f"policy force_on rejected for '{k}'"}})
                            return
                        state.overrides[k] = norm
                    elif k == "loop_action":
                        state.loop_action = v
                self._send_json(200, state.policy_json())

    return MockHandler


class DashboardPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.state = MockEngineState()
        self.engine_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_mock_engine_handler(self.state))
        self.engine_port = self.engine_srv.server_address[1]
        self.engine_th = threading.Thread(target=self.engine_srv.serve_forever, daemon=True)
        self.engine_th.start()

        self._orig_engine = dash_server.ENGINE
        self._orig_col = dash_server.COL
        dash_server.ENGINE = f"http://127.0.0.1:{self.engine_port}"
        dash_server.COL = dash_server.Collector()
        dash_server.COL.sample_once()

        self.dash_srv = ThreadingHTTPServer(("127.0.0.1", 0), dash_server.Handler)
        self.dash_port = self.dash_srv.server_address[1]
        self.dash_th = threading.Thread(target=self.dash_srv.serve_forever, daemon=True)
        self.dash_th.start()

    def tearDown(self) -> None:
        self.dash_srv.shutdown()
        self.dash_srv.server_close()
        self.engine_srv.shutdown()
        self.engine_srv.server_close()
        dash_server.ENGINE = self._orig_engine
        dash_server.COL = self._orig_col

    def _req(self, path: str, method: str = "GET", body: dict | None = None,
             headers: dict[str, str] | None = None, content_type: str | None = "application/json") -> tuple[int, dict]:
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode()
            if content_type is not None and "Content-Type" not in hdrs:
                hdrs["Content-Type"] = content_type
        req = urllib.request.Request(f"http://127.0.0.1:{self.dash_port}{path}", data=raw, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=3.0) as r:
                return int(r.status), json.loads(r.read())
        except urllib.error.HTTPError as e:
            return int(e.code), json.loads(e.read())

    def test_metrics_live_engine_and_loop_guard_no_hardcoded_stubs(self) -> None:
        code, m = self._req("/metrics")
        self.assertEqual(code, 200)
        self.assertEqual(m["engine"]["model"], "Qwen3.8-27B-NVFP4")
        self.assertEqual(m["engine"]["engine_kind"], "qwen3_5")
        self.assertEqual(m["engine"]["max_context"], 32768)
        self.assertTrue(m["loop_guard"]["on"])
        self.assertEqual(m["loop_guard"]["effective_mode"], "auto_active")
        self.assertEqual(m["loop_guard"]["detected"], 4)
        self.assertIsInstance(m["policy"], dict)
        self.assertEqual(m["policy"]["effective"]["loop_guard"]["effective_mode"], "auto_active")

    def test_policy_proxy_auto_on_off_and_fail_loud_400(self) -> None:
        # GET /api/policy
        code, pol = self._req("/api/policy")
        self.assertEqual(code, 200)
        self.assertEqual(pol["effective"]["loop_guard"]["effective_mode"], "auto_active")

        # POST /api/policy with same-origin browser Origin + Sec-Fetch-Site succeeds via proxy (no Origin leaked to engine)
        code, pol2 = self._req("/api/policy", method="POST", body={"loop_guard": "force_off"},
                               headers={"Origin": f"http://127.0.0.1:{self.dash_port}", "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(code, 200)
        self.assertFalse(self.state.seen_origin_on_policy)
        self.assertEqual(pol2["effective"]["loop_guard"]["effective_mode"], "forced_off")

        # /metrics immediately reflects live Forced OFF state!
        code, m2 = self._req("/metrics")
        self.assertEqual(code, 200)
        self.assertFalse(m2["loop_guard"]["on"])
        self.assertEqual(m2["loop_guard"]["effective_mode"], "forced_off")

        # Unsupported capability force_on fails loud with HTTP 400!
        code, err = self._req("/api/policy", method="POST", body={"ple_overlay": "force_on"})
        self.assertEqual(code, 400)
        self.assertIn("ple_overlay", err["error"]["message"])

        # Loop action toggle + reset back to Auto
        code, pol3 = self._req("/api/policy", method="POST", body={"loop_action": "stop"})
        self.assertEqual(code, 200)
        self.assertEqual(pol3["loop_guard_config"]["action"], "stop")

        code, pol4 = self._req("/api/policy", method="POST", body={"reset": True})
        self.assertEqual(code, 200)
        self.assertEqual(pol4["effective"]["loop_guard"]["effective_mode"], "auto_active")
        self.assertEqual(pol4["loop_guard_config"]["action"], "ban")

    def test_csrf_cross_origin_and_non_json_rejected(self) -> None:
        # Cross-origin Origin + text/plain (classic CORS-simple no-cors CSRF attack) -> 403, state unchanged!
        code, err = self._req(
            "/api/policy",
            method="POST",
            body={"loop_guard": "force_off"},
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
        self.assertEqual(code, 403)
        self.assertIn("cross-origin", err["error"]["message"].lower())
        self.assertIsNone(self.state.overrides["loop_guard"])

        # Cross-origin Origin even with application/json -> 403
        code, _ = self._req(
            "/api/policy",
            method="POST",
            body={"loop_guard": "force_off"},
            headers={"Origin": "http://127.0.0.1:9999"},
        )
        self.assertEqual(code, 403)
        self.assertIsNone(self.state.overrides["loop_guard"])

        # Opaque "null" Origin (sandboxed iframe CSRF) -> 403
        code, _ = self._req(
            "/api/policy",
            method="POST",
            body={"loop_guard": "force_off"},
            headers={"Origin": "null"},
        )
        self.assertEqual(code, 403)
        self.assertIsNone(self.state.overrides["loop_guard"])

        # Malformed Origin port -> clean HTTP 403 JSON (never unhandled ValueError / 500)
        for bad_origin in ("http://127.0.0.1:notaport", "http://127.0.0.1:99999"):
            code, err_port = self._req(
                "/api/policy",
                method="POST",
                body={"loop_guard": "force_off"},
                headers={"Origin": bad_origin},
            )
            self.assertEqual(code, 403)
            self.assertIn("malformed", err_port["error"]["message"].lower())
            self.assertIsNone(self.state.overrides["loop_guard"])

        # Cross-site Sec-Fetch-Site -> 403
        code, _ = self._req(
            "/api/policy",
            method="POST",
            body={"loop_guard": "force_off"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(code, 403)
        self.assertIsNone(self.state.overrides["loop_guard"])

        # Non-JSON Content-Type (text/plain) even without Origin -> 415
        code, err_ct = self._req(
            "/api/policy",
            method="POST",
            body={"loop_guard": "force_off"},
            content_type="text/plain",
        )
        self.assertEqual(code, 415)
        self.assertIn("application/json", err_ct["error"]["message"])
        self.assertIsNone(self.state.overrides["loop_guard"])

        # Missing Content-Type -> 415
        code, _ = self._req(
            "/api/policy",
            method="POST",
            body={"loop_guard": "force_off"},
            content_type=None,
        )
        self.assertEqual(code, 415)
        self.assertIsNone(self.state.overrides["loop_guard"])

    def test_api_context_uses_live_collector_max_context(self) -> None:
        code, ctx = self._req("/api/context")
        self.assertEqual(code, 200)
        self.assertEqual(ctx["context"], 32768)

    def test_ui_assets_expose_clickable_tri_state_pills(self) -> None:
        monitor_js = (DASH_DIR / "web" / "monitor.js").read_text(encoding="utf-8")
        server_js = (DASH_DIR / "web" / "server.js").read_text(encoding="utf-8")
        self.assertIn("RuntimePolicyCard", monitor_js)
        self.assertIn("setRuntimePolicy", monitor_js)
        self.assertIn("Auto", monitor_js)
        self.assertIn("force_on", monitor_js)
        self.assertIn("force_off", monitor_js)
        self.assertIn("api/policy", server_js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
