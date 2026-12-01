#!/usr/bin/env python3
"""Transparent observability + Claude Code 2.1.333 compatibility proxy for local ingine-serve.

Forwards all HTTP requests to client-host ingine-serve (tunneled on 127.0.0.1:8014).
Normalizes ONLY Claude Code 2.1.333's inline messages[i].role == "system" blocks on
POST /v1/messages* (which ingine-serve's native/src/serve/anthropic.cpp:112 rejects
with HTTP 400), and strips query params on GET /v1/models?... if needed.
Logs every request/response summary (without ever logging secrets) to JSONL.
"""

import http.server
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

UPSTREAM = os.environ.get("INGINE_UPSTREAM", "http://127.0.0.1:8014")
LISTEN_HOST = os.environ.get("PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "18652"))
LOG_PATH = os.environ.get("PROXY_LOG", "/tmp/hurdle_1652/proxy_traffic.jsonl")

LOG_LOCK = threading.Lock()


def append_log(record):
    line = json.dumps(record, ensure_ascii=False)
    with LOG_LOCK:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def normalize_anthropic_request(raw_bytes):
    j = json.loads(raw_bytes)
    normalized_system_msgs = 0
    msgs = j.get("messages")
    if isinstance(msgs, list):
        new_msgs = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "system":
                normalized_system_msgs += 1
                c = m.get("content")
                if new_msgs and new_msgs[-1].get("role") == "user":
                    prev = new_msgs[-1].get("content")
                    if isinstance(prev, str):
                        prev = [{"type": "text", "text": prev}]
                    if isinstance(c, str):
                        c = [{"type": "text", "text": c}]
                    if isinstance(prev, list) and isinstance(c, list):
                        new_msgs[-1]["content"] = prev + c
                        continue
                m2 = dict(m)
                m2["role"] = "user"
                new_msgs.append(m2)
            else:
                new_msgs.append(m)
        j["messages"] = new_msgs
    meta = {
        "req_model": j.get("model"),
        "stream": bool(j.get("stream", False)),
        "max_tokens": j.get("max_tokens"),
        "temperature": j.get("temperature"),
        "num_messages": len(j.get("messages") or []),
        "num_tools": len(j.get("tools") or []),
        "normalized_inline_system_msgs": normalized_system_msgs,
    }
    return json.dumps(j).encode("utf-8"), meta


def parse_sse_metrics(raw_bytes):
    text = raw_bytes.decode("utf-8", "replace")
    input_tokens = None
    output_tokens = None
    stop_reason = None
    tool_names = []
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except Exception:
            continue
        et = ev.get("type")
        if et == "message_start":
            u = (ev.get("message") or {}).get("usage") or {}
            if "input_tokens" in u:
                input_tokens = u["input_tokens"]
        elif et == "content_block_start":
            cb = ev.get("content_block") or {}
            if cb.get("type") == "tool_use" and cb.get("name"):
                tool_names.append(cb["name"])
        elif et == "message_delta":
            d = ev.get("delta") or {}
            if d.get("stop_reason"):
                stop_reason = d["stop_reason"]
            u = ev.get("usage") or {}
            if "output_tokens" in u:
                output_tokens = u["output_tokens"]
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "stop_reason": stop_reason,
        "tool_names": tool_names,
    }


def parse_json_metrics(raw_bytes):
    try:
        j = json.loads(raw_bytes)
    except Exception:
        return {}
    if j.get("type") == "message":
        u = j.get("usage") or {}
        tools = [b.get("name") for b in (j.get("content") or []) if isinstance(b, dict) and b.get("type") == "tool_use"]
        return {
            "input_tokens": u.get("input_tokens"),
            "output_tokens": u.get("output_tokens"),
            "stop_reason": j.get("stop_reason"),
            "tool_names": tools,
        }
    if j.get("object") == "chat.completion":
        u = j.get("usage") or {}
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        tcs = msg.get("tool_calls") or []
        tools = [(tc.get("function") or {}).get("name") for tc in tcs if isinstance(tc, dict)]
        return {
            "input_tokens": u.get("prompt_tokens"),
            "output_tokens": u.get("completion_tokens"),
            "stop_reason": ch.get("finish_reason"),
            "tool_names": tools,
        }
    return {}


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _forward(self, method):
        t0 = time.monotonic()
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        parsed = urllib.parse.urlsplit(self.path)
        upstream_path = parsed.path
        if upstream_path == "/v1/models":
            target_url = UPSTREAM + "/v1/models"
        else:
            target_url = UPSTREAM + self.path

        n = int(self.headers.get("Content-Length", "0")) if method == "POST" else 0
        raw_body = self.rfile.read(n) if n > 0 else None
        req_meta = {}
        send_body = raw_body
        if method == "POST" and raw_body is not None:
            if upstream_path.startswith("/v1/messages"):
                try:
                    send_body, req_meta = normalize_anthropic_request(raw_body)
                except Exception as ex:
                    req_meta = {"normalize_error": str(ex)}
            elif upstream_path == "/v1/chat/completions":
                try:
                    j = json.loads(raw_body)
                    req_meta = {
                        "req_model": j.get("model"),
                        "stream": bool(j.get("stream", False)),
                        "max_tokens": j.get("max_tokens"),
                        "temperature": j.get("temperature"),
                        "num_messages": len(j.get("messages") or []),
                        "num_tools": len(j.get("tools") or []),
                    }
                except Exception:
                    pass

        headers = {}
        if method == "POST":
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(target_url, data=send_body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                ct = r.headers.get("Content-Type", "application/json")
                is_sse = "text/event-stream" in ct.lower()
                if is_sse:
                    self.send_response(r.status)
                    self.send_header("Content-Type", ct)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    buf = bytearray()
                    while True:
                        chunk = r.read(4096)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    self.close_connection = True
                    resp_metrics = parse_sse_metrics(bytes(buf))
                    resp_bytes = len(buf)
                else:
                    rb = r.read()
                    self.send_response(r.status)
                    self.send_header("Content-Type", ct)
                    self.send_header("Content-Length", str(len(rb)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(rb)
                    self.wfile.flush()
                    self.close_connection = True
                    resp_metrics = parse_json_metrics(rb)
                    resp_bytes = len(rb)

                append_log({
                    "ts": ts,
                    "method": method,
                    "path": upstream_path,
                    "status": r.status,
                    "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                    "resp_bytes": resp_bytes,
                    **req_meta,
                    **resp_metrics,
                })
        except urllib.error.HTTPError as e:
            rb = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(rb)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(rb)
            self.wfile.flush()
            self.close_connection = True
            append_log({
                "ts": ts,
                "method": method,
                "path": upstream_path,
                "status": e.code,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "error_preview": rb.decode("utf-8", "replace")[:400],
                **req_meta,
            })
        except Exception as ex:
            err = json.dumps({"error": {"type": "proxy_error", "message": str(ex)}}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(err)
            self.wfile.flush()
            self.close_connection = True
            append_log({
                "ts": ts,
                "method": method,
                "path": upstream_path,
                "status": 502,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "error_preview": str(ex)[:400],
                **req_meta,
            })

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    srv = ReusableThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    print(f"ingine_hurdle_proxy listening on http://{LISTEN_HOST}:{LISTEN_PORT} -> {UPSTREAM} (log={LOG_PATH})", flush=True)
    srv.serve_forever()
