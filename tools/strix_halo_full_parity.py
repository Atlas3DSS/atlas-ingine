#!/usr/bin/env python3
"""1-Command AMD Strix Halo (gfx1151) Full Parity Verification Pack (PR #24 / 3-Strix Community Run).

Runs the complete end-to-end parity battery using Python 3 standard library only:
  1. Hardware / ROCm preflight & model provenance fingerprinting
  2. Clean HIP build + full CTest suite (0-fail gate) + zero-CUDA `ldd` audit
  3. Live runtime identity check (`/health` and `/v1/models` backend/arch/content_sha256)
  4. Paired Inkling-2-Mini plain vs `--spec` (DSpark) decode & prefill benchmarks
     (recording exact CLI args and refusing cross-model Qwen3.8-Flash-Next floor scoring)
  5. OpenAI `/v1/chat/completions` `ignore_eos` contract check (false vs true)
  6. Anthropic `/v1/messages` + `/v1/messages/count_tokens` + inline system + SSE prefix-cache check
  7. Arm3 `q_tail=24` 64K Elastic KV needle-recall smoke + persistent `ElasticParked`
     multi-session host-RAM cache restore check (across an interleaved displacing session)
  8. Deterministic `FULL_PARITY_SUMMARY.md`, `full_parity_report.json`, and `SHA256SUMS` manifest
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import strix_halo_verify as shv  # noqa: E402


def http_post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 300.0,
) -> tuple[int, dict[str, str], Any]:
    parsed = urllib.parse.urlparse(base_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("POST", f"{prefix}{path}", body=body, headers=req_headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            data = raw
        return resp.status, resp_headers, data
    finally:
        conn.close()


def anthropic_sse_messages(
    base_url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    req_payload = dict(payload)
    req_payload["stream"] = True
    body = json.dumps(req_payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)

    t0 = time.monotonic()
    events_seen: list[str] = []
    text_parts: list[str] = []
    input_tokens = 0
    output_tokens = 0
    cache_read_input_tokens = 0
    stop_reason: str | None = None
    msg_id: str | None = None
    resp_headers: dict[str, str] = {}

    try:
        conn.request(
            "POST",
            f"{prefix}/v1/messages",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
                "anthropic-version": "2023-06-01",
            },
        )
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"POST /v1/messages (stream) failed with HTTP {resp.status}: {err[:500]}")

        cur_event = ""
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                cur_event = ""
                continue
            if line.startswith("event:"):
                cur_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            obj = json.loads(data_str)
            ev_type = str(obj.get("type") or cur_event or "")
            if ev_type:
                events_seen.append(ev_type)
            if ev_type == "message_start":
                msg = obj.get("message") or {}
                msg_id = msg.get("id")
                usage = msg.get("usage") or {}
                input_tokens = int(usage.get("input_tokens") or 0)
                cache_read_input_tokens = int(usage.get("cache_read_input_tokens") or 0)
                if usage.get("output_tokens") is not None:
                    output_tokens = max(output_tokens, int(usage.get("output_tokens") or 0))
            elif ev_type == "content_block_delta":
                delta = obj.get("delta") or {}
                piece = delta.get("text") or delta.get("thinking") or ""
                if isinstance(piece, str) and piece:
                    text_parts.append(piece)
            elif ev_type == "message_delta":
                delta = obj.get("delta") or {}
                if delta.get("stop_reason") is not None:
                    stop_reason = str(delta["stop_reason"])
                usage = obj.get("usage") or {}
                if usage.get("output_tokens") is not None:
                    output_tokens = int(usage["output_tokens"])
                if usage.get("cache_read_input_tokens") is not None:
                    cache_read_input_tokens = max(cache_read_input_tokens, int(usage["cache_read_input_tokens"]))
            elif ev_type == "message_stop":
                break
        total_s = max(0.0, time.monotonic() - t0)
    finally:
        conn.close()

    return {
        "message_id": msg_id,
        "events_seen": events_seen,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "stop_reason": stop_reason,
        "kv_mode": resp_headers.get("x-ingine-kv-mode"),
        "total_s": round(total_s, 4),
        "output_preview": "".join(text_parts)[:240],
        "output_text": "".join(text_parts),
    }


def check_runtime_identity(
    base_url: str,
    model_id_override: str | None = None,
    *,
    require_fields: bool = True,
) -> dict[str, Any]:
    st_h, health = shv.http_get_json(base_url, "/health", timeout_s=10.0)
    st_m, models = shv.http_get_json(base_url, "/v1/models", timeout_s=10.0)
    info = shv.detect_server_runtime_info(base_url, model_id_override)

    health_ok = st_h == 200 and isinstance(health, dict) and health.get("status") == "ok"
    models_ok = st_m == 200 and isinstance(models, dict) and bool(models.get("data"))
    fields_present = bool(info.get("backend")) and bool(info.get("selected_device_arch")) and bool(
        info.get("content_sha256")
    )
    no_conflicts = (not info.get("accelerator_conflict")) and (not info.get("model_identity_conflict"))
    ok = health_ok and models_ok and no_conflicts and (fields_present if require_fields else True)

    return {
        "ok": ok,
        "require_fields": require_fields,
        "health_status": st_h,
        "models_status": st_m,
        "model_id": info.get("model_id"),
        "backend": info.get("backend"),
        "selected_device_arch": info.get("selected_device_arch"),
        "content_sha256": info.get("content_sha256"),
        "accelerator_conflict": info.get("accelerator_conflict"),
        "model_identity_conflict": info.get("model_identity_conflict"),
        "health_elastic_kv_enabled": health.get("elastic_kv_enabled") if isinstance(health, dict) else None,
        "health_elastic_kv_mode": health.get("elastic_kv_mode") if isinstance(health, dict) else None,
        "health_dense_max_model_len": health.get("dense_max_model_len") if isinstance(health, dict) else None,
        "health_max_model_len": health.get("max_model_len") if isinstance(health, dict) else None,
    }


def check_ignore_eos(
    base_url: str,
    model_id: str,
    *,
    max_tokens: int = 48,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    nonce = uuid.uuid4().hex[:10]
    msgs = [
        {"role": "system", "content": f"[ignore-eos-check nonce={nonce}] Follow the instruction strictly."},
        {"role": "user", "content": "Reply with only the single word OK and stop immediately."},
    ]
    ctrl = shv.sse_chat_completion(
        base_url,
        model_id,
        msgs,
        max_completion_tokens=max_tokens,
        temperature=0.0,
        timeout_s=timeout_s,
        extra_body={"ignore_eos": False},
    )
    ctrl.pop("output_text", None)

    forced = shv.sse_chat_completion(
        base_url,
        model_id,
        msgs,
        max_completion_tokens=max_tokens,
        temperature=0.0,
        timeout_s=timeout_s,
        extra_body={"ignore_eos": True},
    )
    forced.pop("output_text", None)

    forced_hit_budget = forced["completion_tokens"] == max_tokens and forced.get("finish_reason") == "length"
    ctrl_valid = ctrl["completion_tokens"] >= 1
    ok = forced_hit_budget and ctrl_valid
    return {
        "ok": ok,
        "max_tokens": max_tokens,
        "control_ignore_eos_false": ctrl,
        "test_ignore_eos_true": forced,
        "forced_hit_exact_budget": forced_hit_budget,
        "control_stopped_earlier": ctrl["completion_tokens"] < forced["completion_tokens"],
    }


def check_anthropic_messages(
    base_url: str,
    model_id: str,
    *,
    prefix_words: int = 900,
    max_tokens: int = 32,
    require_cache_hit: bool = True,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    nonce = uuid.uuid4().hex[:12]
    shared_system = (
        f"[anthropic-parity nonce={nonce}] You are a precise systems verification assistant.\n"
        + shv.make_deterministic_text(prefix_words, nonce, "anthropic-system-prefix")
    )
    inline_system = "Additional policy: answer concisely in plain English without markdown tables."

    count_payload = {
        "model": model_id,
        "system": shared_system,
        "messages": [
            {"role": "system", "content": inline_system},
            {"role": "user", "content": "Confirm you received the workspace context by saying READY."},
        ],
    }
    st_cnt, _, cnt_data = http_post_json(
        base_url,
        "/v1/messages/count_tokens",
        count_payload,
        headers={"anthropic-version": "2023-06-01"},
        timeout_s=timeout_s,
    )
    count_ok = (
        st_cnt == 200
        and isinstance(cnt_data, dict)
        and isinstance(cnt_data.get("input_tokens"), int)
        and cnt_data["input_tokens"] > 0
    )

    turn1_payload = {
        "model": model_id,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "system": shared_system,
        "messages": [
            {"role": "system", "content": inline_system},
            {"role": "user", "content": "State READY and summarize the first topic in one short sentence."},
        ],
    }
    t1_start = time.monotonic()
    st_t1, hdr_t1, t1_data = http_post_json(
        base_url,
        "/v1/messages",
        turn1_payload,
        headers={"anthropic-version": "2023-06-01"},
        timeout_s=timeout_s,
    )
    t1_s = round(max(0.0, time.monotonic() - t1_start), 4)
    t1_usage = t1_data.get("usage") if isinstance(t1_data, dict) and isinstance(t1_data.get("usage"), dict) else {}
    t1_content = t1_data.get("content") if isinstance(t1_data, dict) and isinstance(t1_data.get("content"), list) else []
    t1_ok = (
        st_t1 == 200
        and isinstance(t1_data, dict)
        and t1_data.get("type") == "message"
        and t1_data.get("role") == "assistant"
        and len(t1_content) > 0
        and int(t1_usage.get("input_tokens") or 0) > 0
        and int(t1_usage.get("output_tokens") or 0) > 0
    )

    turn2_payload = {
        "model": model_id,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "system": shared_system,
        "messages": [
            {"role": "system", "content": inline_system},
            {"role": "user", "content": "Now confirm the workspace verification status with one short sentence."},
        ],
    }
    t2_stream = anthropic_sse_messages(base_url, turn2_payload, timeout_s=timeout_s)
    t2_stream.pop("output_text", None)
    t2_events = set(t2_stream["events_seen"])
    t2_ok = (
        "message_start" in t2_events
        and "message_stop" in t2_events
        and t2_stream["input_tokens"] > 0
        and t2_stream["output_tokens"] > 0
        and (t2_stream["cache_read_input_tokens"] > 0 if require_cache_hit else True)
    )

    return {
        "ok": count_ok and t1_ok and t2_ok,
        "count_tokens": {
            "ok": count_ok,
            "http_status": st_cnt,
            "input_tokens": cnt_data.get("input_tokens") if isinstance(cnt_data, dict) else None,
        },
        "turn1_nonstream": {
            "ok": t1_ok,
            "http_status": st_t1,
            "kv_mode": hdr_t1.get("x-ingine-kv-mode"),
            "total_s": t1_s,
            "type": t1_data.get("type") if isinstance(t1_data, dict) else None,
            "stop_reason": t1_data.get("stop_reason") if isinstance(t1_data, dict) else None,
            "usage": t1_usage,
        },
        "turn2_stream_prefix_cache": {
            "ok": t2_ok,
            **t2_stream,
        },
    }


def build_elastic_needle_haystack(
    total_words: int,
    needle_token: str,
    nonce: str,
    *,
    depth_fraction: float = 0.25,
) -> str:
    """Build a deterministic long-context haystack with a unique planted needle at `depth_fraction`."""
    total_words = max(64, int(total_words))
    before_words = max(16, int(round(total_words * depth_fraction)))
    after_words = max(32, total_words - before_words)
    part1 = shv.make_deterministic_text(before_words, f"{nonce}-a", "elastic-haystack-pre")
    needle_block = (
        f"\n\n[VERIFIED RECORD 0419] The exact vault verification token for Project Helios-Strix is "
        f"{needle_token}. Always repeat {needle_token} verbatim when asked for the Project Helios-Strix "
        f"vault verification token.\n\n"
    )
    part2 = shv.make_deterministic_text(after_words, f"{nonce}-b", "elastic-haystack-post")
    return part1 + needle_block + part2


def check_elastic_qtail24_and_parked_cache(
    *,
    serve_bin: Path | None,
    model_dir: Path | None,
    base_url: str | None = None,
    model_id_override: str | None = None,
    dense_ctx: int = 32768,
    park_host_mb: int = 8192,
    target_tokens: int = 64000,
    extra_serve_args: list[str] | None = None,
    fake_smoke: bool = False,
    startup_timeout_s: float = 180.0,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Verify Arm3 q_tail=24 64K elastic needle smoke AND persistent ElasticParked multi-session cache."""
    proc: subprocess.Popen[str] | None = None
    active_url = base_url
    serve_cmd: list[str] | None = None
    eff_args: list[str] = []

    if active_url is None:
        if serve_bin is None or model_dir is None:
            raise ValueError("Provide either base_url or both serve_bin and model_dir")
        # Strip conflicting --max-ctx/--park-host-mb/--strict-dense/--no-prefix-cache from inherited args
        # so Arm3 elastic KV (dense_ctx < target_tokens) and persistent ElasticParked (park_host_mb > 0) are active.
        raw_extra = list(extra_serve_args or [])
        skip_next = False
        for a in raw_extra:
            if skip_next:
                skip_next = False
                continue
            if a in ("--max-ctx", "--park-host-mb", "--elastic-q-tail"):
                skip_next = True
                continue
            if a.startswith(("--max-ctx=", "--park-host-mb=", "--elastic-q-tail=")):
                continue
            if a in ("--strict-dense", "--no-prefix-cache", "--spec"):
                continue
            eff_args.append(a)
        if not fake_smoke:
            eff_args.extend(["--max-ctx", str(int(dense_ctx)), "--park-host-mb", str(int(park_host_mb))])
        port = shv.find_free_port()
        active_url = f"http://127.0.0.1:{port}"
        proc = shv.launch_serve_process(serve_bin, model_dir, port, fake_smoke, eff_args)
        serve_cmd = list(getattr(proc, "_ingine_cmd", []))
        shv.wait_for_health(active_url, proc, startup_timeout_s)
    else:
        shv.wait_for_health(active_url, None, min(startup_timeout_s, 30.0))

    try:
        st_h, health = shv.http_get_json(active_url, "/health", timeout_s=10.0)
        info = shv.detect_server_runtime_info(active_url, model_id_override)
        model_id = str(info["model_id"])
        words_per_tok = shv.calibrate_words_per_token(active_url, model_id)
        nonce = uuid.uuid4().hex[:12]
        needle_token = f"STRIX-PARITY-{nonce.upper()}"
        margin = 1.02 if target_tokens >= 1024 else 1.0
        total_words = max(64, int(round(target_tokens * words_per_tok * margin)))
        haystack = build_elastic_needle_haystack(total_words, needle_token, nonce, depth_fraction=0.25)

        sys_msg = {"role": "system", "content": "You are a precise needle-retrieval assistant."}
        t1_msgs = [
            sys_msg,
            {
                "role": "user",
                "content": (
                    haystack
                    + "\n\nQuestion: What is the exact vault verification token for Project Helios-Strix? "
                    "Reply with only the token."
                ),
            },
        ]
        t1 = shv.sse_chat_completion(
            active_url,
            model_id,
            t1_msgs,
            max_completion_tokens=48,
            temperature=0.0,
            timeout_s=timeout_s,
        )
        t1_text = t1.pop("output_text", "")
        needle_found_t1 = needle_token in t1_text

        # Displace live GPU KV state with an unrelated short session so Turn 2 MUST restore from persistent ElasticParked.
        displace = shv.sse_chat_completion(
            active_url,
            model_id,
            [
                {"role": "system", "content": f"[displace-session nonce={uuid.uuid4().hex[:8]}]"},
                {"role": "user", "content": "Reply with one word: pong."},
            ],
            max_completion_tokens=8,
            temperature=0.0,
            timeout_s=timeout_s,
        )
        displace.pop("output_text", None)

        # Turn 2 keeps identical haystack prefix well past body_end - 2048 so ElasticParked prefix matches cleanly.
        t2_msgs = [
            sys_msg,
            {
                "role": "user",
                "content": (
                    haystack
                    + "\n\nFollow-up check: Confirm the exact vault verification token for Project Helios-Strix. "
                    "Reply with only the token."
                ),
            },
        ]
        t2 = shv.sse_chat_completion(
            active_url,
            model_id,
            t2_msgs,
            max_completion_tokens=48,
            temperature=0.0,
            timeout_s=timeout_s,
        )
        t2_text = t2.pop("output_text", "")
        needle_found_t2 = needle_token in t2_text
    finally:
        shv.stop_serve_process(proc)

    min_prompt = int(0.88 * target_tokens)
    t1_elastic_mode = (t1.get("kv_mode") == "elastic-arm3") if not fake_smoke else True
    t2_elastic_mode = (t2.get("kv_mode") == "elastic-arm3") if not fake_smoke else True
    t1_len_ok = t1["prompt_tokens"] >= min_prompt
    t1_cold_ok = t1["cached_tokens"] == 0
    min_cached_t2 = int(0.75 * t1["prompt_tokens"]) if target_tokens >= 8192 else 1
    t2_parked_hit = t2["cached_tokens"] >= min_cached_t2
    hit_ratio_t2 = (t2["cached_tokens"] / float(t2["prompt_tokens"])) if t2["prompt_tokens"] > 0 else 0.0
    ttft_speedup = (t1["ttft_s"] / t2["ttft_s"]) if (t1["ttft_s"] > 0.0 and t2["ttft_s"] > 0.0) else None

    health_elastic_ok = True
    if not fake_smoke and st_h == 200 and isinstance(health, dict):
        health_elastic_ok = bool(health.get("elastic_kv_enabled")) and health.get("elastic_kv_mode") == "elastic-arm3"

    needle_required = not fake_smoke
    qtail24_ok = (
        health_elastic_ok
        and t1_elastic_mode
        and t1_len_ok
        and t1_cold_ok
        and (needle_found_t1 if needle_required else True)
    )
    elastic_parked_ok = (
        t2_elastic_mode
        and t2_parked_hit
        and (needle_found_t2 if needle_required else True)
    )

    return {
        "ok": qtail24_ok and elastic_parked_ok,
        "qtail24_elastic_ok": qtail24_ok,
        "elastic_parked_cache_ok": elastic_parked_ok,
        "config": {
            "target_tokens": target_tokens,
            "dense_ctx": dense_ctx,
            "park_host_mb": park_host_mb,
            "q_tail_default": 24,
            "serve_cmd": serve_cmd,
            "effective_args": eff_args,
            "flags": shv.parse_serve_cli_flags(eff_args),
        },
        "health_elastic_kv_enabled": health.get("elastic_kv_enabled") if isinstance(health, dict) else None,
        "health_elastic_kv_mode": health.get("elastic_kv_mode") if isinstance(health, dict) else None,
        "needle_token": needle_token,
        "turn1_cold_64k": {
            **t1,
            "needle_found": needle_found_t1,
        },
        "interleaved_displace_session": displace,
        "turn2_warm_parked_64k": {
            **t2,
            "cache_hit_ratio": round(hit_ratio_t2, 4),
            "needle_found": needle_found_t2,
            "ttft_speedup_vs_turn1": round(ttft_speedup, 3) if ttft_speedup is not None else None,
        },
    }


def write_sha256sums(out_dir: Path) -> Path:
    """Write standard `sha256sum`-compatible SHA256SUMS for every artifact under out_dir."""
    entries: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel == "SHA256SUMS":
            continue
        digest = shv.sha256_file(p)
        entries.append(f"{digest}  {rel}")
    sums_path = out_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return sums_path


def verify_sha256sums(out_dir: Path) -> dict[str, Any]:
    sums_path = out_dir / "SHA256SUMS"
    if not sums_path.exists():
        return {"ok": False, "checked": 0, "mismatches": ["SHA256SUMS missing"]}
    mismatches: list[str] = []
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            mismatches.append(f"malformed line: {line}")
            continue
        expected_hex, rel = parts[0].strip().lower(), parts[1].strip()
        target = out_dir / rel
        if not target.is_file():
            mismatches.append(f"missing file: {rel}")
            continue
        actual_hex = shv.sha256_file(target).lower()
        checked += 1
        if actual_hex != expected_hex:
            mismatches.append(f"sha256 mismatch for {rel}: expected {expected_hex}, got {actual_hex}")
    return {"ok": checked > 0 and not mismatches, "checked": checked, "mismatches": mismatches}


def _fmt_num(val: Any, suffix: str = "") -> str:
    if isinstance(val, (int, float)):
        return f"{val:.2f}{suffix}" if isinstance(val, float) else f"{val}{suffix}"
    return "n/a"


def render_full_parity_summary(report: dict[str, Any]) -> str:
    pf = report.get("preflight") or {}
    rocm = pf.get("rocm") or {}
    bt = report.get("build_test") or {}
    cs = bt.get("ctest_summary") or {}
    plain = report.get("bench_plain") or {}
    spec = report.get("bench_spec") or {}
    feat = report.get("feature_parity") or {}
    gates = report.get("gates") or {}
    sums = report.get("sha256sums") or {}

    lines = [
        f"# 3-Strix Full Parity Verification Report (`{report.get('node_label')}`)",
        "",
        f"- **Overall Parity Verdict:** `{'PASS' if report.get('all_gates_pass') else 'FAIL'}`",
        f"- **Timestamp (UTC):** `{report.get('timestamp_utc')}`",
        f"- **Host / Kernel:** `{pf.get('hostname')}` / `{pf.get('kernel')}`",
        f"- **ROCm Targets:** `{rocm.get('gfx_targets')}` (`gfx1151_detected={rocm.get('gfx1151_detected')}`)",
        f"- **Git HEAD:** `{((pf.get('git') or {}).get('head'))}` (dirty=`{((pf.get('git') or {}).get('dirty'))}`)",
        f"- **Model Dir:** `{((pf.get('model') or {}).get('path'))}`",
        "",
        "## Gate Summary",
        "",
        "| Gate | Status | Details |",
        "|---|---|---|",
        f"| 1. Preflight | **{'PASS' if gates.get('preflight') else 'FAIL'}** | gfx1151={rocm.get('gfx1151_detected')}, warnings={len(pf.get('warnings') or [])} |",
        f"| 2. Build + CTest 0-fail + Zero-CUDA | **{'PASS' if gates.get('build_ctest_zero_cuda') else 'FAIL'}** | preset={bt.get('preset')}, skipped_build={bool(bt.get('skipped', False))}, passed={cs.get('passed', 0)}, failed={cs.get('failed', 0)}, skipped={cs.get('skipped', 0)}, zero_cuda={((bt.get('zero_cuda_audit') or {}).get('zero_cuda_clean'))} |",
        f"| 3. Runtime Identity (`/health`, `/v1/models`) | **{'PASS' if gates.get('runtime_identity') else 'FAIL'}** | backend={((feat.get('runtime_identity') or {}).get('backend'))}, arch={((feat.get('runtime_identity') or {}).get('selected_device_arch'))}, sha256={str(((feat.get('runtime_identity') or {}).get('content_sha256')) or 'None')[:16]}... |",
        f"| 4. Plain & `--spec` Bench + Floor Refusal | **{'PASS' if gates.get('plain_and_spec_bench') else 'FAIL'}** | floor_refusal_verified={gates.get('floor_model_refusal_guard')} |",
        f"| 5. OpenAI `ignore_eos` | **{'PASS' if gates.get('ignore_eos') else 'FAIL'}** | false={((feat.get('ignore_eos') or {}).get('control_ignore_eos_false') or {}).get('completion_tokens')}t, true={((feat.get('ignore_eos') or {}).get('test_ignore_eos_true') or {}).get('completion_tokens')}t/{((feat.get('ignore_eos') or {}).get('max_tokens'))}t |",
        f"| 6. Anthropic `/v1/messages` + Prefix Cache | **{'PASS' if gates.get('anthropic_messages') else 'FAIL'}** | count={(((feat.get('anthropic_messages') or {}).get('count_tokens') or {}).get('input_tokens'))}, cache_read={(((feat.get('anthropic_messages') or {}).get('turn2_stream_prefix_cache') or {}).get('cache_read_input_tokens'))} |",
        f"| 7. `q_tail=24` 64K Elastic + `ElasticParked` | **{'PASS' if gates.get('elastic_qtail24_and_parked') else 'FAIL'}** | t1_needle={(((feat.get('elastic_qtail24_and_parked') or {}).get('turn1_cold_64k') or {}).get('needle_found'))}, t2_cached={(((feat.get('elastic_qtail24_and_parked') or {}).get('turn2_warm_parked_64k') or {}).get('cached_tokens'))}, t2_needle={(((feat.get('elastic_qtail24_and_parked') or {}).get('turn2_warm_parked_64k') or {}).get('needle_found'))} |",
        f"| 8. `SHA256SUMS` Manifest | **{'PASS' if sums.get('ok') else 'FAIL'}** | verified_files={sums.get('checked', 0)} |",
        "",
        "## Inkling-2-Mini Plain vs `--spec` Paired Throughput",
        "",
        f"- **Plain serve args:** `{(plain.get('serve_config') or {}).get('effective_main_args')}` (`flags={(plain.get('serve_config') or {}).get('flags')}`)",
        f"- **Spec serve args:** `{(spec.get('serve_config') or {}).get('effective_main_args')}` (`flags={(spec.get('serve_config') or {}).get('flags')}`)",
        "",
        "| Suite | Plain | `--spec` | Speedup |",
        "|---|---:|---:|---:|",
    ]

    p_dec = (plain.get("diagnostic_metrics") or {}).get("decode_tok_s") or {}
    s_dec = (spec.get("diagnostic_metrics") or {}).get("decode_tok_s") or {}
    for suite in ("code", "prose", "edit", "tool", "multilang"):
        pv = p_dec.get(suite)
        sv = s_dec.get(suite)
        ratio = (sv / pv) if (isinstance(pv, (int, float)) and isinstance(sv, (int, float)) and pv > 0) else None
        lines.append(
            f"| Decode — {suite} | {_fmt_num(pv, ' tok/s')} | {_fmt_num(sv, ' tok/s')} | "
            f"{f'{ratio:.2f}x' if ratio is not None else 'n/a'} |"
        )

    p_pre = (plain.get("diagnostic_metrics") or {}).get("prefill_tok_s_by_requested_len") or {}
    s_pre = (spec.get("diagnostic_metrics") or {}).get("prefill_tok_s_by_requested_len") or {}
    for length_key in sorted(set(p_pre.keys()) | set(s_pre.keys()), key=lambda x: int(x) if x.isdigit() else 0):
        pv = (p_pre.get(length_key) or {}).get("prefill_tok_s")
        sv = (s_pre.get(length_key) or {}).get("prefill_tok_s")
        lines.append(f"| Prefill — {length_key} tok | {_fmt_num(pv, ' tok/s')} | {_fmt_num(sv, ' tok/s')} | — |")

    lines.append("")
    return "\n".join(lines)


def run_full_parity(
    *,
    repo_root: Path,
    model_dir: Path,
    out_dir: Path,
    preset: str = "hip-strix-dev",
    jobs: int = max(1, (os.cpu_count() or 4)),
    ctest_regex: str | None = None,
    ctest_timeout_s: float = 7200.0,
    extra_cmake_args: list[str] | None = None,
    require_gfx1151: bool = False,
    hash_packs: bool = False,
    skip_build: bool = False,
    serve_bin_override: Path | None = None,
    model_id_override: str | None = None,
    fake_smoke: bool = False,
    common_serve_args: list[str] | None = None,
    decode_max_tokens: int = 256,
    prefill_lengths: list[int] | None = None,
    spec_prefill_lengths: list[int] | None = None,
    agent_lengths: list[int] | None = None,
    cold_tokens: int = 34816,
    elastic_target_tokens: int = 64000,
    elastic_dense_ctx: int = 32768,
    elastic_park_host_mb: int = 8192,
    ignore_eos_max_tokens: int = 48,
    anthropic_prefix_words: int = 900,
    startup_timeout_s: float = 180.0,
    node_label: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = model_dir.expanduser().resolve()
    prefill_lengths = prefill_lengths if prefill_lengths is not None else [8192, 32768, 131072]
    spec_prefill_lengths = spec_prefill_lengths if spec_prefill_lengths is not None else [8192, 32768]
    agent_lengths = agent_lengths if agent_lengths is not None else [32768, 65536, 96000]
    common_args = list(common_serve_args or [])

    report: dict[str, Any] = {
        "schema_version": "atlas-strix-full-parity/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "node_label": node_label or socket.gethostname(),
        "fake_smoke": fake_smoke,
        "gates": {},
    }

    # 1. Preflight
    preflight = shv.run_preflight(repo_root, model_dir, require_gfx1151, hash_packs)
    report["preflight"] = preflight
    report["gates"]["preflight"] = bool(preflight.get("ok"))
    shv.write_json(out_dir / "preflight.json", preflight)
    if not preflight.get("ok"):
        report["all_gates_pass"] = False
        shv.write_json(out_dir / "full_parity_report.json", report)
        (out_dir / "FULL_PARITY_SUMMARY.md").write_text(render_full_parity_summary(report), encoding="utf-8")
        write_sha256sums(out_dir)
        report["sha256sums"] = verify_sha256sums(out_dir)
        return report

    # 2. Build + CTest 0-fail + Zero-CUDA audit
    if skip_build:
        if serve_bin_override is None or not serve_bin_override.exists():
            raise ValueError("--skip-build requires an existing --serve-bin")
        serve_bin = serve_bin_override.expanduser().resolve()
        bt: dict[str, Any] = {
            "ok": True,
            "skipped": True,
            "preset": preset,
            "serve_bin": str(serve_bin),
            "ctest_summary": {"passed": 0, "failed": 0, "skipped": 0, "total_observed": 0},
            "zero_cuda_audit": shv.check_zero_cuda_linkage([serve_bin]),
        }
        bt["ok"] = bool(bt["zero_cuda_audit"]["zero_cuda_clean"]) if preset.startswith(("cpu", "hip", "sycl")) else True
    else:
        bt = shv.run_build_and_test(
            repo_root,
            preset,
            jobs,
            ctest_regex,
            model_dir,
            list(extra_cmake_args or []),
            ctest_timeout_s=ctest_timeout_s,
        )
    report["build_test"] = bt
    ctest_zero_fail = bool(bt.get("ok")) and int((bt.get("ctest_summary") or {}).get("failed", 0)) == 0
    report["gates"]["build_ctest_zero_cuda"] = ctest_zero_fail
    shv.write_json(out_dir / "build_test.json", bt)
    if not ctest_zero_fail or not bt.get("serve_bin"):
        report["all_gates_pass"] = False
        shv.write_json(out_dir / "full_parity_report.json", report)
        (out_dir / "FULL_PARITY_SUMMARY.md").write_text(render_full_parity_summary(report), encoding="utf-8")
        write_sha256sums(out_dir)
        report["sha256sums"] = verify_sha256sums(out_dir)
        return report

    serve_bin = Path(bt["serve_bin"])

    # 3. Paired Inkling-2-Mini Plain benchmark
    plain_args = [a for a in common_args if a != "--spec"]
    bench_plain = shv.run_benchmark_suite(
        base_url=None,
        serve_bin=serve_bin,
        model_dir=model_dir,
        model_id_override=model_id_override,
        fake_smoke=fake_smoke,
        extra_serve_args=plain_args,
        decode_max_tokens=decode_max_tokens,
        prefill_lengths=prefill_lengths,
        agent_lengths=agent_lengths,
        cold_tokens=cold_tokens,
        startup_timeout_s=startup_timeout_s,
    )
    plain_report = {"preflight": preflight, "build_test": bt, "bench": bench_plain}
    plain_score_auto = shv.score_report(plain_report, floor_model="auto")
    # Verify cross-model floor refusal guard when served model is Inkling-2-Mini.
    served_fam = shv.canonicalize_floor_model(bench_plain.get("model_id"))
    if (not fake_smoke) and served_fam == "inkling-2-mini":
        qwen_floor_check = shv.score_report(plain_report, floor_model="qwen3.8-flash-next")
        floor_refusal_ok = qwen_floor_check.get("verdict") == "REFUSED_MODEL_FLOOR_MISMATCH"
    else:
        qwen_floor_check = None
        floor_refusal_ok = True

    report["bench_plain"] = bench_plain
    report["score_plain"] = plain_score_auto
    report["qwen_floor_refusal_check"] = qwen_floor_check
    shv.write_json(out_dir / "bench_plain.json", bench_plain)
    (out_dir / "scorecard_plain.md").write_text(
        shv.render_scorecard_markdown(plain_report, plain_score_auto), encoding="utf-8"
    )

    # 4. Paired Inkling-2-Mini --spec benchmark
    spec_args = shv.merge_serve_cli_flags(plain_args, spec=True)
    bench_spec = shv.run_benchmark_suite(
        base_url=None,
        serve_bin=serve_bin,
        model_dir=model_dir,
        model_id_override=model_id_override,
        fake_smoke=fake_smoke,
        extra_serve_args=spec_args,
        decode_max_tokens=decode_max_tokens,
        prefill_lengths=spec_prefill_lengths,
        agent_lengths=[],
        cold_tokens=0,
        startup_timeout_s=startup_timeout_s,
    )
    spec_report = {"preflight": preflight, "build_test": bt, "bench": bench_spec}
    spec_score_auto = shv.score_report(spec_report, floor_model="auto")
    report["bench_spec"] = bench_spec
    report["score_spec"] = spec_score_auto
    shv.write_json(out_dir / "bench_spec.json", bench_spec)
    (out_dir / "scorecard_spec.md").write_text(
        shv.render_scorecard_markdown(spec_report, spec_score_auto), encoding="utf-8"
    )

    plain_has_decode = all(
        (bench_plain.get("decode_runs") or {}).get(k, {}).get("decode_tok_s", 0.0) > 0.0
        for k in ("code", "prose", "edit", "tool", "multilang")
    )
    spec_has_decode = all(
        (bench_spec.get("decode_runs") or {}).get(k, {}).get("decode_tok_s", 0.0) > 0.0
        for k in ("code", "prose", "edit", "tool", "multilang")
    )
    report["gates"]["floor_model_refusal_guard"] = floor_refusal_ok
    report["gates"]["plain_and_spec_bench"] = plain_has_decode and spec_has_decode and floor_refusal_ok

    # 5 & 6. Live server feature checks: runtime identity + ignore_eos + Anthropic /v1/messages + prefix cache
    feat_port = shv.find_free_port()
    feat_url = f"http://127.0.0.1:{feat_port}"
    feat_proc = shv.launch_serve_process(serve_bin, model_dir, feat_port, fake_smoke, plain_args)
    try:
        shv.wait_for_health(feat_url, feat_proc, startup_timeout_s)
        rt_id = check_runtime_identity(feat_url, model_id_override, require_fields=not fake_smoke)
        active_model_id = str(rt_id.get("model_id") or bench_plain.get("model_id") or "inkling-2-mini")
        ieos_res = check_ignore_eos(feat_url, active_model_id, max_tokens=ignore_eos_max_tokens)
        anth_res = check_anthropic_messages(
            feat_url,
            active_model_id,
            prefix_words=anthropic_prefix_words,
            max_tokens=32,
            require_cache_hit=not fake_smoke,
        )
    finally:
        shv.stop_serve_process(feat_proc)

    # 7. Dedicated Arm3 q_tail=24 64K elastic smoke + persistent ElasticParked multi-session cache check
    elastic_res = check_elastic_qtail24_and_parked_cache(
        serve_bin=serve_bin,
        model_dir=model_dir,
        model_id_override=model_id_override,
        dense_ctx=elastic_dense_ctx,
        park_host_mb=elastic_park_host_mb,
        target_tokens=elastic_target_tokens,
        extra_serve_args=plain_args,
        fake_smoke=fake_smoke,
        startup_timeout_s=startup_timeout_s,
    )

    feature_parity = {
        "runtime_identity": rt_id,
        "ignore_eos": ieos_res,
        "anthropic_messages": anth_res,
        "elastic_qtail24_and_parked": elastic_res,
    }
    report["feature_parity"] = feature_parity
    shv.write_json(out_dir / "feature_parity.json", feature_parity)

    report["gates"]["runtime_identity"] = bool(rt_id.get("ok"))
    report["gates"]["ignore_eos"] = bool(ieos_res.get("ok"))
    report["gates"]["anthropic_messages"] = bool(anth_res.get("ok"))
    report["gates"]["elastic_qtail24_and_parked"] = bool(elastic_res.get("ok"))
    report["all_gates_pass"] = all(bool(v) for v in report["gates"].values())

    # 8. Write master report, human summary, and SHA256SUMS (then self-verify SHA256SUMS).
    shv.write_json(out_dir / "full_parity_report.json", report)
    (out_dir / "FULL_PARITY_SUMMARY.md").write_text(render_full_parity_summary(report), encoding="utf-8")
    write_sha256sums(out_dir)
    sums_ver = verify_sha256sums(out_dir)
    report["sha256sums"] = sums_ver
    # Re-write summary + report with sha256sums verification count? Keep SHA256SUMS strictly matching files on disk:
    # write summary with expected file count first, or re-seal SHA256SUMS once after stamping report/summary.
    shv.write_json(out_dir / "full_parity_report.json", report)
    (out_dir / "FULL_PARITY_SUMMARY.md").write_text(render_full_parity_summary(report), encoding="utf-8")
    write_sha256sums(out_dir)
    report["sha256sums"] = verify_sha256sums(out_dir)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="strix_halo_full_parity.py",
        description="1-command 3-Strix Halo Full Parity verification pack (CTest + plain/--spec + elastic/q_tail=24 + /v1/messages + ignore_eos + ElasticParked + SHA256SUMS).",
    )
    p.add_argument("--repo-root", type=Path, default=shv.repo_root_default())
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--node-label", default=None, help="Short node identifier for 3-Strix runs (default: hostname).")
    p.add_argument("--preset", default="hip-strix-dev")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4)))
    p.add_argument("--ctest-regex", default=None)
    p.add_argument("--ctest-timeout", type=float, default=7200.0)
    p.add_argument("--extra-cmake-args", default="")
    p.add_argument("--require-gfx1151", action="store_true")
    p.add_argument("--hash-packs", action="store_true")
    p.add_argument("--skip-build", action="store_true", help="Skip CMake/CTest and use --serve-bin directly.")
    p.add_argument("--serve-bin", type=Path, default=None)
    p.add_argument("--model-id", default=None)
    p.add_argument("--fake-smoke", action="store_true", help="Dry-run against ingine-serve --fake (for harness CI only).")
    p.add_argument("--dense-fp8", action="store_true", help="Pass --dense-fp8 to managed ingine-serve.")
    p.add_argument("--kv-fp8", action="store_true", help="Pass --kv-fp8 to managed ingine-serve.")
    p.add_argument("--max-ctx", type=int, default=None, help="Pass --max-ctx N to plain/--spec ingine-serve.")
    p.add_argument("--extra-serve-args", default="")
    p.add_argument("--decode-max-tokens", type=int, default=256)
    p.add_argument("--prefill-lengths", default="8192,32768,131072")
    p.add_argument("--spec-prefill-lengths", default="8192,32768")
    p.add_argument("--agent-lengths", default="32768,65536,96000")
    p.add_argument("--cold-tokens", type=int, default=34816)
    p.add_argument("--elastic-target-tokens", type=int, default=64000)
    p.add_argument("--elastic-dense-ctx", type=int, default=32768)
    p.add_argument("--elastic-park-host-mb", type=int, default=8192)
    p.add_argument("--ignore-eos-max-tokens", type=int, default=48)
    p.add_argument("--anthropic-prefix-words", type=int, default=900)
    p.add_argument("--startup-timeout-s", type=float, default=180.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    common_serve_args = shv.merge_serve_cli_flags(
        shlex.split(args.extra_serve_args),
        dense_fp8=args.dense_fp8,
        kv_fp8=args.kv_fp8,
        max_ctx=args.max_ctx,
    )
    report = run_full_parity(
        repo_root=args.repo_root,
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        preset=args.preset,
        jobs=args.jobs,
        ctest_regex=args.ctest_regex,
        ctest_timeout_s=args.ctest_timeout,
        extra_cmake_args=shlex.split(args.extra_cmake_args),
        require_gfx1151=args.require_gfx1151,
        hash_packs=args.hash_packs,
        skip_build=args.skip_build,
        serve_bin_override=args.serve_bin,
        model_id_override=args.model_id,
        fake_smoke=args.fake_smoke,
        common_serve_args=common_serve_args,
        decode_max_tokens=args.decode_max_tokens,
        prefill_lengths=shv.parse_csv_ints(args.prefill_lengths),
        spec_prefill_lengths=shv.parse_csv_ints(args.spec_prefill_lengths),
        agent_lengths=shv.parse_csv_ints(args.agent_lengths),
        cold_tokens=args.cold_tokens,
        elastic_target_tokens=args.elastic_target_tokens,
        elastic_dense_ctx=args.elastic_dense_ctx,
        elastic_park_host_mb=args.elastic_park_host_mb,
        ignore_eos_max_tokens=args.ignore_eos_max_tokens,
        anthropic_prefix_words=args.anthropic_prefix_words,
        startup_timeout_s=args.startup_timeout_s,
        node_label=args.node_label,
    )
    summary_path = args.out_dir / "FULL_PARITY_SUMMARY.md"
    if summary_path.exists():
        sys.stdout.write(summary_path.read_text(encoding="utf-8"))
        sys.stdout.flush()
    ok = bool(report.get("all_gates_pass")) and bool((report.get("sha256sums") or {}).get("ok"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
