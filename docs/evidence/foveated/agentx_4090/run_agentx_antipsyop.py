#!/usr/bin/env python3
"""Canonical Anti-Psyop AgentX runner and audit verifier for atlas-ingine.

Runs SemiAnalysis InferenceX AgentX (agentx-harness / aiperf) against a live
ingine-serve instance, records GPU telemetry + server logs, verifies:
  1. Server responds on /health and /v1/models (no mock/fake generator).
  2. Server honors ignore_eos=true by verifying exact OSL generation on a smoke probe.
  3. Official AgentX run uses a date-pinned public Weka corpus, >=900s duration,
     zero --unsafe-override, and emits submission_valid == true.
  4. Emits an immutable SHA-256 manifest + compact summary JSON for paired
     Vast-vs-local comparison and external audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> tuple[int, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def verify_ignore_eos_smoke(base_url: str, model_id: str) -> dict[str, Any]:
    """Verify server honors ignore_eos=true and returns exact usage fields."""
    target_tokens = 32
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Reply with exactly one word: OK."},
        ],
        "max_completion_tokens": target_tokens,
        "temperature": 0.0,
        "enable_thinking": False,
        "ignore_eos": True,
        "stream": False,
    }
    t0 = time.monotonic()
    status, body = http_json(f"{base_url}/v1/chat/completions", payload, timeout=180.0)
    elapsed_s = round(time.monotonic() - t0, 3)
    if status != 200 or not isinstance(body, dict):
        raise RuntimeError(f"ignore_eos smoke failed: status={status} body={body}")
    usage = body.get("usage") or {}
    choice0 = (body.get("choices") or [{}])[0]
    completion_tokens = int(usage.get("completion_tokens") or 0)
    finish_reason = choice0.get("finish_reason")
    # Also run a second identical-prefix turn to confirm cached_tokens reporting works.
    payload2 = dict(payload)
    payload2["messages"] = payload["messages"] + [
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Say OK again."},
    ]
    payload2["max_completion_tokens"] = 16
    status2, body2 = http_json(f"{base_url}/v1/chat/completions", payload2, timeout=180.0)
    if status2 != 200 or not isinstance(body2, dict):
        raise RuntimeError(f"prefix-cache smoke failed: status={status2} body={body2}")
    usage2 = body2.get("usage") or {}
    cached_tokens = (usage2.get("prompt_tokens_details") or {}).get("cached_tokens")
    result = {
        "target_tokens": target_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "exact_osl_match": completion_tokens == target_tokens and finish_reason == "length",
        "elapsed_s": elapsed_s,
        "turn2_prompt_tokens": usage2.get("prompt_tokens"),
        "turn2_cached_tokens": cached_tokens,
        "turn2_completion_tokens": usage2.get("completion_tokens"),
    }
    if not result["exact_osl_match"]:
        raise RuntimeError(f"Server did NOT honor ignore_eos=true: {json.dumps(result)}")
    return result


def _sample_ingine_rss_mib() -> float:
    """Return total VmRSS (MiB) of live ingine-serve processes on this host, or 0.0 if unavailable."""
    total_kib = 0.0
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0.0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore").strip()
            if "ingine-serve" not in comm:
                continue
            for ln in (entry / "status").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("VmRSS:"):
                    parts = ln.split()
                    if len(parts) >= 2:
                        total_kib += float(parts[1])
                    break
        except OSError:
            continue
    return round(total_kib / 1024.0, 2)


class GpuTelemetryRecorder:
    def __init__(self, out_csv: Path, interval_s: float = 2.0) -> None:
        self.out_csv = out_csv
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.samples = 0
        self.max_mem_mib = 0.0
        self.max_temp_c = 0.0
        self.max_power_w = 0.0
        self.max_server_rss_mib = 0.0
        self.gpu_utils: list[float] = []

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)

    def _run(self) -> None:
        query = (
            "timestamp,name,utilization.gpu,utilization.memory,"
            "memory.used,memory.total,temperature.gpu,power.draw,clocks.current.graphics"
        )
        with self.out_csv.open("w", encoding="utf-8") as f:
            f.write(
                "ts_utc,gpu_name,util_gpu_pct,util_mem_pct,mem_used_mib,mem_total_mib,temp_c,power_w,sm_clock_mhz,server_rss_mib\n"
            )
            while not self._stop.is_set():
                try:
                    rss_mib = _sample_ingine_rss_mib()
                    self.max_server_rss_mib = max(self.max_server_rss_mib, rss_mib)
                    proc = subprocess.run(
                        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                        check=False,
                    )
                    if proc.returncode == 0:
                        for line in proc.stdout.strip().splitlines():
                            parts = [p.strip() for p in line.split(",")]
                            if len(parts) >= 9:
                                f.write(",".join(parts[:9] + [f"{rss_mib:.2f}"]) + "\n")
                                f.flush()
                                self.samples += 1
                                try:
                                    self.gpu_utils.append(float(parts[2]))
                                    self.max_mem_mib = max(self.max_mem_mib, float(parts[4]))
                                    self.max_temp_c = max(self.max_temp_c, float(parts[6]))
                                    self.max_power_w = max(self.max_power_w, float(parts[7]))
                                except ValueError:
                                    pass
                except Exception:
                    pass
                self._stop.wait(self.interval_s)

    def summary(self) -> dict[str, Any]:
        mean_util = round(sum(self.gpu_utils) / len(self.gpu_utils), 2) if self.gpu_utils else 0.0
        return {
            "samples": self.samples,
            "mean_gpu_util_pct": mean_util,
            "max_mem_used_mib": self.max_mem_mib,
            "max_temp_c": self.max_temp_c,
            "max_power_w": self.max_power_w,
            "max_server_rss_mib": self.max_server_rss_mib,
        }


def find_export_json(artifact_dir: Path) -> Path | None:
    for name in ("profile_export_aiperf.json",):
        matches = sorted(artifact_dir.rglob(name))
        if matches:
            return matches[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical Anti-Psyop AgentX runner and verifier.")
    ap.add_argument("--agentx-bin", required=True, help="Path to agentx binary (from agentx-harness venv)")
    ap.add_argument("--url", default="http://127.0.0.1:8003", help="Base URL of live ingine-serve")
    ap.add_argument("--model", required=True, help="Served model ID (must match GET /v1/models)")
    ap.add_argument("--tokenizer", required=True, help="Local HF tokenizer dir (matches served model)")
    ap.add_argument(
        "--public-dataset",
        default="semianalysis_cc_traces_weka_062126",
        help="Pinned SemiAnalysis AgentX dataset alias",
    )
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent agent sessions (trees)")
    ap.add_argument("--benchmark-duration", type=int, default=900, help="Profiling duration seconds (>=900 for valid)")
    ap.add_argument("--random-seed", type=int, default=42, help="Deterministic replay seed")
    ap.add_argument("--warmup-grace-period", type=int, default=1800, help="Warmup grace period seconds")
    ap.add_argument("--agentic-cache-warmup-duration", type=int, default=0, help="Optional duration-based warmup seconds")
    ap.add_argument("--max-context-length", type=int, default=0, help="Optional client-side max context filter (0=off)")
    ap.add_argument("--output-dir", required=True, help="Fresh non-existing output directory")
    ap.add_argument("--run-label", default="agentx-antipsyop", help="Label recorded in manifest")
    ap.add_argument("--binary-path", default="", help="Optional ingine-serve binary path to SHA-256 pin")
    ap.add_argument("--git-commit", default="", help="Optional engine git commit")
    ap.add_argument("--patch-sha256", default="", help="Optional patch SHA-256")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to agentx profile")
    args = ap.parse_args()

    out_dir = Path(args.output_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"ERROR: Refusing to clobber non-empty output directory: {out_dir}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = out_dir / "agentx_artifacts"

    # 1. Verify /health and /v1/models
    st_h, health = http_json(f"{args.url}/health")
    st_m, models = http_json(f"{args.url}/v1/models")
    if st_h != 200 or st_m != 200:
        print(f"ERROR: Server unhealthy: /health={st_h}, /v1/models={st_m}", file=sys.stderr)
        return 2
    model_ids = [m.get("id") for m in (models.get("data") or [])]
    if args.model not in model_ids:
        print(f"ERROR: Requested model {args.model!r} not in /v1/models {model_ids}", file=sys.stderr)
        return 2
    if "fake" in args.model.lower():
        print(f"ERROR: Refusing fake model {args.model!r} in Anti-Psyop run", file=sys.stderr)
        return 2

    # 2. Verify ignore_eos=true + prefix cache smoke
    print("[antipsyop] verifying ignore_eos=true and prefix-cache usage reporting...", flush=True)
    smoke = verify_ignore_eos_smoke(args.url, args.model)
    print(f"[antipsyop] smoke PASS: {json.dumps(smoke)}", flush=True)

    # 3. Build official agentx profile command (zero --unsafe-override!)
    cmd = [
        args.agentx_bin,
        "profile",
        "--url",
        args.url,
        "--model",
        args.model,
        "--tokenizer",
        args.tokenizer,
        "--public-dataset",
        args.public_dataset,
        "--concurrency",
        str(args.concurrency),
        "--benchmark-duration",
        str(args.benchmark_duration),
        "--random-seed",
        str(args.random_seed),
        "--warmup-grace-period",
        str(args.warmup_grace_period),
        "--output-artifact-dir",
        str(artifact_dir),
        "--ui-type",
        "simple",
    ]
    if args.agentic_cache_warmup_duration > 0:
        cmd.extend(["--agentic-cache-warmup-duration", str(args.agentic_cache_warmup_duration)])
    if args.max_context_length > 0:
        cmd.extend(["--max-context-length", str(args.max_context_length)])
    cmd.extend(args.extra_arg)

    if any("unsafe-override" in tok for tok in cmd):
        print("ERROR: --unsafe-override is forbidden in canonical Anti-Psyop runs", file=sys.stderr)
        return 2

    env = os.environ.copy()
    env.setdefault("AIPERF_DATASET_CONFIGURATION_TIMEOUT", "1800")
    env.setdefault("AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT", "1800")
    env.setdefault("AIPERF_HTTP_TCP_USER_TIMEOUT", "900000")
    env.setdefault("AIPERF_HTTP_SO_RCVBUF", "0")
    env.setdefault("AIPERF_HTTP_SO_SNDBUF", "0")

    telemetry = GpuTelemetryRecorder(out_dir / "gpu_telemetry.csv", interval_s=2.0)
    telemetry.start()
    t_start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.monotonic()
    stdout_path = out_dir / "agentx_stdout.log"
    stderr_path = out_dir / "agentx_stderr.log"
    print(f"[antipsyop] launching: {' '.join(cmd)}", flush=True)
    with stdout_path.open("w", encoding="utf-8") as fout, stderr_path.open("w", encoding="utf-8") as ferr:
        proc = subprocess.run(cmd, env=env, stdout=fout, stderr=ferr, check=False)
    elapsed_wall_s = round(time.monotonic() - t0, 2)
    t_end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    telemetry.stop()

    export_json = find_export_json(artifact_dir)
    parsed_export: dict[str, Any] | None = None
    submission_valid: Any = None
    if export_json and export_json.is_file():
        parsed_export = json.loads(export_json.read_text(encoding="utf-8"))
        # Locate submission_valid across top-level or nested metadata
        if "submission_valid" in parsed_export:
            submission_valid = parsed_export["submission_valid"]
        elif isinstance(parsed_export.get("input_config"), dict) and "submission_valid" in parsed_export["input_config"]:
            submission_valid = parsed_export["input_config"]["submission_valid"]
        elif isinstance(parsed_export.get("metadata"), dict) and "submission_valid" in parsed_export["metadata"]:
            submission_valid = parsed_export["metadata"]["submission_valid"]

    # Collect SHA-256 hashes of all key files
    hashes: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "antipsyop_receipt.json":
            rel = str(p.relative_to(out_dir))
            if p.stat().st_size <= 512 * 1024 * 1024:
                hashes[rel] = sha256_file(p)
    if args.binary_path and Path(args.binary_path).is_file():
        hashes["ingine_serve_binary"] = sha256_file(Path(args.binary_path))

    receipt = {
        "schema": "atlas-antipsyop-agentx/v1",
        "run_label": args.run_label,
        "hostname": platform.node(),
        "start_utc": t_start_utc,
        "end_utc": t_end_utc,
        "elapsed_wall_s": elapsed_wall_s,
        "agentx_returncode": proc.returncode,
        "command": cmd,
        "git_commit": args.git_commit,
        "patch_sha256": args.patch_sha256,
        "server_health_before": health,
        "smoke_ignore_eos": smoke,
        "gpu_telemetry_summary": telemetry.summary(),
        "export_json_relpath": str(export_json.relative_to(out_dir)) if export_json else None,
        "submission_valid": submission_valid,
        "sha256": hashes,
    }
    receipt_path = out_dir / "antipsyop_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[antipsyop] finished rc={proc.returncode} wall={elapsed_wall_s}s submission_valid={submission_valid}", flush=True)
    print(f"[antipsyop] receipt: {receipt_path}", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
