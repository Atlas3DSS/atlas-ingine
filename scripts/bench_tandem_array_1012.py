#!/usr/bin/env python3
"""Matched 3-arm 2x V100 benchmark harness for Dual-Model Tandem Array Mode (#1012).

Compares on identical 2x GPU hardware behind the same ingine-serve binary:
  Arm A: Fast Omni talker alone (e.g. Inkling-2-Mini EXL3-9G)
  Arm B: Deep thinker PP=2 alone (e.g. Qwen3.8-Flash-Next 177B atlas-42g)
  Arm C: Seamless Tandem Array Mode (--mode tandem-array, both all-resident)

Measures client-observed SSE TTFT, handoff seam latency, sustained decode tok/s,
peak per-GPU VRAM, deterministic executable coding/math/logic pass rate, and
Omni /v1/embeddings (+ optional Plato's Key) capability.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import selectors
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


FAST_PROMPTS = [
    {
        "id": "fast_1",
        "prompt": "State the capital of Japan in one short sentence.",
        "expected_substrings": ["tokyo"],
    },
    {
        "id": "fast_2",
        "prompt": "What is the time complexity of binary search on a sorted array of n elements? Answer concisely.",
        "expected_substrings": ["log"],
    },
    {
        "id": "fast_3",
        "prompt": "Convert binary 101101 to decimal and reply with the number.",
        "expected_substrings": ["45"],
    },
    {
        "id": "fast_4",
        "prompt": "Name the HTTP status code for Service Unavailable.",
        "expected_substrings": ["503"],
    },
]

HARD_PROBLEMS = [
    {
        "id": "hard_crt_mod",
        "kind": "exact_int",
        "prompt": (
            "Find the smallest positive integer x such that:\n"
            "  x == 3 (mod 7)\n"
            "  x == 5 (mod 11)\n"
            "  x == 4 (mod 13)\n"
            "Show your reasoning briefly and end your final line with: FINAL_ANSWER: <integer>"
        ),
        "expected_int": 654,
    },
    {
        "id": "hard_dp_stairs",
        "kind": "exact_int",
        "prompt": (
            "How many binary strings of length 14 contain NO three consecutive 1s ('111')? "
            "Compute carefully and end your final line with: FINAL_ANSWER: <integer>"
        ),
        "expected_int": 5768,
    },
    {
        "id": "hard_comb_paths",
        "kind": "exact_int",
        "prompt": (
            "A grid has points (x, y) from (0, 0) to (6, 6). You may only move Right (+1, 0) or Up (0, +1). "
            "How many paths from (0, 0) to (6, 6) NEVER pass through (3, 3)? "
            "End your final line with: FINAL_ANSWER: <integer>"
        ),
        "expected_int": 524,
    },
    {
        "id": "hard_logic_loktar",
        "kind": "exact_str",
        "prompt": (
            "Four engineers (Alice, Bob, Carol, Dave) each own a distinct GPU (V100, A100, H100, B200) and sit in "
            "seats 1, 2, 3, 4 from left to right.\n"
            "Clues:\n"
            "1. Alice sits immediately to the left of the H100 owner.\n"
            "2. The V100 owner sits in seat 1.\n"
            "3. Bob owns the B200 and does not sit in seat 4.\n"
            "4. Carol sits in seat 4.\n"
            "5. Dave does not own the H100.\n"
            "Who owns the A100? End your final line with: FINAL_ANSWER: <Name>"
        ),
        "expected_str": "alice",
    },
    {
        "id": "hard_code_intervals",
        "kind": "python_code",
        "prompt": (
            "Write a Python function `merge_and_count_gaps(intervals)` that takes a list of closed integer intervals "
            "`[(start, end), ...]` (possibly unsorted or empty, with `start <= end`), merges all overlapping OR "
            "adjacent intervals (`end + 1 >= next_start`), and returns `(merged_sorted_list, total_gap_integers)` where "
            "`total_gap_integers` is the count of integers strictly between the merged intervals (0 if <= 1 merged interval). "
            "Return the complete function inside a single ```python ... ``` code block."
        ),
        "test_spec": {
            "mode": "call_tuples",
            "symbol": "merge_and_count_gaps",
            "tuple_arg_index": 0,
            "cases": [
                {"args": [[]], "expected": [[], 0]},
                {"args": [[[5, 7]]], "expected": [[[5, 7]], 0]},
                {"args": [[[1, 3], [4, 6]]], "expected": [[[1, 6]], 0]},
                {"args": [[[10, 12], [1, 3], [2, 4], [7, 8]]], "expected": [[[1, 4], [7, 8], [10, 12]], 3]},
                {"args": [[[-5, -2], [1, 1], [-3, 0]]], "expected": [[[-5, 1]], 0]},
                {"args": [[[100, 100], [1, 1]]], "expected": [[[1, 1], [100, 100]], 98]},
            ],
        },
    },
    {
        "id": "hard_code_lru",
        "kind": "python_code",
        "prompt": (
            "Implement an O(1) `LRUCache` class in Python supporting `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (returns -1 if absent), and `put(self, key: int, value: int) -> None` "
            "(updates existing key or inserts, evicting least-recently-used key when exceeding capacity; handle capacity=0 safely). "
            "Return the complete class inside a single ```python ... ``` code block."
        ),
        "test_spec": {
            "mode": "lru_ops",
            "symbol": "LRUCache",
            "cases": [
                {
                    "capacity": 2,
                    "ops": [
                        ["put", 1, 10],
                        ["put", 2, 20],
                        ["get", 1],
                        ["put", 3, 30],
                        ["get", 2],
                        ["put", 1, 11],
                        ["put", 4, 40],
                        ["get", 3],
                        ["get", 1],
                        ["get", 4],
                    ],
                    "expected": [None, None, 10, None, -1, None, None, -1, 11, 40],
                },
                {
                    "capacity": 0,
                    "ops": [["put", 1, 1], ["get", 1]],
                    "expected": [None, -1],
                },
            ],
        },
    },
    {
        "id": "hard_code_dijkstra_k",
        "kind": "python_code",
        "prompt": (
            "Write a Python function `cheapest_path_with_one_free_edge(n, edges, src, dst)` where `n` is the number of nodes "
            "`0..n-1` and `edges` is a list of directed weighted edges `(u, v, w)` with `w >= 0`. "
            "You may set the weight of AT MOST ONE edge along the path to 0. Return the minimum total cost from `src` to `dst`, "
            "or `-1` if unreachable. Return the complete function inside a single ```python ... ``` code block."
        ),
        "test_spec": {
            "mode": "call_tuples",
            "symbol": "cheapest_path_with_one_free_edge",
            "tuple_arg_index": 1,
            "cases": [
                {"args": [3, [[0, 1, 10], [1, 2, 20]], 0, 2], "expected": 10},
                {"args": [4, [[0, 1, 5], [1, 2, 5], [2, 3, 5], [0, 3, 100]], 0, 3], "expected": 0},
                {"args": [3, [[0, 1, 7]], 0, 2], "expected": -1},
                {"args": [1, [], 0, 0], "expected": 0},
                {
                    "args": [5, [[0, 1, 4], [1, 2, 9], [2, 4, 3], [0, 3, 2], [3, 2, 10], [3, 4, 20]], 0, 4],
                    "expected": 2,
                },
            ],
        },
    },
    {
        "id": "hard_code_expr_eval",
        "kind": "python_code",
        "prompt": (
            "Write a Python function `eval_arith(expr: str) -> int` WITHOUT using Python's `eval`, `exec`, or `ast` modules. "
            "It must evaluate integer arithmetic expressions with `+`, `-`, `*`, `/` (integer division truncating toward zero, "
            "like C/C++), unary `-`, parentheses `(...)`, and spaces. "
            "Return the complete function inside a single ```python ... ``` code block."
        ),
        "test_spec": {
            "mode": "call",
            "symbol": "eval_arith",
            "cases": [
                {"args": ["3 + 5 * 2"], "expected": 13},
                {"args": ["(3 + 5) * 2"], "expected": 16},
                {"args": ["-7 / 2 + 10"], "expected": 7},
                {"args": ["14 - (3 * (2 + 4) - 8) / 2"], "expected": 9},
                {"args": ["--5 + -(2 * -3)"], "expected": 11},
            ],
        },
    },
]

SEAM_PROMPTS = [
    {
        "id": "seam_1",
        "prompt": "Explain step by step how pipelined two-GPU model execution minimizes inter-GPU transfer overhead.",
    },
    {
        "id": "seam_2",
        "prompt": "Describe how an LRU cache achieves O(1) lookup and eviction using a hash map and doubly linked list.",
    },
]


def query_gpu_vram_mib(cuda_visible_devices: str | None) -> list[dict[str, Any]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True)
    rows = []
    allowed_idx: set[int] | None = None
    allowed_uuid: set[str] | None = None
    if cuda_visible_devices:
        parts = [p.strip() for p in cuda_visible_devices.split(",") if p.strip()]
        if parts:
            if all(p.isdigit() for p in parts):
                allowed_idx = {int(p) for p in parts}
            else:
                allowed_uuid = set(parts)
    for line in out.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 6:
            continue
        idx = int(cols[0])
        uuid = cols[1]
        if allowed_idx is not None and idx not in allowed_idx:
            continue
        if allowed_uuid is not None and uuid not in allowed_uuid:
            continue
        rows.append(
            {
                "index": idx,
                "uuid": uuid,
                "name": cols[2],
                "used_mib": int(cols[3]),
                "free_mib": int(cols[4]),
                "total_mib": int(cols[5]),
            }
        )
    return rows


def wait_for_health(port: int, proc: subprocess.Popen[str], timeout_s: float = 600.0) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ingine-serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {url} after {timeout_s}s")


def post_chat_sse(
    port: int,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")

    t0 = time.perf_counter()
    t_first_delta: float | None = None
    t_first_content: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] | None = None
    telemetry: dict[str, Any] | None = None
    finish_reason: str | None = None
    resp_headers: dict[str, str] = {}

    try:
        resp_cm = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {e.code} on {url}: {err_body}") from e

    with resp_cm as resp:
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if "error" in chunk:
                raise RuntimeError(f"SSE error chunk: {chunk['error']}")
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("tandem_telemetry"):
                telemetry = chunk["tandem_telemetry"]
            choices = chunk.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                ct = delta.get("content") or ""
                if rc or ct:
                    now = time.perf_counter()
                    if t_first_delta is None:
                        t_first_delta = now
                    if ct and t_first_content is None:
                        t_first_content = now
                    if rc:
                        reasoning_parts.append(rc)
                    if ct:
                        content_parts.append(ct)
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_ms = (t_first_delta - t0) * 1e3 if t_first_delta is not None else wall_s * 1e3
    content_ttft_ms = (t_first_content - t0) * 1e3 if t_first_content is not None else wall_s * 1e3
    comp_toks = int(usage.get("completion_tokens", 0)) if usage else 0
    decode_s = max(t_end - (t_first_delta or t0), 1e-6)
    tok_s = (comp_toks - 1) / decode_s if comp_toks > 1 else 0.0

    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "finish_reason": finish_reason,
        "ttft_ms": round(ttft_ms, 2),
        "content_ttft_ms": round(content_ttft_ms, 2),
        "wall_s": round(wall_s, 3),
        "decode_tok_s": round(tok_s, 2),
        "usage": usage,
        "tandem_telemetry": telemetry,
        "route_header": resp_headers.get("x-ingine-tandem-route", ""),
    }


def probe_embeddings(port: int, health: dict[str, Any], use_platos_key: bool) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/embeddings"
    payload: dict[str, Any] = {"model": health.get("model", "default"), "input": "Omni Plato's Key conditioning probe."}
    if use_platos_key:
        payload["platos_key"] = True
        if health.get("platos_key_tap_layer") is not None:
            payload["tap_layer"] = int(health["platos_key_tap_layer"])
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            dt_ms = (time.perf_counter() - t0) * 1e3
            data = json.loads(resp.read().decode("utf-8"))
            vec = data["data"][0]["embedding"]
            return {
                "supported": True,
                "status": resp.status,
                "dim": len(vec),
                "platos_key": use_platos_key,
                "tap_layer": payload.get("tap_layer"),
                "latency_ms": round(dt_ms, 2),
            }
    except urllib.error.HTTPError as e:
        return {"supported": False, "status": e.code, "error": e.read().decode("utf-8", errors="replace")[:200]}


def extract_python_block(text: str) -> str | None:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return None


_SANDBOX_MAX_STDOUT_BYTES = 65536
_SANDBOX_MAX_STDERR_BYTES = 16384

_BPF_LD_W_ABS = 0x20
_BPF_JMP_JEQ_K = 0x15
_BPF_JMP_JGE_K = 0x35
_BPF_RET_K = 0x06
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_EPERM = 0x00050000 | 1  # EPERM == 1 on Linux
_X32_SYSCALL_BIT = 0x40000000


def build_no_task_seccomp_insns(arch: str) -> list[tuple[int, int, int, int]]:
    """Build Linux seccomp-BPF instructions rejecting compat/x32 ABIs and task creation."""
    if arch in ("x86_64", "AMD64"):
        audit_arch = 0xC000003E  # AUDIT_ARCH_X86_64
        blocked = (56, 57, 58, 59, 322, 435)  # clone, fork, vfork, execve, execveat, clone3
        reject_x32 = True
    elif arch in ("aarch64", "arm64"):
        audit_arch = 0xC00000B7  # AUDIT_ARCH_AARCH64
        blocked = (220, 221, 281, 435)  # clone, execve, execveat, clone3
        reject_x32 = False
    else:
        raise RuntimeError(f"seccomp_unsupported_arch:{arch}")

    insns: list[tuple[int, int, int, int]] = [
        # Validate seccomp_data.arch (offset 4); kill on mismatch (blocks i386/compat).
        (_BPF_LD_W_ABS, 0, 0, 4),
        (_BPF_JMP_JEQ_K, 1, 0, audit_arch),
        (_BPF_RET_K, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        # Load seccomp_data.nr (offset 0).
        (_BPF_LD_W_ABS, 0, 0, 0),
    ]
    if reject_x32:
        # On x86_64, x32 syscalls share AUDIT_ARCH_X86_64 with bit 0x40000000 set (seccomp(2)).
        insns.append((_BPF_JMP_JGE_K, 0, 1, _X32_SYSCALL_BIT))
        insns.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_KILL_PROCESS))
    n = len(blocked)
    for i, nr in enumerate(blocked):
        jt = n - i
        insns.append((_BPF_JMP_JEQ_K, jt, 0, nr))
    insns.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_ALLOW))
    insns.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_EPERM))
    return insns


_SANDBOX_CHILD_RUNNER = r"""
import ctypes
import io
import json
import resource
import struct
import sys

def _install_seccomp_insns(insns):
    bpf_buf = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", c, jt, jf, k) for c, jt, jf, k in insns))
    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = SockFprog(len(insns), ctypes.addressof(bpf_buf))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    PR_SET_NO_NEW_PRIVS = 38
    PR_SET_SECCOMP = 22
    SECCOMP_MODE_FILTER = 2
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(fprog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP) failed")

def _main():
    payload = json.loads(sys.stdin.read())
    candidate_code = payload["candidate_code"]
    mode = payload["mode"]
    symbol = payload["symbol"]
    cases = payload["cases"]
    tuple_arg_index = payload.get("tuple_arg_index")
    seccomp_insns = payload["seccomp_insns"]

    # Apply strict kernel resource limits and seccomp task-creation ban before candidate code runs.
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    _install_seccomp_insns(seccomp_insns)

    ns = {"__name__": "__candidate__"}
    cap_out = io.StringIO()
    cap_err = io.StringIO()
    real_stdout, real_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = cap_out, cap_err
    try:
        exec(compile(candidate_code, "<candidate>", "exec"), ns, ns)
        if symbol not in ns:
            raise NameError(f"missing_symbol:{symbol}")
        target = ns[symbol]
        outputs = []
        if mode in ("call", "call_tuples"):
            for case in cases:
                args = list(case["args"])
                if mode == "call_tuples" and tuple_arg_index is not None:
                    args[tuple_arg_index] = [tuple(x) for x in args[tuple_arg_index]]
                outputs.append(target(*args))
        elif mode == "lru_ops":
            for case in cases:
                inst = target(case["capacity"])
                seq = []
                for op in case["ops"]:
                    name = op[0]
                    if name == "put":
                        seq.append(inst.put(op[1], op[2]))
                    elif name == "get":
                        seq.append(inst.get(op[1]))
                    else:
                        raise ValueError(f"unknown_op:{name}")
                outputs.append(seq)
        else:
            raise ValueError(f"unknown_mode:{mode}")
    except BaseException as exc:
        sys.stdout, sys.stderr = real_stdout, real_stderr
        sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        sys.stdout.flush()
        sys.exit(1)
    sys.stdout, sys.stderr = real_stdout, real_stderr
    sys.stdout.write(json.dumps({"ok": True, "outputs": outputs}) + "\n")
    sys.stdout.flush()

_main()
"""

_BWRAP_PROBE_CACHE: dict[str, tuple[bool, str]] = {}


def _resolve_sandbox_python() -> str | None:
    candidates = ["/usr/bin/python3", os.path.realpath(sys.executable)]
    for path in candidates:
        if not path:
            continue
        real = os.path.realpath(path)
        if real.startswith("/usr/") and os.path.isfile(real) and os.access(real, os.X_OK):
            return real
    return None


def _build_bwrap_command(bwrap_bin: str, python_real: str, child_code: str) -> list[str]:
    cmd: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--uid",
        "65534",
        "--gid",
        "65534",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PYTHONHASHSEED",
        "0",
        "--tmpfs",
        "/",
        "--ro-bind",
        python_real,
        "/usr/bin/python3",
    ]
    if os.path.isdir("/usr/lib"):
        cmd += ["--ro-bind", "/usr/lib", "/usr/lib"]
    if os.path.isdir("/usr/lib64"):
        cmd += ["--ro-bind", "/usr/lib64", "/usr/lib64"]
    for top_dir, usr_target in (("/lib", "usr/lib"), ("/lib64", "usr/lib64")):
        if os.path.islink(top_dir):
            cmd += ["--symlink", usr_target, top_dir]
        elif os.path.isdir(top_dir):
            cmd += ["--ro-bind", top_dir, top_dir]
    cmd += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--chdir",
        "/",
        "--remount-ro",
        "/",
        "--",
        "/usr/bin/python3",
        "-I",
        "-c",
        child_code,
    ]
    return cmd


def _probe_bwrap_sandbox(bwrap_bin: str, python_real: str) -> tuple[bool, str]:
    key = f"{bwrap_bin}|{python_real}"
    cached = _BWRAP_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    probe_cmd = _build_bwrap_command(bwrap_bin, python_real, "import os; print(os.getuid())")
    try:
        res = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=5.0)
    except Exception as exc:
        out = (False, f"bwrap_probe_error:{exc}")
        _BWRAP_PROBE_CACHE[key] = out
        return out
    if res.returncode != 0 or res.stdout.strip() != "65534":
        msg = (res.stderr or res.stdout or f"rc={res.returncode}").strip()[-200:]
        out = (False, f"bwrap_probe_failed:{msg}")
    else:
        out = (True, "")
    _BWRAP_PROBE_CACHE[key] = out
    return out


def _communicate_bounded(
    proc: subprocess.Popen[bytes],
    stdin_bytes: bytes,
    timeout_s: float,
    max_stdout: int,
    max_stderr: int,
) -> tuple[bytes, bytes, str | None]:
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        proc.stdin.write(stdin_bytes)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    os.set_blocking(proc.stdout.fileno(), False)
    os.set_blocking(proc.stderr.fileno(), False)
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
    sel.register(proc.stderr, selectors.EVENT_READ, "stderr")
    out_buf = bytearray()
    err_buf = bytearray()
    abort_reason: str | None = None
    deadline = time.monotonic() + timeout_s
    try:
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                abort_reason = "timeout"
                break
            events = sel.select(timeout=min(remaining, 0.2))
            for key, _ in events:
                tag = key.data
                fd = key.fileobj.fileno()
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                if tag == "stdout":
                    out_buf.extend(chunk)
                    if len(out_buf) > max_stdout:
                        abort_reason = "stdout_limit_exceeded"
                        break
                else:
                    err_buf.extend(chunk)
                    if len(err_buf) > max_stderr:
                        abort_reason = "stderr_limit_exceeded"
                        break
            if abort_reason is not None:
                break
        if abort_reason is not None:
            proc.kill()
            proc.wait(timeout=2.0)
        else:
            rem = max(0.1, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                abort_reason = "timeout"
                proc.kill()
                proc.wait(timeout=2.0)
    finally:
        sel.close()
        proc.stdout.close()
        proc.stderr.close()
    return bytes(out_buf[:max_stdout]), bytes(err_buf[:max_stderr]), abort_reason


def _strict_json_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_strict_json_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def run_isolated_python_tests(
    candidate_code: str,
    test_spec: dict[str, Any],
    timeout_s: float = 8.0,
    bwrap_bin: str | None = None,
) -> dict[str, Any]:
    resolved_bwrap = bwrap_bin if bwrap_bin is not None else shutil.which("bwrap")
    if not resolved_bwrap or not os.path.isfile(resolved_bwrap) or not os.access(resolved_bwrap, os.X_OK):
        return {"passed": False, "refused": True, "error": "os_isolation_unavailable:bwrap_not_found"}
    python_real = _resolve_sandbox_python()
    if not python_real:
        return {"passed": False, "refused": True, "error": "os_isolation_unavailable:no_usr_python"}
    ok_probe, probe_err = _probe_bwrap_sandbox(resolved_bwrap, python_real)
    if not ok_probe:
        return {"passed": False, "refused": True, "error": f"os_isolation_unavailable:{probe_err}"}

    # Strip expected outputs completely before handing inputs to the untrusted sandbox child.
    mode = test_spec["mode"]
    symbol = test_spec["symbol"]
    cases = test_spec["cases"]
    child_cases: list[dict[str, Any]] = []
    expected_outputs: list[Any] = []
    for case in cases:
        expected_outputs.append(case["expected"])
        if mode == "lru_ops":
            child_cases.append({"capacity": case["capacity"], "ops": case["ops"]})
        else:
            child_cases.append({"args": case["args"]})
    try:
        seccomp_insns = [list(x) for x in build_no_task_seccomp_insns(platform.machine())]
    except RuntimeError as exc:
        return {"passed": False, "refused": True, "error": f"os_isolation_unavailable:{exc}"}

    child_payload: dict[str, Any] = {
        "candidate_code": candidate_code,
        "mode": mode,
        "symbol": symbol,
        "cases": child_cases,
        "seccomp_insns": seccomp_insns,
    }
    if "tuple_arg_index" in test_spec:
        child_payload["tuple_arg_index"] = test_spec["tuple_arg_index"]

    cmd = _build_bwrap_command(resolved_bwrap, python_real, _SANDBOX_CHILD_RUNNER)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes, abort_reason = _communicate_bounded(
        proc,
        json.dumps(child_payload).encode("utf-8"),
        timeout_s=timeout_s,
        max_stdout=_SANDBOX_MAX_STDOUT_BYTES,
        max_stderr=_SANDBOX_MAX_STDERR_BYTES,
    )
    if abort_reason is not None:
        return {"passed": False, "error": abort_reason, "returncode": proc.returncode}

    stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    parsed: dict[str, Any] | None = None
    if stdout_text:
        try:
            obj = json.loads(stdout_text)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None

    if proc.returncode != 0 or parsed is None or parsed.get("ok") is not True:
        err = ""
        if parsed and parsed.get("error"):
            err = str(parsed["error"])
        elif stderr_text:
            err = stderr_text
        else:
            err = "invalid_child_output"
        return {"passed": False, "returncode": proc.returncode, "stderr": err[-300:]}

    actual_outputs = parsed.get("outputs")
    if not isinstance(actual_outputs, list) or len(actual_outputs) != len(expected_outputs):
        return {"passed": False, "returncode": proc.returncode, "stderr": "output_count_mismatch"}

    for idx, (got, exp) in enumerate(zip(actual_outputs, expected_outputs)):
        if not _strict_json_equal(got, exp):
            return {
                "passed": False,
                "returncode": proc.returncode,
                "stderr": f"case_{idx}_mismatch: got={got!r} expected={exp!r}"[-300:],
            }
    return {"passed": True, "returncode": 0}


def score_hard_problem(prob: dict[str, Any], content: str) -> dict[str, Any]:
    kind = prob["kind"]
    if kind == "exact_int":
        m = re.findall(r"FINAL_ANSWER:\s*(-?\d+)", content, flags=re.IGNORECASE)
        if not m:
            nums = re.findall(r"-?\d+", content)
            got = int(nums[-1]) if nums else None
        else:
            got = int(m[-1])
        passed = got == prob["expected_int"]
        return {"passed": passed, "got": got, "expected": prob["expected_int"]}
    if kind == "exact_str":
        m = re.findall(r"FINAL_ANSWER:\s*([A-Za-z]+)", content, flags=re.IGNORECASE)
        got = m[-1].strip().lower() if m else content.strip().lower()[-40:]
        passed = prob["expected_str"] in got
        return {"passed": passed, "got": got, "expected": prob["expected_str"]}
    if kind == "python_code":
        code = extract_python_block(content)
        if not code:
            return {"passed": False, "error": "no_python_code_block"}
        if prob["id"] == "hard_code_expr_eval":
            if re.search(r"\b(eval|exec|ast)\b", code):
                return {"passed": False, "error": "forbidden_eval_exec_ast"}
        return run_isolated_python_tests(code, prob["test_spec"])
    return {"passed": False, "error": f"unknown_kind:{kind}"}


def score_fast_prompt(item: dict[str, Any], content: str) -> bool:
    low = content.lower()
    return any(sub in low for sub in item["expected_substrings"])


def run_arm(
    arm_name: str,
    cmd: list[str],
    port: int,
    has_platos_key: bool,
    run_seam_probes: bool,
    hard_max_tokens: int,
    hard_reasoning_effort: str,
    log_dir: Path,
    load_timeout_s: float = 600.0,
    request_timeout_s: float = 600.0,
) -> dict[str, Any]:
    log_path = log_dir / f"{arm_name}.server.log"
    print(f"\n=== Starting Arm {arm_name} on port {port} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True)
        try:
            t_load0 = time.perf_counter()
            health = wait_for_health(port, proc, timeout_s=load_timeout_s)
            load_s = round(time.perf_counter() - t_load0, 2)
            vram_idle = query_gpu_vram_mib(os.environ.get("CUDA_VISIBLE_DEVICES"))
            print(f"  [{arm_name}] ready in {load_s}s | VRAM={vram_idle}", flush=True)

            # Warmup 1 tiny request so CUDA lazy init does not skew first timed prompt.
            _ = post_chat_sse(
                port,
                {
                    "model": health.get("model", "default"),
                    "messages": [{"role": "user", "content": "Reply OK."}],
                    "enable_thinking": False,
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "top_k": 1,
                    "seed": 42,
                    "max_tokens": 8,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                timeout_s=request_timeout_s,
            )

            fast_results = []
            for item in FAST_PROMPTS:
                r = post_chat_sse(
                    port,
                    {
                        "model": health.get("model", "default"),
                        "messages": [{"role": "user", "content": item["prompt"]}],
                        "enable_thinking": False,
                        "reasoning_effort": "none",
                        "temperature": 0.0,
                        "top_k": 1,
                        "seed": 42,
                        "max_tokens": 64,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    timeout_s=request_timeout_s,
                )
                r["id"] = item["id"]
                r["passed"] = score_fast_prompt(item, r["content"])
                fast_results.append(r)
                print(
                    f"  [{arm_name}] {item['id']}: pass={r['passed']} ttft={r['ttft_ms']}ms wall={r['wall_s']}s "
                    f"tok/s={r['decode_tok_s']} route={r['route_header']}",
                    flush=True,
                )

            hard_results = []
            for prob in HARD_PROBLEMS:
                r = post_chat_sse(
                    port,
                    {
                        "model": health.get("model", "default"),
                        "messages": [{"role": "user", "content": prob["prompt"]}],
                        "enable_thinking": True,
                        "reasoning_effort": hard_reasoning_effort,
                        "temperature": 0.0,
                        "top_k": 1,
                        "seed": 42,
                        "max_tokens": hard_max_tokens,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    timeout_s=request_timeout_s,
                )
                sc = score_hard_problem(prob, r["content"])
                r["id"] = prob["id"]
                r["score"] = sc
                r["passed"] = bool(sc["passed"])
                hard_results.append(r)
                print(
                    f"  [{arm_name}] {prob['id']}: pass={r['passed']} ttft={r['ttft_ms']}ms wall={r['wall_s']}s "
                    f"tok/s={r['decode_tok_s']} route={r['route_header']} tel={r['tandem_telemetry']}",
                    flush=True,
                )

            seam_results = []
            if run_seam_probes:
                for sp in SEAM_PROMPTS:
                    r = post_chat_sse(
                        port,
                        {
                            "model": health.get("model", "default"),
                            "messages": [{"role": "user", "content": sp["prompt"]}],
                            "enable_thinking": False,
                            "tandem_policy": "prefix-handoff",
                            "temperature": 0.0,
                            "top_k": 1,
                            "seed": 42,
                            "max_tokens": 160,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                        },
                        timeout_s=request_timeout_s,
                    )
                    r["id"] = sp["id"]
                    seam_results.append(r)
                    print(
                        f"  [{arm_name}] {sp['id']}: ttft={r['ttft_ms']}ms wall={r['wall_s']}s "
                        f"tel={r['tandem_telemetry']}",
                        flush=True,
                    )

            omni_embed_probe = probe_embeddings(port, health, use_platos_key=False)
            omni_probe = probe_embeddings(port, health, use_platos_key=has_platos_key) if has_platos_key else omni_embed_probe
            vram_peak = query_gpu_vram_mib(os.environ.get("CUDA_VISIBLE_DEVICES"))

            fast_ttfts = [x["ttft_ms"] for x in fast_results]
            hard_ttfts = [x["ttft_ms"] for x in hard_results]
            hard_tok_s = [x["decode_tok_s"] for x in hard_results if x["decode_tok_s"] > 0]
            summary = {
                "load_s": load_s,
                "fast_pass": sum(1 for x in fast_results if x["passed"]),
                "fast_total": len(fast_results),
                "fast_ttft_p50_ms": round(statistics.median(fast_ttfts), 2),
                "hard_pass": sum(1 for x in hard_results if x["passed"]),
                "hard_total": len(hard_results),
                "hard_ttft_p50_ms": round(statistics.median(hard_ttfts), 2),
                "hard_decode_tok_s_p50": round(statistics.median(hard_tok_s), 2) if hard_tok_s else 0.0,
                "omni_supported": bool(omni_probe.get("supported", False)),
                "omni_embed_supported": bool(omni_embed_probe.get("supported", False)),
                "vram_idle": vram_idle,
                "vram_peak": vram_peak,
            }
            return {
                "arm": arm_name,
                "health": health,
                "summary": summary,
                "omni_embed_probe": omni_embed_probe,
                "omni_probe": omni_probe,
                "fast_results": fast_results,
                "hard_results": hard_results,
                "seam_results": seam_results,
                "server_log": str(log_path),
            }
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            time.sleep(2.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="3-arm 2x V100 Dual-Model Tandem Array benchmark (#1012)")
    ap.add_argument("--serve-bin", required=True)
    ap.add_argument("--fast-model-dir", required=True)
    ap.add_argument("--deep-model-dir", required=True)
    ap.add_argument("--platos-key", default="")
    ap.add_argument("--fast-dense-fp8", action="store_true", help="Pass --dense-fp8 for FP8-dense Inkling packs")
    ap.add_argument("--devices", default="0,1")
    ap.add_argument("--deep-devices", default="", help="Override --deep-devices for Arm C (defaults to --devices)")
    ap.add_argument("--deep-solo-devices", default="", help="Override --devices for Arm B solo (defaults to --devices)")
    ap.add_argument("--deep-solo-split-layer", type=int, default=0)
    ap.add_argument("--tandem-split-layer", type=int, default=18)
    ap.add_argument("--deep-arm-name", default="B_qwen4exp_pp2_solo")
    ap.add_argument("--deep-tokenizer", default="")
    ap.add_argument("--deep-pins-json", default="")
    ap.add_argument("--deep-pin-key", default="primary")
    ap.add_argument("--deep-allow-unverified", action="store_true")
    ap.add_argument("--deep-host-ram-gb", type=float, default=0.0)
    ap.add_argument("--deep-vram-gb", type=float, default=0.0)
    ap.add_argument("--deep-kv-reserve-gb", type=float, default=0.0)
    ap.add_argument("--deep-lru-min-slots", type=int, default=0)
    ap.add_argument("--deep-prefill-chunk", type=int, default=0)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--hard-max-tokens", type=int, default=2048)
    ap.add_argument("--hard-reasoning-effort", default="low", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--load-timeout-s", type=float, default=600.0)
    ap.add_argument("--request-timeout-s", type=float, default=600.0)
    ap.add_argument("--port-base", type=int, default=18100)
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    has_pk = bool(args.platos_key)
    pk_flags = ["--platos-key", args.platos_key] if has_pk else []
    fast_extra = ["--dense-fp8"] if args.fast_dense_fp8 else []
    deep_devices_c = args.deep_devices or args.devices
    deep_devices_b = args.deep_solo_devices or args.devices
    deep_extra: list[str] = []
    if args.deep_tokenizer:
        deep_extra += ["--deep-tokenizer", args.deep_tokenizer]
    if args.deep_pins_json:
        deep_extra += ["--deep-pins-json", args.deep_pins_json, "--deep-pin-key", args.deep_pin_key]
    if args.deep_allow_unverified:
        deep_extra += ["--deep-allow-unverified"]
    if args.deep_host_ram_gb > 0:
        deep_extra += ["--deep-host-ram-gb", str(args.deep_host_ram_gb)]
    if args.deep_vram_gb > 0:
        deep_extra += ["--deep-vram-gb", str(args.deep_vram_gb)]
    if args.deep_kv_reserve_gb > 0:
        deep_extra += ["--deep-kv-reserve-gb", str(args.deep_kv_reserve_gb)]
    if args.deep_lru_min_slots > 0:
        deep_extra += ["--deep-lru-min-slots", str(args.deep_lru_min_slots)]
    if args.deep_prefill_chunk > 0:
        deep_extra += ["--deep-prefill-chunk", str(args.deep_prefill_chunk)]

    report: dict[str, Any] = {
        "benchmark": "tandem_array_1012_3arm",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "devices_arg": args.devices,
        "deep_devices_arm_c": deep_devices_c,
        "deep_solo_devices_arm_b": deep_devices_b,
        "max_ctx": args.max_ctx,
        "hard_max_tokens": args.hard_max_tokens,
        "hard_reasoning_effort": args.hard_reasoning_effort,
        "tandem_split_layer": args.tandem_split_layer,
        "arms": {},
    }

    if "A" in arms:
        cmd_a = [
            args.serve_bin,
            "--engine",
            "--model-dir",
            args.fast_model_dir,
            "--max-ctx",
            str(args.max_ctx),
            "--no-vision",
            "--port",
            str(args.port_base),
            *fast_extra,
            *pk_flags,
        ]
        report["arms"]["A_inkling_solo"] = run_arm(
            "A_inkling_solo",
            cmd_a,
            args.port_base,
            has_pk,
            False,
            args.hard_max_tokens,
            args.hard_reasoning_effort,
            out_path.parent,
            load_timeout_s=args.load_timeout_s,
            request_timeout_s=args.request_timeout_s,
        )

    if "B" in arms:
        cmd_b = [
            args.serve_bin,
            "--engine",
            "--model-dir",
            args.deep_model_dir,
            "--max-ctx",
            str(args.max_ctx),
            "--devices",
            deep_devices_b,
            "--split-layer",
            str(args.deep_solo_split_layer),
            "--port",
            str(args.port_base + 1),
            *deep_extra,
        ]
        report["arms"][args.deep_arm_name] = run_arm(
            args.deep_arm_name,
            cmd_b,
            args.port_base + 1,
            has_pk,
            False,
            args.hard_max_tokens,
            args.hard_reasoning_effort,
            out_path.parent,
            load_timeout_s=args.load_timeout_s,
            request_timeout_s=args.request_timeout_s,
        )

    if "C" in arms:
        cmd_c = [
            args.serve_bin,
            "--engine",
            "--mode",
            "tandem-array",
            "--model-dir",
            args.fast_model_dir,
            "--deep-model-dir",
            args.deep_model_dir,
            "--max-ctx",
            str(args.max_ctx),
            "--deep-max-ctx",
            str(args.max_ctx),
            "--deep-devices",
            deep_devices_c,
            "--deep-split-layer",
            str(args.tandem_split_layer),
            "--tandem-policy",
            "auto",
            "--no-vision",
            "--port",
            str(args.port_base + 2),
            *fast_extra,
            *pk_flags,
            *deep_extra,
        ]
        report["arms"]["C_tandem_array"] = run_arm(
            "C_tandem_array",
            cmd_c,
            args.port_base + 2,
            has_pk,
            True,
            args.hard_max_tokens,
            args.hard_reasoning_effort,
            out_path.parent,
            load_timeout_s=args.load_timeout_s,
            request_timeout_s=args.request_timeout_s,
        )

    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote benchmark report to {out_path}", flush=True)
    for k, v in report["arms"].items():
        print(f"SUMMARY {k}: {json.dumps(v['summary'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
