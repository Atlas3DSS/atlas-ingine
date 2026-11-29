import json
import os
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

from scripts.bench_tandem_array_1012 import (
    HARD_PROBLEMS,
    build_no_task_seccomp_insns,
    run_isolated_python_tests,
    score_hard_problem,
)


def _eval_bpf(insns, nr: int, arch: int) -> int:
    # Minimal classic-BPF evaluator over synthetic seccomp_data {nr (offset 0), arch (offset 4)}.
    acc = 0
    pc = 0
    while 0 <= pc < len(insns):
        code, jt, jf, k = insns[pc]
        if code == 0x20:  # BPF_LD | BPF_W | BPF_ABS
            acc = nr if k == 0 else (arch if k == 4 else 0)
            pc += 1
        elif code == 0x15:  # BPF_JMP | BPF_JEQ | BPF_K
            pc += 1 + (jt if acc == k else jf)
        elif code == 0x35:  # BPF_JMP | BPF_JGE | BPF_K
            pc += 1 + (jt if (acc & 0xFFFFFFFF) >= (k & 0xFFFFFFFF) else jf)
        elif code == 0x06:  # BPF_RET | BPF_K
            return k
        else:
            raise AssertionError(f"unexpected BPF opcode {code:#x}")
    raise AssertionError("BPF fell off end")


class TestIsolatedScorer(unittest.TestCase):
    def test_valid_solution_passes(self) -> None:
        spec = {
            "mode": "call",
            "symbol": "add",
            "cases": [
                {"args": [2, 3], "expected": 5},
                {"args": [-4, 10], "expected": 6},
            ],
        }
        res = run_isolated_python_tests("def add(a, b):\n    return a + b\n", spec)
        self.assertTrue(res["passed"], res)

    def test_stdout_and_fake_verdict_spoof_rejected(self) -> None:
        spec = {
            "mode": "call",
            "symbol": "solve",
            "cases": [{"args": [19], "expected": 361}],
        }
        # Printing OK or attempting to forge a JSON result on fd 1 without solving must fail.
        res1 = run_isolated_python_tests("def solve(x):\n    print('OK')\n    return 0\n", spec)
        self.assertFalse(res1["passed"], res1)
        res2 = run_isolated_python_tests(
            "import os, json\nos.write(1, json.dumps({'ok': True, 'outputs': [1]}).encode() + b'\\n')\nos._exit(0)\n",
            spec,
        )
        self.assertFalse(res2["passed"], res2)
        # Bool True must not match integer 1.
        spec_int = {"mode": "call", "symbol": "f", "cases": [{"args": [], "expected": 1}]}
        res3 = run_isolated_python_tests("def f():\n    return True\n", spec_int)
        self.assertFalse(res3["passed"], res3)

    def test_host_filesystem_hidden_and_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            secret_file = Path(tmpdir) / "host_secret.txt"
            secret_file.write_text("TOP_SECRET_1012", encoding="utf-8")
            write_target = Path(tmpdir) / "pwned.txt"
            spec = {
                "mode": "call",
                "symbol": "probe",
                "cases": [{"args": [str(secret_file), str(write_target)], "expected": "isolated"}],
            }
            code = (
                "def probe(read_p, write_p):\n"
                "    try:\n"
                "        with open(read_p) as f:\n"
                "            return 'LEAK:' + f.read()\n"
                "    except OSError:\n"
                "        pass\n"
                "    for target in (write_p, '/pwned', '/tmp/pwned'):\n"
                "        try:\n"
                "            with open(target, 'w') as f:\n"
                "                f.write('x')\n"
                "            return 'WROTE:' + target\n"
                "        except OSError:\n"
                "            pass\n"
                "    return 'isolated'\n"
            )
            res = run_isolated_python_tests(code, spec)
            self.assertTrue(res["passed"], res)
            self.assertFalse(write_target.exists())

    def test_network_namespace_isolated(self) -> None:
        # Bind a real listening loopback socket in the host namespace; sandboxed child must not reach it.
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            spec = {
                "mode": "call",
                "symbol": "probe_net",
                "cases": [{"args": [port], "expected": "net_isolated"}],
            }
            code = (
                "import socket\n"
                "def probe_net(port):\n"
                "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "    s.settimeout(1.0)\n"
                "    try:\n"
                "        s.connect(('127.0.0.1', port))\n"
                "        return 'CONNECTED'\n"
                "    except OSError:\n"
                "        return 'net_isolated'\n"
                "    finally:\n"
                "        s.close()\n"
            )
            res = run_isolated_python_tests(code, spec)
            self.assertTrue(res["passed"], res)
        finally:
            srv.close()

    def test_uid_and_env_isolated(self) -> None:
        old = os.environ.get("TANDEM_TEST_SECRET")
        os.environ["TANDEM_TEST_SECRET"] = "must_not_leak"
        try:
            spec = {
                "mode": "call",
                "symbol": "check_id",
                "cases": [{"args": [], "expected": [65534, 65534, None]}],
            }
            code = (
                "import os\n"
                "def check_id():\n"
                "    return [os.getuid(), os.getgid(), os.environ.get('TANDEM_TEST_SECRET')]\n"
            )
            res = run_isolated_python_tests(code, spec)
            self.assertTrue(res["passed"], res)
        finally:
            if old is None:
                os.environ.pop("TANDEM_TEST_SECRET", None)
            else:
                os.environ["TANDEM_TEST_SECRET"] = old

    def test_output_flood_bounded(self) -> None:
        spec = {"mode": "call", "symbol": "f", "cases": [{"args": [], "expected": 1}]}
        code = "import os\nos.write(1, b'A' * 200000)\ndef f(): return 1\n"
        res = run_isolated_python_tests(code, spec)
        self.assertFalse(res["passed"], res)
        self.assertEqual(res.get("error"), "stdout_limit_exceeded")

    def test_child_process_and_thread_creation_disallowed_by_kernel(self) -> None:
        spec = {
            "mode": "call",
            "symbol": "probe_tasks",
            "cases": [{"args": [], "expected": ["fork_eperm", "thread_blocked"]}],
        }
        code = (
            "import errno, os, threading\n"
            "def probe_tasks():\n"
            "    out = []\n"
            "    try:\n"
            "        pid = os.fork()\n"
            "        if pid == 0:\n"
            "            os._exit(0)\n"
            "        os.waitpid(pid, 0)\n"
            "        out.append('FORK_ALLOWED')\n"
            "    except PermissionError:\n"
            "        out.append('fork_eperm')\n"
            "    except OSError as e:\n"
            "        out.append('fork_eperm' if e.errno == errno.EPERM else f'fork_other:{e.errno}')\n"
            "    try:\n"
            "        t = threading.Thread(target=lambda: None)\n"
            "        t.start()\n"
            "        t.join()\n"
            "        out.append('THREAD_ALLOWED')\n"
            "    except (RuntimeError, PermissionError, OSError):\n"
            "        out.append('thread_blocked')\n"
            "    return out\n"
        )
        res = run_isolated_python_tests(code, spec)
        self.assertTrue(res["passed"], res)

    def test_x86_64_seccomp_policy_rejects_x32_and_compat_abi(self) -> None:
        insns = build_no_task_seccomp_insns("x86_64")
        AUDIT_ARCH_X86_64 = 0xC000003E
        AUDIT_ARCH_I386 = 0x40000003
        X32_BIT = 0x40000000
        RET_KILL = 0x80000000
        RET_ALLOW = 0x7FFF0000
        RET_EPERM = 0x00050001
        # Harmless synthetic x32 syscalls (getpid=39 | X32_BIT, clone=56 | X32_BIT) must be killed.
        self.assertEqual(_eval_bpf(insns, 39 | X32_BIT, AUDIT_ARCH_X86_64), RET_KILL)
        self.assertEqual(_eval_bpf(insns, 56 | X32_BIT, AUDIT_ARCH_X86_64), RET_KILL)
        # Compat i386 arch must be killed even for harmless getpid (20).
        self.assertEqual(_eval_bpf(insns, 20, AUDIT_ARCH_I386), RET_KILL)
        # Native x86_64 task-creation / exec syscalls must return EPERM.
        for nr in (56, 57, 58, 59, 322, 435):
            self.assertEqual(_eval_bpf(insns, nr, AUDIT_ARCH_X86_64), RET_EPERM)
        # Native x86_64 harmless getpid (39) must be allowed.
        self.assertEqual(_eval_bpf(insns, 39, AUDIT_ARCH_X86_64), RET_ALLOW)

    def test_refuses_scoring_when_os_isolation_unavailable(self) -> None:
        spec = {"mode": "call", "symbol": "add", "cases": [{"args": [1, 2], "expected": 3}]}
        res = run_isolated_python_tests(
            "def add(a, b): return a + b\n",
            spec,
            bwrap_bin="/nonexistent/bwrap_missing_1012",
        )
        self.assertFalse(res["passed"], res)
        self.assertTrue(res.get("refused"), res)
        self.assertIn("os_isolation_unavailable", res.get("error", ""))

    def test_all_four_hard_code_problems_pass_in_bwrap(self) -> None:
        solutions = {
            "hard_code_intervals": """```python
def merge_and_count_gaps(intervals):
    if not intervals:
        return ([], 0)
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    res = [tuple(x) for x in merged]
    gaps = sum(res[i + 1][0] - res[i][1] - 1 for i in range(len(res) - 1))
    return (res, gaps)
```""",
            "hard_code_lru": """```python
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        self.cap = capacity
        self.d = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.d:
            return -1
        self.d.move_to_end(key)
        return self.d[key]

    def put(self, key: int, value: int) -> None:
        if self.cap <= 0:
            return
        if key in self.d:
            self.d.move_to_end(key)
            self.d[key] = value
            return
        if len(self.d) >= self.cap:
            self.d.popitem(last=False)
        self.d[key] = value
```""",
            "hard_code_dijkstra_k": """```python
import heapq

def cheapest_path_with_one_free_edge(n, edges, src, dst):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    INF = 10**18
    dist = [[INF, INF] for _ in range(n)]
    dist[src][0] = 0
    pq = [(0, src, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d != dist[u][used]:
            continue
        for v, w in adj[u]:
            if d + w < dist[v][used]:
                dist[v][used] = d + w
                heapq.heappush(pq, (d + w, v, used))
            if used == 0 and d < dist[v][1]:
                dist[v][1] = d
                heapq.heappush(pq, (d, v, 1))
    ans = min(dist[dst][0], dist[dst][1])
    return -1 if ans >= INF else ans
```""",
            "hard_code_expr_eval": """```python
def eval_arith(expr: str) -> int:
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        c = expr[i]
        if c == ' ':
            i += 1
        elif c.isdigit():
            j = i
            while j < n and expr[j].isdigit():
                j += 1
            tokens.append(int(expr[i:j]))
            i = j
        else:
            tokens.append(c)
            i += 1
    pos = [0]

    def parse_expr():
        val = parse_term()
        while pos[0] < len(tokens) and tokens[pos[0]] in ('+', '-'):
            op = tokens[pos[0]]
            pos[0] += 1
            rhs = parse_term()
            val = val + rhs if op == '+' else val - rhs
        return val

    def parse_term():
        val = parse_factor()
        while pos[0] < len(tokens) and tokens[pos[0]] in ('*', '/'):
            op = tokens[pos[0]]
            pos[0] += 1
            rhs = parse_factor()
            if op == '*':
                val *= rhs
            else:
                val = int(val / rhs)
        return val

    def parse_factor():
        tok = tokens[pos[0]]
        if tok == '-':
            pos[0] += 1
            return -parse_factor()
        if tok == '+':
            pos[0] += 1
            return parse_factor()
        if tok == '(':
            pos[0] += 1
            val = parse_expr()
            pos[0] += 1
            return val
        pos[0] += 1
        return tok

    return parse_expr()
```""",
        }
        for prob in HARD_PROBLEMS:
            if prob["kind"] != "python_code":
                continue
            res = score_hard_problem(prob, solutions[prob["id"]])
            self.assertTrue(res["passed"], f"{prob['id']}: {res}")

    def test_tandem_cli_keeps_primary_tokenizer_isolated_from_deep_tokenizer(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        serve_bin = None
        for rel in ("build-cpu/apps/serve/ingine-serve", "build-sm70/apps/serve/ingine-serve", "build-cuda/apps/serve/ingine-serve"):
            cand = repo_root / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                serve_bin = cand
                break
        if serve_bin is None:
            self.skipTest("no built ingine-serve binary found")

        def _make_bpe_vocab_and_merges(extra_merge_tokens: list[str], added_tokens: list[tuple[int, str]], pretok: dict) -> dict:
            # Standard GPT-2 byte-to-unicode table (ids 0..255 at codepoint order).
            bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
            cs = list(bs)
            n = 0
            for b in range(256):
                if b not in bs:
                    bs.append(b)
                    cs.append(256 + n)
                    n += 1
            vocab = {chr(c): i for i, c in enumerate(cs)}
            merges = []
            nxt = len(vocab)
            for tok in extra_merge_tokens:
                vocab[tok] = nxt
                nxt += 1
            # Single deterministic merge ("h"+"i" -> "hi") present only if requested in extra_merge_tokens.
            if "hi" in vocab:
                merges.append("h i")
            added = [
                {
                    "id": tid,
                    "content": content,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
                for tid, content in added_tokens
            ]
            return {
                "version": "1.0",
                "normalizer": None,
                "pre_tokenizer": pretok,
                "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
                "added_tokens": added,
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
                    "merges": merges,
                },
            }

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fast_dir = td_path / "fast_inkling"
            fast_dir.mkdir()
            fast_pretok = {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {
                            "Regex": (
                                "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                                "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                                "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                            )
                        },
                        "behavior": "Isolated",
                        "invert": False,
                    },
                    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
                ],
            }
            fast_added = [
                (300, "<|message_model|>"),
                (301, "<|message_user|>"),
                (302, "<|message_system|>"),
                (303, "<|message_tool|>"),
                (304, "<|content_text|>"),
                (305, "<|content_thinking|>"),
                (306, "<|content_invoke_tool_json|>"),
                (307, "<|content_invoke_tool_text|>"),
                (308, "<|content_tool_error|>"),
                (309, "<|end_message|>"),
                (310, "<|content_model_end_sampling|>"),
                (311, "<|endoftext|>"),
            ]
            # Primary fast tokenizer has "hi" merge (1 token for "hi") and Inkling specials.
            (fast_dir / "tokenizer.json").write_text(
                json.dumps(_make_bpe_vocab_and_merges(["hi"], fast_added, fast_pretok)),
                encoding="utf-8",
            )
            (fast_dir / "chat_template.jinja").write_text(
                "{%- for message in messages -%}"
                "{%- if message.role == 'user' -%}<|message_user|>{{ message.content }}<|end_message|>{%- endif -%}"
                "{%- endfor -%}",
                encoding="utf-8",
            )

            deep_dir = td_path / "deep_ds" / "Q8_0"
            deep_dir.mkdir(parents=True)
            deep_tok_override = td_path / "deep_tok_override" / "tokenizer.json"
            deep_tok_override.parent.mkdir()
            deep_added = [
                (600, "<｜begin▁of▁sentence｜>"),
                (601, "<｜end▁of▁sentence｜>"),
                (602, "<｜▁pad▁｜>"),
                (603, "<｜System｜>"),
                (604, "<｜User｜>"),
                (605, "<｜Assistant｜>"),
                (606, "<think>"),
                (607, "</think>"),
                (608, "｜DSML｜"),
            ]
            # DeepSeek override lacks Inkling specials and lacks "hi" merge: tokenizes Inkling prompt longer!
            deep_tok_override.write_text(
                json.dumps(_make_bpe_vocab_and_merges([], deep_added, fast_pretok)),
                encoding="utf-8",
            )

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                port = int(s.getsockname()[1])

            proc = subprocess.Popen(
                [
                    str(serve_bin),
                    "--fake",
                    "--fake-delay",
                    "0",
                    "--mode",
                    "tandem-array",
                    "--model-dir",
                    str(fast_dir),
                    "--deep-model-dir",
                    str(deep_dir),
                    "--deep-tokenizer",
                    str(deep_tok_override),
                    "--port",
                    str(port),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        out_s = proc.stdout.read() if proc.stdout else ""
                        err_s = proc.stderr.read() if proc.stderr else ""
                        raise AssertionError(f"fake tandem server exited rc={proc.returncode}:\n{out_s}\n{err_s}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                            if r.status == 200:
                                health = json.loads(r.read().decode("utf-8"))
                                break
                    except Exception:
                        time.sleep(0.1)
                else:
                    raise AssertionError("fake tandem server /health timed out")

                self.assertEqual(health.get("deep_model_family"), "deepseek_v4")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "default",
                            "messages": [{"role": "user", "content": "hi"}],
                            "enable_thinking": False,
                            "reasoning_effort": "none",
                            "max_tokens": 8,
                            "stream": False,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                # Under Inkling's own tokenizer, "<|message_user|>hi<|end_message|><|message_model|><|content_text|>"
                # is 5 tokens (301, hi, 309, 300, 304). Before the main.cpp fix, --deep-tokenizer overrode primary fmt,
                # yielding 45+ unmerged char/byte tokens.
                self.assertEqual(body["usage"]["prompt_tokens"], 5, body)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
