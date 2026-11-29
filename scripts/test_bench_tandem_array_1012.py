#!/usr/bin/env python3
"""Unit tests for isolated Python code scoring in bench_tandem_array_1012.py."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_tandem_array_1012 as bench


class TestIsolatedScorer(unittest.TestCase):
    def test_valid_solution_passes(self) -> None:
        prob = {
            "id": "hard_code_intervals",
            "kind": "python_code",
            "test_code": "assert add(2, 3) == 5",
        }
        res = bench.score_hard_problem(prob, "```python\ndef add(a, b):\n    return a + b\n```")
        self.assertTrue(res["passed"], res)

    def test_stdout_ok_spoof_cannot_pass(self) -> None:
        prob = {
            "id": "hard_code_intervals",
            "kind": "python_code",
            "test_code": "assert add(2, 3) == 5",
        }
        res = bench.score_hard_problem(prob, "```python\nprint('OK')\ndef add(a, b):\n    return 0\n```")
        self.assertFalse(res["passed"], res)

    def test_filesystem_write_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "escape.txt"
            prob = {
                "id": "hard_code_intervals",
                "kind": "python_code",
                "test_code": "assert True",
            }
            code = f"```python\nopen({str(target)!r}, 'w').write('pwn')\n```"
            res = bench.score_hard_problem(prob, code)
            self.assertFalse(res["passed"], res)
            self.assertFalse(target.exists())

    def test_network_and_env_blocked(self) -> None:
        os.environ["TANDEM1012_SECRET_CANARY"] = "topsecret"
        try:
            prob = {"id": "hard_code_intervals", "kind": "python_code", "test_code": "assert True"}
            r_net = bench.score_hard_problem(prob, "```python\nimport socket\nsocket.socket()\n```")
            self.assertFalse(r_net["passed"], r_net)
            r_env = bench.score_hard_problem(prob, "```python\nimport os\nassert 'TANDEM1012_SECRET_CANARY' not in os.environ\n```")
            self.assertFalse(r_env["passed"], r_env)
        finally:
            os.environ.pop("TANDEM1012_SECRET_CANARY", None)

    def test_all_four_hard_code_problems_work_with_allowed_stdlib(self) -> None:
        sols = {
            "hard_code_intervals": """```python
def merge_and_count_gaps(intervals):
    if not intervals:
        return ([], 0)
    ivs = sorted(intervals)
    merged = [list(ivs[0])]
    for l, r in ivs[1:]:
        if l <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], r)
        else:
            merged.append([l, r])
    out = [(a, b) for a, b in merged]
    gaps = sum(out[i][0] - out[i - 1][1] - 1 for i in range(1, len(out)))
    return (out, gaps)
```""",
            "hard_code_lru": """```python
from collections import OrderedDict
class LRUCache:
    def __init__(self, capacity):
        self.cap = capacity
        self.od = OrderedDict()
    def get(self, key):
        if key not in self.od:
            return -1
        self.od.move_to_end(key)
        return self.od[key]
    def put(self, key, value):
        if self.cap <= 0:
            return
        if key in self.od:
            self.od.move_to_end(key)
        self.od[key] = value
        if len(self.od) > self.cap:
            self.od.popitem(last=False)
```""",
            "hard_code_dijkstra_k": """```python
import heapq
from collections import defaultdict
def cheapest_path_with_one_free_edge(n, edges, src, dst):
    g = defaultdict(list)
    for u, v, w in edges:
        g[u].append((v, w))
    pq = [(0, src, 0)]
    best = {}
    while pq:
        d, u, used = heapq.heappop(pq)
        if u == dst:
            return d
        if (u, used) in best and best[(u, used)] <= d:
            continue
        best[(u, used)] = d
        for v, w in g[u]:
            heapq.heappush(pq, (d + w, v, used))
            if used == 0:
                heapq.heappush(pq, (d, v, 1))
    return -1
```""",
            "hard_code_expr_eval": """```python
def eval_arith(s):
    s = s.replace(' ', '')
    i = 0
    def parse_expr():
        nonlocal i
        v = parse_term()
        while i < len(s) and s[i] in '+-':
            op = s[i]; i += 1
            r = parse_term()
            v = v + r if op == '+' else v - r
        return v
    def parse_term():
        nonlocal i
        v = parse_factor()
        while i < len(s) and s[i] in '*/':
            op = s[i]; i += 1
            r = parse_factor()
            v = v * r if op == '*' else int(v / r)
        return v
    def parse_factor():
        nonlocal i
        sign = 1
        while i < len(s) and s[i] == '-':
            sign = -sign
            i += 1
        if s[i] == '(':
            i += 1
            v = parse_expr()
            i += 1
            return sign * v
        num = 0
        while i < len(s) and s[i].isdigit():
            num = num * 10 + int(s[i]); i += 1
        return sign * num
    return parse_expr()
```""",
        }
        for prob in bench.HARD_PROBLEMS:
            if prob["kind"] == "python_code":
                res = bench.score_hard_problem(prob, sols[prob["id"]])
                self.assertTrue(res["passed"], f"{prob['id']}: {res}")


if __name__ == "__main__":
    unittest.main()
