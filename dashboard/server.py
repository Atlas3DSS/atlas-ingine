#!/usr/bin/env python3
"""dashboard/server.py - the IK2 monitor's server.

Maya's Monitor page (serve/web/monitor.js) is unchanged; this process gives it the same JSON shape Maya's
/metrics does, built from what the IK2 stack actually exposes:

  * GET  http://127.0.0.1:8090/health   the live slots (running, active, waiting)
  * journalctl -u ik2-serve.service     one line per finished request (prompt/cached/ttft/decode)
  * nvidia-smi                          GPUs 2 and 3: load, VRAM, power, temperature, PCIe
  * /proc/stat, /proc/meminfo, /proc/diskstats

No engine changes. The page is served from this process on 0.0.0.0:8080, so the same URL answers on loopback
and on the tailnet.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = os.environ.get("IK2_URL", "http://127.0.0.1:8090").rstrip("/")
UNIT = os.environ.get("IK2_UNIT", "ik2-serve.service")
# portability: all of these are opt-in; the defaults are host-neutral.
GPU_FILTER = {int(x) for x in os.environ.get("IK2_GPUS", "").replace(" ", "").split(",") if x.strip()} or None
HOST = os.environ.get("IK2_DASH_HOST", "127.0.0.1")
PORT = int(os.environ.get("IK2_DASH_PORT", "8080"))
MAX_CONTEXT_ENV = int(os.environ.get("IK2_MAX_CONTEXT", "0") or 0)
HISTORY = 60

PREFILL_RE = re.compile(
    r"(chatcmpl-[0-9a-f]+): slot=.*?reused=(\d+) recomputed=(\d+).*?prefill=([\d.]+)s")
DONE_RE = re.compile(
    r"(chatcmpl-[0-9a-f]+): kv_cache_mode=\S+ prompt=(\d+) cached=(\d+) recomputed=(\d+) .*?"
    r"completion=(\d+) finish=(\w+) queued=([\d.]+)s ttft=([\d.]+)s decode=([\d.]+) tok/s")
CANCEL_RE = re.compile(r"(chatcmpl-[0-9a-f]+): client disconnected after (\d+) tokens; cancelled")
STAMP_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+)")


def log(msg: str) -> None:
    print(f"[ik2-dash] {msg}", flush=True)


def http_json(path: str, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(ENGINE + path, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def http_request_json(path: str, method: str = "GET", body: bytes | None = None,
                      timeout: float = 3.0) -> tuple[int, dict | None]:
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(ENGINE + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return int(r.status), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            payload = json.loads(raw) if raw else {"error": {"message": str(e)}}
        except Exception:
            payload = {"error": {"message": raw.decode("utf-8", errors="replace") or str(e)}}
        return int(e.code), payload
    except Exception as e:
        return 502, {"error": {"message": f"upstream engine unreachable: {e}"}}


def _engine_kind_from_family(family: str) -> str:
    fam = (family or "").lower()
    if fam in ("deepseek_v4", "deepseek"):
        return "ds4"
    if fam in ("glm_flash", "glm5"):
        return "glm5"
    if fam in ("qwen4exp", "qwen3_5"):
        return fam
    if fam in ("embedding_gemma2",):
        return "eg2"
    return "ik2"


def stamp_epoch(line: str) -> float:
    m = STAMP_RE.match(line)
    if not m:
        return time.time()
    try:
        return time.mktime(time.strptime(m.group(1)[:19], "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return time.time()


class Collector:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.since = time.time()
        self.health: dict = {}
        self.max_context = MAX_CONTEXT_ENV or 262144   # replaced by the engine's /health max_context
        self.stats: dict = {}
        self.policy: dict = {}
        self.live_tok_s: float | None = None
        self._prev_gen: int | None = None
        self._prev_gen_t: float | None = None
        self.gpus: list[dict] = []
        self.cpu = 0.0
        self.ram_used = 0
        self.ram_total = 0
        self.disk_read_mb = 0.0
        self.disk_write_mb = 0.0
        self.requests: deque[dict] = deque(maxlen=200)
        self.current: dict[str, dict] = {}
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0, "peak_decode": None}
        self.history: dict[str, deque] = {k: deque(maxlen=HISTORY) for k in
                                          ("tok_s", "prefill_tok_s_mean", "gpu_util", "gpu_mem_used",
                                           "gpu_power", "gpu_temp", "gpu_pcie_rx_mb", "cpu",
                                           "ram_used", "disk_read_mb")}
        self._prev_cpu: tuple[int, int] | None = None
        self._prev_disk: tuple[float, float] | None = None

    # ---------------------------------------------------------------- journal: one line per request
    def follow_journal(self) -> None:
        while True:
            cmd = ["journalctl", "--user", "-u", UNIT, "-f", "-o", "cat", "--since=-2hours"]
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                        bufsize=1)
            except Exception as e:  # journalctl missing: the page still shows live slots and hardware
                log(f"journalctl: {e}")
                time.sleep(10)
                continue
            log("following " + " ".join(cmd))
            for line in proc.stdout or []:
                self._parse(line.rstrip("\n"))
            proc.wait()
            time.sleep(2)

    def _parse(self, line: str) -> None:
        m = PREFILL_RE.search(line)
        if m:
            cid, reused, recomputed, prefill_s = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4))
            with self.lock:
                self.current[cid] = {"time": stamp_epoch(line), "reused": reused,
                                     "recomputed": recomputed, "prefill_s": prefill_s,
                                     "prompt": reused + recomputed}
            return
        m = DONE_RE.search(line)
        if m:
            cid = m.group(1)
            prompt, cached, recomputed = int(m.group(2)), int(m.group(3)), int(m.group(4))
            out, finish = int(m.group(5)), m.group(6)
            queued_s, ttft_s, decode_s = float(m.group(7)), float(m.group(8)), float(m.group(9))
            decode_tok_s = float(m.group(9))
            with self.lock:
                pre = self.current.pop(cid, {})
                prefill_s = pre.get("prefill_s")
                prefill_tok_s = (recomputed / prefill_s) if prefill_s else None
                duration = queued_s + ttft_s + (out / decode_tok_s if decode_tok_s > 0 else 0.0)
                rec = {"time": pre.get("time", stamp_epoch(line)), "finish": finish,
                       "prompt_tokens": prompt, "reused": cached, "prefill_tok_s": prefill_tok_s,
                       "output_tokens": out, "decode_tok_s": decode_tok_s, "hit_rate": None,
                       "duration_s": duration, "api": "openai", "spec_off": False}
                self.requests.append(rec)
                t = self.totals
                t["requests"] += 1
                t["prompt_tokens"] += prompt
                t["reused"] += cached
                t["output_tokens"] += out
                if prefill_s:
                    t["prompt_ms"] += prefill_s * 1000.0
                t["decode_ms"] += duration * 1000.0  # wall time, so cancelled answers do not inflate the total rate
                if out >= 32 and (t["peak_decode"] is None or decode_tok_s > t["peak_decode"]["tok_s"]):
                    t["peak_decode"] = {"tok_s": decode_tok_s, "time": rec["time"], "tokens": out}
            return
        m = CANCEL_RE.search(line)
        if m:
            cid, out = m.group(1), int(m.group(2))
            with self.lock:
                pre = self.current.pop(cid, {})
                if pre:
                    rec = {"time": pre.get("time", stamp_epoch(line)), "finish": "cancel",
                           "prompt_tokens": pre.get("prompt", 0), "reused": pre.get("reused", 0),
                           "prefill_tok_s": (pre.get("recomputed", 0) / pre["prefill_s"]) if pre.get("prefill_s") else None,
                           "output_tokens": out, "decode_tok_s": None, "hit_rate": None,
                           "duration_s": max(0.0, stamp_epoch(line) - pre.get("time", stamp_epoch(line))),
                           "api": "openai", "spec_off": False}
                    self.requests.append(rec)
                    self.totals["requests"] += 1
                    self.totals["output_tokens"] += out
                    self.totals["decode_ms"] += rec["duration_s"] * 1000.0

    # ---------------------------------------------------------------- hardware
    def sample_once(self) -> None:
        h = http_json("/health") or {}
        st = http_json("/stats") or {}
        pol = http_json("/v1/policy") or st.get("policy") or h.get("policy") or {}
        gpus = self._gpus()
        cpu = self._cpu()
        ram_used, ram_total = self._ram()
        disk_read, disk_write = self._disk()
        reqs = st.get("requests") or []
        now = time.time()
        if reqs:
            gen = sum(int(r.get("generated") or 0) for r in reqs)
            if self._prev_gen is not None and self._prev_gen_t is not None:
                dt = now - self._prev_gen_t
                dg = gen - self._prev_gen
                self.live_tok_s = (dg / dt) if dt > 0 and dg >= 0 else None
            self._prev_gen, self._prev_gen_t = gen, now
        else:
            self.live_tok_s, self._prev_gen, self._prev_gen_t = None, None, None
        if h.get("max_context"):
            self.max_context = int(h["max_context"])
        with self.lock:
            self.health = h
            self.stats = st
            if pol:
                self.policy = pol
            self.gpus = gpus
            self.cpu = cpu
            self.ram_used, self.ram_total = ram_used, ram_total
            self.disk_read_mb, self.disk_write_mb = disk_read, disk_write
            self._history(gpus, cpu, ram_used, disk_read)

    def sample(self) -> None:
        while True:
            t0 = time.time()
            self.sample_once()
            time.sleep(max(0.2, 1.0 - (time.time() - t0)))

    def _gpus(self) -> list[dict]:
        q = ("index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,"
             "pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max")
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=3)
        except Exception:
            return []
        rows = []
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 11:
                continue
            try:
                idx = int(p[0])
            except ValueError:
                continue
            if GPU_FILTER is not None and idx not in GPU_FILTER:
                continue

            def num(x):
                try:
                    return float(x)
                except ValueError:
                    return None
            rows.append({"index": idx, "name": p[1], "util": num(p[2]),
                         "mem_used": (num(p[3]) or 0) * 1024 * 1024,
                         "mem_total": (num(p[4]) or 0) * 1024 * 1024,
                         "temp": num(p[5]), "power": num(p[6]), "power_limit": num(p[7]),
                         "pcie_gen": num(p[8]), "pcie_width": num(p[9]), "pcie_gen_max": num(p[10])})
        return rows

    def _cpu(self) -> float:
        try:
            with open("/proc/stat") as f:
                vals = [int(x) for x in f.readline().split()[1:]]
        except Exception:
            return 0.0
        idle, total = vals[3] + vals[4], sum(vals)
        prev, self._prev_cpu = self._prev_cpu, (idle, total)
        if not prev:
            return 0.0
        dt = total - prev[1]
        return 100.0 * (1.0 - (idle - prev[0]) / dt) if dt > 0 else 0.0

    @staticmethod
    def _ram() -> tuple[int, int]:
        try:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k] = int(v.split()[0]) * 1024
            total, avail = info.get("MemTotal", 0), info.get("MemAvailable", 0)
            return max(0, total - avail), total
        except Exception:
            return 0, 0

    def _disk(self) -> tuple[float, float]:
        read = write = 0
        try:
            with open("/proc/diskstats") as f:
                for line in f:
                    p = line.split()
                    if len(p) < 10 or p[2].startswith(("loop", "ram", "dm-", "sr")):
                        continue
                    read += int(p[5])
                    write += int(p[9])
        except Exception:
            return 0.0, 0.0
        now = time.time()
        prev, self._prev_disk = self._prev_disk, (now, read, write)
        if not prev:
            return 0.0, 0.0
        dt = max(1e-3, now - prev[0])
        return (read - prev[1]) * 512 / dt / 1e6, (write - prev[2]) * 512 / dt / 1e6

    def _history(self, gpus: list[dict], cpu: float, ram_used: int, disk_read: float) -> None:
        def avg(k):
            v = [g[k] for g in gpus if g.get(k) is not None]
            return sum(v) / len(v) if v else None

        def total(k):
            v = [g[k] for g in gpus if g.get(k) is not None]
            return sum(v) if v else None

        last = self.requests[-1] if self.requests else None
        # live aggregate while a request runs; a finished request's rate is a spike at the second it landed
        fresh = last is not None and time.time() - last["time"] <= 2
        live = self.live_tok_s if (self.stats.get("requests") or []) else None
        self.history["tok_s"].append(live if live is not None else (last["decode_tok_s"] if fresh else None))
        self.history["prefill_tok_s_mean"].append(last.get("prefill_tok_s") if fresh else None)
        self.history["gpu_util"].append(avg("util"))
        self.history["gpu_mem_used"].append(total("mem_used"))
        self.history["gpu_power"].append(total("power"))
        self.history["gpu_temp"].append(max((g["temp"] for g in gpus if g.get("temp") is not None), default=None))
        self.history["gpu_pcie_rx_mb"].append(None)
        self.history["cpu"].append(cpu)
        self.history["ram_used"].append(ram_used)
        self.history["disk_read_mb"].append(disk_read)

    # ---------------------------------------------------------------- the page's JSON
    def metrics(self, all_requests: bool = False) -> dict:
        with self.lock:
            h, gpus = dict(self.health), [dict(g) for g in self.gpus]
            stats = dict(self.stats)
            pol = dict(self.policy)
            reqs = list(self.requests)
            current = dict(self.current)
            totals = dict(self.totals)
            hist = {k: list(v) for k, v in self.history.items()}
            cpu, ram_used, ram_total = self.cpu, self.ram_used, self.ram_total
            disk_read, disk_write = self.disk_read_mb, self.disk_write_mb
        sreqs = stats.get("requests") or []
        active = len(sreqs) or int(h.get("active") or 0)
        queued = int(h.get("waiting") or 0)
        reading = bool(sreqs) and all(not r.get("first_token") and not (r.get("generated") or 0) for r in sreqs)
        state = "reading" if reading else "generating" if active else "idle"
        now = time.time()
        cur = next(iter(current.values()), None)
        last = reqs[-1] if reqs else None
        generated = sum(int(r.get("generated") or 0) for r in sreqs) if sreqs else None
        max_tokens = sum(int(r.get("max_tokens") or 0) for r in sreqs) if sreqs else None
        elapsed = max((float(r.get("elapsed_s") or 0) for r in sreqs), default=None) if sreqs else None
        live = {"state": state, "queued": queued, "active": active, "writing": active,
                "spec_off": False, "phase": None,
                "prompt_tokens": (sum(int(r.get("prompt_tokens") or 0) for r in sreqs) if sreqs
                                  else (last or {}).get("prompt_tokens")),
                "prompt_read": None, "prompt_total": None,
                "generated": generated, "max_tokens": max_tokens,
                "elapsed_s": round(elapsed, 1) if elapsed is not None else None,
                "tok_s": self.live_tok_s if state == "generating" else None,
                "tok_s_mean": self.live_tok_s if state == "generating" else None,
                "prefill_tok_s_mean": None,
                "prompt_reused": (cur or {}).get("reused") if active and cur else (last or {}).get("reused"),
                "tok_s_window_s": 1 if active else None}
        model_name = h.get("model") or pol.get("model") or "atlas-ingine"
        model_family = h.get("model_family") or pol.get("model_family") or "inkling2"
        mods = h.get("input_modalities") or []
        spec_modes = ["DSpark"] if (h.get("mtp_cutoff") or (pol.get("capabilities") or {}).get("ngram_draft")) else []
        engine = {"model": model_name, "model_label": model_name,
                  "model_family": model_family,
                  "max_context": self.max_context, "images": "image" in mods,
                  "version": "atlas-ingine",
                  "engine_kind": _engine_kind_from_family(model_family),
                  "speculation": spec_modes}
        lg_raw = stats.get("loop_guard") or pol.get("loop_guard_stats") or h.get("loop_guard")
        if isinstance(lg_raw, dict):
            loop_guard = dict(lg_raw)
        else:
            lg_eff = (pol.get("effective") or {}).get("loop_guard") or {}
            lg_cfg = pol.get("loop_guard_config") or {}
            loop_guard = {
                "on": bool(lg_eff.get("effective_enabled", False)),
                "mode": lg_eff.get("requested_policy", lg_cfg.get("mode", "auto")),
                "mode_short": lg_eff.get("requested_short", "auto"),
                "effective_mode": lg_eff.get("effective_mode", "auto_idle"),
                "action": lg_cfg.get("action", "ban"),
                "max_period": lg_cfg.get("max_period", 512),
                "detected": 0,
            }
        gpu_util = [g["util"] for g in gpus if g.get("util") is not None]
        gpu_mem = [g["mem_used"] for g in gpus if g.get("mem_used") is not None]
        gpu_mem_total = [g["mem_total"] for g in gpus if g.get("mem_total") is not None]
        gpu_temp = [g["temp"] for g in gpus if g.get("temp") is not None]
        gpu_power = [g["power"] for g in gpus if g.get("power") is not None]
        gpu_plim = [g["power_limit"] for g in gpus if g.get("power_limit") is not None]
        gen = max((g.get("pcie_gen_max") or g.get("pcie_gen") or 0) for g in gpus) if gpus else 0
        width = max((g.get("pcie_width") or 0) for g in gpus) if gpus else 0
        hardware = {"gpus": gpus,
                    "gpu_util": sum(gpu_util) / len(gpu_util) if gpu_util else None,
                    "gpu_mem_used": sum(gpu_mem) if gpu_mem else None,
                    "gpu_mem_total": sum(gpu_mem_total) if gpu_mem_total else None,
                    "gpu_temp": max(gpu_temp) if gpu_temp else None,
                    "gpu_power": sum(gpu_power) if gpu_power else None,
                    "gpu_power_limit": sum(gpu_plim) if gpu_plim else None,
                    "gpu_pcie_gen": gen or None, "gpu_pcie_gen_max": gen or None,
                    "gpu_pcie_width": width or None, "gpu_pcie_rx_mb": None,
                    "cpu": cpu, "ram_used": ram_used, "ram_total": ram_total,
                    "disk_read_mb": disk_read, "disk_write_mb": disk_write}
        totals["since"] = self.since
        gpu_name = gpus[0]["name"] if gpus else (h.get("selected_device_arch") or h.get("backend") or "CPU")
        return {"engine": engine, "live": live, "tiers": None, "gpu_map": None,
                "requests": reqs[::-1][:None if all_requests else 12],
                "requests_kept": len(reqs), "totals": totals,
                "loop_guard": loop_guard, "policy": pol or None, "hardware": hardware,
                "hardware_static": {"gpu_name": gpu_name, "cores": os.cpu_count() or 1,
                                    "threads": os.cpu_count() or 1, "psutil": False},
                "history": hist, "time": now, "reload": None, "storage": None, "savings": None}

    def health_json(self) -> dict:
        with self.lock:
            h = dict(self.health)
            pol = dict(self.policy)
        model_name = h.get("model") or pol.get("model") or "atlas-ingine"
        mods = h.get("input_modalities") or []
        return {"status": h.get("status", "ok"), "model": model_name,
                "model_label": model_name, "model_family": h.get("model_family", "inkling2"),
                "max_context": self.max_context, "images": "image" in mods, "version": "atlas-ingine",
                "api_key": False, "kv_cache_mode": h.get("kv_cache_mode", "per_pass"),
                "max_batch": h.get("max_batch", 1), "max_queue": h.get("max_queue", 4),
                "loop_guard": h.get("loop_guard") or pol.get("loop_guard_stats"),
                "policy": pol or h.get("policy"),
                "defaults": {"temperature": 1.0, "top_p": 1.0, "top_k": 0}}

    def report(self) -> str:
        m = self.metrics(True)
        eng, hw, t = m["engine"], m["hardware"], m["totals"]
        lines = [f"IK2 monitor report - {time.strftime('%Y-%m-%d %H:%M:%S')}",
                 f"model: {eng['model_label']} ({eng['model']})",
                 f"context: {eng['max_context']}  kv: {m['live'].get('state')}",
                 f"requests: {t['requests']}  prompt {t['prompt_tokens']} (reused {t['reused']})  output {t['output_tokens']}",
                 "GPUs:"]
        for g in hw["gpus"]:
            lines.append(f"  GPU {g['index']} {g['name']}: {g['util']}%  "
                         f"{g['mem_used']/2**30:.1f}/{g['mem_total']/2**30:.1f} GB  {g['temp']} C  {g['power']} W")
        lines.append(f"CPU {hw['cpu']:.0f}%  RAM {hw['ram_used']/2**30:.1f}/{hw['ram_total']/2**30:.1f} GB")
        lines.append("last requests:")
        for r in m["requests"][:8]:
            lines.append(f"  {time.strftime('%H:%M:%S', time.localtime(r['time']))} {r['finish']:6} "
                         f"prompt {r['prompt_tokens']:6} out {r['output_tokens']:5} "
                         f"decode {r['decode_tok_s'] or 0:6.1f} tok/s")
        return "\n".join(lines) + "\n"


COL = Collector()


# ---------------------------------------------------------------- electricity (the tracker Maya shipped)
# The same daemon (energy-cost.py: live ComEd price x this machine's draw, SQLite) and the same summary Maya's
# Settings > Usage showed.  Cached for 15 s; the script runs at most once per TTL.
_ENERGY_ENV = os.environ.get("IK2_ENERGY_SCRIPT", "").strip()
ENERGY_SCRIPT = Path(_ENERGY_ENV).expanduser() if _ENERGY_ENV else None
ENERGY_TTL = 15.0
ENERGY_TIMEOUT = 30.0
ENERGY_DAYS = 400
_energy_lock = threading.Lock()
_energy = {"t": 0.0, "data": None, "err": None, "busy": False}


def _er(v, n=4):
    return None if v is None else round(float(v), n)


def _eperiod(x):
    if not x:
        return None
    return {"kwh": _er(x.get("kwh")), "usd": _er(x.get("cost_usd"), 6), "idle_kwh": _er(x.get("idle_kwh")),
            "idle_usd": _er(x.get("idle_cost_usd"), 6), "active_kwh": _er(x.get("active_kwh")),
            "active_usd": _er(x.get("active_cost_usd"), 6), "avg_w": _er(x.get("avg_w"), 1),
            "peak_w": _er(x.get("peak_w"), 1)}


def _esummarize(d):
    now = d.get("now") or {}
    month_key = time.strftime("%Y-%m")
    months = d.get("months") or []
    month = next((m for m in months if m.get("group") == month_key), None)
    days = d.get("days") or []
    tot = lambda k: sum(float(m.get(k) or 0) for m in months)
    tracked_kwh, tracked_usd = tot("kwh"), tot("cost_usd")
    first_day = min((x.get("group") for x in days if x.get("group")), default=None)
    return {
        "now": {"time": now.get("time"), "ac_w": _er(now.get("ac_w"), 1), "gpu_w": _er(now.get("gpu_w"), 1),
                "gpu_each": [_er(w, 1) for w in (now.get("gpu_each") or [])], "cpu_w": _er(now.get("cpu_w"), 1),
                "base_w": _er(now.get("base_w"), 1), "price_cents": _er(now.get("price_cents"), 2)},
        "today": _eperiod(d.get("today")),
        "month": {"name": month_key, **(_eperiod(month) or {"kwh": 0.0, "usd": 0.0})},
        "days": [{"day": x.get("group"), "kwh": _er(x.get("kwh")), "usd": _er(x.get("cost_usd"), 6)} for x in days],
        "tracked": {"kwh": round(tracked_kwh, 4), "usd": round(tracked_usd, 6), "since": first_day,
                    "active_kwh": round(tot("active_kwh"), 4), "active_usd": round(tot("active_cost_usd"), 6),
                    "idle_kwh": round(tot("idle_kwh"), 4), "idle_usd": round(tot("idle_cost_usd"), 6)},
        "runs": [{"start": x.get("start_ts"), "end": x.get("end_ts"), "kwh": _er(x.get("kwh")),
                  "usd": _er(x.get("cost_usd"), 6), "avg_w": _er(x.get("avg_w"), 1)} for x in (d.get("runs") or [])[:12]],
    }


def _energy_refresh(script: Path) -> None:
    data, err = None, None
    try:
        out = subprocess.run([sys.executable or "python3", str(script), "json", "--days", str(ENERGY_DAYS)],
                             capture_output=True, text=True, timeout=ENERGY_TIMEOUT)
        if out.returncode == 0:
            data = json.loads(out.stdout)
        else:
            err = ((out.stderr or "").strip().splitlines() or ["the tracker failed"])[-1][:300]
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        err = str(e)[:300]
    with _energy_lock:
        if data is not None:
            _energy["data"], _energy["err"] = data, None
        else:
            _energy["err"] = err
        _energy["t"] = time.time()
        _energy["busy"] = False


def energy_report() -> dict:
    if ENERGY_SCRIPT is None or not ENERGY_SCRIPT.is_file():
        return {"available": False, "why": "no electricity tracker (set IK2_ENERGY_SCRIPT)"}
    th = None
    with _energy_lock:
        if time.time() - _energy["t"] > ENERGY_TTL and not _energy["busy"]:
            _energy["busy"] = True
            th = threading.Thread(target=_energy_refresh, args=(ENERGY_SCRIPT,), daemon=True, name="energy")
    if th is not None:
        th.start()
        if _energy["data"] is None:
            th.join(ENERGY_TIMEOUT + 5)
    with _energy_lock:
        d, e, t = _energy["data"], _energy["err"], _energy["t"]
    if d is None:
        return {"available": False, "why": e or "reading the electricity tracker"}
    return {"available": True, "age_s": round(time.time() - t, 1), "error": e, "script": str(ENERGY_SCRIPT),
            **_esummarize(d)}


class Handler(BaseHTTPRequestHandler):
    server_version = "ik2-monitor/1"

    def log_message(self, fmt, *args):  # quiet: one line per poll would be noise
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/health":
            self._json(COL.health_json())
            return
        if path == "/metrics":
            self._json(COL.metrics(all_requests="requests=all" in self.path))
            return
        if path == "/api/policy":
            code, payload = http_request_json("/v1/policy", method="GET")
            if code == 200 and isinstance(payload, dict):
                with COL.lock:
                    COL.policy = payload
            self._json(payload, status=code)
            return
        if path == "/mcp":
            self._json({"servers": [], "tools": 0})
            return
        if path == "/api/energy":
            self._json(energy_report())
            return
        if path == "/api/report":
            self._send(200, COL.report().encode(), "text/plain; charset=utf-8")
            return
        if path == "/api/context":
            ctx = COL.max_context
            self._json({"context": ctx, "min": 4096, "max": ctx,
                        "stops": [4096, 8192, 16384, 32768, 65536, 131072, 262144]})
            return
        if path in ("/api/port", "/api/thinking-budget", "/api/update", "/settings"):
            self._json(None)
            return
        if path.startswith("/web/"):
            f = (ROOT / path.lstrip("/")).resolve()
            if ROOT not in f.parents or not f.is_file():
                self._send(404, b"not found", "text/plain")
                return
            ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                     ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                     ".png": "image/png", ".woff2": "font/woff2"}.get(f.suffix, "application/octet-stream")
            self._send(200, f.read_bytes(), ctype)
            return
        self._send(404, b"not found", "text/plain")

    def _is_same_origin_post(self) -> tuple[bool, str]:
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            return False, "cross-site requests are forbidden for /api/policy"
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            host_hdr = (self.headers.get("Host") or "").strip()
            if not host_hdr:
                return False, "missing Host header for Origin validation"
            try:
                parsed = urllib.parse.urlsplit(origin)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    return False, "cross-origin requests are forbidden for /api/policy"
                if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
                    return False, "cross-origin requests are forbidden for /api/policy"
                default_port = 443 if parsed.scheme == "https" else 80
                host_parsed = urllib.parse.urlsplit(f"{parsed.scheme}://{host_hdr}")
                if not host_parsed.hostname or not parsed.hostname:
                    return False, "cross-origin requests are forbidden for /api/policy"
                origin_port = parsed.port if parsed.port is not None else default_port
                host_port = host_parsed.port if host_parsed.port is not None else default_port
            except ValueError:
                return False, "malformed Origin or Host port for /api/policy"
            if parsed.hostname.lower() != host_parsed.hostname.lower() or origin_port != host_port:
                return False, "cross-origin requests are forbidden for /api/policy"
        return True, ""

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/policy":
            self._json({"error": {"message": f"no route for POST {path}"}}, status=404)
            return
        ok_origin, origin_err = self._is_same_origin_post()
        if not ok_origin:
            self._json({"error": {"message": origin_err}}, status=403)
            return
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._json({"error": {"message": "Content-Type must be application/json for /api/policy"}}, status=415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json({"error": {"message": "invalid Content-Length"}}, status=400)
            return
        if length < 0 or length > 65536:
            self._json({"error": {"message": "request body too large"}}, status=413)
            return
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw)
        except Exception as e:
            self._json({"error": {"message": f"invalid JSON body: {e}"}}, status=400)
            return
        if not isinstance(parsed, dict):
            self._json({"error": {"message": "request body must be a JSON object"}}, status=400)
            return
        code, payload = http_request_json("/v1/policy", method="POST", body=json.dumps(parsed).encode())
        if code == 200 and isinstance(payload, dict):
            with COL.lock:
                COL.policy = payload
                if isinstance(payload.get("loop_guard_stats"), dict):
                    COL.stats["loop_guard"] = payload["loop_guard_stats"]
        self._json(payload, status=code)


def main() -> None:
    threading.Thread(target=COL.sample, name="sample", daemon=True).start()
    threading.Thread(target=COL.follow_journal, name="journal", daemon=True).start()
    log(f"serving the IK2 monitor on http://{HOST}:{PORT}  (engine {ENGINE}, unit {UNIT})")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
