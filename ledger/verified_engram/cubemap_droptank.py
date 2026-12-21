#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Alpha Stage a0 (A0.3): 6x8x8 (1,536 B) VL N-Gram Cube-Map Drop-Tank,
Deterministic Fixed-Lag Async CPU Refuel ("Chinese-Typewriter Fixed-Lag Refuel"),
Win-Close Dual-Collar Bolt, and Exact O(1) Jettison (Toggle-OFF == 0.000000 KLD).

Pure Python stdlib (zero pickle, zero external API calls). Bit-exact parity with C++20
`ingine::phase1::CubeMapDropTank6x8x8` and `FixedLagRefuelSchedule` in
`native/include/ingine/phase1_alpha_gate.h`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import queue
import sqlite3
import struct
import threading
import time
from typing import Any, Callable, Sequence

CUBEMAP_FACES = 6
CUBEMAP_GRID = 8
CUBEMAP_TEXELS = CUBEMAP_FACES * CUBEMAP_GRID * CUBEMAP_GRID  # 384
CUBEMAP_PAYLOAD_BYTES = CUBEMAP_TEXELS * 4  # 1,536 B exact IEEE-754 float32

_MASK64 = (1 << 64) - 1
_MASK32 = (1 << 32) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


@dataclass(frozen=True)
class CubeMapCoord:
    face: int  # [0..5]
    u: int     # [0..7]
    v: int     # [0..7]

    @property
    def flat_index(self) -> int:
        return self.face * 64 + self.u * 8 + self.v


def project_vl_ngram_to_cubemap(ngram_tokens: Sequence[int]) -> CubeMapCoord:
    """Bit-exact FNV-1a + splitmix64 projection matching C++20 project_vl_ngram_to_cubemap."""
    h = (14695981039346656037 ^ (len(ngram_tokens) & _MASK64)) & _MASK64
    for tok in ngram_tokens:
        h ^= int(tok) & _MASK32
        h = (h * 1099511628211) & _MASK64
    z = _splitmix64(h)
    return CubeMapCoord(
        face=z % CUBEMAP_FACES,
        u=(z >> 8) & 7,
        v=(z >> 16) & 7,
    )


def _to_f32(x: float) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float rejected: {x!r}")
    return struct.unpack("<f", struct.pack("<f", v))[0]


@dataclass(frozen=True)
class WinCloseDualCollarConfig:
    enabled: bool = False  # Default OFF -> strict 0.000000 KLD bypass
    fail_close_min_delta: float = 0.05
    win_close_conf_thresh: float = 0.65
    max_abs_logit_delta: float = 2.0


@dataclass(frozen=True)
class CubeMapLookupOutcome:
    hit: bool = False
    win_close_fired: bool = False
    fail_close_rejected: bool = False
    coord: CubeMapCoord = CubeMapCoord(0, 0, 0)
    logit_delta: float = 0.0


class CubeMapDropTank6x8x8:
    """1,536 B (6x8x8 FP32) Cube-Map Drop-Tank with exact O(1) jettison and Win-Close collar."""

    def __init__(self) -> None:
        self._attached: bool = False
        self._active_epoch: int = 0
        self._nonzero_texels: int = 0
        self._texels: list[float] = [0.0] * CUBEMAP_TEXELS
        self._confidence: list[float] = [0.0] * CUBEMAP_TEXELS

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def nonzero_texels(self) -> int:
        return self._nonzero_texels

    @staticmethod
    def payload_bytes_size() -> int:
        return CUBEMAP_PAYLOAD_BYTES

    def jettison(self) -> None:
        """Exact O(1) jettison: detaches tank with zero drag (Toggle-OFF == 0.000000 KLD)."""
        self._attached = False
        self._active_epoch = 0
        self._nonzero_texels = 0
        self._texels = [0.0] * CUBEMAP_TEXELS
        self._confidence = [0.0] * CUBEMAP_TEXELS

    def install_tank(
        self,
        texels: Sequence[float],
        confidence: Sequence[float],
        epoch: int,
    ) -> None:
        if len(texels) != CUBEMAP_TEXELS or len(confidence) != CUBEMAP_TEXELS:
            raise ValueError(f"Expected {CUBEMAP_TEXELS} texels and confidence values")
        f_tex: list[float] = []
        f_conf: list[float] = []
        nz = 0
        for t, c in zip(texels, confidence):
            tv = _to_f32(t)
            cv = _to_f32(c)
            if cv < 0.0 or cv > 1.0:
                raise ValueError(f"Confidence out of [0, 1]: {cv}")
            if tv != 0.0:
                nz += 1
            f_tex.append(tv)
            f_conf.append(cv)
        self._texels = f_tex
        self._confidence = f_conf
        self._nonzero_texels = nz
        self._active_epoch = int(epoch)
        self._attached = True

    def serialize_payload_bytes(self) -> bytes:
        raw = struct.pack(f"<{CUBEMAP_TEXELS}f", *self._texels)
        assert len(raw) == CUBEMAP_PAYLOAD_BYTES
        return raw

    def payload_sha256(self) -> str:
        return hashlib.sha256(self.serialize_payload_bytes()).hexdigest()

    def lookup(
        self,
        ngram_tokens: Sequence[int],
        collar: WinCloseDualCollarConfig,
    ) -> CubeMapLookupOutcome:
        if not self._attached or not collar.enabled or not ngram_tokens:
            return CubeMapLookupOutcome()
        coord = project_vl_ngram_to_cubemap(ngram_tokens)
        idx = coord.flat_index
        raw_delta = self._texels[idx]
        conf = self._confidence[idx]
        if raw_delta == 0.0:
            return CubeMapLookupOutcome(coord=coord)
        if abs(raw_delta) < collar.fail_close_min_delta or conf < collar.win_close_conf_thresh:
            return CubeMapLookupOutcome(
                hit=True,
                win_close_fired=False,
                fail_close_rejected=True,
                coord=coord,
                logit_delta=0.0,
            )
        clamped = max(-collar.max_abs_logit_delta, min(collar.max_abs_logit_delta, raw_delta))
        return CubeMapLookupOutcome(
            hit=True,
            win_close_fired=True,
            fail_close_rejected=False,
            coord=coord,
            logit_delta=_to_f32(clamped),
        )

    def apply_logit_bias(
        self,
        logits: list[float],
        target_token: int,
        ngram_tokens: Sequence[int],
        collar: WinCloseDualCollarConfig,
    ) -> CubeMapLookupOutcome:
        """Mutates logits[target_token] ONLY when attached and collar permits; 0-diff when off."""
        if not self._attached or not collar.enabled or target_token < 0 or target_token >= len(logits):
            return CubeMapLookupOutcome()
        res = self.lookup(ngram_tokens, collar)
        if res.win_close_fired and res.logit_delta != 0.0:
            logits[target_token] = _to_f32(logits[target_token] + res.logit_delta)
        return res


def build_cubemap_from_vl_observations(
    observations: Sequence[tuple[Sequence[int], float, float]],
) -> tuple[list[float], list[float]]:
    """Aggregate (ngram_tokens, logit_delta, confidence) into a deterministic 6x8x8 Drop-Tank."""
    sum_delta = [0.0] * CUBEMAP_TEXELS
    sum_conf = [0.0] * CUBEMAP_TEXELS
    counts = [0] * CUBEMAP_TEXELS
    for toks, delta, conf in observations:
        if not toks:
            continue
        idx = project_vl_ngram_to_cubemap(toks).flat_index
        sum_delta[idx] += float(delta)
        sum_conf[idx] += max(0.0, min(1.0, float(conf)))
        counts[idx] += 1
    texels = [_to_f32(sum_delta[i] / counts[i]) if counts[i] > 0 else 0.0 for i in range(CUBEMAP_TEXELS)]
    confs = [_to_f32(sum_conf[i] / counts[i]) if counts[i] > 0 else 0.0 for i in range(CUBEMAP_TEXELS)]
    return texels, confs


def export_cubemap_from_engram_sqlite(
    db_path: str,
    *,
    namespace: str = "default",
    default_delta: float = 0.85,
) -> tuple[list[float], list[float], int]:
    """Build a 1,536 B Cube-Map Drop-Tank from verified SQLite CAS engram ngram_aliases."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT a.ngram_key, e.corroboration_count, e.status "
            "FROM ngram_aliases a "
            "JOIN engrams e ON a.namespace = e.namespace AND a.entity_key = e.entity_key "
            "WHERE a.namespace = ? AND e.status = 'verified' "
            "ORDER BY a.ngram_key ASC",
            (namespace,),
        ).fetchall()
    finally:
        conn.close()

    obs: list[tuple[list[int], float, float]] = []
    for row in rows:
        key_bytes = str(row["ngram_key"]).encode("utf-8")
        toks = [int(b) for b in key_bytes]
        corr = max(1, int(row["corroboration_count"]))
        conf = min(0.99, 0.70 + 0.10 * min(corr - 1, 2))
        obs.append((toks, float(default_delta), conf))
    texels, confs = build_cubemap_from_vl_observations(obs)
    return texels, confs, len(obs)


@dataclass(frozen=True)
class RefuelStats:
    installs_completed: int
    total_cpu_picker_ms: float
    total_wait_bubble_ms: float
    fixed_lag_det_sha256: str


class FixedLagAsyncRefuelWorker:
    """Async background CPU refuel worker with deterministic fixed-lag installation barrier.

    Guarantees that chunk `t` ALWAYS installs the tank produced from chunk `t - lag_chunks`,
    so `fixed_lag_det_sha256` is bit-identical across arbitrary thread scheduling/latency jitter.
    """

    def __init__(
        self,
        lag_chunks: int = 1,
        *,
        extra_delay_fn: Callable[[int], float] | None = None,
    ) -> None:
        if lag_chunks < 1:
            raise ValueError("lag_chunks must be >= 1")
        self._lag = int(lag_chunks)
        self._extra_delay_fn = extra_delay_fn
        self._in_q: queue.Queue[tuple[int, Sequence[tuple[Sequence[int], float, float]]] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._completed: dict[int, tuple[list[float], list[float]]] = {}
        self._transcript_lines: list[str] = []
        self._installs = 0
        self._cpu_ms = 0.0
        self._bubble_ms = 0.0
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="cubemap-fixed-lag-refuel", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while True:
                item = self._in_q.get()
                if item is None:
                    return
                chunk_id, observations = item
                t0 = time.perf_counter()
                if self._extra_delay_fn is not None:
                    d = float(self._extra_delay_fn(chunk_id))
                    if d > 0.0:
                        time.sleep(d)
                texels, confs = build_cubemap_from_vl_observations(observations)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._cond:
                    self._completed[chunk_id] = (texels, confs)
                    self._cpu_ms += dt_ms
                    self._cond.notify_all()
        except BaseException as exc:  # pragma: no cover
            with self._cond:
                self._error = exc
                self._cond.notify_all()

    def submit_chunk(
        self,
        chunk_id: int,
        observations: Sequence[tuple[Sequence[int], float, float]],
    ) -> None:
        self._in_q.put((int(chunk_id), observations))

    def advance_and_install(self, consume_chunk_id: int, tank: CubeMapDropTank6x8x8, timeout_s: float = 5.0) -> bool:
        """Install the exact tank for `consume_chunk_id - lag_chunks`, waiting only if CPU lagged."""
        if consume_chunk_id < self._lag:
            return False
        target_src = consume_chunk_id - self._lag
        t_wait0 = time.perf_counter()
        with self._cond:
            deadline = time.monotonic() + timeout_s
            while target_src not in self._completed and self._error is None:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"Timed out waiting for fixed-lag refuel chunk {target_src}")
                self._cond.wait(timeout=rem)
            if self._error is not None:
                raise RuntimeError("Async refuel worker failed") from self._error
            texels, confs = self._completed.pop(target_src)
        self._bubble_ms += (time.perf_counter() - t_wait0) * 1000.0
        tank.install_tank(texels, confs, epoch=consume_chunk_id)
        sha = tank.payload_sha256()
        self._transcript_lines.append(f"{consume_chunk_id}:{target_src}:{sha}\n")
        self._installs += 1
        return True

    def stats(self) -> RefuelStats:
        det_sha = hashlib.sha256("".join(self._transcript_lines).encode("utf-8")).hexdigest()
        return RefuelStats(
            installs_completed=self._installs,
            total_cpu_picker_ms=self._cpu_ms,
            total_wait_bubble_ms=self._bubble_ms,
            fixed_lag_det_sha256=det_sha,
        )

    def close(self) -> None:
        self._in_q.put(None)
        self._thread.join(timeout=5.0)


def compute_kld_from_logits(p_logits: Sequence[float], q_logits: Sequence[float]) -> float:
    """Exact discrete KL(softmax(p) || softmax(q)); returns 0.0 for identical logit vectors."""
    if len(p_logits) != len(q_logits) or not p_logits:
        raise ValueError("Logit vectors must be non-empty and equal length")
    if all(a == b for a, b in zip(p_logits, q_logits)):
        return 0.0
    mp = max(p_logits)
    mq = max(q_logits)
    ep = [math.exp(x - mp) for x in p_logits]
    eq = [math.exp(x - mq) for x in q_logits]
    zp = sum(ep)
    zq = sum(eq)
    kld = 0.0
    for pi, qi in zip(ep, eq):
        p = pi / zp
        q = qi / zq
        if p > 0.0:
            kld += p * math.log(p / max(q, 1e-300))
    return max(0.0, kld)


def evaluate_phase1_alpha_gate_dict(payload: dict[str, Any]) -> str:
    """Python mirror of C++20 fail-closed phase1_alpha_layer_gate/v1 verdict computation."""
    top = payload["toggle_off_parity"]
    sw = payload["sensor_wall"]
    rw = payload["roofline_wall"]
    bit_exact = bool(top["toggle_off_bit_exact"]) and (top["baseline_sha256"] == top["toggle_off_sha256"])
    toggle_ok = (not bool(top["enabled_default"])) and bit_exact and (float(top["toggle_off_kld"]) == 0.0)
    if not toggle_ok:
        return "FAIL_TOGGLE_OFF_PARITY"
    if not bool(sw["wall_pass"]):
        return "FAIL_SENSOR_WALL"
    if not bool(rw["wall_pass"]):
        return "FAIL_ROOFLINE_WALL"
    if not bool(sw["real_weights_verified"]):
        return "HOLD_SYNTHETIC_ONLY"
    return "PASS"
