#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Alpha Stage a2 (W10-7): Bidirectional Collar Opcode ISA (0x0..0x4) and
M43 Persistent Distant-Copy 5-gram + strictly F_{t-1}-causal Ville e-Process Head.

Pure Python stdlib (zero pickle, zero external API calls). Bit-exact parity with C++20
`ingine::phase1::CollarOpcode` and `M43PersistentDistantCopyVilleHead`.
Default OFF everywhere; Toggle-OFF guarantees exact 0.000000 KLD and pass1_invariance_diff == 0.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Sequence


class CollarOpcode(IntEnum):
    PASS = 0x0
    SKIP_FFN_LEAF = 0x1  # Skips FFN leaf ONLY; Attention + KV write ALWAYS runs (0 KV holes)
    LOOP_FULL = 0x2
    LOOP_SUBSET = 0x3
    BLEND_INIT = 0x4


@dataclass(frozen=True)
class CollarIsaConfig:
    enabled: bool = False  # Default OFF -> always emits 0x0 PASS
    skip_ffn_max_entropy: float = 0.45
    loop_subset_min_entropy: float = 3.2
    enable_blend_init: bool = True
    loop_subset_layers: tuple[int, ...] = (2, 4, 5)


@dataclass(frozen=True)
class CollarExecutionPlan:
    opcode: CollarOpcode = CollarOpcode.PASS
    kv_write_required: bool = True  # INVARIANT: ALWAYS True across ALL opcodes (0 KV holes!)
    run_ffn: bool = True
    run_loop2: bool = False
    run_blend_init: bool = False
    blend_slot: int = -1
    rmsnorm_depth_slot: int = 0


def select_collar_plan(
    cfg: CollarIsaConfig,
    token_entropy: float,
    win_close_early_exit: bool,
    requested_blend_slot: int = 0,
) -> CollarExecutionPlan:
    if not cfg.enabled or not math.isfinite(token_entropy):
        return CollarExecutionPlan()
    if token_entropy <= cfg.skip_ffn_max_entropy:
        return CollarExecutionPlan(
            opcode=CollarOpcode.SKIP_FFN_LEAF,
            kv_write_required=True,
            run_ffn=False,
            run_loop2=False,
            run_blend_init=False,
            blend_slot=-1,
            rmsnorm_depth_slot=0,
        )
    if token_entropy >= cfg.loop_subset_min_entropy and not win_close_early_exit:
        if cfg.enable_blend_init and 0 <= requested_blend_slot < 4:
            return CollarExecutionPlan(
                opcode=CollarOpcode.BLEND_INIT,
                kv_write_required=True,
                run_ffn=True,
                run_loop2=True,
                run_blend_init=True,
                blend_slot=requested_blend_slot,
                rmsnorm_depth_slot=1,
            )
        return CollarExecutionPlan(
            opcode=CollarOpcode.LOOP_SUBSET,
            kv_write_required=True,
            run_ffn=True,
            run_loop2=True,
            run_blend_init=False,
            blend_slot=-1,
            rmsnorm_depth_slot=1,
        )
    return CollarExecutionPlan()


@dataclass(frozen=True)
class M43VilleConfig:
    enabled: bool = False  # Default OFF -> Toggle-OFF 0.000000 KLD
    ngram_order: int = 5
    min_distant_gap: int = 64
    copy_sharpness: float = 0.85
    ville_eta: float = 0.25
    fixed_share: float = 0.02


@dataclass(frozen=True)
class M43Prediction:
    distant_hit: bool = False
    predicted_token: int = -1
    copy_distance: int = 0
    ville_copy_weight: float = 0.0


class M43PersistentDistantCopyVilleHead:
    """Strictly F_{t-1}-causal persistent distant-copy 5-gram + Ville e-process convex mixer."""

    def __init__(self, cfg: M43VilleConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else M43VilleConfig()
        if self.cfg.ngram_order < 1:
            raise ValueError("ngram_order must be >= 1")
        if not (0.0 < self.cfg.copy_sharpness < 1.0):
            raise ValueError("copy_sharpness must be in (0, 1)")
        if not (0.0 < self.cfg.ville_eta <= 1.0):
            raise ValueError("ville_eta must be in (0, 1]")
        if not (0.0 <= self.cfg.fixed_share < 1.0):
            raise ValueError("fixed_share must be in [0, 1)")
        self.reset()

    def reset(self) -> None:
        self._history: list[int] = []
        self._ctx_last_pos: dict[tuple[int, ...], int] = {}  # Persistent: zero epoch eviction
        self._w_base = 0.5
        self._w_copy = 0.5
        self._log_w_base = 0.0
        self._log_w_copy = 0.0
        self._hits_total = 0
        self._hits_correct = 0

    @property
    def copy_expert_weight(self) -> float:
        return self._w_copy

    @property
    def total_hits(self) -> int:
        return self._hits_total

    @property
    def empirical_precision(self) -> float:
        return (self._hits_correct / self._hits_total) if self._hits_total > 0 else 0.0

    def query_distant_copy(self) -> M43Prediction:
        w = self._w_copy if self.cfg.enabled else 0.0
        n = len(self._history)
        k = self.cfg.ngram_order
        if not self.cfg.enabled or n < k:
            return M43Prediction(ville_copy_weight=w)
        key = tuple(self._history[n - k : n])
        pos = self._ctx_last_pos.get(key)
        if pos is None or pos + k >= n:
            return M43Prediction(ville_copy_weight=w)
        dist = n - pos
        if dist < self.cfg.min_distant_gap:
            return M43Prediction(ville_copy_weight=w)
        return M43Prediction(
            distant_hit=True,
            predicted_token=self._history[pos + k],
            copy_distance=dist,
            ville_copy_weight=w,
        )

    def mix_probabilities(self, base_probs: Sequence[float]) -> tuple[list[float], M43Prediction]:
        if not base_probs:
            raise ValueError("base_probs must be non-empty")
        out = [float(p) for p in base_probs]
        pred = self.query_distant_copy()
        if not self.cfg.enabled or not pred.distant_hit or not (0 <= pred.predicted_token < len(out)):
            return out, pred
        v = len(out)
        bg = (1.0 - self.cfg.copy_sharpness) / (v - 1) if v > 1 else 1.0
        mixed = [
            self._w_base * out[i] + self._w_copy * (self.cfg.copy_sharpness if i == pred.predicted_token else bg)
            for i in range(v)
        ]
        s = sum(mixed)
        if s > 0.0:
            mixed = [x / s for x in mixed]
        return mixed, pred

    def observe_and_update(self, actual_token: int, base_probs: Sequence[float]) -> None:
        if self.cfg.enabled and base_probs and 0 <= actual_token < len(base_probs):
            mixed, pred = self.mix_probabilities(base_probs)
            if pred.distant_hit:
                self._hits_total += 1
                if pred.predicted_token == actual_token:
                    self._hits_correct += 1
                v = len(base_probs)
                bg = (1.0 - self.cfg.copy_sharpness) / (v - 1) if v > 1 else 1.0
                p_base = max(float(base_probs[actual_token]), 1e-12)
                p_copy = self.cfg.copy_sharpness if actual_token == pred.predicted_token else bg
                p_mix = max(mixed[actual_token], 1e-12)
                eta = self.cfg.ville_eta
                # Exact valid e-value under p_mix: E[e_i] == 1
                e_base = (1.0 - eta) + eta * (p_base / p_mix)
                e_copy = (1.0 - eta) + eta * (p_copy / p_mix)
                self._log_w_base += math.log(max(e_base, 1e-9))
                self._log_w_copy += math.log(max(e_copy, 1e-9))

                m = max(self._log_w_base, self._log_w_copy)
                rb = math.exp(self._log_w_base - m)
                rc = math.exp(self._log_w_copy - m)
                rs = rb + rc
                sh = self.cfg.fixed_share
                self._w_base = (1.0 - sh) * (rb / rs) + sh * 0.5
                self._w_copy = (1.0 - sh) * (rc / rs) + sh * 0.5
                self._log_w_base = math.log(max(self._w_base, 1e-12))
                self._log_w_copy = math.log(max(self._w_copy, 1e-12))

        n = len(self._history)
        k = self.cfg.ngram_order
        if n >= k:
            key = tuple(self._history[n - k : n])
            self._ctx_last_pos[key] = n - k
        self._history.append(int(actual_token))
