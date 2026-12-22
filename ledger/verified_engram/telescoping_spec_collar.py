#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Alpha Stage a3 (Walking the Dogs Wave-3 9-GPU Silicon Survivors):
  - A3.1 (G1+G6): KVarN 3-bit KV policy guard banning DuoAttention head pruning on 3:1 hybrids
  - A3.3 (G4+G9): Middle-layer [2..5] locked Zero-Sum Collar ISA (<=1.00x FLOPs, 0 KV holes)
  - A3.4 (G7): Lossless TelescopingSeedSpreader speculative collar (0 mismatches, 0.0 MB VRAM,
               3:1 hybrid burst rung clamp {3, 5, 12} on match_n >= 3)

Pure Python stdlib (zero pickle, zero external API calls). Bit-exact parity with C++20
`native/include/ingine/phase1_alpha_stage_a3.h`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from m43_ville_head import CollarExecutionPlan, CollarOpcode


@dataclass(frozen=True)
class KVarNKvPolicy:
    enabled: bool = False  # Default OFF -> exact FP16 KV
    attn_sink_tokens: int = 8
    recent_fp16_tokens: int = 64
    quant_bits: int = 3
    duoattention_head_pruning: bool = False
    is_3to1_hybrid_arch: bool = False


def validate_kvarn_kv_policy(policy: KVarNKvPolicy) -> None:
    if policy.is_3to1_hybrid_arch and policy.duoattention_head_pruning:
        raise ValueError(
            "FAIL-CLOSED BAN (Wave-3 G6): zero-shot DuoAttention head pruning is banned on "
            "3:1 Hybrid Linear+Full architectures (9/9 -> 2/9 needle collapse); use KVarN 3-bit KV."
        )
    if policy.attn_sink_tokens < 0 or policy.recent_fp16_tokens < 0:
        raise ValueError("sink/recent token counts must be >= 0")
    if not (2 <= policy.quant_bits <= 8):
        raise ValueError("quant_bits must be in [2, 8]")


@dataclass(frozen=True)
class ZeroSumMiddleCollarConfig:
    enabled: bool = False  # Default OFF -> 0x0 PASS (Toggle-OFF 0.0 KLD)
    skip_layer_min: int = 2  # G4 lock: never skip early 0..1 (+0.700 bpb collapse)
    skip_layer_max: int = 5  # G4 lock: never skip late 6..7 (+0.220 bpb collapse)
    skip_maxp_thresh: float = 0.70  # G9 Blackwell 52.5M knee (0.9856x); V100 knee = 0.85 (0.9954x)
    imply_ent_thresh: float = 5.60  # G9 Blackwell knee; V100 knee = 6.00
    enable_blend_init: bool = True


def select_zerosum_middle_collar_plan(
    cfg: ZeroSumMiddleCollarConfig,
    layer_idx: int,
    max_prob: float,
    token_entropy: float,
    win_close_early_exit: bool,
    requested_blend_slot: int = 0,
) -> CollarExecutionPlan:
    if not cfg.enabled or not math.isfinite(max_prob) or not math.isfinite(token_entropy):
        return CollarExecutionPlan()
    if cfg.skip_layer_min <= layer_idx <= cfg.skip_layer_max and max_prob >= cfg.skip_maxp_thresh:
        return CollarExecutionPlan(
            opcode=CollarOpcode.SKIP_FFN_LEAF,
            kv_write_required=True,  # 0 KV holes invariant
            run_ffn=False,
            run_loop2=False,
            run_blend_init=False,
            blend_slot=-1,
            rmsnorm_depth_slot=0,
        )
    if token_entropy >= cfg.imply_ent_thresh and not win_close_early_exit:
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
class TelescopingSpecCollarConfig:
    enabled: bool = False  # Default OFF -> stock 1-tok greedy
    is_3to1_hybrid_arch: bool = False
    min_match_order: int = 3
    max_match_order: int = 8
    mesh_rungs: tuple[int, int, int, int] = (1, 3, 5, 12)
    hybrid_rungs: tuple[int, int, int] = (5, 8, 12)  # W3.5-B calibrated Qwen3.5-4B ladder


@dataclass(frozen=True)
class TelescopingDraftProposal:
    rung_k: int = 0
    matched_order: int = 0
    draft_tokens: tuple[int, ...] = ()


@dataclass(frozen=True)
class TelescopingVerifyOutcome:
    committed_tokens: tuple[int, ...]
    drafted_count: int
    accepted_count: int
    next_rung_idx: int


class TelescopingSeedSpreaderSpecCollar:
    """Lossless 0.0 MB VRAM Telescoping speculative collar matching C++20 bit-for-bit."""

    def __init__(self, cfg: TelescopingSpecCollarConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else TelescopingSpecCollarConfig()
        if self.cfg.min_match_order < 1 or self.cfg.max_match_order < self.cfg.min_match_order:
            raise ValueError("Invalid match order bounds")
        self.reset()

    def reset(self) -> None:
        self._rung_idx = 0
        self._total_drafted = 0
        self._total_accepted = 0

    def propose(self, history: Sequence[int]) -> TelescopingDraftProposal:
        n = len(history)
        if not self.cfg.enabled or n <= self.cfg.min_match_order:
            return TelescopingDraftProposal()
        max_ord = min(self.cfg.max_match_order, n - 1)
        best_pos = -1
        best_ord = 0
        for ord_n in range(max_ord, self.cfg.min_match_order - 1, -1):
            suffix = tuple(history[n - ord_n : n])
            for pos in range(n - ord_n - 1, -1, -1):
                if tuple(history[pos : pos + ord_n]) == suffix and pos + ord_n < n:
                    best_pos = pos
                    best_ord = ord_n
                    break
            if best_ord > 0:
                break
        if best_ord == 0:
            return TelescopingDraftProposal()
        if self.cfg.is_3to1_hybrid_arch and best_ord >= 3:
            hyb_idx = max(0, min(2, self._rung_idx))
            rung_k = self.cfg.hybrid_rungs[hyb_idx]  # W3.5-B {5, 8, 12} calibrated hybrid ladder
        else:
            eff_idx = max(0, min(3, self._rung_idx))
            rung_k = self.cfg.mesh_rungs[eff_idx]
        avail = n - (best_pos + best_ord)
        emit_n = min(rung_k, avail)
        return TelescopingDraftProposal(
            rung_k=rung_k,
            matched_order=best_ord,
            draft_tokens=tuple(int(history[best_pos + best_ord + i]) for i in range(emit_n)),
        )

    def verify_and_advance(
        self,
        proposal: TelescopingDraftProposal,
        target_greedy: Sequence[int],
    ) -> TelescopingVerifyOutcome:
        if len(target_greedy) != len(proposal.draft_tokens) + 1:
            raise ValueError("target_greedy must have length len(draft_tokens) + 1")
        drafted = len(proposal.draft_tokens)
        self._total_drafted += drafted
        committed: list[int] = []
        accepted = 0
        for i, tok in enumerate(proposal.draft_tokens):
            if tok == target_greedy[i]:
                committed.append(tok)
                accepted += 1
            else:
                committed.append(int(target_greedy[i]))
                break
        max_idx = 2 if self.cfg.is_3to1_hybrid_arch else 3
        if accepted == drafted:
            committed.append(int(target_greedy[drafted]))
            if drafted > 0 and self._rung_idx < max_idx:
                self._rung_idx += 1
        else:
            self._rung_idx = max(0, self._rung_idx - 1)
        self._total_accepted += accepted
        return TelescopingVerifyOutcome(
            committed_tokens=tuple(committed),
            drafted_count=drafted,
            accepted_count=accepted,
            next_rung_idx=self._rung_idx,
        )
