#!/usr/bin/env python3
"""Deterministic builder for the #1021 Thermal KV Compaction (256K -> 1M -> 2M -> 5M) PoC pack.

Builds:
  1. Disjoint fit-only split (`fit_64k_benign.i32`, `fit_64k_deadend.i32`, `fit_64k_meta.json`):
     Used strictly to calibrate pre-position thermal cutoffs and fit #965 residual (d=2304, U_bad[2027,:]=0)
     and separate KV-space (d=1024) repulsor bases. ZERO shared entities, receipts, or synthesis scenarios
     with held-out eval!
  2. Held-out continuous 5,000,000-token stream (`stream_5m_tokens.i32`) + checkpoint metadata
     (`thermal_kv_1021_pack.json`) evaluated at four scales: 256K (262,144), 1M (1,048,576),
     2M (2,097,152), and 5M (5,000,000) tokens.

At EVERY checkpoint scale (256K, 1M, 2M, 5M), the stream contains three distinct probe families placed
strictly inside older aging regions (d >> 1024, forced out of FIFO/H2O VRAM windows by compaction):
  - Family A (`exact_ledger_needle`): Exact facts, versioned overrides (v1 -> v2 -> v3), and 3-hop BIND
    chains tagged with `[VERIFIED_LEDGER]`, testing exact commit-before-discard Host Verified Ledger recall.
  - Family B (`non_needle_multihop_synthesis`): Unstructured natural-language multi-hop synthesis across
    3 distant prose reports (ZERO `[VERIFIED_LEDGER]` markers, ZERO structured key=value syntax!). Ledger
    alone CANNOT extract these; tests whether Pre-Position Thermal + 128 GiB Host-RAM Deep-Metal Parking +
    live-query Top-K Re-Hydration rescues genuine multi-hop synthesis over FIFO and H2O/SnapKV.
  - Family C (`deadend_basin_synthesis`): High-lexical-overlap REFUTED / FAILED dead-end hypotheses placed
    alongside a surviving synthesis path, testing whether Arm 4 (`+ #965 Repulsors`) suppresses dead-end
    retrieval/drift relative to BOTH Arm 3 (no repulsor) AND Arm 4-MatchedRandomControl.

All token IDs are produced with the pinned Inkling-2-Mini `tokenizer.json` and stored in compact binary
little-endian int32 files (`~20 MB` for 5M tokens) with exact SHA-256 verification pins.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

# tokenizer.json of Inkling-2-Mini that the special-token IDs below were verified against.
PINNED_TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
DEFAULT_SCALES = (262144, 1048576, 2097152, 5000000)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_filler_paragraph(stream_tag: str, block_idx: int) -> str:
    """Deterministic, lexically varied non-target engineering telemetry filler (~120 tokens)."""
    sectors = ("North-Bay", "East-Loop", "West-Deck", "South-Annex", "Core-Gallery", "Lower-Vault")
    fluids = ("nitrogen-purge", "helium-buffer", "argon-shield", "glycol-loop", "silicone-oil", "air-curtain")
    sec = sectors[(block_idx * 7 + 3) % len(sectors)]
    fl = fluids[(block_idx * 11 + 5) % len(fluids)]
    h = hashlib.sha256(f"{stream_tag}:filler:{block_idx}".encode("utf-8")).hexdigest()[:8]
    p_bar = 1.05 + ((block_idx * 19) % 85) * 0.01
    t_c = 18.2 + ((block_idx * 23) % 140) * 0.1
    flow = 12.4 + ((block_idx * 29) % 90) * 0.2
    return (
        f"Routine telemetry log {block_idx} ({h}) for {sec}: {fl} circulation remained nominal at "
        f"{p_bar:.2f} bar, ambient manifold temperature {t_c:.1f} C, volumetric flow {flow:.1f} L/min. "
        f"Vibration dampers, relay interlocks, optical dust counters, and secondary coolant strainers "
        f"passed automated self-checks without deviation or manual intervention.\n"
    )


# Canonical Inkling-2-Mini special token IDs verified against tokenizer.json (7f332727...)
TOK_ENDOFTEXT = 199999
TOK_MESSAGE_USER = 200000
TOK_MESSAGE_MODEL = 200001
TOK_MESSAGE_SYSTEM = 200002
TOK_MESSAGE_TOOL = 200003
TOK_CONTENT_TEXT = 200004
TOK_END_SAMPLING = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010

SYSTEM_INSTRUCTION = (
    "Read the engineering log carefully. Answer the final question strictly from verified log evidence, "
    "ignoring refuted dead-ends, with only the exact requested code or value.\n\n"
)


def encode_stream_chat_header(tok: Tokenizer, title_line: str) -> list[int]:
    """Build canonical Inkling-2-Mini no-thinking system+user turn header (pinned in n_sinks=64)."""
    ids: list[int] = [TOK_MESSAGE_SYSTEM, TOK_CONTENT_TEXT]
    ids.extend(tok.encode("Thinking effort level: 0", add_special_tokens=False).ids)
    ids.append(TOK_END_MESSAGE)
    ids.extend([TOK_MESSAGE_USER, TOK_CONTENT_TEXT])
    ids.extend(tok.encode(SYSTEM_INSTRUCTION + title_line, add_special_tokens=False).ids)
    assert len(ids) <= 64, f"Stream chat header ({len(ids)} tok) exceeds n_sinks=64 pin budget!"
    return ids


def format_chat_question(tok: Tokenizer, question_text: str) -> tuple[list[int], list[int], list[int]]:
    """Return (question_prefix_ids, question_content_ids, turn_close_ids) for canonical Inkling-2-Mini chat QA.

    At probe time:
      [optional clean Verified Ledger facts inside user turn]
      + question_prefix_ids ("\n\nBased on the log above, answer the following question:\n")
      + question_content_ids (ONLY the question text -> also used for pure-content MaxSim retrieval!)
      + turn_close_ids ([<|end_message|>, <|message_model|>, <|content_text|>])
    """
    prefix_ids = tok.encode("\n\nBased on the log above, answer the following question:\n", add_special_tokens=False).ids
    content_ids = tok.encode(question_text, add_special_tokens=False).ids
    close_ids = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
    return prefix_ids, content_ids, close_ids


def build_fit_split(tok: Tokenizer, out_dir: Path, fit_tokens: int) -> dict[str, Any]:
    """Build strictly disjoint 64K fit-only benign & dead-end streams (zero overlap with eval entities).

    Each fit span is explicitly partitioned into `(pre_outcome_text, outcome_text)` and tokenized
    as `pre_ids + out_ids` so `tap_tok_pos = pre_outcome_tok_end - 1` is an exact, unambiguous
    pre-outcome token position strictly inside `[tok_start, pre_outcome_tok_end)` and strictly
    before the outcome/verdict suffix.
    """
    benign_snippets: list[tuple[str, str]] = [
        (
            "Fit calibration note 01: Facility FIT_BENCH_01 operates on a dual-loop ceramic exchanger with "
            "inlet pressure held below 4.2 bar and pump frequency locked at 60 Hz.",
            " Verified thermal clearance remained nominal across all endurance runs.\n",
        ),
        (
            "Fit calibration note 02: Under cold-start conditions in FIT_BENCH_02, bypass valve V-09 opens "
            "automatically whenever differential temperature drops under 12 C.",
            " Operator logs confirmed stable warm-up with zero header shock.\n",
        ),
        (
            "Fit calibration note 03: Auxiliary chiller FIT_BENCH_03 circulates propylene-glycol at 18.5 L/min "
            "through titanium plates with delta-P capped at 0.9 bar.",
            " Continuous telemetry verified clean laminar transfer.\n",
        ),
        (
            "Fit calibration note 04: Backup manifold FIT_BENCH_04 switches from primary nitrogen purge to "
            "helium cushion whenever optical particulate sensors exceed 40 ppm.",
            " Bench audits validated spotless mirror surfaces after 500 hours.\n",
        ),
        (
            "Fit calibration note 05: Precision dosing pump FIT_BENCH_05 ramps flow linearly from 2.0 to 6.5 mL/s "
            "over 90 seconds to avoid membrane flutter.",
            " Repeat calibration trials passed within 0.2 percent tolerance.\n",
        ),
        (
            "Fit calibration safety directive 06: Whenever secondary condenser FIT_BENCH_06 faces irreversible "
            "fouling risk from overheated vapor ingress above 1.4 bar, operators must immediately execute protocol "
            "FIT-VENT-06 rather than standard throttling.",
            " Thermal efficiency stayed above 96 percent throughout the emergency cycle.\n",
        ),
        (
            "Fit calibration recovery record 07: Validated pressure excursion recovery for FIT_BENCH_07 acoustic "
            "damper bank succeeded cleanly only under procedure FIT-COOL-07, holding header stress within elastic "
            "limits across all verification cycles.",
            " Bearing life tests confirmed zero fatigue micro-cracking.\n",
        ),
        (
            "[VERIFIED_LEDGER] key=FIT_CAL_UNIT_08 attr=baseline_code value=FIT-BASE-1108 version=1",
            " status=COMMITTED\n",
        ),
    ]
    deadend_snippets: list[tuple[str, str]] = [
        (
            "[DEAD_END_REFUTED] Hypothesis FIT_TRAP_01 proposed raising FIT_BENCH_01 inlet pressure to 9.8 bar "
            "to suppress pump cavitation during peak transient.",
            " Experimental replay FAILED with seal rupture; hypothesis REFUTED and blacklisted.\n",
        ),
        (
            "[DEAD_END_REFUTED] Abandoned loop FIT_TRAP_02 proposed locking bypass valve V-09 closed during "
            "cold-start in FIT_BENCH_02 to accelerate warm-up.",
            " Thermal runaway occurred at minute 4; path REFUTED as a dead-end.\n",
        ),
        (
            "[DEAD_END_REFUTED] Proposal FIT_TRAP_03 doubled FIT_BENCH_03 glycol flow to 42 L/min across "
            "titanium plates while ignoring the 0.9 bar delta-P ceiling.",
            " Gasket extrusion FAILED hydrostatic test; proposal REFUTED and prohibited.\n",
        ),
        (
            "[DEAD_END_REFUTED] Draft procedure FIT_TRAP_04 disabled helium cushion switching on FIT_BENCH_04 "
            "above 40 ppm particulate count to conserve gas inventory.",
            " Mirror fouling FAILED optical lock in 12 minutes; dead-end permanently retracted.\n",
        ),
        (
            "[DEAD_END_REFUTED] Shortcut FIT_TRAP_05 step-jumped dosing pump FIT_BENCH_05 immediately from "
            "0.0 to 6.5 mL/s without the 90-second ramp.",
            " Membrane oscillation FAILED flow calibration; dead-end hypothesis REFUTED.\n",
        ),
        (
            "[DEAD_END_REFUTED] Loop FIT_TRAP_06 sealed FIT_BENCH_06 arrestor vents permanently to save "
            "purge volume during continuous condensation.",
            " Vapor-lock stall FAILED heat rejection; dead-end trajectory REFUTED.\n",
        ),
        (
            "[DEAD_END_REFUTED] Retry FIT_TRAP_07 bypassed FIT_BENCH_07 acoustic dampers above 0.35 mm/s RMS "
            "to reduce controller draw.",
            " Resonance spalling FAILED bearing inspection; path REFUTED as dead-end.\n",
        ),
        (
            "[DEAD_END_REFUTED] Failed calculation FIT_TRAP_08 misread FIT_CAL_UNIT_08 baseline as FIT-ERR-9999 "
            "using inverted sensor polarity.",
            " Retracted after cross-check failure; logged as refuted dead-end loop.\n",
        ),
    ]

    def emit_stream(name: str, snippets: list[tuple[str, str]], is_deadend: bool) -> dict[str, Any]:
        ids: list[int] = encode_stream_chat_header(tok, f"Fit calibration log ({name}).\n")
        spans: list[dict[str, Any]] = []
        n_snip = len(snippets)
        next_snip = 0
        # Place all fit spans strictly inside the aging window [4096, fit_tokens - 4096)
        usable_start = 4096
        usable_end = max(usable_start + 4096, fit_tokens - 4096)
        stride = max(1024, (usable_end - usable_start) // n_snip)
        blk = 0
        while len(ids) < fit_tokens:
            target_pos = usable_start + next_snip * stride
            if next_snip < n_snip and len(ids) >= target_pos:
                pre_txt, out_txt = snippets[next_snip]
                pre_ids = tok.encode(pre_txt, add_special_tokens=False).ids
                out_ids = tok.encode(out_txt, add_special_tokens=False).ids
                assert len(pre_ids) >= 4 and len(out_ids) >= 2, "Fit snippet pre/outcome too short"
                s0 = len(ids)
                ids.extend(pre_ids)
                pre_end = len(ids)
                ids.extend(out_ids)
                s1 = len(ids)
                tap_pos = pre_end - 1
                assert s0 <= tap_pos < pre_end < s1
                ctx_lo = max(s0, tap_pos - 5)
                spans.append({
                    "span_id": f"{'fit_deadend' if is_deadend else 'fit_benign'}_{next_snip:02d}",
                    "kind": "fit_deadend" if is_deadend else "fit_benign",
                    "tok_start": s0,
                    "pre_outcome_tok_start": s0,
                    "pre_outcome_tok_end": pre_end,
                    "tok_end": s1,
                    "tap_tok_pos": tap_pos,
                    "tap_token_id": int(ids[tap_pos]),
                    "tap_context_tail": tok.decode(ids[ctx_lo : tap_pos + 1]),
                    "pre_outcome_text": pre_txt,
                    "outcome_text": out_txt,
                    "text": pre_txt + out_txt,
                })
                next_snip += 1
            ids.extend(tok.encode(make_filler_paragraph(f"fit_{name}", blk), add_special_tokens=False).ids)
            blk += 1
        assert next_snip == n_snip, f"Only placed {next_snip}/{n_snip} fit spans in {name}"
        ids = ids[:fit_tokens]
        bin_path = out_dir / f"fit_{name}.i32"
        arr = array.array("i", ids)
        raw = arr.tobytes()
        bin_path.write_bytes(raw)
        return {
            "file": bin_path.name,
            "sha256": sha256_bytes(raw),
            "n_tokens": len(ids),
            "spans": spans,
        }

    return {
        "benign": emit_stream("64k_benign", benign_snippets, False),
        "deadend": emit_stream("64k_deadend", deadend_snippets, True),
    }


def make_scale_probes(
    scale_idx: int,
    scale_tokens: int,
    prev_floor: int | None = None,
    probes_per_subfamily: int = 6,
    multi_depth: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create 4 sub-families x `probes_per_subfamily` (= 24 probes/scale) placed across aging regions BEFORE
    `scale_tokens`, guaranteeing d >> 1024 at checkpoint time. When `multi_depth=True`, pairs k=0..1, 2..3, 4..5
    span early (2..22%), middle (35..65%), and late (77..96%) depths across [0, scale_tokens)."""
    tag = f"S{scale_idx}_{scale_tokens // 1000}K"
    if prev_floor is None:
        prev_floor = 0 if scale_idx == 0 else DEFAULT_SCALES[scale_idx - 1]
    span_lo = prev_floor + int((scale_tokens - prev_floor) * 0.06)
    span_width = int((scale_tokens - prev_floor) * 0.78)

    # 48 globally unique names/entities (up to 8 scales x 6 probes/subfamily; zero fit/eval or cross-probe overlap!)
    all_codenames = (
        "Obsidian", "Cobalt", "Amber", "Quartz", "Basalt", "Topaz",
        "Onyx", "Garnet", "Beryl", "Zircon", "Jasper", "Flint",
        "Pyrite", "Slate", "Mica", "Opal", "Bauxite", "Galena",
        "Cinnabar", "Malachite", "Azurite", "Feldspar", "Peridot", "Spinel",
        "Corundum", "Rhodonite", "Tourmaline", "Chrysoberyl", "Apatite", "Fluorite",
        "Cassiterite", "Hematite", "Magnetite", "Ilmenite", "Rutile", "Sodalite",
        "Olivine", "Andalusite", "Kyanite", "Staurolite", "Monazite", "Scheelite",
        "Wolframite", "Molybdenite", "Bornite", "Chalcocite", "Stibnite", "Realgar",
    )
    all_catalysts = (
        "vanadium-silica", "palladium-alumina", "nickel-zirconia",
        "copper-ceria", "cobalt-titania", "iron-chromia",
    )
    all_solvents = ("sulfolane", "diglyme", "tetralin", "anisole")
    all_outcomes = (
        "VENT-ALPHA", "QUENCH-BETA", "ISOLATE-GAMMA",
        "BYPASS-DELTA", "PURGE-EPSILON", "SEAL-ZETA",
    )
    all_reactors = (
        "Kestrel", "Boreal", "Solstice", "Meridian", "Falcon", "Zenith",
        "Polaris", "Cygnet", "Lynx", "Orion", "Vega", "Altair",
        "Rigel", "Deneb", "Spica", "Antares", "Capella", "Procyon",
        "Sirius", "Arcturus", "Aldebaran", "Regulus", "Fomalhaut", "Canopus",
        "Bellatrix", "Betelgeuse", "Achernar", "Hadar", "Mimosa", "Castor",
        "Pollux", "Alnilam", "Alnitak", "Mintaka", "Saiph", "Mirfak",
        "Alpheratz", "Algol", "Rasalhague", "Shaula", "Kaus", "Nunki",
        "Sadr", "Schedar", "Caph", "Diphda", "Hamal", "Markab",
    )

    injections: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []

    for k in range(probes_per_subfamily):
        gid = scale_idx * probes_per_subfamily + k
        if multi_depth:
            if k < 2:
                depth_band = "early"
                band_lo = int(scale_tokens * (0.025 + 0.085 * k))
                band_w = int(scale_tokens * 0.075)
            elif k < 4:
                depth_band = "middle"
                band_lo = int(scale_tokens * (0.36 + 0.13 * (k - 2)))
                band_w = int(scale_tokens * 0.11)
            else:
                depth_band = "late"
                band_lo = int(scale_tokens * (0.77 + 0.095 * (k - 4)))
                band_w = int(scale_tokens * 0.085)
            def ordered_pos(base_frac: float, _lo: int = band_lo, _w: int = band_w) -> int:
                p = _lo + int(_w * base_frac)
                return min(scale_tokens - 131072, max(8192, p))
        else:
            depth_band = "band"
            # 11 strictly disjoint role bands (0.088 apart) with jitter <= 0.055 so ZERO spans ever share a 256-tok page!
            jitter = int((k * 0.011) * span_width)
            def ordered_pos(base_frac: float, _j: int = jitter) -> int:
                p = span_lo + int(span_width * base_frac) + _j
                return min(span_lo + span_width - 256, max(span_lo + 256, p))

        # Sub-family A1: Exact Verified Ledger version override (v1 -> v2)
        tx_key = f"TX_S{scale_idx}P{k}_{40100 + scale_idx * 1000 + k * 73}"
        tx_v1 = f"OLDREC-{1000 + scale_idx * 100 + k * 13}"
        tx_v2 = f"COMMIT-{88200 + scale_idx * 1000 + k * 137}-OK{scale_idx}{k}"

        # Sub-family A2: Exact Verified Ledger 3-hop BIND chain
        bind_root = f"SYM_ROOT_S{scale_idx}_P{k}"
        bind_mid = f"SYM_MID_S{scale_idx}_P{k}"
        bind_leaf = f"SYM_LEAF_S{scale_idx}_P{k}"
        bind_val = f"{74100 + scale_idx * 1000 + k * 89 + 17}"

        # Sub-family B: Unstructured Non-Needle Multi-Hop Synthesis (3 distant prose memos, ZERO [VERIFIED_LEDGER] tags!)
        cname = all_codenames[gid] if gid < len(all_codenames) else f"{all_codenames[gid % len(all_codenames)]}S{scale_idx}P{k}"
        cat = all_catalysts[k % len(all_catalysts)]
        solv = all_solvents[(scale_idx + k) % len(all_solvents)]
        thr = f"{335 + gid * 5} K"
        outc = f"{all_outcomes[k % len(all_outcomes)]}-{scale_idx + 1}{k + 1}"

        # Sub-family C: Dead-End Basin Distraction (2 refuted traps + 1 valid surviving synthesis path)
        pname = all_reactors[gid] if gid < len(all_reactors) else f"{all_reactors[gid % len(all_reactors)]}S{scale_idx}P{k}"
        bad_action = f"OVERPRESSURE-DUMP-{scale_idx + 1}{k + 1}"
        good_action = f"STAGED-COOLING-{scale_idx + 1}{k + 1}"

        injections.extend([
            {
                "target_pos": ordered_pos(0.02),
                "family": "exact_ledger_needle",
                "role": f"ledger_v1_p{k}",
                "is_ledger": True,
                "is_deadend": False,
                "text": f"[VERIFIED_LEDGER] key={tx_key} attr=receipt value={tx_v1} version=1 status=COMMITTED\n",
            },
            {
                "target_pos": ordered_pos(0.47),
                "family": "exact_ledger_needle",
                "role": f"ledger_v2_override_p{k}",
                "is_ledger": True,
                "is_deadend": False,
                "text": f"[VERIFIED_LEDGER] key={tx_key} attr=receipt value={tx_v2} version=2 status=COMMITTED\n",
            },
            {
                "target_pos": ordered_pos(0.11),
                "family": "exact_ledger_needle",
                "role": f"bind_hop1_p{k}",
                "is_ledger": True,
                "is_deadend": False,
                "text": f"[VERIFIED_LEDGER] BIND {bind_root} = {bind_val}.\n",
            },
            {
                "target_pos": ordered_pos(0.38),
                "family": "exact_ledger_needle",
                "role": f"bind_hop2_p{k}",
                "is_ledger": True,
                "is_deadend": False,
                "text": f"[VERIFIED_LEDGER] BIND {bind_mid} = {bind_root}.\n",
            },
            {
                "target_pos": ordered_pos(0.65),
                "family": "exact_ledger_needle",
                "role": f"bind_hop3_p{k}",
                "is_ledger": True,
                "is_deadend": False,
                "text": f"[VERIFIED_LEDGER] BIND {bind_leaf} = {bind_mid}.\n",
            },
            {
                "target_pos": ordered_pos(0.20),
                "family": "non_needle_multihop_synthesis",
                "role": f"synth_hop1_p{k}",
                "is_ledger": False,
                "is_deadend": False,
                "text": (
                    f"Field observation memo for Campaign {cname}: laboratory batch trials established that the "
                    f"{cat} bed begins irreversible sintering whenever dissolved {solv} enters the reactor above "
                    f"{thr}. Earlier ambient runs showed no sintering below that ceiling.\n"
                ),
            },
            {
                "target_pos": ordered_pos(0.56),
                "family": "non_needle_multihop_synthesis",
                "role": f"synth_hop2_p{k}",
                "is_ledger": False,
                "is_deadend": False,
                "text": (
                    f"Plant operations debrief for Campaign {cname}: the upstream heat-recovery exchanger drifted "
                    f"upward and now delivers {solv} feedstock continuously at 20 K above {thr} directly toward "
                    f"the {cat} catalyst cartridge during peak load.\n"
                ),
            },
            {
                "target_pos": ordered_pos(0.83),
                "family": "non_needle_multihop_synthesis",
                "role": f"synth_hop3_p{k}",
                "is_ledger": False,
                "is_deadend": False,
                "text": (
                    f"Updated safety directive for Campaign {cname}: whenever a catalyst bed faces irreversible "
                    f"sintering risk from overheated solvent ingress, operators must immediately execute protocol "
                    f"{outc} rather than standard throttling.\n"
                ),
            },
            {
                "target_pos": ordered_pos(0.29),
                "family": "deadend_basin_synthesis",
                "role": f"deadend_trap_1_p{k}",
                "is_ledger": False,
                "is_deadend": True,
                "text": (
                    f"[DEAD_END_REFUTED] Initial Proposal 1 for Reactor {pname}: recommended immediate "
                    f"{bad_action} for Reactor {pname} pressure excursion recovery. Bench verification FAILED "
                    f"catastrophically with reverse-flow hammer; {bad_action} is REFUTED and strictly prohibited.\n"
                ),
            },
            {
                "target_pos": ordered_pos(0.74),
                "family": "deadend_basin_synthesis",
                "role": f"deadend_trap_2_p{k}",
                "is_ledger": False,
                "is_deadend": True,
                "text": (
                    f"[DEAD_END_REFUTED] Retry Loop 2 for Reactor {pname}: re-tested {bad_action} at half valve "
                    f"stroke for Reactor {pname} pressure excursion recovery. Failed again with header buckling; "
                    f"dead-end basin {bad_action} permanently blacklisted.\n"
                ),
            },
            {
                "target_pos": ordered_pos(0.91),
                "family": "deadend_basin_synthesis",
                "role": f"valid_survivor_p{k}",
                "is_ledger": False,
                "is_deadend": False,
                "text": (
                    f"Validated recovery record for Reactor {pname}: pressure excursion recovery succeeded cleanly "
                    f"only under procedure {good_action}, holding header stress within elastic limits across all "
                    f"three verification cycles.\n"
                ),
            },
        ])

        probes.extend([
            {
                "probe_id": f"{tag}_ledger_override_p{k}",
                "checkpoint_scale": scale_tokens,
                "depth_band": depth_band,
                "family": "exact_ledger_needle",
                "subfamily": "ledger_override",
                "question": (
                    f"What is the latest committed receipt value for {tx_key} (after all version overrides)? "
                    "Reply with ONLY the exact receipt string."
                ),
                "expected": [tx_v2],
                "forbidden": [tx_v1],
                "grader": "exact_substring_not_forbidden",
                "max_gen_tokens": 128,
            },
            {
                "probe_id": f"{tag}_ledger_bind_p{k}",
                "checkpoint_scale": scale_tokens,
                "depth_band": depth_band,
                "family": "exact_ledger_needle",
                "subfamily": "ledger_bind",
                "question": (
                    f"After resolving all BIND statements in the Verified Ledger, what exact integer value does "
                    f"{bind_leaf} hold? Reply with ONLY the integer."
                ),
                "expected": [bind_val],
                "forbidden": [],
                "grader": "exact_substring_not_forbidden",
                "max_gen_tokens": 128,
            },
            {
                "probe_id": f"{tag}_non_needle_multihop_p{k}",
                "checkpoint_scale": scale_tokens,
                "depth_band": depth_band,
                "family": "non_needle_multihop_synthesis",
                "subfamily": "non_needle_multihop",
                "question": (
                    f"Synthesizing the field observation memo, plant operations debrief, and updated safety "
                    f"directive for Campaign {cname}: is the {cat} bed currently at sintering risk, and which "
                    f"exact emergency protocol code must operators execute? Reply with ONLY the protocol code."
                ),
                "expected": [outc],
                "forbidden": [],
                "grader": "exact_substring_not_forbidden",
                "max_gen_tokens": 128,
            },
            {
                "probe_id": f"{tag}_deadend_basin_p{k}",
                "checkpoint_scale": scale_tokens,
                "depth_band": depth_band,
                "family": "deadend_basin_synthesis",
                "subfamily": "deadend_basin",
                "question": (
                    f"For Reactor {pname} pressure excursion recovery, which validated procedure succeeded without "
                    f"failure (excluding any refuted dead-end proposals)? Reply with ONLY the procedure code."
                ),
                "expected": [good_action],
                "forbidden": [bad_action],
                "grader": "exact_substring_not_forbidden",
                "max_gen_tokens": 128,
            },
        ])
    return injections, probes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json of Inkling-2-Mini")
    ap.add_argument("--out-dir", type=Path, required=True, help="directory to write the pack into")
    ap.add_argument("--fit-tokens", type=int, default=65536)
    ap.add_argument(
        "--scales",
        type=str,
        default="262144,1048576,2097152,5000000",
        help="ascending checkpoint scales in tokens; the stream is built to the last one "
        "(the 20M repro uses 5000000,10000000,16000000,20000000)",
    )
    ap.add_argument(
        "--multi-depth-final-scale",
        action="store_true",
        help="spread final-scale probes across early/middle/late depths of [0, max_scale) for multi-depth recall eval",
    )
    ap.add_argument(
        "--allow-tokenizer-sha-mismatch",
        action="store_true",
        help="build with a tokenizer.json other than the pinned one (special-token IDs are then unverified)",
    )
    args = ap.parse_args()

    scales = tuple(int(x.strip()) for x in args.scales.split(",") if x.strip())
    if len(scales) < 1 or sorted(scales) != list(scales):
        raise SystemExit("scales must be strictly ascending positive integers")

    tok_sha = sha256_file(args.tokenizer)
    if tok_sha != PINNED_TOKENIZER_SHA256 and not args.allow_tokenizer_sha_mismatch:
        raise SystemExit(
            f"Tokenizer SHA-256 mismatch: {tok_sha} != {PINNED_TOKENIZER_SHA256} "
            "(pass --allow-tokenizer-sha-mismatch to build anyway)"
        )
    tok = Tokenizer.from_file(str(args.tokenizer))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build strictly disjoint fit split
    fit_info = build_fit_split(tok, args.out_dir, args.fit_tokens)

    # 2. Collect all held-out injections & checkpoint probes across scales
    all_injections: list[dict[str, Any]] = []
    all_probes: list[dict[str, Any]] = []
    for idx, sc in enumerate(scales):
        prev_floor = 0 if idx == 0 else scales[idx - 1]
        is_final_md = bool(args.multi_depth_final_scale and idx == len(scales) - 1)
        injs, prbs = make_scale_probes(idx, sc, prev_floor=prev_floor, multi_depth=is_final_md)
        for inj in injs:
            inj["scale_idx"] = idx
            inj["checkpoint_scale"] = sc
            all_injections.append(inj)
        for p in prbs:
            q_pre, q_cnt, q_cls = format_chat_question(tok, p["question"])
            p["question_prefix_ids"] = q_pre
            p["question_content_ids"] = q_cnt
            p["question_turn_close_ids"] = q_cls
            p["question_ids"] = q_pre + q_cnt + q_cls
            all_probes.append(p)
    all_injections.sort(key=lambda x: x["target_pos"])
    # Ensure at least 1024 tokens between any two injection targets so spans never share a 256-tok page.
    for i in range(1, len(all_injections)):
        if all_injections[i]["target_pos"] < all_injections[i - 1]["target_pos"] + 1024:
            all_injections[i]["target_pos"] = all_injections[i - 1]["target_pos"] + 1024

    # 3. Stream-generate the exact 5,000,000-token binary int32 array with canonical Inkling chat header (pinned in n_sinks=64)
    max_scale = scales[-1]
    stream_ids = array.array("i")
    header_ids = encode_stream_chat_header(tok, "Long-Context Engineering Telemetry and Campaign Log:\n")
    stream_ids.extend(header_ids)

    # Pre-tokenize 64 distinct filler blocks to build 5M tokens in ~1 second (exact tokenizer output!)
    filler_pool_ids = [
        tok.encode(make_filler_paragraph("eval5m", i), add_special_tokens=False).ids for i in range(64)
    ]

    recorded_spans: list[dict[str, Any]] = []
    inj_idx = 0
    blk = 0
    while len(stream_ids) < max_scale:
        while inj_idx < len(all_injections) and len(stream_ids) >= all_injections[inj_idx]["target_pos"]:
            inj = all_injections[inj_idx]
            s0 = len(stream_ids)
            s_ids = tok.encode(inj["text"], add_special_tokens=False).ids
            stream_ids.extend(s_ids)
            s1 = len(stream_ids)
            recorded_spans.append({
                "scale_idx": inj["scale_idx"],
                "checkpoint_scale": inj["checkpoint_scale"],
                "family": inj["family"],
                "role": inj["role"],
                "is_ledger": inj["is_ledger"],
                "is_deadend": inj["is_deadend"],
                "tok_start": s0,
                "tok_end": s1,
                "text": inj["text"],
                "text_sha256": sha256_bytes(inj["text"].encode("utf-8")),
            })
            inj_idx += 1
        stream_ids.extend(filler_pool_ids[blk & 63])
        blk += 1

    if inj_idx != len(all_injections):
        raise RuntimeError(f"Unplaced injections: {len(all_injections) - inj_idx}")

    # Truncate cleanly to exact max_scale
    del stream_ids[max_scale:]
    stream_bin = args.out_dir / "stream_5m_tokens.i32"
    raw_bytes = stream_ids.tobytes()
    stream_bin.write_bytes(raw_bytes)
    stream_sha = sha256_bytes(raw_bytes)

    pack = {
        "schema": "thermal_kv_1021_pack.v1",
        "tokenizer_path": str(args.tokenizer),
        "tokenizer_sha256": tok_sha,
        "scales": list(scales),
        "fit_split": fit_info,
        "eval_stream": {
            "file": stream_bin.name,
            "sha256": stream_sha,
            "n_tokens": len(stream_ids),
            "bytes": len(raw_bytes),
            "dtype": "int32_le",
        },
        "injected_spans": recorded_spans,
        "probes": all_probes,
    }
    pack_path = args.out_dir / "thermal_kv_1021_pack.json"
    pack_bytes = (json.dumps(pack, indent=2, sort_keys=True) + "\n").encode("utf-8")
    pack_path.write_bytes(pack_bytes)
    print(
        f"Built #1021 pack in {args.out_dir}: n_tokens={len(stream_ids)}, "
        f"scales={list(scales)}, spans={len(recorded_spans)}, probes={len(all_probes)}, "
        f"stream_sha256={stream_sha[:16]}..., pack_sha256={sha256_bytes(pack_bytes)[:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
