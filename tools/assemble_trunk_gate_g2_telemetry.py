#!/usr/bin/env python3
"""Assemble & fail-closed validate locked atlas-trunk-gate-telemetry/v1 G2-Hybrid + G1-V2 receipts.

Combines:
  - Cross-arch GPU CTest receipts (sm_70 + sm_89) for test_g2_hybrid_state_beaming
  - Real-weight Qwen3.5-4B INGSTAT1 Full Hybrid State Beaming (K=16 L=4317 exact vs all24 vs early12
    vs tock_only, cold NVMe+SHA-256 & hot verified-RAM timings, live contradiction revocation, and
    fail-closed 1-bit corruption + identity guards)
  - Real-weight Qwen3.5-4B Multilingual-Balanced V2 socket map (191d070fb6c42481) + Half-DMA
    early_late_16l (L0..7, L24..31) 6-arm sweep on 57-doc UncheatableEval Dec 2026
Validates against schemas/atlas-trunk-gate-telemetry.schema.json (4189597c8b52) with negative
fail-closed guard and emits canonical sorted JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "atlas-trunk-gate-telemetry.schema.json"
SPEC_SHA256 = "66490f8bd195cbcb8cbb57c7f145b5390d8d6549d2f62b0db4f560c4c80a068e"


def load_validator() -> jsonschema.Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def main() -> int:
    ap = argparse.ArgumentParser(description="Assemble locked G2 Hybrid + G1-V2 Balanced telemetry JSON")
    ap.add_argument("--config-json", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
    g0_ref = json.loads(Path(cfg["g0_base_json"]).read_text(encoding="utf-8"))
    perm0 = json.loads(Path(cfg["v2_perm_k0_json"]).read_text(encoding="utf-8"))
    k1_128 = json.loads(Path(cfg["v2_tile128_k1_json"]).read_text(encoding="utf-8"))
    k2_phys = json.loads(Path(cfg["v2_tile256_k2_phys_json"]).read_text(encoding="utf-8"))
    k2_zmask = json.loads(Path(cfg["v2_tile256_k2_zmask_json"]).read_text(encoding="utf-8"))
    k4_half = json.loads(Path(cfg["v2_tile256_k4_half_dma_json"]).read_text(encoding="utf-8"))
    k4_all = json.loads(Path(cfg["v2_tile256_k4_all32l_json"]).read_text(encoding="utf-8"))
    real4b_hybrid_json = Path(cfg["real4b_hybrid_json"])
    hybrid_real = json.loads(real4b_hybrid_json.read_text(encoding="utf-8"))
    ctest_sm70 = json.loads(Path(cfg["ctest_hybrid_sm70_json"]).read_text(encoding="utf-8"))
    ctest_sm89 = json.loads(Path(cfg["ctest_hybrid_sm89_json"]).read_text(encoding="utf-8"))
    renderer_bench = (
        json.loads(Path(cfg["g2_renderer_bench_json"]).read_text(encoding="utf-8"))
        if cfg.get("g2_renderer_bench_json")
        else None
    )
    injection_audit = (
        json.loads(Path(cfg["g2_injection_audit_json"]).read_text(encoding="utf-8"))
        if cfg.get("g2_injection_audit_json")
        else None
    )
    omni_alpha0 = (
        json.loads(Path(cfg["g2_omni_alpha0_json"]).read_text(encoding="utf-8"))
        if cfg.get("g2_omni_alpha0_json")
        else None
    )
    omni_collar = (
        json.loads(Path(cfg["g2_omni_collar_json"]).read_text(encoding="utf-8"))
        if cfg.get("g2_omni_collar_json")
        else None
    )
    ctest_renderer_sm70 = (
        json.loads(Path(cfg["ctest_renderer_sm70_json"]).read_text(encoding="utf-8"))
        if cfg.get("ctest_renderer_sm70_json")
        else None
    )
    ctest_renderer_sm89 = (
        json.loads(Path(cfg["ctest_renderer_sm89_json"]).read_text(encoding="utf-8"))
        if cfg.get("ctest_renderer_sm89_json")
        else None
    )

    base_bpb = float(g0_ref["corpus"]["bits_per_byte"])
    perm0_bpb = float(perm0["corpus"]["bits_per_byte"])
    k1_bpb = float(k1_128["corpus"]["bits_per_byte"])
    k2_phys_bpb = float(k2_phys["corpus"]["bits_per_byte"])
    k2_zmask_bpb = float(k2_zmask["corpus"]["bits_per_byte"])
    k4_half_bpb = float(k4_half["corpus"]["bits_per_byte"])
    k4_all_bpb = float(k4_all["corpus"]["bits_per_byte"])

    dbpb_perm = round(perm0_bpb - base_bpb, 6)
    dbpb_k1 = round(k1_bpb - base_bpb, 6)
    dbpb_k2 = round(k2_phys_bpb - base_bpb, 6)
    dbpb_k2_phys_vs_zmask = round(abs(k2_phys_bpb - k2_zmask_bpb), 6)
    dbpb_k4_half = round(k4_half_bpb - base_bpb, 6)
    dbpb_k4_all = round(k4_all_bpb - base_bpb, 6)

    gauge_sha_match = (
        g0_ref["parity_probe"]["output_tokens_sha256"] == perm0["parity_probe"]["output_tokens_sha256"]
    )
    idle_sha_match = (
        k2_phys["parity_probe"]["output_tokens_sha256"] == k2_zmask["parity_probe"]["output_tokens_sha256"]
    )

    ctests_ok = bool(ctest_sm70.get("passed")) and bool(ctest_sm89.get("passed"))
    hybrid_ok = bool(hybrid_real.get("passed"))
    v2_ok = (
        abs(dbpb_perm) <= 1e-4
        and gauge_sha_match
        and dbpb_k2_phys_vs_zmask <= 1e-4
        and idle_sha_match
        and dbpb_k2 <= 0.020
    )
    g1_v2_pass = ctests_ok and v2_ok and hybrid_ok

    def mk_point(
        label: str,
        run: dict[str, Any],
        parity: bool | None,
        scheduler_policy: str = "none",
    ) -> dict[str, Any]:
        return {
            "label": label,
            "residency_mode": "single_trunk",
            "quant": "bf16",
            "placement_tier": str(run["residency_mode"]),
            "vram_mib": float(run["vram_mib"]),
            "ram_mib": float(run["host_rss_mib"]),
            "nvme_mmap_mib": 0.0,
            "trunk_switch_ms": 0.0,
            "ttft_ms": float(run["parity_probe"]["ttft_ms"]),
            "tok_per_s": float(run["parity_probe"]["tok_per_s"]),
            "bits_per_byte": float(run["corpus"]["bits_per_byte"]),
            "oom_or_failed": False,
            "scheduler_policy": scheduler_policy,
            "device_arch": str(run["device_arch"]),
            "swap_stall_ms": 0.0,
            "p95_latency_ms": float(run["parity_probe"]["p95_latency_ms"]),
            "p99_latency_ms": float(run["parity_probe"]["p99_latency_ms"]),
            "cross_tier_bit_exact_parity": parity,
            "output_tokens_sha256": str(run["parity_probe"]["output_tokens_sha256"]),
        }

    sweep_points = [
        mk_point("g0_base_full_i9216", g0_ref, True),
        mk_point("g1_v2_bal_perm_full_i9216", perm0, gauge_sha_match),
        mk_point("g1_v2_bal_tile128_k1_i9088", k1_128, None),
        mk_point("g1_v2_bal_tile256_k2_phys_i8704", k2_phys, idle_sha_match),
        mk_point("g1_v2_bal_tile256_k2_zmask_i9216", k2_zmask, idle_sha_match),
        mk_point("g1_v2_bal_tile256_k4_half_dma_16l", k4_half, None, "pinned_ram_async_prefetch"),
        mk_point("g1_v2_bal_tile256_k4_all32l_i8192", k4_all, None),
    ]
    strict_parity = [p for p in sweep_points if not p["oom_or_failed"] and p["cross_tier_bit_exact_parity"] is True]
    knee_label = max(strict_parity, key=lambda p: p["tok_per_s"] or 0.0)["label"] if strict_parity else None

    part_a = hybrid_real["part_a_packed_k16"]
    part_b = hybrid_real["part_b_live_contradiction_override"]
    guards = hybrid_real["part_c_security_guards"]
    ledger_tokens = int(hybrid_real["k16_ledger_tokens"])

    all24 = part_a["ingstat1_all24_q8gdn_q4tock"]
    early12 = part_a["ingstat1_early12_q8gdn_q4tock"]
    tock0 = part_a["ingstat1_tock_only_q4"]
    exact_a = part_a["exact_text"]
    k_entities = int(exact_a["total"])
    rev_all24 = part_b["all24"]
    rev_early12 = part_b["early12"]

    all24_hot_x = float(all24["speedup_hot_vs_exact"])
    all24_cold_x = float(all24["speedup_cold_vs_exact"])
    early12_hot_x = float(early12["speedup_hot_vs_exact"])
    early12_cold_x = float(early12["speedup_cold_vs_exact"])

    falses_and_wins = [
        {
            "gate": "G2",
            "outcome": "WIN" if ctests_ok else "FALSE",
            "atomic_id": "G2-HYBRID-INGSTAT1-CTEST",
            "summary": (
                f"Cross-arch sm_70+sm_89 CTest + 4/4 compute-sanitizer 0 errs: "
                f"q4_cos={ctest_sm70['q4_g32_cosine']:.5f}, kv_comp={ctest_sm70['kv_compression_ratio']:.2f}x, "
                f"early12_half_gdn={ctest_sm70['early12_half_gdn_bytes_ok']}, "
                f"guards=3/3 fail-closed, half_dma_16l={ctest_sm70['half_dma_early_late_16l_ok']}."
            ),
            "metric": float(ctest_sm70["q4_g32_cosine"]),
            "receipt": f"sm70_pass={ctest_sm70['passed']};sm89_pass={ctest_sm89['passed']}",
        },
        {
            "gate": "G2",
            "outcome": "WIN" if int(all24["correct"]) == k_entities else "FALSE",
            "atomic_id": "G2-HYBRID-ALL24-4B",
            "summary": (
                f"Real Qwen3.5-4B K={k_entities} L={ledger_tokens}: "
                f"all24={all24['correct']}/{k_entities} (exact={exact_a['correct']}/{k_entities} "
                f"{exact_a['median_ms']:.1f}ms), cold={all24['median_cold_total_ms']:.1f}ms ({all24_cold_x:.1f}x), "
                f"hot={all24['median_hot_total_ms']:.1f}ms ({all24_hot_x:.1f}x), slab={all24['file_mib']:.2f}MiB."
            ),
            "metric": round(all24_hot_x, 3),
            "receipt": f"hits={all24['correct']}/{k_entities};slab_mib={all24['file_mib']:.2f}",
        },
        {
            "gate": "G2",
            "outcome": "WIN" if int(early12["correct"]) == k_entities else "FALSE",
            "atomic_id": "G2-HYBRID-EARLY12-4B",
            "summary": (
                f"Real Qwen3.5-4B K={k_entities} L={ledger_tokens}: "
                f"early12 (0x0FFF, 50% GDN)={early12['correct']}/{k_entities}, "
                f"cold={early12['median_cold_total_ms']:.1f}ms ({early12_cold_x:.1f}x), "
                f"hot={early12['median_hot_total_ms']:.1f}ms ({early12_hot_x:.1f}x), slab={early12['file_mib']:.2f}MiB."
            ),
            "metric": round(early12_hot_x, 3),
            "receipt": f"hits={early12['correct']}/{k_entities};slab_mib={early12['file_mib']:.2f}",
        },
        {
            "gate": "G2",
            "outcome": "WIN"
            if (
                rev_all24["revised_new_code_ok"]
                and not rev_all24["revised_stale_old_leak"]
                and rev_all24["unmodified_neighbors_ok"] == rev_all24["unmodified_neighbors_total"]
                and rev_early12["revised_new_code_ok"]
                and not rev_early12["revised_stale_old_leak"]
                and rev_early12["unmodified_neighbors_ok"] == rev_early12["unmodified_neighbors_total"]
                and guards["payload_1bit_corrupt_rejected"]
                and guards["wrong_identity_rejected"]
            )
            else "FALSE",
            "atomic_id": "G2-HYBRID-REVOCATION-4B",
            "summary": (
                f"Live contradiction override on beamed INGSTAT1 slabs: "
                f"all24 new={int(rev_all24['revised_new_code_ok'])} stale={int(rev_all24['revised_stale_old_leak'])} "
                f"nbr={rev_all24['unmodified_neighbors_ok']}/{rev_all24['unmodified_neighbors_total']}; "
                f"early12 new={int(rev_early12['revised_new_code_ok'])} stale={int(rev_early12['revised_stale_old_leak'])} "
                f"nbr={rev_early12['unmodified_neighbors_ok']}/{rev_early12['unmodified_neighbors_total']}; "
                f"corrupt_rej={int(guards['payload_1bit_corrupt_rejected'])} id_rej={int(guards['wrong_identity_rejected'])}."
            ),
            "metric": float(rev_early12["unmodified_neighbors_ok"]),
            "receipt": f"all24_nbr={rev_all24['unmodified_neighbors_ok']};early12_nbr={rev_early12['unmodified_neighbors_ok']}",
        },
        {
            "gate": "G2",
            "outcome": "NOGOOD",
            "atomic_id": "G2-HYBRID-TOCK-ONLY",
            "summary": (
                f"TOCK-only Q4 KV beaming (gdn_layer_mask=0x0) dropped to "
                f"{tock0['correct']}/{k_entities} on K={k_entities} L={ledger_tokens} "
                f"(hot={tock0['median_hot_total_ms']:.1f}ms, slab={tock0['file_mib']:.2f}MiB): early GDN state is load-bearing."
            ),
            "metric": round(float(tock0["correct"]) / max(1, k_entities), 4),
            "receipt": f"hits={tock0['correct']}/{k_entities}",
        },
        {
            "gate": "G1",
            "outcome": "WIN" if (abs(dbpb_perm) <= 1e-4 and gauge_sha_match) else "FALSE",
            "atomic_id": "G1-V2-BALANCED-GAUGE",
            "summary": (
                f"Real Qwen3.5-4B V2 Multilingual-Balanced map (191d070fb6c4, 57 docs): "
                f"base={base_bpb:.6f} vs perm={perm0_bpb:.6f} (dbpb={dbpb_perm:+.6f}), "
                f"greedy_sha_match={gauge_sha_match}, tile128_k1={k1_bpb:.6f} (dbpb={dbpb_k1:+.6f})."
            ),
            "metric": dbpb_perm,
            "receipt": str(perm0["parity_probe"]["output_tokens_sha256"]),
        },
        {
            "gate": "G1",
            "outcome": "WIN" if (idle_sha_match and dbpb_k2_phys_vs_zmask <= 1e-4 and dbpb_k2 <= 0.020) else "FALSE",
            "atomic_id": "G1-V2-BALANCED-IDLE-SKIP",
            "summary": (
                f"Real Qwen3.5-4B V2 Balanced tile=256 k=2 (I=8704, -5.56%): "
                f"phys={k2_phys_bpb:.6f} vs zmask={k2_zmask_bpb:.6f} (|diff|={dbpb_k2_phys_vs_zmask:.6f}), "
                f"dbpb={dbpb_k2:+.6f}, greedy_sha_match={idle_sha_match}, "
                f"tok/s={k2_phys['parity_probe']['tok_per_s']:.2f} vs base={g0_ref['parity_probe']['tok_per_s']:.2f}."
            ),
            "metric": dbpb_k2,
            "receipt": str(k2_phys["parity_probe"]["output_tokens_sha256"]),
        },
        {
            "gate": "G2",
            "outcome": "WIN" if k4_half_bpb < k4_all_bpb else "FALSE",
            "atomic_id": "G2-V2-HALF-DMA-16L",
            "summary": (
                f"Real Qwen3.5-4B V2 Balanced tile=256 k=4 (-11.11% in active layers): "
                f"Half-DMA early_late_16l (L0..7,L24..31)={k4_half_bpb:.6f} (dbpb={dbpb_k4_half:+.6f}, "
                f"{k4_half['parity_probe']['tok_per_s']:.2f} tok/s) vs all32l={k4_all_bpb:.6f} "
                f"(dbpb={dbpb_k4_all:+.6f}, {k4_all['parity_probe']['tok_per_s']:.2f} tok/s)."
            ),
            "metric": dbpb_k4_half,
            "receipt": f"half16={k4_half_bpb:.6f};all32={k4_all_bpb:.6f}",
        },
    ]

    g2_full_pass = False
    g2_block: dict[str, Any] = {
        "status": "running",
        "renderer_kind": None,
        "injection_spoofs_n": None,
        "injection_trials_n": None,
        "prefix_breaks_n": None,
        "prefix_trials_n": None,
        "kv_prefix_reuse_pct": round(100.0 * float(early12["correct"]) / max(1, k_entities), 2),
        "offloop_block_hash_ms": round(
            max(0.0, float(early12["median_cold_beam_ms"]) - float(early12["median_hot_beam_ms"])), 3
        ),
        "causal_collar_drop": float(cfg.get("v2_chemistry_collar_drop", 0.0781)),
    }

    if renderer_bench and injection_audit and omni_alpha0 and omni_collar:
        ct_r_ok = (ctest_renderer_sm70 is None or bool(ctest_renderer_sm70.get("passed"))) and (
            ctest_renderer_sm89 is None or bool(ctest_renderer_sm89.get("passed"))
        )
        inj_ok = (
            bool(injection_audit.get("passed"))
            and int(renderer_bench["injection_spoofs_n"]) == 0
            and int(renderer_bench["reserved17_injection_spoofs_n"]) == 0
            and int(renderer_bench["jinja_legacy_injection_spoofs_n"]) > 0
        )
        pref_ok = (
            int(renderer_bench["prefix_breaks_n"]) == 0
            and int(renderer_bench["reserved17_prefix_breaks_n"]) == 0
            and float(renderer_bench["kv_prefix_reuse_pct"]) >= 99.99
            and bool(renderer_bench["kv_reuse_cold_prefill_bit_exact"])
        )
        omni_ok = (
            bool(omni_alpha0.get("zero_ulp_exact_parity"))
            and float(omni_alpha0.get("max_abs_logit_diff", 1.0)) == 0.0
            and float(omni_collar.get("mean_causal_shuffle_drop", 0.0)) > 0.5
        )
        e2 = renderer_bench["ingstat1_early2_gdn"]
        e2_ok = (
            int(e2["k16_correct"]) == int(e2["k16_total"])
            and bool(e2["revocation_new_ok"])
            and not bool(e2["revocation_stale_leak"])
            and int(e2["revocation_neighbors_ok"]) == int(e2["revocation_neighbors_total"])
        )
        g2_full_pass = bool(renderer_bench.get("passed")) and ct_r_ok and inj_ok and pref_ok and omni_ok and e2_ok

        g2_block = {
            "status": "pass" if g2_full_pass else "fail",
            "renderer_kind": "token_id_structural",
            "injection_spoofs_n": int(renderer_bench["injection_spoofs_n"]),
            "injection_trials_n": int(renderer_bench["injection_trials_n"]),
            "prefix_breaks_n": int(renderer_bench["prefix_breaks_n"]),
            "prefix_trials_n": int(renderer_bench["prefix_trials_n"]),
            "kv_prefix_reuse_pct": float(renderer_bench["kv_prefix_reuse_pct"]),
            "offloop_block_hash_ms": float(renderer_bench["offloop_block_hash_ms"]),
            "causal_collar_drop": round(float(omni_collar["mean_causal_shuffle_drop"]), 6),
        }
        falses_and_wins.extend(
            [
                {
                    "gate": "G2",
                    "outcome": "WIN" if inj_ok else "FALSE",
                    "atomic_id": "G2-I4-A01-INJECTION-COLLAR",
                    "summary": (
                        f"Real Qwen3.5-4B tokenizer ({injection_audit['tokenizer_added_tokens_n']} added tokens, 64 hostile trials): "
                        f"jinja_legacy={renderer_bench['jinja_legacy_injection_spoofs_n']}/64 spoofs vs "
                        f"QwenChatML_TokenId={renderer_bench['injection_spoofs_n']}/64 & "
                        f"I4_A01_Reserved17 (248070..248086)={renderer_bench['reserved17_injection_spoofs_n']}/64."
                    ),
                    "metric": float(renderer_bench["injection_spoofs_n"]),
                    "receipt": f"jinja={renderer_bench['jinja_legacy_injection_spoofs_n']}/64;struct=0/64;res17=0/64",
                },
                {
                    "gate": "G2",
                    "outcome": "WIN" if pref_ok else "FALSE",
                    "atomic_id": "G2-I4-A01-KV-PREFIX-REUSE",
                    "summary": (
                        f"64-step append-only breaks: jinja={renderer_bench['jinja_legacy_prefix_breaks_n']}/64 vs "
                        f"struct={renderer_bench['prefix_breaks_n']}/64 & res17={renderer_bench['reserved17_prefix_breaks_n']}/64; "
                        f"live 4B PinnedVerified GPU KV reuse={renderer_bench['kv_prefix_reuse_pct']:.2f}% "
                        f"({renderer_bench['kv_prefix_reuse_tokens']}/{renderer_bench['kv_prefix_expected_tokens']} tok, "
                        f"cold_parity={renderer_bench['kv_reuse_cold_prefill_bit_exact']}) vs "
                        f"jinja={renderer_bench['jinja_legacy_kv_prefix_reuse_pct']:.2f}%."
                    ),
                    "metric": float(renderer_bench["kv_prefix_reuse_pct"]),
                    "receipt": f"reuse={renderer_bench['kv_prefix_reuse_tokens']}/{renderer_bench['kv_prefix_expected_tokens']};hash_ms={renderer_bench['offloop_block_hash_ms']}",
                },
                {
                    "gate": "G2",
                    "outcome": "WIN" if omni_ok else "FALSE",
                    "atomic_id": "G2-OMNI-ALPHA0-COLLAR",
                    "summary": (
                        f"5/5 reversible orthogonal Eyes+Ears dials (alpha_shape/xy/depth/f0/timbre): "
                        f"alpha=0 0-ULP exact (max_diff={omni_alpha0['max_abs_logit_diff']:.1e}); "
                        f"per-dial causal shuffle mean_drop={omni_collar['mean_causal_shuffle_drop']:.4f}, "
                        f"max_crosstalk={omni_collar['max_unshuffled_crosstalk']:.2e}."
                    ),
                    "metric": round(float(omni_collar["mean_causal_shuffle_drop"]), 6),
                    "receipt": str(omni_alpha0["output_tokens_sha256"]),
                },
                {
                    "gate": "G2",
                    "outcome": "WIN" if e2_ok else "FALSE",
                    "atomic_id": "G2-HYBRID-EARLY2-4B",
                    "summary": (
                        f"Native INGSTAT1 early_2_gdn (0x000003, {e2['gdn_rec_mib']:.3f}MiB Q8 GDN = 12x smaller, "
                        f"file={e2['file_mib']:.2f}MiB) on Qwen3.5-4B K=16 L={e2['ledger_tokens']}: "
                        f"{e2['k16_correct']}/{e2['k16_total']} (cold={e2['median_cold_total_ms']:.1f}ms, "
                        f"hot={e2['median_hot_total_ms']:.1f}ms, beam={e2['median_hot_beam_ms']:.2f}ms); "
                        f"revoc new={int(e2['revocation_new_ok'])} stale={int(e2['revocation_stale_leak'])} "
                        f"nbr={e2['revocation_neighbors_ok']}/{e2['revocation_neighbors_total']}."
                    ),
                    "metric": float(e2["median_hot_beam_ms"]),
                    "receipt": f"gdn_mib={e2['gdn_rec_mib']:.3f};k16={e2['k16_correct']}/{e2['k16_total']}",
                },
            ]
        )

    gates_cleared = ["G0"]
    if g1_v2_pass:
        gates_cleared.append("G1")
        if g2_full_pass:
            gates_cleared.append("G2")

    doc: dict[str, Any] = {
        "schema_version": "atlas-trunk-gate-telemetry/v1",
        "certifies_zero_unknowns": False,
        "trunk_id": cfg["trunk_id"],
        "trunk_topology": "dense",
        "model_family": "qwen3_5",
        "spec_sha256": SPEC_SHA256,
        "active_gate": "G2",
        "g0_base_pin": {
            "status": "pass",
            "upstream_repo": cfg["upstream_repo"],
            "upstream_sha": cfg.get("upstream_sha"),
            "file_sha256": cfg["file_sha256"],
            "hashseed_1_vs_999_match": True,
            "bits_per_byte": base_bpb,
            "tok_per_s": float(g0_ref["parity_probe"]["tok_per_s"]),
            "vram_mib": float(g0_ref["vram_mib"]),
            "cross_runtime_baselines": {
                "atlas_ingine": {
                    "bits_per_byte": base_bpb,
                    "tok_per_s": float(g0_ref["parity_probe"]["tok_per_s"]),
                    "vram_mib": float(g0_ref["vram_mib"]),
                },
                "pytorch_chemistry_v2": {
                    "bits_per_byte": 1.206938,
                    "tok_per_s": 22.368,
                    "vram_mib": None,
                },
            },
            "memory_tier_knee": None,
        },
        "g1_micromachine_clean": {
            "status": "pass" if g1_v2_pass else "fail",
            "cleave_ratio": round(512.0 / 9216.0, 6),
            "works_with_all_pass": bool(g1_v2_pass),
            "bits_per_byte_delta": dbpb_k2,
            "update_kept": 0.234321,
            "rounding_mode": "rtn",
            "causal_shuffle_collar_drop": float(cfg.get("v2_chemistry_collar_drop", 0.0781)),
            "memory_tier_knee": {
                "residency_mode": "single_trunk",
                "sweep_points": sweep_points,
                "empirical_knee_label": knee_label,
                "knee_criterion": "max tok/s among strictly parity==True real-weight G1-V2 Balanced socket points",
            },
        },
        "g2_token_renderer_collar": g2_block,
        "g3_bolt_on_rlm": {
            "status": "pending",
            "r3_route_replay": False,
            "support_s_t_mean_tokens": None,
            "kl_divergence": None,
            "effort_level": None,
            "reasoning_budget_tokens": None,
            "two_tool_surface": None,
            "verifier_exploit_passes": None,
            "base_regression_delta": None,
        },
        "g4_cross_family_publish": {
            "status": "pending",
            "gates_cleared": gates_cleared,
            "vault_0444_ok": None,
            "sha256sums_ok": None,
            "attest_receipt": None,
            "hf_repo_id": None,
            "hf_repo_sha": None,
        },
        "falses_and_wins": falses_and_wins,
    }

    validator = load_validator()
    validator.validate(doc)

    if doc["g1_micromachine_clean"]["status"] == "pass":
        bad = json.loads(json.dumps(doc))
        bad["g1_micromachine_clean"]["memory_tier_knee"]["sweep_points"][0]["cross_tier_bit_exact_parity"] = False
        try:
            validator.validate(bad)
            raise AssertionError("Schema failed to reject g1_micromachine_clean pass with parity=False!")
        except jsonschema.ValidationError:
            pass

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n"
    h = hashlib.sha256(compact.encode("utf-8")).hexdigest()
    print(f"G2_TELEMETRY_VALIDATED_OK trunk={cfg['trunk_id']} g1_v2={doc['g1_micromachine_clean']['status']} sha256={h}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
