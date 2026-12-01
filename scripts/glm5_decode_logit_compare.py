#!/usr/bin/env python3
"""Standalone CPU comparator for #834 65+14 greedy-decode first-divergence logit traces.

Compares matched finite FP32 vocabulary rows captured during the existing 64+1 prefill +
cached single-token greedy decode loop (steps 0..14; target divergent decision at index 14:
9514 ' Core' vs 22024 ' Problem') between a pinned oracle capture and native ingine arms
(C0, C3, C4, and gated C5).

This trace is strictly distinct from the missing 127-position teacher-forced NL prompt
reference (22f635d13b225b2f8332631857922c254905fd776b460b7e9854120db98ee7bb), does not
qualify Stage 2B, and explicitly labels host/runtime provenance and epistemic caveats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys
from typing import Any

import numpy as np


PINNED_PROMPT_65_SHA256 = "d37632724b2134853ca582d30f36d2ed7ba5e95af75f24bbdb296ded9b410c7d"
PINNED_GEN_14_TOKENS = [2, 14503, 9282, 1268, 32013, 356, 11823, 369, 71246, 6050, 36, 271, 565, 576]
PINNED_GEN_14_SHA256 = "d07d5636d7c49559765b9e3f02484cffcd53f7af7fdf9ccc0beb18791c947334"
PINNED_COMMON_SEQ_79_SHA256 = "9d77ea09c3f4366c28bedcc711b3115c69e2fbd002821692b2493024cb750042"
MISSING_NL_REF_LOGITS_SHA256 = "22f635d13b225b2f8332631857922c254905fd776b460b7e9854120db98ee7bb"

DEFAULT_CANDIDATE_A = 9514   # ' Core'
DEFAULT_CANDIDATE_B = 22024  # ' Problem'
DEFAULT_VOCAB_SIZE = 154880
DEFAULT_STEPS = 15
DEFAULT_TARGET_STEP = 14


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_i32_list(values: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(values)}i", *values)).hexdigest()


def read_i32_file(path: pathlib.Path) -> list[int]:
    raw = path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"i32 file length not divisible by 4: {path} ({len(raw)} bytes)")
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def load_f32_matrix(path: pathlib.Path, steps: int, vocab_size: int) -> np.ndarray:
    expected_bytes = steps * vocab_size * 4
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"f32 matrix byte size mismatch for {path}: got {actual_bytes}, expected {expected_bytes} "
            f"({steps}x{vocab_size}x4)"
        )
    arr = np.fromfile(path, dtype="<f4").reshape(steps, vocab_size)
    if not np.all(np.isfinite(arr)):
        non_finite = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValueError(f"non-finite FP32 logits in {path}: {non_finite} non-finite elements")
    return arr


def load_vocab_decoder(tokenizer_json: pathlib.Path | None) -> dict[int, str]:
    if tokenizer_json is None:
        return {}
    doc = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab = doc.get("model", {}).get("vocab", {})
    inv: dict[int, str] = {}
    for tok_str, tok_id in vocab.items():
        inv[int(tok_id)] = str(tok_str)
    for added in doc.get("added_tokens", []):
        if "id" in added and "content" in added:
            inv[int(added["id"])] = str(added["content"])
    return inv


def stable_log_softmax_f64(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = row.astype(np.float64, copy=False)
    m = float(np.max(x))
    shifted = x - m
    exp_x = np.exp(shifted)
    sum_exp = float(np.sum(exp_x))
    log_z = math.log(sum_exp)
    log_p = shifted - log_z
    p = exp_x / sum_exp
    return log_p, p


def strict_gt_argmax(row: np.ndarray) -> int:
    # Matches C++ `if (v == 0 || x > best_v)` lowest-index tie-breaking semantics.
    return int(np.argmax(row))


def strict_rank_1indexed(row: np.ndarray, token_id: int) -> int:
    val = float(row[token_id])
    strictly_greater = int(np.count_nonzero(row > val))
    tied_earlier = int(np.count_nonzero(row[:token_id] == val))
    return strictly_greater + tied_earlier + 1


def summarize_logit_row(
    row: np.ndarray,
    candidate_a: int,
    candidate_b: int,
    inv_vocab: dict[int, str],
    top_k: int = 10,
) -> dict[str, Any]:
    if row.ndim != 1 or not np.all(np.isfinite(row)):
        raise ValueError("summarize_logit_row requires a 1D finite FP32 vector")
    vocab_size = int(row.shape[0])
    if not (0 <= candidate_a < vocab_size and 0 <= candidate_b < vocab_size):
        raise ValueError(f"candidate IDs out of range [0, {vocab_size}): {candidate_a}, {candidate_b}")

    _, probs = stable_log_softmax_f64(row)
    # Sort descending by value, ascending by token_id on ties (matches strict_gt_argmax).
    k = min(top_k, vocab_size)
    part = np.argpartition(-row, k - 1)[:k]
    top_ids = sorted([int(i) for i in part], key=lambda idx: (-float(row[idx]), idx))

    argmax_id = top_ids[0]
    second_id = top_ids[1] if len(top_ids) > 1 else top_ids[0]
    logit_a = float(row[candidate_a])
    logit_b = float(row[candidate_b])
    prob_a = float(probs[candidate_a])
    prob_b = float(probs[candidate_b])

    top_table = [
        {
            "rank": r + 1,
            "token_id": tid,
            "token_text": inv_vocab.get(tid, f"<id:{tid}>"),
            "logit": float(row[tid]),
            "prob": float(probs[tid]),
        }
        for r, tid in enumerate(top_ids)
    ]

    return {
        "vocab_size": vocab_size,
        "row_sha256": hashlib.sha256(np.ascontiguousarray(row, dtype="<f4").tobytes()).hexdigest(),
        "argmax_id": argmax_id,
        "argmax_text": inv_vocab.get(argmax_id, f"<id:{argmax_id}>"),
        "argmax_logit": float(row[argmax_id]),
        "second_id": second_id,
        "second_text": inv_vocab.get(second_id, f"<id:{second_id}>"),
        "second_logit": float(row[second_id]),
        "top1_minus_top2_margin": float(row[argmax_id]) - float(row[second_id]),
        "candidate_a_id": candidate_a,
        "candidate_a_text": inv_vocab.get(candidate_a, f"<id:{candidate_a}>"),
        "candidate_a_logit": logit_a,
        "candidate_a_rank": strict_rank_1indexed(row, candidate_a),
        "candidate_a_prob": prob_a,
        "candidate_b_id": candidate_b,
        "candidate_b_text": inv_vocab.get(candidate_b, f"<id:{candidate_b}>"),
        "candidate_b_logit": logit_b,
        "candidate_b_rank": strict_rank_1indexed(row, candidate_b),
        "candidate_b_prob": prob_b,
        "margin_a_minus_b": logit_a - logit_b,
        "margin_b_minus_a": logit_b - logit_a,
        "prob_ratio_a_over_b": (prob_a / prob_b) if prob_b > 0.0 else float("inf"),
        "top10": top_table,
    }


def compare_logit_rows(
    ref_row: np.ndarray,
    got_row: np.ndarray,
    candidate_a: int,
    candidate_b: int,
    top_k: int = 10,
) -> dict[str, Any]:
    if ref_row.shape != got_row.shape or ref_row.ndim != 1:
        raise ValueError(f"row shape mismatch: {ref_row.shape} vs {got_row.shape}")
    if not (np.all(np.isfinite(ref_row)) and np.all(np.isfinite(got_row))):
        raise ValueError("non-finite logits in compare_logit_rows")

    ref64 = ref_row.astype(np.float64)
    got64 = got_row.astype(np.float64)
    diff = got64 - ref64
    abs_diff = np.abs(diff)

    ref_norm = float(np.linalg.norm(ref64))
    got_norm = float(np.linalg.norm(got64))
    cosine = float(np.dot(ref64, got64) / (ref_norm * got_norm)) if (ref_norm > 0.0 and got_norm > 0.0) else 0.0

    log_p_ref, p_ref = stable_log_softmax_f64(ref_row)
    log_p_got, p_got = stable_log_softmax_f64(got_row)
    kl_ref_to_got = float(np.sum(p_ref * (log_p_ref - log_p_got)))
    kl_got_to_ref = float(np.sum(p_got * (log_p_got - log_p_ref)))
    m_prob = 0.5 * (p_ref + p_got)
    # Guard log(0) safely with np.where on positive entries.
    log_m = np.where(m_prob > 0.0, np.log(np.where(m_prob > 0.0, m_prob, 1.0)), 0.0)
    js_div = 0.5 * float(
        np.sum(np.where(p_ref > 0.0, p_ref * (log_p_ref - log_m), 0.0))
        + np.sum(np.where(p_got > 0.0, p_got * (log_p_got - log_m), 0.0))
    )

    k = min(top_k, int(ref_row.shape[0]))
    ref_top = set(int(i) for i in np.argpartition(-ref_row, k - 1)[:k])
    got_top = set(int(i) for i in np.argpartition(-got_row, k - 1)[:k])

    ref_a = float(ref_row[candidate_a])
    ref_b = float(ref_row[candidate_b])
    got_a = float(got_row[candidate_a])
    got_b = float(got_row[candidate_b])
    ref_margin = ref_a - ref_b
    got_margin = got_a - got_b

    return {
        "vocab_size": int(ref_row.shape[0]),
        "candidate_a_id": candidate_a,
        "candidate_b_id": candidate_b,
        "ref_candidate_a_logit": ref_a,
        "got_candidate_a_logit": got_a,
        "delta_candidate_a_logit": got_a - ref_a,
        "ref_candidate_b_logit": ref_b,
        "got_candidate_b_logit": got_b,
        "delta_candidate_b_logit": got_b - ref_b,
        "ref_margin_a_minus_b": ref_margin,
        "got_margin_a_minus_b": got_margin,
        "delta_margin_a_minus_b": got_margin - ref_margin,
        "argmax_ref": strict_gt_argmax(ref_row),
        "argmax_got": strict_gt_argmax(got_row),
        "top1_agree": strict_gt_argmax(ref_row) == strict_gt_argmax(got_row),
        "top10_overlap_count": len(ref_top & got_top),
        "median_abs_diff": float(np.median(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "p99_abs_diff": float(np.percentile(abs_diff, 99.0)),
        "max_abs_diff": float(np.max(abs_diff)),
        "rmse": float(math.sqrt(float(np.mean(diff * diff)))),
        "cosine_similarity": cosine,
        "kl_ref_to_got": max(0.0, kl_ref_to_got),
        "kl_got_to_ref": max(0.0, kl_got_to_ref),
        "js_divergence": max(0.0, js_div),
    }


def verify_and_compare_captures(
    *,
    oracle_dir: pathlib.Path,
    native_dir: pathlib.Path,
    tokenizer_json: pathlib.Path | None = None,
    oracle_provenance: dict[str, Any] | None = None,
    native_provenance: dict[str, Any] | None = None,
    expected_r2_report: pathlib.Path | None = None,
    expected_oracle_64tok_sha256: str = "87fb2bc1f4459955f3e18d1d999b6de994bd3bec953201392e2596d7f92feec6",
    expected_native_c0_64tok_sha256: str = "e59377bf0da17dcd4ddc6561bed51ec33c037793b2246b93821633fb86d32bdd",
    expected_native_c3_64tok_sha256: str = "02e85cc818bad72a777ff9d49e3a6a5840e40f6be4f133a6d6d36ccd77ccfcfe",
    expected_prompt_65_sha256: str = PINNED_PROMPT_65_SHA256,
    expected_gen_prefix: list[int] | None = None,
    expected_common_seq_sha256: str = PINNED_COMMON_SEQ_79_SHA256,
    steps: int = DEFAULT_STEPS,
    target_step: int = DEFAULT_TARGET_STEP,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    candidate_a: int = DEFAULT_CANDIDATE_A,
    candidate_b: int = DEFAULT_CANDIDATE_B,
) -> dict[str, Any]:
    errors: list[str] = []
    gen_prefix = list(PINNED_GEN_14_TOKENS if expected_gen_prefix is None else expected_gen_prefix)
    prefix_len = len(gen_prefix)
    if target_step < 0 or target_step >= steps:
        raise ValueError(f"target_step {target_step} out of range [0, {steps})")
    if prefix_len > target_step:
        raise ValueError(f"gen_prefix len {prefix_len} exceeds target_step {target_step}")

    # Load oracle files
    ora_man_path = oracle_dir / "reference_manifest.json"
    ora_prompt_path = oracle_dir / "prompt_ids.i32"
    ora_greedy_path = oracle_dir / "reference_greedy_tokens.i32"
    ora_counts_path = oracle_dir / "oracle_counts_f32_nommvq.json"
    if not ora_man_path.is_file():
        raise FileNotFoundError(f"missing oracle reference_manifest.json: {ora_man_path}")
    ora_man = json.loads(ora_man_path.read_text(encoding="utf-8"))
    ora_prompt = read_i32_file(ora_prompt_path)
    ora_greedy = read_i32_file(ora_greedy_path)
    ora_counts = json.loads(ora_counts_path.read_text(encoding="utf-8")) if ora_counts_path.is_file() else {}

    greedy_prefix_tokens = int(ora_man.get("greedy_prefix_tokens", 65))
    prompt_prefix = ora_prompt[:greedy_prefix_tokens]
    got_prompt_65_sha = sha256_i32_list(prompt_prefix)
    if got_prompt_65_sha != expected_prompt_65_sha256:
        errors.append(f"prompt_65_sha256_mismatch:{got_prompt_65_sha}!={expected_prompt_65_sha256}")

    got_common_seq_sha = sha256_i32_list(prompt_prefix + gen_prefix)
    if got_common_seq_sha != expected_common_seq_sha256:
        errors.append(f"common_seq_sha256_mismatch:{got_common_seq_sha}!={expected_common_seq_sha256}")

    ora_greedy_sha = sha256_file(ora_greedy_path)
    if ora_man.get("reference_greedy_tokens_sha256") != ora_greedy_sha:
        errors.append("oracle_manifest_greedy_sha256_mismatch")
    if expected_oracle_64tok_sha256 and ora_greedy_sha != expected_oracle_64tok_sha256:
        errors.append(f"oracle_64tok_control_mismatch:{ora_greedy_sha}!={expected_oracle_64tok_sha256}")

    # Verify oracle dispatch counts if present
    if ora_counts:
        if ora_counts.get("patch_id") != "realugbun_diag_no_mmvq_v1":
            errors.append(f"oracle_bad_patch_id:{ora_counts.get('patch_id')}")
        if ora_counts.get("cublas_compute_type_env") != "f32" or ora_counts.get("no_mmvq_env") is not True:
            errors.append("oracle_not_f32_nommvq")
        if (
            ora_counts.get("mmvq_total_calls") != 0
            or ora_counts.get("cublas_bf16_calls") != 0
            or ora_counts.get("cublas_f16_calls") != 0
        ):
            errors.append("oracle_nonzero_mmvq_or_bf16_f16_calls")

    ora_dlog_rel = ora_man.get("greedy_decode_logits_file", "")
    ora_dlog_path = oracle_dir / ora_dlog_rel if ora_dlog_rel else (oracle_dir / "reference_greedy_decode_logits.f32")
    if not ora_dlog_path.is_file():
        raise FileNotFoundError(f"missing oracle decode logits file: {ora_dlog_path}")
    ora_dlog_sha = sha256_file(ora_dlog_path)
    if ora_man.get("greedy_decode_logits_sha256") != ora_dlog_sha:
        errors.append(
            f"oracle_decode_logits_sha256_mismatch:{ora_dlog_sha}!={ora_man.get('greedy_decode_logits_sha256')}"
        )
    if int(ora_man.get("greedy_decode_logits_steps", -1)) != steps:
        errors.append(f"oracle_decode_logits_steps_mismatch:{ora_man.get('greedy_decode_logits_steps')}!={steps}")
    if ora_man.get("greedy_decode_common_seq_sha256") != expected_common_seq_sha256:
        errors.append(
            f"oracle_manifest_common_seq_sha256_mismatch:{ora_man.get('greedy_decode_common_seq_sha256')}!={expected_common_seq_sha256}"
        )

    ora_mat = load_f32_matrix(ora_dlog_path, steps, vocab_size)
    for s in range(steps):
        am = strict_gt_argmax(ora_mat[s])
        if am != ora_greedy[s]:
            errors.append(f"oracle_step_{s}_argmax_vs_greedy_mismatch:{am}!={ora_greedy[s]}")
        if s < prefix_len and am != gen_prefix[s]:
            errors.append(f"oracle_prefix_step_{s}_mismatch:{am}!={gen_prefix[s]}")

    # Load native files
    nat_cr_path = native_dir / "causal_replay_report.json"
    nat_g2_path = native_dir / "gate2_causal_smoke.json"
    nat_ver_path = native_dir / "v2_verification.json"
    nat_cr = json.loads(nat_cr_path.read_text(encoding="utf-8"))
    nat_g2 = json.loads(nat_g2_path.read_text(encoding="utf-8"))
    nat_ver = json.loads(nat_ver_path.read_text(encoding="utf-8"))

    if nat_g2.get("qualified") is not False:
        errors.append(f"native_gate2_unexpected_qualified:{nat_g2.get('qualified')}")
    if nat_g2.get("causal_replay_only") is not True or nat_g2.get("causal_replay_executed") is not True:
        errors.append("native_gate2_missing_causal_replay_only_flags")
    if nat_g2.get("total_failures") != 0:
        errors.append(f"native_gate2_nonzero_failures:{nat_g2.get('total_failures')}")
    if nat_ver.get("verified") is not True or nat_ver.get("errors"):
        errors.append(f"native_v2_verifier_failed:{nat_ver.get('errors')}")

    # Cross-check against archived r2 report if provided
    r2_checks: dict[str, Any] = {"checked": False}
    if expected_r2_report is not None:
        r2_doc = json.loads(expected_r2_report.read_text(encoding="utf-8"))
        r2_checks = {"checked": True, "r2_report_path": str(expected_r2_report), "matches": {}}
        for top_key in [
            "control_native_routing_sha256",
            "c0_greedy_sha256",
            "c3_paired_control_routing_sha256",
            "c3_paired_control_mismatch_signature_sha256",
            "c3_paired_control_greedy_sha256",
        ]:
            ok = nat_cr.get(top_key) == r2_doc.get(top_key)
            r2_checks["matches"][top_key] = ok
            if not ok:
                errors.append(f"r2_repro_mismatch:{top_key}:{nat_cr.get(top_key)}!={r2_doc.get(top_key)}")
        r2_exp2 = r2_doc.get("experiment_2_causal_route_imposition", {})
        nat_exp2 = nat_cr.get("experiment_2_causal_route_imposition", {})
        for arm_id in r2_exp2:
            if arm_id not in nat_exp2:
                errors.append(f"r2_repro_missing_arm:{arm_id}")
                continue
            ok_eval = (
                nat_exp2[arm_id].get("nl_logit_parity", {}).get("eval_logits_sha256")
                == r2_exp2[arm_id].get("nl_logit_parity", {}).get("eval_logits_sha256")
            )
            ok_greedy = (
                nat_exp2[arm_id].get("greedy_64tok_parity", {}).get("greedy_tokens_sha256")
                == r2_exp2[arm_id].get("greedy_64tok_parity", {}).get("greedy_tokens_sha256")
            )
            r2_checks["matches"][f"{arm_id}.eval_logits_sha256"] = ok_eval
            r2_checks["matches"][f"{arm_id}.greedy_tokens_sha256"] = ok_greedy
            if not ok_eval:
                errors.append(f"r2_repro_eval_logits_mismatch:{arm_id}")
            if not ok_greedy:
                errors.append(f"r2_repro_greedy_mismatch:{arm_id}")

    inv_vocab = load_vocab_decoder(tokenizer_json)

    # Load native arm decode logit matrices
    exp2 = nat_cr.get("experiment_2_causal_route_imposition", {})
    arm_order = [
        "C0_control_free",
        "C3_paired_control_l11_pos5_pos14_ids",
        "C4_impose_c3_plus_l20_pos8_ids",
        "C5_impose_c4_plus_l41_pos5_ids",
    ]
    native_mats: dict[str, np.ndarray] = {}
    native_meta: dict[str, dict[str, Any]] = {}

    for arm_id in arm_order:
        if arm_id not in exp2:
            errors.append(f"missing_native_arm:{arm_id}")
            continue
        arm_doc = exp2[arm_id]
        gp = arm_doc.get("greedy_64tok_parity", {})
        arm_greedy = gp.get("generated_token_ids", [])
        arm_greedy_sha = gp.get("greedy_tokens_sha256", "")
        if arm_id == "C0_control_free" and expected_native_c0_64tok_sha256 and arm_greedy_sha != expected_native_c0_64tok_sha256:
            errors.append(f"native_c0_64tok_mismatch:{arm_greedy_sha}!={expected_native_c0_64tok_sha256}")
        if arm_id != "C0_control_free" and expected_native_c3_64tok_sha256 and arm_greedy_sha != expected_native_c3_64tok_sha256:
            errors.append(f"native_{arm_id}_64tok_mismatch:{arm_greedy_sha}!={expected_native_c3_64tok_sha256}")

        cap = gp.get("decode_logits_capture")
        if not isinstance(cap, dict) or cap.get("exported") is not True:
            errors.append(f"missing_native_decode_logits_capture:{arm_id}")
            continue
        f_raw = pathlib.Path(cap["file"])
        arm_path = f_raw if f_raw.is_absolute() else (native_dir / f_raw)
        if not arm_path.is_file():
            errors.append(f"missing_native_decode_logits_file:{arm_id}:{arm_path}")
            continue
        got_sha = sha256_file(arm_path)
        if cap.get("sha256") != got_sha:
            errors.append(f"native_decode_logits_sha256_mismatch:{arm_id}:{got_sha}!={cap.get('sha256')}")
        if int(cap.get("steps", -1)) != steps:
            errors.append(f"native_decode_logits_steps_mismatch:{arm_id}:{cap.get('steps')}!={steps}")
        if cap.get("common_seq_sha256") != expected_common_seq_sha256:
            errors.append(
                f"native_common_seq_sha256_mismatch:{arm_id}:{cap.get('common_seq_sha256')}!={expected_common_seq_sha256}"
            )
        mat = load_f32_matrix(arm_path, steps, vocab_size)
        for s in range(steps):
            am = strict_gt_argmax(mat[s])
            if s < len(arm_greedy) and am != arm_greedy[s]:
                errors.append(f"native_{arm_id}_step_{s}_argmax_vs_greedy_mismatch:{am}!={arm_greedy[s]}")
            if s < prefix_len and am != gen_prefix[s]:
                errors.append(f"native_{arm_id}_prefix_step_{s}_mismatch:{am}!={gen_prefix[s]}")
        native_mats[arm_id] = mat
        native_meta[arm_id] = {
            "file": str(arm_path),
            "sha256": got_sha,
            "greedy_64tok_sha256": arm_greedy_sha,
            "eval_logits_sha256": arm_doc.get("nl_logit_parity", {}).get("eval_logits_sha256", ""),
            "prefill_chunk_schedule": cap.get("prefill_chunk_schedule"),
            "cached_single_token_advances": cap.get("cached_single_token_advances"),
        }

    # Summarize step-14 vectors and full-vocab comparisons
    step14_summaries: dict[str, Any] = {
        "oracle_local_cuda13_1": summarize_logit_row(
            ora_mat[target_step], candidate_a, candidate_b, inv_vocab, top_k=10
        )
    }
    for arm_id, mat in native_mats.items():
        step14_summaries[arm_id] = summarize_logit_row(
            mat[target_step], candidate_a, candidate_b, inv_vocab, top_k=10
        )

    step14_vs_oracle: dict[str, Any] = {}
    per_step_vs_oracle: dict[str, list[dict[str, Any]]] = {}
    for arm_id, mat in native_mats.items():
        step14_vs_oracle[arm_id] = compare_logit_rows(
            ora_mat[target_step], mat[target_step], candidate_a, candidate_b, top_k=10
        )
        traj = []
        for s in range(steps):
            cmp_s = compare_logit_rows(ora_mat[s], mat[s], candidate_a, candidate_b, top_k=10)
            ora_sum_s = summarize_logit_row(ora_mat[s], candidate_a, candidate_b, inv_vocab, top_k=2)
            nat_sum_s = summarize_logit_row(mat[s], candidate_a, candidate_b, inv_vocab, top_k=2)
            traj.append(
                {
                    "step": s,
                    "seq_pos": greedy_prefix_tokens + s,
                    "argmax_oracle": cmp_s["argmax_ref"],
                    "argmax_native": cmp_s["argmax_got"],
                    "top1_agree": cmp_s["top1_agree"],
                    "oracle_top1_minus_top2": ora_sum_s["top1_minus_top2_margin"],
                    "native_top1_minus_top2": nat_sum_s["top1_minus_top2_margin"],
                    "median_abs_diff": cmp_s["median_abs_diff"],
                    "max_abs_diff": cmp_s["max_abs_diff"],
                    "cosine_similarity": cmp_s["cosine_similarity"],
                    "kl_oracle_to_native": cmp_s["kl_ref_to_got"],
                }
            )
        per_step_vs_oracle[arm_id] = traj

    inter_arm_step14: dict[str, Any] = {}
    for a_name, b_name in [
        ("C0_control_free", "C3_paired_control_l11_pos5_pos14_ids"),
        ("C3_paired_control_l11_pos5_pos14_ids", "C4_impose_c3_plus_l20_pos8_ids"),
        ("C4_impose_c3_plus_l20_pos8_ids", "C5_impose_c4_plus_l41_pos5_ids"),
        ("C0_control_free", "C5_impose_c4_plus_l41_pos5_ids"),
    ]:
        if a_name in native_mats and b_name in native_mats:
            inter_arm_step14[f"{b_name}_vs_{a_name}"] = compare_logit_rows(
                native_mats[a_name][target_step],
                native_mats[b_name][target_step],
                candidate_a,
                candidate_b,
                top_k=10,
            )

    return {
        "schema_version": 1,
        "report_id": "glm5_stage2b_decode_trace_index14_comparison",
        "verified": len(errors) == 0,
        "errors": errors,
        "stage2b_qualified": False,
        "qualification_status": "UNQUALIFIED_DIAGNOSTIC_ONLY",
        "distinct_from_missing_127pos_nl_reference": True,
        "missing_127pos_nl_reference_logits_sha256": MISSING_NL_REF_LOGITS_SHA256,
        "decode_trace_contract": {
            "prefill_tokens": greedy_prefix_tokens,
            "prefill_chunk_schedule": ora_man.get("greedy_decode_prefill_chunk_schedule", [64, 1]),
            "cached_single_token_advances_before_target": target_step,
            "captured_steps": steps,
            "target_step_index": target_step,
            "target_predicted_seq_pos": greedy_prefix_tokens + target_step,
            "vocab_size": vocab_size,
            "prompt_65_sha256": got_prompt_65_sha,
            "gen_prefix_tokens": gen_prefix,
            "gen_prefix_sha256": sha256_i32_list(gen_prefix),
            "common_seq_tokens_count": len(prompt_prefix) + len(gen_prefix),
            "common_seq_sha256": got_common_seq_sha,
            "candidate_a_id": candidate_a,
            "candidate_a_text": inv_vocab.get(candidate_a, f"<id:{candidate_a}>"),
            "candidate_b_id": candidate_b,
            "candidate_b_text": inv_vocab.get(candidate_b, f"<id:{candidate_b}>"),
        },
        "host_and_runtime_provenance": {
            "oracle": {
                "runtime_id": ora_man.get("runtime_id", ""),
                "oracle_revision": ora_man.get("oracle_revision", ""),
                "checkpoint_manifest_sha256": ora_man.get("checkpoint_manifest_sha256", ""),
                "reference_greedy_tokens_sha256": ora_greedy_sha,
                "decode_logits_file": str(ora_dlog_path),
                "decode_logits_sha256": ora_dlog_sha,
                "dispatch_counts": ora_counts,
                "provenance": oracle_provenance or {},
            },
            "native": {
                "checkpoint_manifest_sha256": nat_cr.get("checkpoint_manifest_sha256", ""),
                "profile": nat_cr.get("profile", ""),
                "execution_mode": nat_cr.get("execution_mode", ""),
                "arms": native_meta,
                "provenance": native_provenance or {},
            },
        },
        "r2_reproduction_check": r2_checks,
        "target_step_summaries": step14_summaries,
        "target_step_native_vs_oracle": step14_vs_oracle,
        "target_step_inter_arm": inter_arm_step14,
        "per_step_trajectory_vs_oracle": per_step_vs_oracle,
        "epistemic_caveats": [
            "This 65+14 cached single-token decode trace is distinct from the missing 127-position teacher-forced NL prompt reference (22f635d13b225b2f8332631857922c254905fd776b460b7e9854120db98ee7bb).",
            "Matching archived Pass A hashes and 64-token greedy token IDs does not establish identical unrecorded decode logits or isolate cuBLAS as the cause of the CUDA 12.8.1 vs CUDA 13.1 oracle split.",
            "All measurements in this report are labeled by host, CUDA toolkit, driver, and linked runtime versions; Stage 2B remains unqualified, the reader patch remains deferred, and any paid CUDA 12.8.1 capture requires a separate decision.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare matched #834 65+14 greedy decode step logits (index 14).")
    ap.add_argument("--oracle-dir", type=pathlib.Path, required=True)
    ap.add_argument("--native-dir", type=pathlib.Path, required=True)
    ap.add_argument("--tokenizer-json", type=pathlib.Path, default=None)
    ap.add_argument("--oracle-provenance-json", type=pathlib.Path, default=None)
    ap.add_argument("--native-provenance-json", type=pathlib.Path, default=None)
    ap.add_argument("--expected-r2-report", type=pathlib.Path, default=None)
    ap.add_argument(
        "--expected-oracle-64tok-sha256",
        default="87fb2bc1f4459955f3e18d1d999b6de994bd3bec953201392e2596d7f92feec6",
    )
    ap.add_argument(
        "--expected-native-c0-64tok-sha256",
        default="e59377bf0da17dcd4ddc6561bed51ec33c037793b2246b93821633fb86d32bdd",
    )
    ap.add_argument(
        "--expected-native-c3-64tok-sha256",
        default="02e85cc818bad72a777ff9d49e3a6a5840e40f6be4f133a6d6d36ccd77ccfcfe",
    )
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--target-step", type=int, default=DEFAULT_TARGET_STEP)
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    ap.add_argument("--candidate-a", type=int, default=DEFAULT_CANDIDATE_A)
    ap.add_argument("--candidate-b", type=int, default=DEFAULT_CANDIDATE_B)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)

    ora_prov = (
        json.loads(args.oracle_provenance_json.read_text(encoding="utf-8"))
        if args.oracle_provenance_json is not None and args.oracle_provenance_json.is_file()
        else None
    )
    nat_prov = (
        json.loads(args.native_provenance_json.read_text(encoding="utf-8"))
        if args.native_provenance_json is not None and args.native_provenance_json.is_file()
        else None
    )

    res = verify_and_compare_captures(
        oracle_dir=args.oracle_dir,
        native_dir=args.native_dir,
        tokenizer_json=args.tokenizer_json,
        oracle_provenance=ora_prov,
        native_provenance=nat_prov,
        expected_r2_report=args.expected_r2_report,
        expected_oracle_64tok_sha256=args.expected_oracle_64tok_sha256,
        expected_native_c0_64tok_sha256=args.expected_native_c0_64tok_sha256,
        expected_native_c3_64tok_sha256=args.expected_native_c3_64tok_sha256,
        steps=args.steps,
        target_step=args.target_step,
        vocab_size=args.vocab_size,
        candidate_a=args.candidate_a,
        candidate_b=args.candidate_b,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(
        json.dumps(
            {
                "verified": res["verified"],
                "errors": res["errors"],
                "stage2b_qualified": res["stage2b_qualified"],
                "oracle_idx14_margin_a_minus_b": res["target_step_summaries"]["oracle_local_cuda13_1"][
                    "margin_a_minus_b"
                ],
                "native_vs_oracle_idx14": {
                    k: {
                        "got_margin_a_minus_b": v["got_margin_a_minus_b"],
                        "delta_margin_a_minus_b": v["delta_margin_a_minus_b"],
                        "median_abs_diff": v["median_abs_diff"],
                        "cosine_similarity": v["cosine_similarity"],
                        "kl_ref_to_got": v["kl_ref_to_got"],
                        "top1_agree": v["top1_agree"],
                    }
                    for k, v in res["target_step_native_vs_oracle"].items()
                },
            },
            indent=2,
        )
    )
    return 0 if res["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
