#!/usr/bin/env python3
"""Unit and regression tests for glm5_decode_logit_compare.py (CPU-only, synthetic fixtures)."""

from __future__ import annotations

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import glm5_decode_logit_compare as dlc


def _write_i32(path: pathlib.Path, vals: list[int]) -> None:
    path.write_bytes(struct.pack(f"<{len(vals)}i", *vals))


def _write_f32(path: pathlib.Path, arr: np.ndarray) -> None:
    np.ascontiguousarray(arr, dtype="<f4").tofile(path)


class TestDecodeLogitCompare(unittest.TestCase):
    def _build_synthetic_fixture(self, root: pathlib.Path, vocab: int = 32, steps: int = 5, target_step: int = 4):
        ora_dir = root / "oracle"
        nat_dir = root / "native"
        dlog_dir = nat_dir / "decode_logits"
        ora_dir.mkdir(parents=True)
        dlog_dir.mkdir(parents=True)

        prompt_65 = list(range(100, 165))
        prompt_128 = prompt_65 + list(range(200, 263))
        gen_prefix = [2, 5, 7, 11]  # length == target_step (4)
        cand_a, cand_b = 13, 19

        _write_i32(ora_dir / "prompt_ids.i32", prompt_128)
        prompt_65_sha = dlc.sha256_i32_list(prompt_65)
        common_seq_sha = dlc.sha256_i32_list(prompt_65 + gen_prefix)

        # Build deterministic finite FP32 matrices with exact argmax at steps 0..3 == gen_prefix
        rng = np.random.default_rng(12345)
        ora_mat = rng.normal(0.0, 0.5, size=(steps, vocab)).astype(np.float32)
        for s, tok in enumerate(gen_prefix):
            ora_mat[s, tok] = 5.0
        ora_mat[target_step, cand_a] = 4.20
        ora_mat[target_step, cand_b] = 4.10

        ora_greedy = gen_prefix + [cand_a] + [1] * (64 - steps)
        _write_i32(ora_dir / "reference_greedy_tokens.i32", ora_greedy)
        ora_greedy_sha = dlc.sha256_file(ora_dir / "reference_greedy_tokens.i32")

        ora_dlog_path = ora_dir / "reference_greedy_decode_logits.f32"
        _write_f32(ora_dlog_path, ora_mat)
        ora_dlog_sha = dlc.sha256_file(ora_dlog_path)

        (ora_dir / "oracle_counts_f32_nommvq.json").write_text(
            json.dumps(
                {
                    "patch_id": "realugbun_diag_no_mmvq_v1",
                    "cublas_compute_type_env": "f32",
                    "no_mmvq_env": True,
                    "mmvq_total_calls": 0,
                    "cublas_bf16_calls": 0,
                    "cublas_f16_calls": 0,
                }
            ),
            encoding="utf-8",
        )
        (ora_dir / "reference_manifest.json").write_text(
            json.dumps(
                {
                    "runtime_id": "synthetic_oracle_cuda13_1",
                    "oracle_revision": "2eb2530ec4da95453e8ea7d68f937da174dfe799",
                    "checkpoint_manifest_sha256": "a" * 64,
                    "greedy_prefix_tokens": 65,
                    "greedy_decode_tokens": 64,
                    "reference_greedy_tokens_sha256": ora_greedy_sha,
                    "greedy_decode_logits_file": "reference_greedy_decode_logits.f32",
                    "greedy_decode_logits_sha256": ora_dlog_sha,
                    "greedy_decode_logits_steps": steps,
                    "greedy_decode_prefill_chunk_schedule": [64, 1],
                    "greedy_decode_common_seq_sha256": common_seq_sha,
                }
            ),
            encoding="utf-8",
        )

        # Build native arms C0, C3, C4, C5
        arms = [
            "C0_control_free",
            "C3_paired_control_l11_pos5_pos14_ids",
            "C4_impose_c3_plus_l20_pos8_ids",
            "C5_impose_c4_plus_l41_pos5_ids",
        ]
        c0_greedy = gen_prefix + [cand_a] + [3] * (64 - steps)
        c3_greedy = gen_prefix + [cand_a] + [4] * (64 - steps)
        c0_greedy_sha = dlc.sha256_i32_list(c0_greedy)
        c3_greedy_sha = dlc.sha256_i32_list(c3_greedy)

        exp2 = {}
        for idx, arm_id in enumerate(arms):
            mat = ora_mat.copy()
            mat += np.float32(0.02 * (idx + 1))
            mat[target_step, cand_a] = np.float32(4.50 + 0.05 * idx)
            mat[target_step, cand_b] = np.float32(4.00)
            p = dlog_dir / f"{arm_id}_greedy_decode_logits.f32"
            _write_f32(p, mat)
            arm_greedy = c0_greedy if arm_id == "C0_control_free" else c3_greedy
            arm_gsha = c0_greedy_sha if arm_id == "C0_control_free" else c3_greedy_sha
            exp2[arm_id] = {
                "nl_logit_parity": {"eval_logits_sha256": f"{idx}" * 64},
                "greedy_64tok_parity": {
                    "greedy_tokens_sha256": arm_gsha,
                    "generated_token_ids": arm_greedy,
                    "decode_logits_capture": {
                        "exported": True,
                        "file": str(p),
                        "sha256": dlc.sha256_file(p),
                        "steps": steps,
                        "vocab_size": vocab,
                        "common_seq_sha256": common_seq_sha,
                        "prefill_chunk_schedule": [64, 1],
                        "cached_single_token_advances": steps - 1,
                    },
                },
            }

        cr_doc = {
            "checkpoint_manifest_sha256": "a" * 64,
            "profile": "v2-l20-pos8-gated-c5",
            "execution_mode": "causal_replay_only_single_backend_load",
            "control_native_routing_sha256": "1" * 64,
            "c0_greedy_sha256": c0_greedy_sha,
            "c3_paired_control_routing_sha256": "2" * 64,
            "c3_paired_control_mismatch_signature_sha256": "3" * 64,
            "c3_paired_control_greedy_sha256": c3_greedy_sha,
            "experiment_2_causal_route_imposition": exp2,
        }
        (nat_dir / "causal_replay_report.json").write_text(json.dumps(cr_doc), encoding="utf-8")
        (nat_dir / "gate2_causal_smoke.json").write_text(
            json.dumps(
                {
                    "qualified": False,
                    "causal_replay_only": True,
                    "causal_replay_executed": True,
                    "total_failures": 0,
                }
            ),
            encoding="utf-8",
        )
        (nat_dir / "v2_verification.json").write_text(json.dumps({"verified": True, "errors": []}), encoding="utf-8")

        r2_path = root / "r2_report.json"
        r2_path.write_text(json.dumps(cr_doc), encoding="utf-8")

        return {
            "oracle_dir": ora_dir,
            "native_dir": nat_dir,
            "r2_path": r2_path,
            "prompt_65_sha": prompt_65_sha,
            "gen_prefix": gen_prefix,
            "common_seq_sha": common_seq_sha,
            "ora_greedy_sha": ora_greedy_sha,
            "c0_greedy_sha": c0_greedy_sha,
            "c3_greedy_sha": c3_greedy_sha,
            "steps": steps,
            "target_step": target_step,
            "vocab": vocab,
            "cand_a": cand_a,
            "cand_b": cand_b,
        }

    def test_exact_math_margins_ranks_and_kl(self) -> None:
        ref = np.array([1.0, 3.0, 2.0, 3.0], dtype=np.float32)  # tie at 1 & 3 -> lowest idx 1 wins
        got = np.array([1.0, 2.5, 2.0, 3.5], dtype=np.float32)
        s_ref = dlc.summarize_logit_row(ref, 1, 3, {1: " A", 3: " B"}, top_k=4)
        self.assertEqual(s_ref["argmax_id"], 1)
        self.assertEqual(s_ref["candidate_a_rank"], 1)
        self.assertEqual(s_ref["candidate_b_rank"], 2)
        self.assertAlmostEqual(s_ref["margin_a_minus_b"], 0.0, places=6)

        cmp_res = dlc.compare_logit_rows(ref, got, 1, 3, top_k=4)
        self.assertAlmostEqual(cmp_res["delta_candidate_a_logit"], -0.5, places=6)
        self.assertAlmostEqual(cmp_res["delta_candidate_b_logit"], 0.5, places=6)
        self.assertAlmostEqual(cmp_res["delta_margin_a_minus_b"], -1.0, places=6)
        self.assertFalse(cmp_res["top1_agree"])
        self.assertGreater(cmp_res["kl_ref_to_got"], 0.0)
        self.assertGreater(cmp_res["js_divergence"], 0.0)

        ident = dlc.compare_logit_rows(ref, ref, 1, 3, top_k=4)
        self.assertAlmostEqual(ident["cosine_similarity"], 1.0, places=7)
        self.assertAlmostEqual(ident["kl_ref_to_got"], 0.0, places=7)
        self.assertAlmostEqual(ident["median_abs_diff"], 0.0, places=7)
        self.assertTrue(ident["top1_agree"])

    def test_synthetic_end_to_end_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_synthetic_fixture(pathlib.Path(td))
            res = dlc.verify_and_compare_captures(
                oracle_dir=fx["oracle_dir"],
                native_dir=fx["native_dir"],
                expected_r2_report=fx["r2_path"],
                expected_oracle_64tok_sha256=fx["ora_greedy_sha"],
                expected_native_c0_64tok_sha256=fx["c0_greedy_sha"],
                expected_native_c3_64tok_sha256=fx["c3_greedy_sha"],
                expected_prompt_65_sha256=fx["prompt_65_sha"],
                expected_gen_prefix=fx["gen_prefix"],
                expected_common_seq_sha256=fx["common_seq_sha"],
                steps=fx["steps"],
                target_step=fx["target_step"],
                vocab_size=fx["vocab"],
                candidate_a=fx["cand_a"],
                candidate_b=fx["cand_b"],
            )
            self.assertTrue(res["verified"], res["errors"])
            self.assertFalse(res["stage2b_qualified"])
            self.assertTrue(res["distinct_from_missing_127pos_nl_reference"])
            self.assertAlmostEqual(
                res["target_step_summaries"]["oracle_local_cuda13_1"]["margin_a_minus_b"], 0.10, places=5
            )
            self.assertAlmostEqual(
                res["target_step_native_vs_oracle"]["C0_control_free"]["got_margin_a_minus_b"], 0.50, places=5
            )
            self.assertAlmostEqual(
                res["target_step_native_vs_oracle"]["C0_control_free"]["delta_margin_a_minus_b"], 0.40, places=5
            )
            self.assertEqual(len(res["per_step_trajectory_vs_oracle"]["C5_impose_c4_plus_l41_pos5_ids"]), fx["steps"])

    def test_fail_closed_on_non_finite_logits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_synthetic_fixture(pathlib.Path(td))
            p = fx["oracle_dir"] / "reference_greedy_decode_logits.f32"
            arr = np.fromfile(p, dtype="<f4").reshape(fx["steps"], fx["vocab"])
            arr[fx["target_step"], 0] = np.float32("nan")
            _write_f32(p, arr)
            man_p = fx["oracle_dir"] / "reference_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            man["greedy_decode_logits_sha256"] = dlc.sha256_file(p)
            man_p.write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                dlc.verify_and_compare_captures(
                    oracle_dir=fx["oracle_dir"],
                    native_dir=fx["native_dir"],
                    expected_oracle_64tok_sha256=fx["ora_greedy_sha"],
                    expected_native_c0_64tok_sha256=fx["c0_greedy_sha"],
                    expected_native_c3_64tok_sha256=fx["c3_greedy_sha"],
                    expected_prompt_65_sha256=fx["prompt_65_sha"],
                    expected_gen_prefix=fx["gen_prefix"],
                    expected_common_seq_sha256=fx["common_seq_sha"],
                    steps=fx["steps"],
                    target_step=fx["target_step"],
                    vocab_size=fx["vocab"],
                    candidate_a=fx["cand_a"],
                    candidate_b=fx["cand_b"],
                )

    def test_fail_closed_on_prefix_argmax_mismatch_and_qualified_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_synthetic_fixture(pathlib.Path(td))
            # Tamper step 2 argmax on C4
            c4_p = fx["native_dir"] / "decode_logits/C4_impose_c3_plus_l20_pos8_ids_greedy_decode_logits.f32"
            arr = np.fromfile(c4_p, dtype="<f4").reshape(fx["steps"], fx["vocab"])
            arr[2, 0] = np.float32(99.0)
            _write_f32(c4_p, arr)
            cr_p = fx["native_dir"] / "causal_replay_report.json"
            cr = json.loads(cr_p.read_text(encoding="utf-8"))
            cr["experiment_2_causal_route_imposition"]["C4_impose_c3_plus_l20_pos8_ids"]["greedy_64tok_parity"][
                "decode_logits_capture"
            ]["sha256"] = dlc.sha256_file(c4_p)
            cr_p.write_text(json.dumps(cr), encoding="utf-8")
            g2_p = fx["native_dir"] / "gate2_causal_smoke.json"
            g2 = json.loads(g2_p.read_text(encoding="utf-8"))
            g2["qualified"] = True
            g2_p.write_text(json.dumps(g2), encoding="utf-8")

            res = dlc.verify_and_compare_captures(
                oracle_dir=fx["oracle_dir"],
                native_dir=fx["native_dir"],
                expected_oracle_64tok_sha256=fx["ora_greedy_sha"],
                expected_native_c0_64tok_sha256=fx["c0_greedy_sha"],
                expected_native_c3_64tok_sha256=fx["c3_greedy_sha"],
                expected_prompt_65_sha256=fx["prompt_65_sha"],
                expected_gen_prefix=fx["gen_prefix"],
                expected_common_seq_sha256=fx["common_seq_sha"],
                steps=fx["steps"],
                target_step=fx["target_step"],
                vocab_size=fx["vocab"],
                candidate_a=fx["cand_a"],
                candidate_b=fx["cand_b"],
            )
            self.assertFalse(res["verified"])
            joined = " ".join(res["errors"])
            self.assertIn("native_gate2_unexpected_qualified", joined)
            self.assertIn("native_C4_impose_c3_plus_l20_pos8_ids_prefix_step_2_mismatch", joined)

    def test_fail_closed_on_r2_repro_and_common_seq_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_synthetic_fixture(pathlib.Path(td))
            res = dlc.verify_and_compare_captures(
                oracle_dir=fx["oracle_dir"],
                native_dir=fx["native_dir"],
                expected_r2_report=fx["r2_path"],
                expected_oracle_64tok_sha256="0" * 64,
                expected_native_c0_64tok_sha256=fx["c0_greedy_sha"],
                expected_native_c3_64tok_sha256=fx["c3_greedy_sha"],
                expected_prompt_65_sha256=fx["prompt_65_sha"],
                expected_gen_prefix=fx["gen_prefix"],
                expected_common_seq_sha256="f" * 64,
                steps=fx["steps"],
                target_step=fx["target_step"],
                vocab_size=fx["vocab"],
                candidate_a=fx["cand_a"],
                candidate_b=fx["cand_b"],
            )
            self.assertFalse(res["verified"])
            joined = " ".join(res["errors"])
            self.assertIn("common_seq_sha256_mismatch", joined)
            self.assertIn("oracle_64tok_control_mismatch", joined)


if __name__ == "__main__":
    unittest.main()
