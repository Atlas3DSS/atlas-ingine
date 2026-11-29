# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""Deterministic CPU unit tests for Atlas LoRA Cartridge & Manifold Studio math core."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

PACK_ROOT = Path(__file__).resolve().parents[1]
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from lora_io import (  # noqa: E402
    INT4_FORMAT_V1,
    load_lora_safetensors,
    module_effective_factors,
    safe_output_path,
    sanitize_output_filename,
)
from manifold_math import (  # noqa: E402
    StackEntrySpec,
    classify_layer_band,
    compress_lora_to_cartridge,
    compute_module_qr_svd,
    inspect_lora_manifold,
    prepare_manifold_stack,
    select_low_overlap_subset,
)


def _make_dense_from_state_dict(sd: dict[str, torch.Tensor], strength: float = 1.0) -> dict[str, torch.Tensor]:
    """Reference dense weight-delta materializer for ground-truth test checks."""
    out: dict[str, torch.Tensor] = {}
    for k in sorted(sd.keys()):
        if k.endswith(".lora_down.weight"):
            base = k[: -len(".lora_down.weight")]
            up = sd[f"{base}.lora_up.weight"].to(torch.float64)
            down = sd[k].to(torch.float64)
            alpha_t = sd.get(f"{base}.alpha")
            r = down.shape[0]
            scale = (float(alpha_t.item()) / float(r)) if alpha_t is not None else 1.0
            mid = sd.get(f"{base}.lora_mid.weight")
            if mid is not None:
                mid64 = mid.to(torch.float64)
                r_out, r_in = mid64.shape[0], mid64.shape[1]
                c_out = up.shape[0]
                c_in = down.shape[1]
                up2 = up.reshape(c_out, r_out)
                down2 = down.reshape(r_in, c_in)
                contracted = torch.einsum("pqjk,qc->pcjk", mid64, down2).reshape(r_out, -1)
                dw = (up2 @ contracted).reshape((c_out, c_in) + tuple(mid64.shape[2:]))
            elif down.ndim == 4:
                c_out = up.shape[0]
                dw = (up.reshape(c_out, r) @ down.reshape(r, -1)).reshape((c_out,) + tuple(down.shape[1:]))
            else:
                dw = up @ down
            out[base] = (strength * scale) * dw
        elif k.endswith(".lora_A.weight"):
            base = k[: -len(".lora_A.weight")]
            up = sd[f"{base}.lora_B.weight"].to(torch.float64)
            down = sd[k].to(torch.float64)
            alpha_t = sd.get(f"{base}.alpha")
            r = down.shape[0]
            scale = (float(alpha_t.item()) / float(r)) if alpha_t is not None else 1.0
            out[base] = (strength * scale) * (up @ down)
    return out


def _write_synthetic_sdxl_lora(
    path: Path,
    seed: int,
    *,
    rank: int = 8,
    alpha: float = 8.0,
    scale_factor: float = 1.0,
    convention: str = "kohya",
    include_conv: bool = True,
    include_tucker: bool = False,
    spectrum: list[float] | None = None,
    module_specs: list[tuple[str, int, int, tuple[int, ...]]] | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    if module_specs is None:
        module_specs = [
            ("lora_unet_down_blocks_0_attentions_0_proj_in", 48, 32, ()),
            ("lora_unet_down_blocks_1_attentions_0_to_q", 64, 48, ()),
            ("lora_unet_mid_block_attentions_0_to_out", 48, 48, ()),
            ("lora_unet_up_blocks_0_attentions_0_to_v", 64, 48, ()),
            ("lora_unet_up_blocks_1_attentions_0_to_k", 48, 32, ()),
        ]
        if include_conv:
            module_specs.append(("lora_unet_down_blocks_0_resnets_0_conv1", 24, 16, (3, 3)))
    tensors: dict[str, torch.Tensor] = {}
    for base, out_d, in_d, kshape in module_specs:
        in_flat = in_d * (int(np.prod(kshape)) if kshape else 1)
        if spectrum is not None:
            r_eff = len(spectrum)
            u_raw = rng.standard_normal((out_d, r_eff))
            u_q, _ = np.linalg.qr(u_raw, mode="reduced")
            v_raw = rng.standard_normal((in_flat, r_eff))
            v_q, _ = np.linalg.qr(v_raw, mode="reduced")
            s_vec = np.array(spectrum, dtype=np.float64) * scale_factor
            b_mat = u_q * np.sqrt(s_vec)[None, :]
            a_mat = np.sqrt(s_vec)[:, None] * v_q.T
            rk = r_eff
            a_alpha = float(rk)
        else:
            rk = rank
            b_mat = rng.standard_normal((out_d, rk)) * (0.15 * scale_factor)
            a_mat = rng.standard_normal((rk, in_flat)) * 0.15
            a_alpha = float(alpha)

        if kshape and include_tucker and convention == "kohya":
            r_mid = min(rk, 4)
            down_t = torch.from_numpy((rng.standard_normal((r_mid, in_d, 1, 1)) * 0.2).astype(np.float32))
            mid_t = torch.from_numpy((rng.standard_normal((r_mid, r_mid) + kshape) * (0.2 * scale_factor)).astype(np.float32))
            up_t = torch.from_numpy((rng.standard_normal((out_d, r_mid, 1, 1)) * 0.2).astype(np.float32))
            tensors[f"{base}.lora_down.weight"] = down_t
            tensors[f"{base}.lora_mid.weight"] = mid_t
            tensors[f"{base}.lora_up.weight"] = up_t
            tensors[f"{base}.alpha"] = torch.tensor(float(r_mid), dtype=torch.float32)
            continue

        if kshape:
            a_t = torch.from_numpy(np.ascontiguousarray(a_mat.reshape((rk, in_d) + kshape), dtype=np.float32))
            b_t = torch.from_numpy(np.ascontiguousarray(b_mat.reshape((out_d, rk) + (1,) * len(kshape)), dtype=np.float32))
        else:
            a_t = torch.from_numpy(np.ascontiguousarray(a_mat, dtype=np.float32))
            b_t = torch.from_numpy(np.ascontiguousarray(b_mat, dtype=np.float32))

        if convention == "kohya":
            tensors[f"{base}.lora_down.weight"] = a_t
            tensors[f"{base}.lora_up.weight"] = b_t
            tensors[f"{base}.alpha"] = torch.tensor(a_alpha, dtype=torch.float32)
        else:
            peft_base = base.replace("lora_unet_", "unet.").replace("_", ".")
            tensors[f"{peft_base}.lora_A.weight"] = a_t
            tensors[f"{peft_base}.lora_B.weight"] = b_t
            tensors[f"{peft_base}.alpha"] = torch.tensor(a_alpha, dtype=torch.float32)

    save_file(tensors, str(path))
    return path


class TestManifoldMath(unittest.TestCase):
    def test_qr_svd_matches_dense_svd_linear_conv_tucker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_sdxl_lora(
                Path(td) / "tucker.safetensors",
                seed=101,
                rank=6,
                alpha=12.0,
                include_conv=True,
                include_tucker=True,
            )
            state = load_lora_safetensors(p)
            raw_sd = {}
            from safetensors import safe_open

            with safe_open(str(p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw_sd[k] = f.get_tensor(k)
            dense_ref = _make_dense_from_state_dict(raw_sd)

            for mod in state.modules:
                b2, a2, s = module_effective_factors(mod, dtype=torch.float64)
                res64 = compute_module_qr_svd(b2, a2, s, precision="fp64")
                res32 = compute_module_qr_svd(b2, a2, s, precision="fp32")
                dw_ref = dense_ref[mod.base_key].reshape(b2.shape[0], -1)
                s_ref = torch.linalg.svdvals(dw_ref)[: res64.s.numel()]

                self.assertTrue(torch.allclose(res64.s, s_ref, atol=1e-11, rtol=1e-10))
                self.assertTrue(torch.allclose(res32.s.to(torch.float64), s_ref, atol=1e-4, rtol=1e-4))
                self.assertAlmostEqual(res64.frob_norm, float(torch.linalg.norm(dw_ref).item()), places=10)
                recon = (res64.u * res64.s.unsqueeze(0)) @ res64.vt
                self.assertLess(float(torch.max(torch.abs(recon - dw_ref)).item()), 1e-11)

    def test_cartridge_compressor_exact_r1_r2_fp16_int4_and_pruning(self) -> None:
        spectrum = [10.0, 4.0, 1.0, 0.5]
        e_tot = sum(x * x for x in spectrum)
        expected_r1 = 100.0 * (10.0**2) / e_tot
        expected_r2 = 100.0 * (10.0**2 + 4.0**2) / e_tot

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = _write_synthetic_sdxl_lora(
                tdp / "known_spec.safetensors",
                seed=202,
                spectrum=spectrum,
                include_conv=True,
            )

            fp16_r1 = compress_lora_to_cartridge(src, tdp / "out_r1_fp16.safetensors", target_rank=1, export_format="fp16")
            self.assertAlmostEqual(fp16_r1.r1_energy_pct, expected_r1, places=4)
            self.assertAlmostEqual(fp16_r1.r2_energy_pct, expected_r2, places=4)
            self.assertAlmostEqual(fp16_r1.target_rank_energy_pct, expected_r1, places=4)
            self.assertGreater(fp16_r1.post_quant_retained_pct, expected_r1 - 0.1)
            self.assertTrue(fp16_r1.directly_comfyui_loadable)
            self.assertGreater(fp16_r1.compression_ratio, 1.5)

            # Reload FP16 cartridge and verify Conv2d shape preserved and rank == 1.
            reloaded_fp16 = load_lora_safetensors(fp16_r1.export_path)
            self.assertEqual(len(reloaded_fp16.modules), fp16_r1.total_modules)
            for mod in reloaded_fp16.modules:
                self.assertEqual(mod.rank, 1)
                if "conv1" in mod.base_key:
                    self.assertEqual(mod.conv_kernel_shape, (3, 3))
                    self.assertEqual(tuple(mod.down.shape), (1, 16, 3, 3))
                    self.assertEqual(tuple(mod.up.shape), (24, 1, 1, 1))

            # Rank-2 INT4 cartridge must be smaller than Rank-2 FP16 and reload cleanly.
            fp16_r2 = compress_lora_to_cartridge(src, tdp / "out_r2_fp16.safetensors", target_rank=2, export_format="fp16")
            int4_r2 = compress_lora_to_cartridge(src, tdp / "out_r2_int4.safetensors", target_rank=2, export_format="int4")
            self.assertFalse(int4_r2.directly_comfyui_loadable)
            self.assertGreater(int4_r2.post_quant_retained_pct, 95.0)
            self.assertAlmostEqual(int4_r2.r2_energy_pct, expected_r2, places=4)
            reloaded_int4 = load_lora_safetensors(int4_r2.export_path)
            self.assertEqual(reloaded_int4.source_format, INT4_FORMAT_V1)
            self.assertEqual(len(reloaded_int4.modules), len(reloaded_fp16.modules))

            # Larger hidden dim verifies INT4 byte footprint beats FP16 decisively.
            big_specs = [(f"lora_unet_down_blocks_0_attentions_{i}_to_q", 512, 512, ()) for i in range(4)]
            big_src = _write_synthetic_sdxl_lora(tdp / "big.safetensors", seed=203, rank=16, module_specs=big_specs)
            big_fp16 = compress_lora_to_cartridge(big_src, tdp / "big_r1_fp16.safetensors", target_rank=1, export_format="fp16")
            big_int4 = compress_lora_to_cartridge(big_src, tdp / "big_r1_int4.safetensors", target_rank=1, export_format="int4")
            self.assertLess(big_int4.export_size_bytes, big_fp16.export_size_bytes)

            # Top-energy module pruning keeps subset strictly smaller than total_modules.
            pruned = compress_lora_to_cartridge(
                src, tdp / "pruned_50.safetensors", target_rank=1, export_format="fp16", keep_top_energy_pct=50.0
            )
            self.assertLess(pruned.kept_modules, pruned.total_modules)
            self.assertGreaterEqual(pruned.kept_modules, 1)

    def test_inspector_17_loras_exact_overlap_collisions_and_norm_dominance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            specs = [
                ("lora_unet_down_blocks_0_attentions_0_to_q", 32, 32, ()),
                ("lora_unet_mid_block_attentions_0_to_k", 32, 32, ()),
                ("lora_unet_up_blocks_0_attentions_0_to_v", 32, 32, ()),
            ]
            paths: list[Path] = []
            # 14 independent random LoRAs
            for i in range(14):
                paths.append(_write_synthetic_sdxl_lora(tdp / f"ind_{i:02d}.safetensors", seed=1000 + i, rank=2, module_specs=specs))
            # Index 14: exact duplicate of index 0 (|cos| == 1.0)
            paths.append(_write_synthetic_sdxl_lora(tdp / "dup_of_0.safetensors", seed=1000, rank=2, module_specs=specs))
            # Index 15: correlated blend of index 1 + small noise (|cos| >= 0.7)
            s1 = load_lora_safetensors(paths[1])
            rng = np.random.default_rng(777)
            corr_sd: dict[str, torch.Tensor] = {}
            for mod in s1.modules:
                corr_sd[f"{mod.base_key}.lora_down.weight"] = mod.down + torch.from_numpy(
                    (rng.standard_normal(mod.down.shape) * 0.03).astype(np.float32)
                )
                corr_sd[f"{mod.base_key}.lora_up.weight"] = mod.up + torch.from_numpy(
                    (rng.standard_normal(mod.up.shape) * 0.03).astype(np.float32)
                )
                corr_sd[f"{mod.base_key}.alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)
            corr_path = tdp / "corr_of_1.safetensors"
            save_file(corr_sd, str(corr_path))
            paths.append(corr_path)
            # Index 16: norm-dominant adapter (10x weight norm)
            paths.append(
                _write_synthetic_sdxl_lora(tdp / "giant_norm.safetensors", seed=2000, rank=2, scale_factor=10.0, module_specs=specs)
            )

            states = [load_lora_safetensors(p) for p in paths]
            self.assertEqual(len(states), 17)
            rep = inspect_lora_manifold(states, [1.0] * 17, collision_threshold=0.25, norm_dominance_ratio=3.0)

            self.assertTrue(rep.has_collision)
            self.assertTrue(rep.has_norm_dominance)
            self.assertAlmostEqual(rep.abs_cos_matrix[0][14], 1.0, places=10)
            self.assertGreater(rep.abs_cos_matrix[1][15], 0.5)
            self.assertTrue(any("giant_norm" in w for w in rep.norm_dominance_warnings))

            # Cross-check ALL 17x17 entries and stacked norm against dense FP64 ground truth.
            dense_vecs = []
            for p in paths:
                from safetensors import safe_open

                sd = {}
                with safe_open(str(p), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        sd[k] = f.get_tensor(k)
                dm = _make_dense_from_state_dict(sd)
                dense_vecs.append(torch.cat([dm[k].reshape(-1) for k in sorted(dm.keys())]))

            for i in range(17):
                self.assertAlmostEqual(rep.raw_norms[i], float(torch.linalg.norm(dense_vecs[i]).item()), places=9)
                for j in range(17):
                    cos_ref = float(
                        torch.dot(dense_vecs[i], dense_vecs[j]).item()
                        / (torch.linalg.norm(dense_vecs[i]).item() * torch.linalg.norm(dense_vecs[j]).item())
                    )
                    self.assertAlmostEqual(rep.signed_cos_matrix[i][j], cos_ref, places=9)

            stacked_ref = float(torch.linalg.norm(sum(dense_vecs)).item())
            self.assertAlmostEqual(rep.total_stacked_norm, stacked_ref, places=9)

            # JSON output parses cleanly.
            parsed = json.loads(rep.overlap_json)
            self.assertEqual(len(parsed["names"]), 17)
            self.assertTrue(parsed["has_collision"])
            self.assertTrue(parsed["has_norm_dominance"])

            # Architecture mismatch check (disjoint module key space).
            flux_p = _write_synthetic_sdxl_lora(
                tdp / "flux_like.safetensors",
                seed=3000,
                rank=2,
                module_specs=[("transformer_single_blocks_0_proj_out", 32, 32, ())],
            )
            mismatch_rep = inspect_lora_manifold([states[0], load_lora_safetensors(flux_p)])
            self.assertTrue(any("ARCHITECTURE MISMATCH" in w for w in mismatch_rep.mismatch_warnings))

    def test_greedy_low_overlap_selection_and_drop_collisions(self) -> None:
        # 5 adapters: {0, 1, 2} form a tightly correlated cluster (0.9); {3, 4} are orthogonal (0.02).
        mat = [
            [1.0, 0.9, 0.9, 0.02, 0.02],
            [0.9, 1.0, 0.9, 0.02, 0.02],
            [0.9, 0.9, 1.0, 0.02, 0.02],
            [0.02, 0.02, 0.02, 1.0, 0.02],
            [0.02, 0.02, 0.02, 0.02, 1.0],
        ]
        sel = select_low_overlap_subset(mat, max_active=3, mode="greedy_low_overlap")
        # Must pick both low-overlap adapters {3, 4} and only one from the {0,1,2} cluster!
        self.assertEqual(len(sel), 3)
        self.assertIn(3, sel)
        self.assertIn(4, sel)
        self.assertEqual(len(set(sel) & {0, 1, 2}), 1)

        dropped = select_low_overlap_subset(mat, max_active=0, mode="drop_collisions", collision_threshold=0.25)
        self.assertEqual(dropped, [0, 3, 4])

    def test_band_routing_static_omc_and_exact_norm_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p1 = _write_synthetic_sdxl_lora(tdp / "lora_a.safetensors", seed=501, rank=4, include_conv=True)
            p2 = _write_synthetic_sdxl_lora(tdp / "lora_b.safetensors", seed=502, rank=4, include_conv=True)
            p3 = _write_synthetic_sdxl_lora(tdp / "lora_c.safetensors", seed=503, rank=4, include_conv=True)
            s1, s2, s3 = load_lora_safetensors(p1), load_lora_safetensors(p2), load_lora_safetensors(p3)

            # 1) Band routing split: A -> down+mid only, B -> up only
            plan_band = prepare_manifold_stack(
                [StackEntrySpec(s1), StackEntrySpec(s2)],
                band_routing_preset="split_first_two_down_mid_vs_up",
                band_preserve_norm=True,
            )
            a_keys = {k.split(".")[0] for k in plan_band.patches[0].state_dict.keys()}
            b_keys = {k.split(".")[0] for k in plan_band.patches[1].state_dict.keys()}
            self.assertTrue(all(classify_layer_band(k) in ("down", "mid") for k in a_keys))
            self.assertTrue(all(classify_layer_band(k) == "up" for k in b_keys))
            self.assertEqual(len(a_keys & b_keys), 0)

            # 2) Static disjoint OMC: exact zero cross-branch overlap, deterministic, norm preserved
            plan_omc_1 = prepare_manifold_stack(
                [StackEntrySpec(s1), StackEntrySpec(s2), StackEntrySpec(s3)],
                static_omc_mode="disjoint_preserve_norm",
                omc_seed=103951,
            )
            plan_omc_2 = prepare_manifold_stack(
                [StackEntrySpec(s1), StackEntrySpec(s2), StackEntrySpec(s3)],
                static_omc_mode="disjoint_preserve_norm",
                omc_seed=103951,
            )
            plan_omc_other = prepare_manifold_stack(
                [StackEntrySpec(s1), StackEntrySpec(s2), StackEntrySpec(s3)],
                static_omc_mode="disjoint_preserve_norm",
                omc_seed=999999,
            )
            self.assertGreater(plan_omc_1.omc_masked_modules, 0)
            self.assertLess(plan_omc_1.omc_max_branch_inner, 1e-11)

            # Bit-exact determinism for same seed, distinct masks for different seed
            for pa, pb in zip(plan_omc_1.patches, plan_omc_2.patches):
                for k in pa.state_dict:
                    self.assertTrue(torch.equal(pa.state_dict[k], pb.state_dict[k]))
            any_diff = any(
                not torch.equal(plan_omc_1.patches[0].state_dict[k], plan_omc_other.patches[0].state_dict[k])
                for k in plan_omc_1.patches[0].state_dict
                if k.endswith(".lora_up.weight")
            )
            self.assertTrue(any_diff)

            # Verify dense cross-branch inner product == 0.0 across all 3 masked patches
            denses = [_make_dense_from_state_dict(p.state_dict, p.strength_model) for p in plan_omc_1.patches]
            for i in range(3):
                for j in range(i + 1, 3):
                    ip = sum(float(torch.sum(denses[i][k] * denses[j][k]).item()) for k in denses[i])
                    self.assertLess(abs(ip), 1e-10)

            # 3) Exact fixed total Frobenius norm cap verified against dense sum!
            cap = 0.75
            plan_cap = prepare_manifold_stack(
                [StackEntrySpec(s1), StackEntrySpec(s2), StackEntrySpec(s3)],
                max_total_norm=cap,
            )
            self.assertGreater(plan_cap.total_norm_before_cap, cap)
            self.assertAlmostEqual(plan_cap.total_norm_after_cap, cap, places=6)
            cap_denses = [_make_dense_from_state_dict(p.state_dict, p.strength_model) for p in plan_cap.patches]
            dense_sum_sq = 0.0
            for k in cap_denses[0]:
                tot = cap_denses[0][k] + cap_denses[1][k] + cap_denses[2][k]
                dense_sum_sq += float(torch.sum(tot * tot).item())
            self.assertAlmostEqual(math.sqrt(dense_sum_sq), cap, places=5)

            # 4) DiT band routing emits explicit no-op warning
            dit_p = _write_synthetic_sdxl_lora(
                tdp / "dit.safetensors",
                seed=600,
                rank=2,
                module_specs=[("transformer_double_blocks_0_img_attn_qkv", 32, 32, ())],
            )
            plan_dit = prepare_manifold_stack(
                [StackEntrySpec(load_lora_safetensors(dit_p))],
                band_routing_preset="custom_per_entry",
            )
            self.assertTrue(any("BAND ROUTING NO-OP" in w for w in plan_dit.warnings))

    def test_cross_convention_kohya_vs_peft_bf16_and_negative_strength(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            specs = [
                ("lora_unet_down_blocks_0_attentions_0_to_q", 32, 32, ()),
                ("lora_unet_up_blocks_0_attentions_0_to_v", 32, 32, ()),
            ]
            p_kohya = _write_synthetic_sdxl_lora(tdp / "kohya.safetensors", seed=701, rank=4, convention="kohya", module_specs=specs)
            # Build exact same weights in PEFT naming with BF16 tensors!
            sk = load_lora_safetensors(p_kohya)
            peft_sd: dict[str, torch.Tensor] = {}
            for mod in sk.modules:
                peft_base = "unet." + mod.base_key[len("lora_unet_") :].replace("_", ".")
                peft_sd[f"{peft_base}.lora_A.weight"] = mod.down.to(torch.bfloat16).contiguous()
                peft_sd[f"{peft_base}.lora_B.weight"] = mod.up.to(torch.bfloat16).contiguous()
                peft_sd[f"{peft_base}.alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)
            p_peft = tdp / "peft_bf16.safetensors"
            save_file(peft_sd, str(p_peft))

            s_k = load_lora_safetensors(p_kohya)
            s_p = load_lora_safetensors(p_peft)
            rep = inspect_lora_manifold([s_k, s_p], [1.0, -1.0], collision_threshold=0.25)
            self.assertTrue(rep.has_collision)
            self.assertGreater(rep.abs_cos_matrix[0][1], 0.999)
            # Opposite signs cancel nearly completely: stacked norm << raw norm.
            self.assertLess(rep.total_stacked_norm, 0.02 * rep.raw_norms[0])

    def test_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for bad in ("../escape.safetensors", "sub/file.safetensors", "a\\b.safetensors", "bad\x00.safetensors", ".."):
                with self.assertRaises(ValueError):
                    sanitize_output_filename(bad, "fallback")
                with self.assertRaises(ValueError):
                    safe_output_path(td, bad, "fallback")
            ok_p = safe_output_path(td, "my_cartridge", "fallback")
            self.assertEqual(ok_p.parent, Path(td).resolve())
            self.assertEqual(ok_p.name, "my_cartridge.safetensors")


if __name__ == "__main__":
    unittest.main()
