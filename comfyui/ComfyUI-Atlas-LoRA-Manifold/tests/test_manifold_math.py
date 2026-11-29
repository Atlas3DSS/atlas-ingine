# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""Deterministic CPU unit tests for Atlas LoRA Cartridge & Manifold Studio math core."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from safetensors import safe_open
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
    lowrank_squared_diff,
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

            reloaded_fp16 = load_lora_safetensors(fp16_r1.export_path)
            self.assertEqual(len(reloaded_fp16.modules), fp16_r1.total_modules)
            for mod in reloaded_fp16.modules:
                self.assertEqual(mod.rank, 1)
                if "conv1" in mod.base_key:
                    self.assertEqual(mod.conv_kernel_shape, (3, 3))
                    self.assertEqual(tuple(mod.down.shape), (1, 16, 3, 3))
                    self.assertEqual(tuple(mod.up.shape), (24, 1, 1, 1))

            int4_r2 = compress_lora_to_cartridge(src, tdp / "out_r2_int4.safetensors", target_rank=2, export_format="int4")
            self.assertFalse(int4_r2.directly_comfyui_loadable)
            self.assertGreater(int4_r2.post_quant_retained_pct, 95.0)
            self.assertAlmostEqual(int4_r2.r2_energy_pct, expected_r2, places=4)
            reloaded_int4 = load_lora_safetensors(int4_r2.export_path)
            self.assertEqual(reloaded_int4.source_format, INT4_FORMAT_V1)
            self.assertEqual(len(reloaded_int4.modules), len(reloaded_fp16.modules))

            big_specs = [(f"lora_unet_down_blocks_0_attentions_{i}_to_q", 512, 512, ()) for i in range(4)]
            big_src = _write_synthetic_sdxl_lora(tdp / "big.safetensors", seed=203, rank=16, module_specs=big_specs)
            big_fp16 = compress_lora_to_cartridge(big_src, tdp / "big_r1_fp16.safetensors", target_rank=1, export_format="fp16")
            big_int4 = compress_lora_to_cartridge(big_src, tdp / "big_r1_int4.safetensors", target_rank=1, export_format="int4")
            self.assertLess(big_int4.export_size_bytes, big_fp16.export_size_bytes)

            pruned = compress_lora_to_cartridge(
                src, tdp / "pruned_50.safetensors", target_rank=1, export_format="fp16", keep_top_energy_pct=50.0
            )
            self.assertLess(pruned.kept_modules, pruned.total_modules)
            self.assertGreaterEqual(pruned.kept_modules, 1)

    def test_peft_adapter_config_scaling_rslora_and_patterns(self) -> None:
        """PEFT adapter_model.safetensors beside adapter_config.json honors lora_alpha/r, rsLoRA, and patterns."""
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "peft_std"
            d1.mkdir()
            eye2 = torch.eye(2, dtype=torch.float32)
            save_file(
                {
                    "base_model.model.layers.0.q_proj.lora_A.weight": eye2.clone(),
                    "base_model.model.layers.0.q_proj.lora_B.weight": eye2.clone(),
                    "base_model.model.layers.0.v_proj.lora_A.weight": eye2.clone(),
                    "base_model.model.layers.0.v_proj.lora_B.weight": eye2.clone(),
                },
                str(d1 / "adapter_model.safetensors"),
            )
            (d1 / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 2,
                        "lora_alpha": 8,
                        "use_rslora": False,
                        "alpha_pattern": {"v_proj": 16},
                    }
                ),
                encoding="utf-8",
            )
            st = load_lora_safetensors(d1 / "adapter_model.safetensors")
            self.assertEqual(st.scaling_source, "peft_adapter_config")
            scales = {m.base_key.split(".")[-1]: m.scale for m in st.modules}
            self.assertAlmostEqual(scales["q_proj"], 4.0, places=9)
            self.assertAlmostEqual(scales["v_proj"], 8.0, places=9)

            # Verify compressed cartridge preserves exact scale=4.0 amplitude on q_proj!
            out_p = Path(td) / "peft_r2.safetensors"
            compress_lora_to_cartridge(d1 / "adapter_model.safetensors", out_p, target_rank=2, export_format="fp16")
            reloaded = load_lora_safetensors(out_p)
            for mod in reloaded.modules:
                b2, a2, sc = module_effective_factors(mod, dtype=torch.float64)
                dw = sc * (b2 @ a2)
                expected_amp = 4.0 if mod.base_key.endswith("q_proj") else 8.0
                self.assertTrue(torch.allclose(dw, expected_amp * torch.eye(2, dtype=torch.float64), atol=1e-2))

            # rsLoRA: r=4, lora_alpha=8 -> scale = 8 / sqrt(4) = 4.0 (not 8 / 4 = 2.0)
            d2 = Path(td) / "peft_rs"
            d2.mkdir()
            eye4 = torch.eye(4, dtype=torch.float32)
            save_file(
                {
                    "base_model.model.layers.0.q_proj.lora_A.weight": eye4.clone(),
                    "base_model.model.layers.0.q_proj.lora_B.weight": eye4.clone(),
                },
                str(d2 / "adapter_model.safetensors"),
            )
            (d2 / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "use_rslora": True}),
                encoding="utf-8",
            )
            st_rs = load_lora_safetensors(d2 / "adapter_model.safetensors")
            self.assertEqual(st_rs.scaling_source, "peft_adapter_config_rslora")
            self.assertAlmostEqual(st_rs.modules[0].scale, 4.0, places=9)

            # Regex suffix lookup + first-match ordering mirroring installed PEFT `get_pattern_key`.
            d3 = Path(td) / "peft_regex"
            d3.mkdir()
            save_file(
                {
                    "base_model.model.layers.0.q_proj.lora_A.weight": eye2.clone(),
                    "base_model.model.layers.0.q_proj.lora_B.weight": eye2.clone(),
                    "base_model.model.layers.0.k_proj.lora_A.weight": eye2.clone(),
                    "base_model.model.layers.0.k_proj.lora_B.weight": eye2.clone(),
                },
                str(d3 / "adapter_model.safetensors"),
            )
            (d3 / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "r": 2,
                        "lora_alpha": 8,
                        "use_rslora": False,
                        "alpha_pattern": {
                            r"layers\.\d+\.q_proj": 16,
                            r".*\.k_proj": 12,
                            r"layers\.0\.k_proj": 24,
                        },
                    }
                ),
                encoding="utf-8",
            )
            st_rx = load_lora_safetensors(d3 / "adapter_model.safetensors")
            rx_scales = {m.base_key.split(".")[-1]: m.scale for m in st_rx.modules}
            self.assertAlmostEqual(rx_scales["q_proj"], 8.0, places=9)
            self.assertAlmostEqual(rx_scales["k_proj"], 6.0, places=9)
            out_rx = Path(td) / "peft_rx_r2.safetensors"
            compress_lora_to_cartridge(d3 / "adapter_model.safetensors", out_rx, target_rank=2, export_format="fp16")
            reloaded_rx = load_lora_safetensors(out_rx)
            for mod in reloaded_rx.modules:
                b2, a2, sc = module_effective_factors(mod, dtype=torch.float64)
                dw = sc * (b2 @ a2)
                expected_amp = 8.0 if mod.base_key.endswith("q_proj") else 6.0
                self.assertTrue(torch.allclose(dw, expected_amp * torch.eye(2, dtype=torch.float64), atol=1e-2))

    def test_fp16_overflow_and_nan_rejected_before_publish(self) -> None:
        """Finite float32 factors overflowing FP16 (100000) must raise ValueError and publish nothing."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "overflow.safetensors"
            save_file(
                {
                    "lora_unet_down_blocks_0_proj.lora_down.weight": torch.tensor([[100000.0]], dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.lora_up.weight": torch.tensor([[100000.0]], dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(src),
            )
            dst = tdp / "should_not_exist.safetensors"
            with self.assertRaises(ValueError):
                compress_lora_to_cartridge(src, dst, target_rank=1, export_format="fp16")
            self.assertFalse(dst.exists())

            # NaN input in lowrank_squared_diff must raise, never clamp to 0.0.
            nan_t = torch.tensor([[float("nan")]], dtype=torch.float64)
            one_t = torch.tensor([[1.0]], dtype=torch.float64)
            with self.assertRaises(ValueError):
                lowrank_squared_diff(one_t, one_t, 1.0, nan_t, one_t, 1.0)

    def test_file_handling_no_source_overwrite_no_clobber_and_concurrent_race(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = _write_synthetic_sdxl_lora(tdp / "source.safetensors", seed=303, rank=4)

            # Never overwrite source even with overwrite=True.
            with self.assertRaises(ValueError):
                compress_lora_to_cartridge(src, src, target_rank=1, export_format="fp16", overwrite=True)

            # Reject existing destination unless overwrite=True.
            dst = tdp / "cart.safetensors"
            compress_lora_to_cartridge(src, dst, target_rank=1, export_format="fp16", overwrite=False)
            with self.assertRaises(FileExistsError):
                compress_lora_to_cartridge(src, dst, target_rank=1, export_format="fp16", overwrite=False)
            compress_lora_to_cartridge(src, dst, target_rank=2, export_format="fp16", overwrite=True)
            self.assertEqual(load_lora_safetensors(dst).modules[0].rank, 2)

            # Concurrent export race with overwrite=False: exactly one wins, others raise FileExistsError.
            race_dst = tdp / "race_cart.safetensors"

            def _worker(_i: int) -> str:
                try:
                    compress_lora_to_cartridge(src, race_dst, target_rank=1, export_format="fp16", overwrite=False)
                    return "ok"
                except FileExistsError:
                    return "exists"

            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(_worker, range(4)))
            self.assertEqual(results.count("ok"), 1)
            self.assertEqual(results.count("exists"), 3)
            self.assertTrue(race_dst.is_file())
            self.assertEqual(load_lora_safetensors(race_dst).modules[0].rank, 1)

    def test_per_target_clip_only_strengths_in_inspector(self) -> None:
        """CLIP-only deltas with strength_model=0, strength_clip=1 report eff norms [1, 1] and sum norm 2."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            eye1 = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
            up1 = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
            p1 = tdp / "clip_a.safetensors"
            p2 = tdp / "clip_b.safetensors"
            for p in (p1, p2):
                save_file(
                    {
                        "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": eye1,
                        "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_up.weight": up1,
                        "lora_te1_text_model_encoder_layers_0_mlp_fc1.alpha": torch.tensor(1.0, dtype=torch.float32),
                    },
                    str(p),
                )
            rep = inspect_lora_manifold(
                [load_lora_safetensors(p1), load_lora_safetensors(p2)],
                strengths_model=[0.0, 0.0],
                strengths_clip=[1.0, 1.0],
                include_text_encoder=True,
            )
            self.assertAlmostEqual(rep.effective_norms[0], 1.0, places=9)
            self.assertAlmostEqual(rep.effective_norms[1], 1.0, places=9)
            self.assertAlmostEqual(rep.total_stacked_norm, 2.0, places=9)
            self.assertAlmostEqual(rep.abs_cos_matrix[0][1], 1.0, places=9)

    def test_static_omc_zero_target_cancellation_and_impossible_rescaling(self) -> None:
        """Opposing +diag(1,0) and -diag(1,0) cancel to 0; disjoint_preserve_norm must emit norm 0, not 1."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            down = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
            up_pos = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
            up_neg = torch.tensor([[-1.0], [0.0]], dtype=torch.float32)
            p_pos = tdp / "pos.safetensors"
            p_neg = tdp / "neg.safetensors"
            save_file(
                {
                    "lora_unet_down_blocks_0_proj.lora_down.weight": down,
                    "lora_unet_down_blocks_0_proj.lora_up.weight": up_pos,
                    "lora_unet_down_blocks_0_proj.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_pos),
            )
            save_file(
                {
                    "lora_unet_down_blocks_0_proj.lora_down.weight": down,
                    "lora_unet_down_blocks_0_proj.lora_up.weight": up_neg,
                    "lora_unet_down_blocks_0_proj.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_neg),
            )
            plan = prepare_manifold_stack(
                [StackEntrySpec(load_lora_safetensors(p_pos)), StackEntrySpec(load_lora_safetensors(p_neg))],
                static_omc_mode="disjoint_preserve_norm",
                omc_seed=103951,
            )
            self.assertAlmostEqual(plan.total_norm_after_cap, 0.0, places=9)
            self.assertTrue(any("exact opposing cancellation" in w for w in plan.warnings))
            d0 = _make_dense_from_state_dict(plan.patches[0].state_dict, plan.patches[0].strength_model)
            d1 = _make_dense_from_state_dict(plan.patches[1].state_dict, plan.patches[1].strength_model)
            realized = float(torch.linalg.norm(d0["lora_unet_down_blocks_0_proj"] + d1["lora_unet_down_blocks_0_proj"]).item())
            self.assertAlmostEqual(realized, 0.0, places=9)

            # Impossible rescaling: 1-row matrix with adapter 0 all-zero and adapter 1 norm=1 -> mask gives row 0 to adapter 0.
            p_zero = tdp / "zero_1x2.safetensors"
            p_one = tdp / "one_1x2.safetensors"
            save_file(
                {
                    "lora_unet_down_blocks_0_proj.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.lora_up.weight": torch.tensor([[0.0]], dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_zero),
            )
            save_file(
                {
                    "lora_unet_down_blocks_0_proj.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.lora_up.weight": torch.tensor([[1.0]], dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_one),
            )
            with self.assertRaises(ValueError):
                prepare_manifold_stack(
                    [StackEntrySpec(load_lora_safetensors(p_zero)), StackEntrySpec(load_lora_safetensors(p_one))],
                    static_omc_mode="disjoint_preserve_norm",
                    omc_seed=103951,
                )

    def test_dora_and_diff_rejected_in_compressor_and_exact_modes_allowed_in_plain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_dora = tdp / "dora.safetensors"
            save_file(
                {
                    "lora_unet_down_blocks_0_proj.lora_down.weight": torch.eye(2, dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.lora_up.weight": torch.zeros((2, 2), dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.alpha": torch.tensor(2.0, dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.dora_scale": torch.tensor([[10.0], [10.0]], dtype=torch.float32),
                },
                str(p_dora),
            )
            p_diff = tdp / "mixed_diff.safetensors"
            save_file(
                {
                    "lora_unet_down_blocks_0_proj.lora_down.weight": torch.eye(2, dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.lora_up.weight": torch.eye(2, dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.alpha": torch.tensor(2.0, dtype=torch.float32),
                    "lora_unet_down_blocks_0_proj.diff": 10.0 * torch.eye(2, dtype=torch.float32),
                },
                str(p_diff),
            )

            for bad_p in (p_dora, p_diff):
                with self.assertRaises(ValueError):
                    compress_lora_to_cartridge(bad_p, tdp / f"{bad_p.stem}_out.safetensors", target_rank=1)
                st = load_lora_safetensors(bad_p)
                with self.assertRaises(ValueError):
                    prepare_manifold_stack([StackEntrySpec(st)], max_total_norm=1.0)
                with self.assertRaises(ValueError):
                    prepare_manifold_stack([StackEntrySpec(st), StackEntrySpec(st)], static_omc_mode="disjoint_unscaled")
                # Plain stacking remains compatible and forwards passthrough/DoRA cleanly.
                plain = prepare_manifold_stack([StackEntrySpec(st)], max_total_norm=0.0, static_omc_mode="off")
                self.assertEqual(len(plain.patches), 1)
                self.assertTrue(any("PASSTHROUGH FORWARDED" in w for w in plain.warnings))

    def test_inspector_17_loras_exact_overlap_collisions_and_norm_dominance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            specs = [
                ("lora_unet_down_blocks_0_attentions_0_to_q", 32, 32, ()),
                ("lora_unet_mid_block_attentions_0_to_k", 32, 32, ()),
                ("lora_unet_up_blocks_0_attentions_0_to_v", 32, 32, ()),
            ]
            paths: list[Path] = []
            for i in range(14):
                paths.append(_write_synthetic_sdxl_lora(tdp / f"ind_{i:02d}.safetensors", seed=1000 + i, rank=2, module_specs=specs))
            paths.append(_write_synthetic_sdxl_lora(tdp / "dup_of_0.safetensors", seed=1000, rank=2, module_specs=specs))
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
            paths.append(
                _write_synthetic_sdxl_lora(tdp / "giant_norm.safetensors", seed=2000, rank=2, scale_factor=10.0, module_specs=specs)
            )

            states = [load_lora_safetensors(p) for p in paths]
            self.assertEqual(len(states), 17)
            rep = inspect_lora_manifold(states, [1.0] * 17, collision_threshold=0.25, norm_dominance_ratio=3.0)

            self.assertEqual(rep.target_resolution_mode, "offline_file_keys")
            self.assertTrue(rep.has_collision)
            self.assertTrue(rep.has_norm_dominance)
            self.assertAlmostEqual(rep.abs_cos_matrix[0][14], 1.0, places=10)
            self.assertGreater(rep.abs_cos_matrix[1][15], 0.5)
            self.assertTrue(any("giant_norm" in w for w in rep.norm_dominance_warnings))

            dense_vecs = []
            for p in paths:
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

            parsed = json.loads(rep.overlap_json)
            self.assertEqual(len(parsed["names"]), 17)
            self.assertTrue(parsed["has_collision"])
            self.assertTrue(parsed["has_norm_dominance"])

            flux_p = _write_synthetic_sdxl_lora(
                tdp / "flux_like.safetensors",
                seed=3000,
                rank=2,
                module_specs=[("transformer_single_blocks_0_proj_out", 32, 32, ())],
            )
            mismatch_rep = inspect_lora_manifold([states[0], load_lora_safetensors(flux_p)])
            self.assertTrue(any("ARCHITECTURE MISMATCH" in w for w in mismatch_rep.mismatch_warnings))

    def test_greedy_low_overlap_selection_and_drop_collisions(self) -> None:
        mat = [
            [1.0, 0.9, 0.9, 0.02, 0.02],
            [0.9, 1.0, 0.9, 0.02, 0.02],
            [0.9, 0.9, 1.0, 0.02, 0.02],
            [0.02, 0.02, 0.02, 1.0, 0.02],
            [0.02, 0.02, 0.02, 0.02, 1.0],
        ]
        sel = select_low_overlap_subset(mat, max_active=3, mode="greedy_low_overlap")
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

            for pa, pb in zip(plan_omc_1.patches, plan_omc_2.patches):
                for k in pa.state_dict:
                    self.assertTrue(torch.equal(pa.state_dict[k], pb.state_dict[k]))
            any_diff = any(
                not torch.equal(plan_omc_1.patches[0].state_dict[k], plan_omc_other.patches[0].state_dict[k])
                for k in plan_omc_1.patches[0].state_dict
                if k.endswith(".lora_up.weight")
            )
            self.assertTrue(any_diff)

            denses = [_make_dense_from_state_dict(p.state_dict, p.strength_model) for p in plan_omc_1.patches]
            for i in range(3):
                for j in range(i + 1, 3):
                    ip = sum(float(torch.sum(denses[i][k] * denses[j][k]).item()) for k in denses[i])
                    self.assertLess(abs(ip), 1e-10)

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

    def test_large_cancellation_stable_fp64_qr_and_unresolved_rejection(self) -> None:
        """Large cancelling updates (+10000 and -9999) avoid FP32 Gram cancellation; unresolved FP64 cancellation fails closed."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_hi = tdp / "plus_10000.safetensors"
            p_lo = tdp / "minus_9999.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[10000.0], [0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_hi),
            )
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[-9999.0], [0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_lo),
            )
            km = {"diffusion_model.input_blocks.0.0": "diffusion_model.input_blocks.0.0.weight"}
            for prec in ("fp32", "fp64"):
                plan = prepare_manifold_stack(
                    [StackEntrySpec(load_lora_safetensors(p_hi)), StackEntrySpec(load_lora_safetensors(p_lo))],
                    max_total_norm=0.25,
                    model_key_map=km,
                    precision=prec,
                )
                self.assertAlmostEqual(plan.total_norm_before_cap, 1.0, places=6)
                self.assertAlmostEqual(plan.total_norm_after_cap, 0.25, places=6)
                self.assertTrue(any("HIGH CANCELLATION" in w for w in plan.warnings))

            # Extreme cancellation beyond FP64 resolution (+1e14 and -1e14 + 1) must fail closed under cap.
            p_big1 = tdp / "big1.safetensors"
            p_big2 = tdp / "big2.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float64),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[1e14], [0.0]], dtype=torch.float64),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float64),
                },
                str(p_big1),
            )
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float64),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[-1e14 + 1.0], [0.0]], dtype=torch.float64),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float64),
                },
                str(p_big2),
            )
            with self.assertRaises(ValueError):
                prepare_manifold_stack(
                    [StackEntrySpec(load_lora_safetensors(p_big1)), StackEntrySpec(load_lora_safetensors(p_big2))],
                    max_total_norm=0.25,
                    model_key_map=km,
                    precision="fp64",
                )

    def test_intra_file_duplicate_target_flagged_and_rejected_in_exact_modes(self) -> None:
        """One file aliasing diffusion_model.input_blocks.0.0 and unet.conv_in to the same weight is rejected in exact modes."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_dup = tdp / "intra_dup.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[10.0], [0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                    "unet.conv_in.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "unet.conv_in.lora_up.weight": torch.tensor([[-10.0], [0.0]], dtype=torch.float32),
                    "unet.conv_in.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_dup),
            )
            p_other = tdp / "other.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[0.0, 1.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[0.0], [1.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_other),
            )
            km = {
                "diffusion_model.input_blocks.0.0": "diffusion_model.input_blocks.0.0.weight",
                "unet.conv_in": "diffusion_model.input_blocks.0.0.weight",
            }
            rep = inspect_lora_manifold(
                [load_lora_safetensors(p_dup), load_lora_safetensors(p_other)],
                [1.0, 1.0],
                model_key_map=km,
            )
            self.assertTrue(any("DUPLICATE TARGET WITHIN ADAPTER" in w for w in rep.all_warnings))
            with self.assertRaises(ValueError):
                prepare_manifold_stack(
                    [StackEntrySpec(load_lora_safetensors(p_dup))],
                    max_total_norm=1.0,
                    model_key_map=km,
                )

    def test_locon_tucker_fp64_cap_intra_adapter_cancellation_and_mismatched_shapes(self) -> None:
        """LoCon/Tucker cap stays FP64 even under precision='fp32'; intra-adapter cancellation and mismatched shapes fail closed."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # (1) Two 1x1 rank-1 LoCons: (up, mid, down) = (1/16, 4097, 4097) and (-1/16, 4096, 4098).
            # True sum = (4097^2 - 4096*4098)/16 = 1/16 = 0.0625. Must not lose precision under precision='fp32'!
            p_lc1 = tdp / "locon_1.safetensors"
            p_lc2 = tdp / "locon_2.safetensors"
            save_file(
                {
                    "diffusion_model.conv.lora_up.weight": torch.tensor([[[[1.0 / 16.0]]]], dtype=torch.float32),
                    "diffusion_model.conv.lora_mid.weight": torch.tensor([[[[4097.0]]]], dtype=torch.float32),
                    "diffusion_model.conv.lora_down.weight": torch.tensor([[[[4097.0]]]], dtype=torch.float32),
                    "diffusion_model.conv.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_lc1),
            )
            save_file(
                {
                    "diffusion_model.conv.lora_up.weight": torch.tensor([[[[-1.0 / 16.0]]]], dtype=torch.float32),
                    "diffusion_model.conv.lora_mid.weight": torch.tensor([[[[4096.0]]]], dtype=torch.float32),
                    "diffusion_model.conv.lora_down.weight": torch.tensor([[[[4098.0]]]], dtype=torch.float32),
                    "diffusion_model.conv.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_lc2),
            )
            km_lc = {"diffusion_model.conv": "diffusion_model.conv.weight"}
            shapes_lc = {"diffusion_model.conv.weight": (1, 1, 1, 1)}
            for prec in ("fp32", "fp64"):
                plan = prepare_manifold_stack(
                    [StackEntrySpec(load_lora_safetensors(p_lc1)), StackEntrySpec(load_lora_safetensors(p_lc2))],
                    max_total_norm=0.01,
                    model_key_map=km_lc,
                    model_target_shapes=shapes_lc,
                    precision=prec,
                )
                self.assertAlmostEqual(plan.total_norm_before_cap, 0.0625, places=6)
                self.assertAlmostEqual(plan.total_norm_after_cap, 0.01, places=6)

            # (2) Intra-adapter rank cancellation: s=2^24, B=[[s,s,1],[s,s,0],[0,0,0]], A=[[s,s,0],[-s,-s,0],[-1,0,0]].
            # Uncancelled operand bound ~1.13e15 >> FP64 resolution -> must fail closed under cap=0.95!
            s = float(2**24)
            p_ic = tdp / "intra_cancel.safetensors"
            save_file(
                {
                    "diffusion_model.lin.lora_up.weight": torch.tensor(
                        [[s, s, 1.0], [s, s, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32
                    ),
                    "diffusion_model.lin.lora_down.weight": torch.tensor(
                        [[s, s, 0.0], [-s, -s, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float32
                    ),
                    "diffusion_model.lin.alpha": torch.tensor(3.0, dtype=torch.float32),
                },
                str(p_ic),
            )
            km_ic = {"diffusion_model.lin": "diffusion_model.lin.weight"}
            shapes_ic = {"diffusion_model.lin.weight": (3, 3)}
            with self.assertRaises(ValueError):
                prepare_manifold_stack(
                    [StackEntrySpec(load_lora_safetensors(p_ic))],
                    max_total_norm=0.95,
                    model_key_map=km_ic,
                    model_target_shapes=shapes_ic,
                    precision="fp64",
                )

            # (3) Incompatible unfolded shapes [2, 2] vs [1, 4] on the same 2x2 target MUST fail closed in exact modes!
            p_2x2 = tdp / "shape_2x2.safetensors"
            p_1x4 = tdp / "shape_1x4.safetensors"
            save_file(
                {
                    "diffusion_model.w.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.w.lora_up.weight": torch.tensor([[1.0], [0.0]], dtype=torch.float32),
                    "diffusion_model.w.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_2x2),
            )
            save_file(
                {
                    "diffusion_model.w.lora_down.weight": torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.w.lora_up.weight": torch.tensor([[1.0]], dtype=torch.float32),
                    "diffusion_model.w.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_1x4),
            )
            km_w = {"diffusion_model.w": "diffusion_model.w.weight"}
            for kw in ({"max_total_norm": 1.0}, {"static_omc_mode": "disjoint_unscaled"}):
                with self.assertRaises(ValueError):
                    prepare_manifold_stack(
                        [StackEntrySpec(load_lora_safetensors(p_2x2)), StackEntrySpec(load_lora_safetensors(p_1x4))],
                        model_key_map=km_w,
                        **kw,
                    )
            # Even with model_target_shapes alone, two [1, 4] adapters on a (2, 2) target must fail closed under OMC/cap.
            with self.assertRaises(ValueError):
                prepare_manifold_stack(
                    [StackEntrySpec(load_lora_safetensors(p_1x4)), StackEntrySpec(load_lora_safetensors(p_1x4))],
                    model_key_map=km_w,
                    model_target_shapes={"diffusion_model.w.weight": (2, 2)},
                    static_omc_mode="disjoint_unscaled",
                )


if __name__ == "__main__":
    unittest.main()
