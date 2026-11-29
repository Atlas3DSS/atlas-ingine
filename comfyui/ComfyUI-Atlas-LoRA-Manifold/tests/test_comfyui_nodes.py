# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""ComfyUI node contract, zero-lock-in audit, workflow JSON validation, and live
stock ComfyUI ModelPatcher integration smoke tests."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

PACK_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


def _load_pack_like_comfyui():
    """Load the custom node pack via importlib exactly as ComfyUI's load_custom_node() does."""
    mod_name = "ComfyUI-Atlas-LoRA-Manifold"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(
        mod_name,
        str(PACK_ROOT / "__init__.py"),
        submodule_search_locations=[str(PACK_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


pack_init = _load_pack_like_comfyui()
NODE_CLASS_MAPPINGS = pack_init.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = pack_init.NODE_DISPLAY_NAME_MAPPINGS
AtlasLoRACartridgeCompressor = NODE_CLASS_MAPPINGS["AtlasLoRACartridgeCompressor"]
AtlasLoRAManifoldInspector = NODE_CLASS_MAPPINGS["AtlasLoRAManifoldInspector"]
AtlasLoRAManifoldStacker = NODE_CLASS_MAPPINGS["AtlasLoRAManifoldStacker"]
AtlasLoRAStackEntry = NODE_CLASS_MAPPINGS["AtlasLoRAStackEntry"]

from test_manifold_math import _make_dense_from_state_dict, _write_synthetic_sdxl_lora  # noqa: E402


class TestComfyUINodes(unittest.TestCase):
    def test_registration_and_zero_atlas_ingine_dependency(self) -> None:
        expected = {
            "AtlasLoRACartridgeCompressor",
            "AtlasLoRAManifoldInspector",
            "AtlasLoRAManifoldStacker",
            "AtlasLoRAStackEntry",
        }
        self.assertEqual(set(pack_init.NODE_CLASS_MAPPINGS.keys()), expected)
        self.assertEqual(set(pack_init.NODE_DISPLAY_NAME_MAPPINGS.keys()), expected)

        forbidden_modules = {"atlas_ingine", "ingine", "pyingine"}
        forbidden_tokens = ("/home/", "/mnt/storage", "wtatum84", "quincy", "monkeypc")
        for py_file in sorted(PACK_ROOT.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_modules, f"Forbidden import {top} in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_modules, f"Forbidden import {top} in {py_file}")
            if py_file.name != "test_comfyui_nodes.py":
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, src, f"Private path/host token {tok!r} leaked in {py_file}")

    def test_honest_tooltips_match_lora_explainer(self) -> None:
        stacker_inputs = AtlasLoRAManifoldStacker.INPUT_TYPES()["required"]
        band_tip = stacker_inputs["band_routing_preset"][1]["tooltip"].lower()
        omc_tip = stacker_inputs["static_omc_mode"][1]["tooltip"].lower()
        norm_tip = stacker_inputs["max_total_norm"][1]["tooltip"].lower()

        self.assertIn("exploratory", band_tip)
        self.assertIn("single accelerator", band_tip)
        self.assertIn("docs/lora_explainer.md", band_tip)
        self.assertIn("static", omc_tip)
        self.assertIn("not per-step dynamic", omc_tip)
        self.assertIn("docs/lora_explainer.md", norm_tip)

        comp_tip = AtlasLoRACartridgeCompressor.INPUT_TYPES()["required"]["target_rank"][1]["tooltip"].lower()
        self.assertIn("docs/lora_explainer.md", comp_tip)
        self.assertIn("tcd", comp_tip)

        insp_tip = AtlasLoRAManifoldInspector.INPUT_TYPES()["required"]["collision_threshold"][1]["tooltip"].lower()
        self.assertIn("docs/lora_explainer.md", insp_tip)

    def test_example_workflow_json_valid(self) -> None:
        wf_path = PACK_ROOT / "examples" / "atlas_lora_manifold_workflow.json"
        self.assertTrue(wf_path.is_file())
        raw = wf_path.read_text(encoding="utf-8")
        for tok in ("/home/", "/mnt/storage", "wtatum84"):
            self.assertNotIn(tok, raw)
        wf = json.loads(raw)
        nodes_by_id = {n["id"]: n for n in wf["nodes"]}
        self.assertEqual(len(nodes_by_id), len(wf["nodes"]))

        # Validate every link points to valid source/target nodes, slots, and matching types.
        link_ids = set()
        for link in wf["links"]:
            lid, src_id, src_slot, dst_id, dst_slot, ltype = link
            self.assertNotIn(lid, link_ids)
            link_ids.add(lid)
            src = nodes_by_id[src_id]
            dst = nodes_by_id[dst_id]
            self.assertEqual(src["outputs"][src_slot]["type"], ltype)
            self.assertEqual(dst["inputs"][dst_slot]["type"], ltype)
            self.assertEqual(dst["inputs"][dst_slot]["link"], lid)

        # Validate every Atlas node widget list count matches non-linked widget inputs in INPUT_TYPES.
        non_widget_types = {"MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "ATLAS_LORA_STACK"}
        for n in wf["nodes"]:
            ntype = n["type"]
            if ntype not in NODE_CLASS_MAPPINGS:
                continue
            cls = NODE_CLASS_MAPPINGS[ntype]
            it = cls.INPUT_TYPES()
            expected_widgets = 0
            for section in ("required", "optional"):
                for _, spec in it.get(section, {}).items():
                    dtype = spec[0]
                    if isinstance(dtype, list) or dtype not in non_widget_types:
                        expected_widgets += 1
            self.assertEqual(
                len(n["widgets_values"]),
                expected_widgets,
                f"Widget count mismatch on {ntype}: got {len(n['widgets_values'])}, expected {expected_widgets}",
            )
            self.assertEqual(len(n["outputs"]), len(cls.RETURN_TYPES))

    def test_end_to_end_nodes_pipeline_fp16_and_int4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src_a = _write_synthetic_sdxl_lora(tdp / "style_a.safetensors", seed=801, rank=6)
            src_b = _write_synthetic_sdxl_lora(tdp / "style_b.safetensors", seed=802, rank=6)

            comp = AtlasLoRACartridgeCompressor()
            res_fp16 = comp.compress(
                lora_name="style_a.safetensors",
                target_rank=2,
                export_format="fp16",
                precision="fp64",
                lora_path_override=str(src_a),
                output_dir_override=str(tdp / "out"),
            )
            cart_fp16_path, rep_fp16, r1_a, r2_a, ratio_a = res_fp16["result"]
            self.assertTrue(Path(cart_fp16_path).is_file())
            self.assertGreater(r2_a, r1_a)
            self.assertGreater(ratio_a, 1.0)
            self.assertIn("FP16", rep_fp16)

            res_int4 = comp.compress(
                lora_name="style_b.safetensors",
                target_rank=2,
                export_format="int4",
                precision="fp64",
                lora_path_override=str(src_b),
                output_dir_override=str(tdp / "out"),
            )
            cart_int4_path = res_int4["result"][0]
            self.assertTrue(Path(cart_int4_path).is_file())

            # Chain FP16 cartridge + INT4 cartridge through StackEntry -> Inspector -> Stacker
            entry = AtlasLoRAStackEntry()
            (stack1,) = entry.append_entry("None", 1.0, 1.0, 1.0, 1.0, 0.0, lora_path_override=cart_fp16_path)
            (stack2,) = entry.append_entry("None", 1.0, 1.0, 0.0, 0.0, 1.0, lora_stack=stack1, lora_path_override=cart_int4_path)
            self.assertEqual(len(stack1), 1)
            self.assertEqual(len(stack2), 2)

            inspector = AtlasLoRAManifoldInspector()
            insp_out = inspector.inspect(collision_threshold=0.25, norm_dominance_ratio=3.0, lora_stack=stack2)
            out_stack, insp_rep, overlap_json, has_coll, has_dom = insp_out["result"]
            self.assertEqual(len(out_stack), 2)
            self.assertIn("Pairwise |cos| matrix:", insp_rep)
            parsed = json.loads(overlap_json)
            self.assertEqual(len(parsed["abs_cos_matrix"]), 2)
            self.assertFalse(has_coll)

            applied_patches: list[tuple[dict[str, torch.Tensor], float, float]] = []

            def fake_patch_fn(model, clip, sd, sm, sc):
                applied_patches.append((sd, sm, sc))
                return (model, clip)

            stacker = AtlasLoRAManifoldStacker()
            st_out = stacker.apply_stack(
                model="dummy_model",
                clip="dummy_clip",
                lora_stack=out_stack,
                max_total_norm=0.5,
                selection_mode="keep_all",
                band_routing_preset="custom_per_entry",
                static_omc_mode="off",
                patch_fn=fake_patch_fn,
            )
            m_out, c_out, st_rep, tot_norm = st_out["result"]
            self.assertEqual(m_out, "dummy_model")
            self.assertEqual(c_out, "dummy_clip")
            self.assertEqual(len(applied_patches), 2)
            self.assertLessEqual(tot_norm, 0.5 + 1e-6)
            self.assertIn("Atlas LoRA Manifold Stacker", st_rep)

    def test_live_stock_comfyui_modelpatcher_smoke(self) -> None:
        """Exercise REAL ComfyUI comfy.sd.load_lora_for_models + ModelPatcher when ComfyUI is on sys.path."""
        try:
            import comfy.lora  # type: ignore[import-not-found]
            import comfy.model_patcher  # type: ignore[import-not-found]
            import comfy.sd  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("ComfyUI runtime not on sys.path (run with ComfyUI .venv for live smoke)")

        import types

        class TinyUNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model_config = types.SimpleNamespace(unet_config={})
                self.diffusion_model = torch.nn.Module()
                self.diffusion_model.input_blocks = torch.nn.ModuleList([torch.nn.Linear(32, 48, bias=False)])
                self.diffusion_model.middle_block = torch.nn.ModuleList([torch.nn.Linear(48, 48, bias=False)])
                self.diffusion_model.output_blocks = torch.nn.ModuleList([torch.nn.Linear(48, 64, bias=False)])

        torch.manual_seed(42)
        base_model = TinyUNet()
        # Snap initial weights to FP16 grid so ComfyUI's default FP16 intermediate patch math has zero base-cast drift.
        with torch.no_grad():
            for p in base_model.parameters():
                p.copy_(p.to(torch.float16).to(torch.float32))
        w_in_orig = base_model.diffusion_model.input_blocks[0].weight.detach().clone()
        w_mid_orig = base_model.diffusion_model.middle_block[0].weight.detach().clone()
        w_out_orig = base_model.diffusion_model.output_blocks[0].weight.detach().clone()

        patcher = comfy.model_patcher.ModelPatcher(base_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

        # Create two synthetic LoRAs targeting TinyUNet's exact ComfyUI diffusion_model keys.
        specs = [
            ("diffusion_model.input_blocks.0", 48, 32, ()),
            ("diffusion_model.middle_block.0", 48, 48, ()),
            ("diffusion_model.output_blocks.0", 64, 48, ()),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_a = _write_synthetic_sdxl_lora(tdp / "tiny_a.safetensors", seed=901, rank=4, include_conv=False, module_specs=specs)
            p_b = _write_synthetic_sdxl_lora(tdp / "tiny_b.safetensors", seed=902, rank=4, include_conv=False, module_specs=specs)

            # 1) Compress A to FP16 cartridge and load via STOCK ComfyUI comfy.sd.load_lora_for_models!
            comp = AtlasLoRACartridgeCompressor()
            cart_a = comp.compress("tiny_a.safetensors", target_rank=2, export_format="fp16", lora_path_override=str(p_a), output_dir_override=str(tdp / "c"))["result"][0]
            cart_b = comp.compress("tiny_b.safetensors", target_rank=2, export_format="int4", lora_path_override=str(p_b), output_dir_override=str(tdp / "c"))["result"][0]

            from safetensors import safe_open

            sd_a = {}
            with safe_open(cart_a, framework="pt", device="cpu") as f:
                for k in f.keys():
                    sd_a[k] = f.get_tensor(k)
            m_direct, _ = comfy.sd.load_lora_for_models(patcher, None, sd_a, 1.0, 0.0)
            m_direct.patch_model()
            expected_a = _make_dense_from_state_dict(sd_a, 1.0)
            self.assertTrue(
                torch.allclose(
                    base_model.diffusion_model.input_blocks[0].weight,
                    w_in_orig + expected_a["diffusion_model.input_blocks.0"].to(torch.float32),
                    atol=5e-4,
                )
            )
            m_direct.unpatch_model()

            # 2) Run AtlasLoRAManifoldStacker live with FP16 cartridge + INT4 cartridge + static OMC + norm cap!
            entry = AtlasLoRAStackEntry()
            (st1,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=cart_a)
            (st2,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_stack=st1, lora_path_override=cart_b)

            stacker = AtlasLoRAManifoldStacker()
            res = stacker.apply_stack(
                model=patcher,
                clip=None,
                lora_stack=st2,
                max_total_norm=0.4,
                selection_mode="keep_all",
                band_routing_preset="off",
                static_omc_mode="disjoint_preserve_norm",
                omc_seed=103951,
            )
            patched_mp, _, rep, tot_norm = res["result"]
            self.assertAlmostEqual(tot_norm, 0.4, places=5)
            patched_mp.patch_model()
            delta_in = base_model.diffusion_model.input_blocks[0].weight - w_in_orig
            delta_mid = base_model.diffusion_model.middle_block[0].weight - w_mid_orig
            delta_out = base_model.diffusion_model.output_blocks[0].weight - w_out_orig
            realized_norm = float(
                torch.sqrt(torch.sum(delta_in**2) + torch.sum(delta_mid**2) + torch.sum(delta_out**2)).item()
            )
            self.assertAlmostEqual(realized_norm, 0.4, places=3)
            patched_mp.unpatch_model()


if __name__ == "__main__":
    unittest.main()
