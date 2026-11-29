# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""ComfyUI node contract, zero-lock-in audit, workflow JSON validation, and live
stock ComfyUI ModelPatcher integration smoke tests (including same-target aliases,
DoRA/.diff rejection vs plain compatibility, and realized weight checks)."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from safetensors import safe_open
from safetensors.torch import save_file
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
nodes_mod = sys.modules["ComfyUI-Atlas-LoRA-Manifold.nodes"]
NODE_CLASS_MAPPINGS = pack_init.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = pack_init.NODE_DISPLAY_NAME_MAPPINGS
AtlasLoRACartridgeCompressor = NODE_CLASS_MAPPINGS["AtlasLoRACartridgeCompressor"]
AtlasLoRAManifoldInspector = NODE_CLASS_MAPPINGS["AtlasLoRAManifoldInspector"]
AtlasLoRAManifoldStacker = NODE_CLASS_MAPPINGS["AtlasLoRAManifoldStacker"]
AtlasLoRAStackEntry = NODE_CLASS_MAPPINGS["AtlasLoRAStackEntry"]

from test_manifold_math import _make_dense_from_state_dict, _write_synthetic_sdxl_lora  # noqa: E402


class TestComfyUINodes(unittest.TestCase):
    def test_registration_signatures_and_zero_atlas_ingine_dependency(self) -> None:
        expected = {
            "AtlasLoRACartridgeCompressor",
            "AtlasLoRAManifoldInspector",
            "AtlasLoRAManifoldStacker",
            "AtlasLoRAStackEntry",
        }
        self.assertEqual(set(pack_init.NODE_CLASS_MAPPINGS.keys()), expected)
        self.assertEqual(set(pack_init.NODE_DISPLAY_NAME_MAPPINGS.keys()), expected)

        # Public ComfyUI FUNCTION signatures must match declared INPUT_TYPES strictly (no hidden test kwargs).
        for name, cls in NODE_CLASS_MAPPINGS.items():
            it = cls.INPUT_TYPES()
            declared = set(it.get("required", {}).keys()) | set(it.get("optional", {}).keys())
            fn = getattr(cls, cls.FUNCTION)
            params = set(inspect.signature(fn).parameters.keys()) - {"self"}
            self.assertEqual(
                params,
                declared,
                f"Public FUNCTION signature mismatch on {name}: extra={params - declared}, missing={declared - params}",
            )

        forbidden_modules = {"atlas_ingine", "ingine", "pyingine"}
        forbidden_path_prefixes = ("/home/", "/mnt/storage", "/Users/", "C:\\Users\\")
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
                for tok in forbidden_path_prefixes:
                    self.assertNotIn(tok, src, f"Hardcoded local path prefix {tok!r} leaked in {py_file}")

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
        self.assertIn("one norm-matched k=8 stack", omc_tip)
        self.assertIn("docs/lora_explainer.md", norm_tip)

        comp_inputs = AtlasLoRACartridgeCompressor.INPUT_TYPES()["required"]
        comp_tip = comp_inputs["target_rank"][1]["tooltip"].lower()
        keep_tip = comp_inputs["keep_top_energy_pct"][1]["tooltip"].lower()
        self.assertIn("docs/lora_explainer.md", comp_tip)
        self.assertIn("tcd", comp_tip)
        self.assertIn("individual modules", keep_tip)
        self.assertIn("whole transformer blocks", keep_tip)

        insp_tip = AtlasLoRAManifoldInspector.INPUT_TYPES()["required"]["collision_threshold"][1]["tooltip"].lower()
        self.assertIn("246 stored", insp_tip)
        self.assertIn("202 in 42", insp_tip)
        self.assertIn("docs/lora_explainer.md", insp_tip)

    def test_example_workflow_json_valid(self) -> None:
        wf_path = PACK_ROOT / "examples" / "atlas_lora_manifold_workflow.json"
        self.assertTrue(wf_path.is_file())
        raw = wf_path.read_text(encoding="utf-8")
        for tok in ("/home/", "/mnt/storage", "/Users/"):
            self.assertNotIn(tok, raw)
        wf = json.loads(raw)
        nodes_by_id = {n["id"]: n for n in wf["nodes"]}
        self.assertEqual(len(nodes_by_id), len(wf["nodes"]))

        link_ids = set()
        preview_sources = set()
        for link in wf["links"]:
            lid, src_id, src_slot, dst_id, dst_slot, ltype = link
            self.assertNotIn(lid, link_ids)
            link_ids.add(lid)
            src = nodes_by_id[src_id]
            dst = nodes_by_id[dst_id]
            self.assertEqual(src["outputs"][src_slot]["type"], ltype)
            self.assertIn(dst["inputs"][dst_slot]["type"], (ltype, "*"))
            self.assertEqual(dst["inputs"][dst_slot]["link"], lid)
            if dst["type"] == "PreviewAny":
                preview_sources.add((src["type"], src["outputs"][src_slot]["name"]))

        # Verify Preview as Text (PreviewAny) boxes are wired to all three report outputs.
        self.assertIn(("AtlasLoRAManifoldInspector", "report"), preview_sources)
        self.assertIn(("AtlasLoRAManifoldStacker", "report"), preview_sources)
        self.assertIn(("AtlasLoRACartridgeCompressor", "report"), preview_sources)

        # Verify neutral starter Stacker defaults in the example workflow (cap=0.0, selection=keep_all).
        stacker_nodes = [n for n in wf["nodes"] if n["type"] == "AtlasLoRAManifoldStacker"]
        self.assertEqual(len(stacker_nodes), 1)
        self.assertEqual(stacker_nodes[0]["widgets_values"][0], 0.0)
        self.assertEqual(stacker_nodes[0]["widgets_values"][1], "keep_all")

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
            out_dir = tdp / "out"
            out_dir.mkdir()

            comp = AtlasLoRACartridgeCompressor()
            with mock.patch.object(nodes_mod, "_resolve_cartridge_output_dir", return_value=out_dir):
                res_fp16 = comp.compress(
                    lora_name="style_a.safetensors",
                    target_rank=2,
                    export_format="fp16",
                    precision="fp64",
                    lora_path_override=str(src_a),
                )
                cart_fp16_path, rep_fp16, r1_a, r2_a, ratio_a = res_fp16["result"]
                self.assertTrue(Path(cart_fp16_path).is_file())
                self.assertGreater(r2_a, r1_a)
                self.assertGreater(ratio_a, 1.0)
                self.assertIn("FP16", rep_fp16)

                # Reject silent overwrite when overwrite_existing=False.
                with self.assertRaises(FileExistsError):
                    comp.compress(
                        lora_name="style_a.safetensors",
                        target_rank=2,
                        export_format="fp16",
                        precision="fp64",
                        overwrite_existing=False,
                        lora_path_override=str(src_a),
                    )

                res_int4 = comp.compress(
                    lora_name="style_b.safetensors",
                    target_rank=2,
                    export_format="int4",
                    precision="fp64",
                    lora_path_override=str(src_b),
                )
                cart_int4_path = res_int4["result"][0]
                self.assertTrue(Path(cart_int4_path).is_file())

            entry = AtlasLoRAStackEntry()
            (stack1,) = entry.append_entry("None", 1.0, 1.0, 1.0, 1.0, 0.0, lora_path_override=cart_fp16_path)
            (stack2,) = entry.append_entry("None", 1.0, 1.0, 0.0, 0.0, 1.0, lora_stack=stack1, lora_path_override=cart_int4_path)
            self.assertEqual(len(stack1), 1)
            self.assertEqual(len(stack2), 2)

            inspector = AtlasLoRAManifoldInspector()
            insp_out = inspector.inspect(collision_threshold=0.25, norm_dominance_ratio=3.0, lora_stack=stack2)
            out_stack, insp_rep, overlap_json, has_coll, _ = insp_out["result"]
            self.assertEqual(len(out_stack), 2)
            self.assertIn("OFFLINE FILE-KEY ESTIMATE", insp_rep)
            self.assertIn("Pairwise |cos| matrix:", insp_rep)
            parsed = json.loads(overlap_json)
            self.assertEqual(len(parsed["abs_cos_matrix"]), 2)
            self.assertFalse(has_coll)

            # Build explicit mock key map for offline stacker unit check (private helpers mocked, not public signature).
            sd_keys = set()
            for p in (cart_fp16_path,):
                with safe_open(p, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if k.endswith(".lora_down.weight"):
                            base = k[: -len(".lora_down.weight")]
                            sd_keys.add(base)
            mock_km = {b: f"{b}.weight" for b in sd_keys}

            applied_patches: list[tuple[dict[str, torch.Tensor], float, float]] = []

            def fake_patch(model, clip, sd, sm, sc):
                applied_patches.append((sd, sm, sc))
                return (model, clip)

            stacker = AtlasLoRAManifoldStacker()
            with mock.patch.object(nodes_mod, "_extract_comfy_key_maps", return_value=(mock_km, None)), mock.patch.object(
                nodes_mod, "_apply_comfy_patch", side_effect=fake_patch
            ):
                st_out = stacker.apply_stack(
                    model="dummy_model",
                    clip="dummy_clip",
                    lora_stack=out_stack,
                    max_total_norm=0.5,
                    selection_mode="keep_all",
                    band_routing_preset="custom_per_entry",
                    static_omc_mode="off",
                )
            m_out, c_out, st_rep, tot_norm = st_out["result"]
            self.assertEqual(m_out, "dummy_model")
            self.assertEqual(c_out, "dummy_clip")
            self.assertEqual(len(applied_patches), 2)
            self.assertLessEqual(tot_norm, 0.5 + 1e-6)
            self.assertIn("Atlas LoRA Manifold Stacker", st_rep)

    def test_live_stock_comfyui_modelpatcher_smoke(self) -> None:
        """Exercise REAL ComfyUI ModelPatcher: FP16/INT4 cartridges, same-target aliases, DoRA/.diff refusal, and opposing OMC."""
        try:
            import comfy.model_patcher  # type: ignore[import-not-found]
            import comfy.sd  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("ComfyUI runtime not on sys.path (run with ComfyUI .venv for live smoke)")

        # 1) 2x2 U-Net fixture where BOTH `diffusion_model.input_blocks.0.0` AND `unet.conv_in`
        # map to the exact same weight `diffusion_model.input_blocks.0.0.weight` via ComfyUI's key map!
        class AliasUNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model_config = types.SimpleNamespace(
                    unet_config={
                        "num_res_blocks": [1],
                        "channel_mult": [1],
                        "attention_resolutions": [],
                        "transformer_depth": [0],
                        "transformer_depth_output": [0, 0],
                        "transformer_depth_middle": 0,
                        "model_channels": 2,
                        "use_spatial_transformer": False,
                    }
                )
                self.diffusion_model = torch.nn.Module()
                block0 = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
                self.diffusion_model.input_blocks = torch.nn.ModuleList([block0])
                with torch.no_grad():
                    self.diffusion_model.input_blocks[0][0].weight.copy_(torch.eye(2, dtype=torch.float32))

        alias_model = AliasUNet()
        w_eye = alias_model.diffusion_model.input_blocks[0][0].weight.detach().clone()
        alias_patcher = comfy.model_patcher.ModelPatcher(
            alias_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
        )

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            down = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
            up = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
            p_native = tdp / "alias_native.safetensors"
            p_diffusers = tdp / "alias_conv_in.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": down,
                    "diffusion_model.input_blocks.0.0.lora_up.weight": up,
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_native),
            )
            save_file(
                {
                    "unet.conv_in.lora_down.weight": down,
                    "unet.conv_in.lora_up.weight": up,
                    "unet.conv_in.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_diffusers),
            )

            entry = AtlasLoRAStackEntry()
            (st1,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_native))
            (st2,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_stack=st1, lora_path_override=str(p_diffusers))

            # Inspector with MODEL connected detects exact |cos| == 1.0 across the two aliases!
            inspector = AtlasLoRAManifoldInspector()
            insp_res = inspector.inspect(model=alias_patcher, lora_stack=st2)["result"]
            _, insp_rep, insp_json, has_coll, _ = insp_res
            parsed = json.loads(insp_json)
            self.assertEqual(parsed["target_resolution_mode"], "exact_model_targets")
            self.assertTrue(has_coll)
            self.assertAlmostEqual(parsed["abs_cos_matrix"][0][1], 1.0, places=6)
            self.assertAlmostEqual(parsed["total_stacked_norm"], 2.0, places=6)
            self.assertIn("exact_model_targets", insp_rep)

            # Stacker cap=1.0 on same-target aliases MUST realize exact norm 1.0 on ModelPatcher (not 1.4142)!
            stacker = AtlasLoRAManifoldStacker()
            cap_res = stacker.apply_stack(model=alias_patcher, lora_stack=st2, max_total_norm=1.0)["result"]
            mp_cap, _, _, rep_norm = cap_res
            self.assertAlmostEqual(rep_norm, 1.0, places=5)
            mp_cap.patch_model()
            realized_cap = float(torch.linalg.norm(alias_model.diffusion_model.input_blocks[0][0].weight - w_eye).item())
            self.assertAlmostEqual(realized_cap, 1.0, places=3)
            mp_cap.unpatch_model()

            # Stacker static OMC on same-target aliases MUST mask the 1 shared target!
            omc_res = stacker.apply_stack(
                model=alias_patcher, lora_stack=st2, static_omc_mode="disjoint_unscaled", omc_seed=103951
            )["result"]
            mp_omc, _, omc_rep, _ = omc_res
            self.assertIn("masked 1 shared target(s)", omc_rep)
            self.assertIn("max |<dW_i, dW_j>|=0.00e+00", omc_rep)
            mp_omc.patch_model()
            realized_omc = float(torch.linalg.norm(alias_model.diffusion_model.input_blocks[0][0].weight - w_eye).item())
            self.assertAlmostEqual(realized_omc, 1.0, places=3)
            mp_omc.unpatch_model()

            # Opposing +diag(1,0) and -diag(1,0) aliases under disjoint_preserve_norm MUST realize norm 0.0!
            (st_opp1,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_native))
            (st_opp2,) = entry.append_entry("None", -1.0, 0.0, 1.0, 1.0, 1.0, lora_stack=st_opp1, lora_path_override=str(p_diffusers))
            opp_res = stacker.apply_stack(
                model=alias_patcher, lora_stack=st_opp2, static_omc_mode="disjoint_preserve_norm", omc_seed=103951
            )["result"]
            mp_opp, _, _, opp_norm = opp_res
            self.assertAlmostEqual(opp_norm, 0.0, places=6)
            mp_opp.patch_model()
            realized_opp = float(torch.linalg.norm(alias_model.diffusion_model.input_blocks[0][0].weight - w_eye).item())
            self.assertAlmostEqual(realized_opp, 0.0, places=5)
            mp_opp.unpatch_model()

            # DoRA and mixed LoRA+.diff MUST fail closed under cap=1.0, but succeed cleanly in plain mode!
            p_dora = tdp / "dora_2x2.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.eye(2, dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.zeros((2, 2), dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(2.0, dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.dora_scale": torch.tensor([[10.0], [10.0]], dtype=torch.float32),
                },
                str(p_dora),
            )
            p_diff = tdp / "diff_2x2.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": down,
                    "diffusion_model.input_blocks.0.0.lora_up.weight": up,
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.diff": 10.0 * torch.eye(2, dtype=torch.float32),
                },
                str(p_diff),
            )
            for bad_p in (p_dora, p_diff):
                (st_bad,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(bad_p))
                with self.assertRaises(ValueError):
                    stacker.apply_stack(model=alias_patcher, lora_stack=st_bad, max_total_norm=1.0)
                # Plain stacking remains compatible.
                mp_plain, _, plain_rep, _ = stacker.apply_stack(model=alias_patcher, lora_stack=st_bad, max_total_norm=0.0)["result"]
                self.assertIn("PASSTHROUGH FORWARDED", plain_rep)
                mp_plain.patch_model()
                mp_plain.unpatch_model()

            # (A) Intra-file duplicate aliases (+10/-10 and +10/+10 in ONE file) MUST be flagged by
            # Inspector and refused under exact cap=1.0 (while two-file aliases above stay additive).
            for label, val_b in (("cancel", -10.0), ("same", 10.0)):
                p_intra = tdp / f"intra_{label}.safetensors"
                save_file(
                    {
                        "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                        "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[10.0], [0.0]], dtype=torch.float32),
                        "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                        "unet.conv_in.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                        "unet.conv_in.lora_up.weight": torch.tensor([[val_b], [0.0]], dtype=torch.float32),
                        "unet.conv_in.alpha": torch.tensor(1.0, dtype=torch.float32),
                    },
                    str(p_intra),
                )
                (st_intra,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_intra))
                (st_intra2,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_stack=st_intra, lora_path_override=str(p_native))
                _, intra_insp_rep, _, _, _ = inspector.inspect(model=alias_patcher, lora_stack=st_intra2)["result"]
                self.assertIn("DUPLICATE TARGET WITHIN ADAPTER", intra_insp_rep)
                with self.assertRaises(ValueError):
                    stacker.apply_stack(model=alias_patcher, lora_stack=st_intra, max_total_norm=1.0)

            # (B) PEFT factor names (.lora_A.weight / .lora_B.weight) + .dora_scale MUST forward the
            # exact stock-consumed .dora_scale key in plain mode and match stock load_lora_for_models!
            p_peft_dora = tdp / "peft_dora_2x2.safetensors"
            peft_dora_sd = {
                "diffusion_model.input_blocks.0.0.lora_A.weight": torch.eye(2, dtype=torch.float32),
                "diffusion_model.input_blocks.0.0.lora_B.weight": torch.zeros((2, 2), dtype=torch.float32),
                "diffusion_model.input_blocks.0.0.dora_scale": torch.tensor([[10.0], [10.0]], dtype=torch.float32),
            }
            save_file(peft_dora_sd, str(p_peft_dora))
            mp_stock_dora, _ = comfy.sd.load_lora_for_models(alias_patcher, None, peft_dora_sd, 1.0, 0.0)
            mp_stock_dora.patch_model()
            w_stock_dora = alias_model.diffusion_model.input_blocks[0][0].weight.detach().clone()
            stock_dora_norm = float(torch.linalg.norm(w_stock_dora - w_eye).item())
            mp_stock_dora.unpatch_model()
            self.assertGreater(stock_dora_norm, 12.0)

            (st_pd,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_peft_dora))
            with self.assertRaises(ValueError):
                stacker.apply_stack(model=alias_patcher, lora_stack=st_pd, max_total_norm=1.0)
            mp_plain_dora, _, _, _ = stacker.apply_stack(model=alias_patcher, lora_stack=st_pd, max_total_norm=0.0)["result"]
            mp_plain_dora.patch_model()
            w_plain_dora = alias_model.diffusion_model.input_blocks[0][0].weight.detach().clone()
            mp_plain_dora.unpatch_model()
            self.assertTrue(torch.allclose(w_plain_dora, w_stock_dora, atol=1e-3))

            # (C) Large cancelling updates (+10000 and -9999) at cap=0.25 under BOTH fp32 and fp64:
            # computed additive norm is 0.25 (never 0 from FP32 Gram cancellation), and explicit FP32
            # stock ComfyUI weight calculation realizes 0.25!
            p_p10k = tdp / "p10k.safetensors"
            p_m9999 = tdp / "m9999.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[10000.0], [0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_p10k),
            )
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[-9999.0], [0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_m9999),
            )
            (st_c1,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_p10k))
            (st_c2,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_stack=st_c1, lora_path_override=str(p_m9999))
            import comfy.lora as comfy_lora_mod  # type: ignore[import-not-found]

            for prec in ("fp32", "fp64"):
                mp_can, _, can_rep, can_norm = stacker.apply_stack(
                    model=alias_patcher, lora_stack=st_c2, max_total_norm=0.25, precision=prec
                )["result"]
                self.assertAlmostEqual(can_norm, 0.25, places=6)
                self.assertIn("HIGH CANCELLATION", can_rep)
                key_w = "diffusion_model.input_blocks.0.0.weight"
                w_fp32_out = comfy_lora_mod.calculate_weight(
                    mp_can.patches[key_w], w_eye.clone(), key_w, intermediate_dtype=torch.float32
                )
                realized_fp32 = float(torch.linalg.norm(w_fp32_out - w_eye).item())
                self.assertAlmostEqual(realized_fp32, 0.25, places=4)

            # (D) Stock format conversion (Wan Fun `lora_unet__blocks_0_cross_attn_k`):
            # convert_lora runs BEFORE resolution so cap=1.0 realizes exact norm 1.0 (not 0.0)!
            class MiniWanUNet(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model_config = types.SimpleNamespace(unet_config={})
                    self.diffusion_model = torch.nn.Module()
                    ca = torch.nn.Module()
                    ca.k = torch.nn.Linear(2, 2, bias=False)
                    with torch.no_grad():
                        ca.k.weight.copy_(torch.eye(2, dtype=torch.float32))
                    blk0 = torch.nn.Module()
                    blk0.cross_attn = ca
                    self.diffusion_model.blocks = torch.nn.ModuleList([blk0])

            wan_model = MiniWanUNet()
            w_wan_eye = wan_model.diffusion_model.blocks[0].cross_attn.k.weight.detach().clone()
            wan_patcher = comfy.model_patcher.ModelPatcher(
                wan_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
            )
            p_wan = tdp / "wan_fun.safetensors"
            wan_sd = {
                "lora_unet__blocks_0_cross_attn_k.lora_down.weight": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                "lora_unet__blocks_0_cross_attn_k.lora_up.weight": torch.tensor([[10.0], [0.0]], dtype=torch.float32),
                "lora_unet__blocks_0_cross_attn_k.alpha": torch.tensor(1.0, dtype=torch.float32),
            }
            save_file(wan_sd, str(p_wan))
            (st_wan,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_wan))
            # Plain mode realizes 10.0 (matching stock load_lora_for_models).
            mp_wan_plain, _, _, wan_plain_norm = stacker.apply_stack(
                model=wan_patcher, lora_stack=st_wan, max_total_norm=0.0
            )["result"]
            self.assertAlmostEqual(wan_plain_norm, 10.0, places=5)
            mp_wan_plain.patch_model()
            realized_wan_plain = float(
                torch.linalg.norm(wan_model.diffusion_model.blocks[0].cross_attn.k.weight - w_wan_eye).item()
            )
            mp_wan_plain.unpatch_model()
            self.assertAlmostEqual(realized_wan_plain, 10.0, places=3)

            # Cap=1.0 resolves converted key and realizes exact norm 1.0 (not 0.0!).
            mp_wan_cap, _, _, wan_cap_norm = stacker.apply_stack(
                model=wan_patcher, lora_stack=st_wan, max_total_norm=1.0
            )["result"]
            self.assertAlmostEqual(wan_cap_norm, 1.0, places=5)
            mp_wan_cap.patch_model()
            realized_wan_cap = float(
                torch.linalg.norm(wan_model.diffusion_model.blocks[0].cross_attn.k.weight - w_wan_eye).item()
            )
            mp_wan_cap.unpatch_model()
            self.assertAlmostEqual(realized_wan_cap, 1.0, places=3)

            # (E) LoCon/Tucker FP32-setting regression: two 1x1 rank-1 LoCons (1/16, 4097, 4097) and
            # (-1/16, 4096, 4098) have exact sum 0.0625. With precision='fp32' AND 'fp64' at cap=0.01,
            # Stacker MUST contract in FP64, report 0.01, and realize exact 0.01 on zero FP64 base!
            class MiniConvModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model_config = types.SimpleNamespace(unet_config={})
                    self.diffusion_model = torch.nn.Module()
                    self.diffusion_model.conv = torch.nn.Conv2d(1, 1, kernel_size=1, bias=False)
                    with torch.no_grad():
                        self.diffusion_model.conv.weight.zero_()

            conv_model = MiniConvModel()
            conv_patcher = comfy.model_patcher.ModelPatcher(
                conv_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
            )
            p_lc1 = tdp / "live_locon1.safetensors"
            p_lc2 = tdp / "live_locon2.safetensors"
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
            (st_lc1,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_lc1))
            (st_lc2,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_stack=st_lc1, lora_path_override=str(p_lc2))
            lc_key = "diffusion_model.conv.weight"
            w_zero64 = torch.zeros((1, 1, 1, 1), dtype=torch.float64)
            for prec in ("fp32", "fp64"):
                mp_lc, _, _, lc_norm = stacker.apply_stack(
                    model=conv_patcher, lora_stack=st_lc2, max_total_norm=0.01, precision=prec
                )["result"]
                self.assertAlmostEqual(lc_norm, 0.01, places=6)
                w_lc_fp64 = comfy_lora_mod.calculate_weight(
                    mp_lc.patches[lc_key], w_zero64.clone(), lc_key, intermediate_dtype=torch.float64
                )
                self.assertAlmostEqual(float(torch.linalg.norm(w_lc_fp64).item()), 0.01, places=6)

            # (F) Intra-adapter rank cancellation (s=2^24, BA=diag(-1,0,0) exact) MUST be rejected under cap=0.95!
            class Mini3x3Model(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model_config = types.SimpleNamespace(unet_config={})
                    self.diffusion_model = torch.nn.Module()
                    self.diffusion_model.lin = torch.nn.Linear(3, 3, bias=False)
                    with torch.no_grad():
                        self.diffusion_model.lin.weight.zero_()

            m3_patcher = comfy.model_patcher.ModelPatcher(
                Mini3x3Model(), load_device=torch.device("cpu"), offload_device=torch.device("cpu")
            )
            s_big = float(2**24)
            p_ic = tdp / "live_intra_cancel.safetensors"
            save_file(
                {
                    "diffusion_model.lin.lora_up.weight": torch.tensor(
                        [[s_big, s_big, 1.0], [s_big, s_big, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32
                    ),
                    "diffusion_model.lin.lora_down.weight": torch.tensor(
                        [[s_big, s_big, 0.0], [-s_big, -s_big, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float32
                    ),
                    "diffusion_model.lin.alpha": torch.tensor(3.0, dtype=torch.float32),
                },
                str(p_ic),
            )
            (st_ic,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_ic))
            with self.assertRaises(ValueError):
                stacker.apply_stack(model=m3_patcher, lora_stack=st_ic, max_total_norm=0.95, precision="fp64")

            # (G) Incompatible unfolded factor shapes ([2, 2] vs [1, 4]) targeting the same 2x2 weight
            # MUST be rejected under both max_total_norm=1.0 and static_omc_mode!='off' (plain mode stays compatible)!
            p_1x4 = tdp / "alias_1x4.safetensors"
            save_file(
                {
                    "diffusion_model.input_blocks.0.0.lora_down.weight": torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.lora_up.weight": torch.tensor([[1.0]], dtype=torch.float32),
                    "diffusion_model.input_blocks.0.0.alpha": torch.tensor(1.0, dtype=torch.float32),
                },
                str(p_1x4),
            )
            (st_sh1,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_path_override=str(p_native))
            (st_sh2,) = entry.append_entry("None", 1.0, 0.0, 1.0, 1.0, 1.0, lora_stack=st_sh1, lora_path_override=str(p_1x4))
            with self.assertRaises(ValueError):
                stacker.apply_stack(model=alias_patcher, lora_stack=st_sh2, max_total_norm=1.0)
            with self.assertRaises(ValueError):
                stacker.apply_stack(model=alias_patcher, lora_stack=st_sh2, static_omc_mode="disjoint_unscaled")
            # Plain mode remains compatible with stock ComfyUI reshape behavior.
            mp_sh_plain, _, _, _ = stacker.apply_stack(model=alias_patcher, lora_stack=st_sh2, max_total_norm=0.0)["result"]
            w_sh_fp32 = comfy_lora_mod.calculate_weight(
                mp_sh_plain.patches["diffusion_model.input_blocks.0.0.weight"],
                w_eye.clone(),
                "diffusion_model.input_blocks.0.0.weight",
                intermediate_dtype=torch.float32,
            )
            self.assertAlmostEqual(float(torch.linalg.norm(w_sh_fp32 - w_eye).item()), 2.0, places=4)

        # 2) Multi-layer FP16 + INT4 cartridge live stock ModelPatcher check.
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
        with torch.no_grad():
            for p in base_model.parameters():
                p.copy_(p.to(torch.float16).to(torch.float32))
        w_in_orig = base_model.diffusion_model.input_blocks[0].weight.detach().clone()
        w_mid_orig = base_model.diffusion_model.middle_block[0].weight.detach().clone()
        w_out_orig = base_model.diffusion_model.output_blocks[0].weight.detach().clone()

        patcher = comfy.model_patcher.ModelPatcher(base_model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        specs = [
            ("diffusion_model.input_blocks.0", 48, 32, ()),
            ("diffusion_model.middle_block.0", 48, 48, ()),
            ("diffusion_model.output_blocks.0", 64, 48, ()),
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_a = _write_synthetic_sdxl_lora(tdp / "tiny_a.safetensors", seed=901, rank=4, include_conv=False, module_specs=specs)
            p_b = _write_synthetic_sdxl_lora(tdp / "tiny_b.safetensors", seed=902, rank=4, include_conv=False, module_specs=specs)
            out_c = tdp / "c"
            out_c.mkdir()

            comp = AtlasLoRACartridgeCompressor()
            with mock.patch.object(nodes_mod, "_resolve_cartridge_output_dir", return_value=out_c):
                cart_a = comp.compress("tiny_a.safetensors", target_rank=2, export_format="fp16", lora_path_override=str(p_a))["result"][0]
                cart_b = comp.compress("tiny_b.safetensors", target_rank=2, export_format="int4", lora_path_override=str(p_b))["result"][0]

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
            patched_mp, _, _, tot_norm = res["result"]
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
