# Copyright 2026 Atlas3DSS Contributors
# Licensed under the Apache License, Version 2.0.
"""ComfyUI custom nodes for Atlas LoRA Cartridge & Manifold Studio.

Standalone pure Python/PyTorch ComfyUI nodes with zero atlas-ingine runtime
dependencies. Works out of the box in stock ComfyUI on CPU or GPU.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import folder_paths  # type: ignore[import-not-found]
except ImportError:
    folder_paths = None  # type: ignore[assignment]

try:
    import comfy.sd  # type: ignore[import-not-found]
except ImportError:
    comfy = None  # type: ignore[assignment]

try:
    from .lora_io import load_lora_safetensors, safe_output_path
    from .manifold_math import (
        StackEntrySpec,
        compress_lora_to_cartridge,
        inspect_lora_manifold,
        prepare_manifold_stack,
    )
except ImportError:
    from lora_io import load_lora_safetensors, safe_output_path  # type: ignore[no-redef]
    from manifold_math import (  # type: ignore[no-redef]
        StackEntrySpec,
        compress_lora_to_cartridge,
        inspect_lora_manifold,
        prepare_manifold_stack,
    )


NONE_CHOICE = "None"
NODE_CATEGORY = "Atlas LoRA Manifold"


def _get_lora_choices(include_none: bool = True) -> List[str]:
    names: List[str] = []
    if folder_paths is not None:
        try:
            names = list(folder_paths.get_filename_list("loras"))
        except Exception:
            names = []
    if include_none:
        return [NONE_CHOICE] + names
    return names if names else [NONE_CHOICE]


def _resolve_lora_path(lora_name: str, path_override: str = "") -> Path:
    raw_override = (path_override or "").strip()
    if raw_override:
        p = Path(raw_override).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"LoRA file not found at lora_path_override: {p}")
        return p

    cleaned = (lora_name or "").strip()
    if not cleaned or cleaned == NONE_CHOICE:
        raise ValueError("No LoRA selected")

    # Allow direct path when running outside ComfyUI or via multiline path entry.
    direct = Path(cleaned).expanduser()
    if direct.is_file():
        return direct

    if folder_paths is not None:
        resolved = folder_paths.get_full_path("loras", cleaned)
        if resolved:
            p = Path(resolved)
            if p.is_file():
                return p
    raise FileNotFoundError(f"Could not resolve LoRA {cleaned!r} in ComfyUI loras folder or as a direct file path")


def _resolve_cartridge_output_dir(subfolder: str) -> Path:
    sub = (subfolder or "").strip()
    if sub:
        if sub.startswith("/") or sub.startswith("\\") or ".." in sub or "\x00" in sub:
            raise ValueError(f"output_subfolder must be a relative subfolder without '..': {subfolder!r}")
        parts = [re.sub(r"[^A-Za-z0-9._-]+", "_", part).strip("._") for part in re.split(r"[/\\]+", sub) if part]
        clean_sub = Path(*parts) if parts else Path()
    else:
        clean_sub = Path()

    base_dir: Optional[Path] = None
    if folder_paths is not None:
        try:
            lora_dirs = folder_paths.get_folder_paths("loras")
            if lora_dirs:
                base_dir = Path(lora_dirs[0])
        except Exception:
            base_dir = None
        if base_dir is None:
            try:
                base_dir = Path(folder_paths.get_output_directory())
            except Exception:
                base_dir = None
    if base_dir is None:
        base_dir = Path.cwd() / "atlas_cartridges_out"

    root = base_dir.resolve()
    target = (root / clean_sub).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"output_subfolder escapes base directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _parse_extra_loras(extra_loras: str) -> List[Dict[str, Any]]:
    """Parse newline-separated `lora_name_or_path[|strength_model[|strength_clip]]` lines."""
    parsed: List[Dict[str, Any]] = []
    for raw_line in (extra_loras or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        ref = parts[0]
        if not ref or ref == NONE_CHOICE:
            continue
        sm = float(parts[1]) if len(parts) >= 2 and parts[1] else 1.0
        sc = float(parts[2]) if len(parts) >= 3 and parts[2] else sm
        path = _resolve_lora_path(ref)
        parsed.append(
            {
                "name": path.stem,
                "path": str(path),
                "strength_model": sm,
                "strength_clip": sc,
                "band_down": 1.0,
                "band_mid": 1.0,
                "band_up": 1.0,
            }
        )
    return parsed


def _collect_stack_dicts(
    lora_stack: Optional[Sequence[Mapping[str, Any]]],
    inline_slots: Sequence[Tuple[str, float]],
    extra_loras: str,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if lora_stack:
        for raw in lora_stack:
            items.append(dict(raw))
    for lora_name, strength in inline_slots:
        if lora_name and lora_name != NONE_CHOICE:
            path = _resolve_lora_path(lora_name)
            items.append(
                {
                    "name": path.stem,
                    "path": str(path),
                    "strength_model": float(strength),
                    "strength_clip": float(strength),
                    "band_down": 1.0,
                    "band_mid": 1.0,
                    "band_up": 1.0,
                }
            )
    if extra_loras and extra_loras.strip():
        items.extend(_parse_extra_loras(extra_loras))
    return items


class AtlasLoRAStackEntry:
    """Chainable LoRA stack entry carrying per-LoRA strength and U-Net band weights."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        choices = _get_lora_choices(include_none=True)
        return {
            "required": {
                "lora_name": (
                    choices,
                    {
                        "default": NONE_CHOICE,
                        "tooltip": "Standard .safetensors LoRA or Atlas INT4 cartridge to append to the stack.",
                    },
                ),
                "strength_model": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.05,
                        "tooltip": "Diffusion model weight multiplier for this LoRA.",
                    },
                ),
                "strength_clip": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.05,
                        "tooltip": "Text encoder (CLIP) weight multiplier for this LoRA.",
                    },
                ),
                "band_down": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Exploratory U-Net down/input-block multiplier (active when stacker band_routing_preset='custom_per_entry'). Dual-style band routing is unverified (docs/LORA_EXPLAINER.md).",
                    },
                ),
                "band_mid": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Exploratory U-Net mid-block multiplier (active when band_routing_preset='custom_per_entry').",
                    },
                ),
                "band_up": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Exploratory U-Net up/output-block multiplier (active when band_routing_preset='custom_per_entry').",
                    },
                ),
            },
            "optional": {
                "lora_stack": (
                    "ATLAS_LORA_STACK",
                    {"tooltip": "Optional upstream stack to append to. Chain 2..17+ entries cleanly."},
                ),
                "lora_path_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional explicit .safetensors file path (overrides lora_name dropdown).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("ATLAS_LORA_STACK",)
    RETURN_NAMES = ("lora_stack",)
    OUTPUT_TOOLTIPS = ("Immutable list of LoRA stack entries for AtlasLoRAManifoldInspector or AtlasLoRAManifoldStacker.",)
    FUNCTION = "append_entry"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Appends one LoRA (with per-adapter model/CLIP strength and optional exploratory U-Net down/mid/up band "
        "multipliers) to an ATLAS_LORA_STACK for 2..17+ LoRA inspection or stacking."
    )

    def append_entry(
        self,
        lora_name: str,
        strength_model: float,
        strength_clip: float,
        band_down: float,
        band_mid: float,
        band_up: float,
        lora_stack: Optional[Sequence[Mapping[str, Any]]] = None,
        lora_path_override: str = "",
    ) -> Tuple[List[Dict[str, Any]]]:
        out = [dict(x) for x in (lora_stack or [])]
        if (not (lora_path_override or "").strip()) and (not lora_name or lora_name == NONE_CHOICE):
            return (out,)
        path = _resolve_lora_path(lora_name, lora_path_override)
        out.append(
            {
                "name": path.stem,
                "path": str(path),
                "strength_model": float(strength_model),
                "strength_clip": float(strength_clip),
                "band_down": float(band_down),
                "band_mid": float(band_mid),
                "band_up": float(band_up),
            }
        )
        return (out,)


class AtlasLoRACartridgeCompressor:
    """Exact FP64/FP32 QR-SVD ridge extractor exporting rank-1/rank-2 FP16 or INT4 cartridges."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        choices = _get_lora_choices(include_none=False)
        return {
            "required": {
                "lora_name": (
                    choices,
                    {
                        "tooltip": "Any standard .safetensors LoRA (SDXL, FLUX, Wan, SD1.5, SD3, PEFT, Kohya, Diffusers, LyCORIS LoCon/Tucker).",
                    },
                ),
                "target_rank": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Singular directions kept per module. Across 15 tested LLM checkpoints, rank-1 kept 43-93% of weight-update energy; rank-2 was used for SDXL image studies (docs/LORA_EXPLAINER.md). Always verify compressed accelerator LoRAs visually (native 4-step rank-2 TCD produced noise-like images; cause unresolved).",
                    },
                ),
                "export_format": (
                    ["fp16", "int4"],
                    {
                        "default": "fp16",
                        "tooltip": "fp16 exports standard .safetensors directly loadable by ComfyUI's built-in LoraLoader. int4 exports real group-64 packed INT4 cartridges (~4x smaller than fp16; dequantized automatically by AtlasLoRAManifoldStacker).",
                    },
                ),
                "precision": (
                    ["fp64", "fp32"],
                    {
                        "default": "fp64",
                        "tooltip": "QR-SVD arithmetic precision. fp64 gives exact singular values and energy retention without materializing dense weight matrices.",
                    },
                ),
                "keep_top_energy_pct": (
                    "FLOAT",
                    {
                        "default": 100.0,
                        "min": 10.0,
                        "max": 100.0,
                        "step": 5.0,
                        "tooltip": "Keep the highest-energy modules covering this percentage of total Frobenius energy (100% keeps every module; 80% mirrors the Qwen3.5-4B val_dev top-80% cartridge preset).",
                    },
                ),
            },
            "optional": {
                "output_filename": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional output filename (.safetensors). Blank auto-generates <name>_r<rank>_<fmt>.safetensors.",
                    },
                ),
                "output_subfolder": (
                    "STRING",
                    {
                        "default": "atlas_cartridges",
                        "multiline": False,
                        "tooltip": "Relative subfolder inside ComfyUI's loras directory where the cartridge will be written.",
                    },
                ),
                "lora_path_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional explicit .safetensors file path (overrides lora_name dropdown).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("cartridge_path", "report", "r1_energy_pct", "r2_energy_pct", "compression_ratio")
    OUTPUT_TOOLTIPS = (
        "Absolute path to the exported cartridge .safetensors file.",
        "Exact R1%/R2% energy retained, post-quantization retention, effective rank, and size reduction summary.",
        "Exact rank-1 Frobenius energy retained before quantization (%).",
        "Exact rank-2 Frobenius energy retained before quantization (%).",
        "File size reduction factor (source_bytes / export_bytes).",
    )
    FUNCTION = "compress"
    OUTPUT_NODE = True
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Compresses any standard .safetensors LoRA via exact FP64/FP32 QR-SVD ridge extraction into a rank-1 or "
        "rank-2 FP16 (standard ComfyUI-loadable) or group-64 INT4 cartridge, reporting exact R1%/R2% energy retained "
        "and file size reduction. See docs/LORA_EXPLAINER.md."
    )

    def compress(
        self,
        lora_name: str,
        target_rank: int = 2,
        export_format: str = "fp16",
        precision: str = "fp64",
        keep_top_energy_pct: float = 100.0,
        output_filename: str = "",
        output_subfolder: str = "atlas_cartridges",
        lora_path_override: str = "",
        output_dir_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = _resolve_lora_path(lora_name, lora_path_override)
        out_dir = Path(output_dir_override).resolve() if output_dir_override else _resolve_cartridge_output_dir(output_subfolder)
        out_dir.mkdir(parents=True, exist_ok=True)
        pct_tag = "" if keep_top_energy_pct >= 100.0 else f"_top{int(round(keep_top_energy_pct))}pct"
        default_stem = f"{src.stem}_r{int(target_rank)}{pct_tag}_{export_format.lower()}"
        out_path = safe_output_path(out_dir, output_filename, default_stem)

        res = compress_lora_to_cartridge(
            src,
            out_path,
            target_rank=int(target_rank),
            export_format=export_format,
            precision=precision,
            keep_top_energy_pct=float(keep_top_energy_pct),
        )
        return {
            "ui": {"text": [res.report_text]},
            "result": (
                res.export_path,
                res.report_text,
                float(res.r1_energy_pct),
                float(res.r2_energy_pct),
                float(res.compression_ratio),
            ),
        }


class AtlasLoRAManifoldInspector:
    """Pre-generation exact pairwise Frobenius |cos| overlap & norm-dominance diagnostic for 2..17+ LoRAs."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        choices = _get_lora_choices(include_none=True)
        return {
            "required": {
                "collision_threshold": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.05,
                        "max": 0.99,
                        "step": 0.01,
                        "tooltip": "Flag pairs with exact pairwise Frobenius |cos| >= this threshold. Across 246 public adapters (docs/LORA_EXPLAINER.md), collisions >= 0.25 concentrated in near-duplicate/same-family recipes or colliding accelerators (TCD+LCM cos=+0.3825).",
                    },
                ),
                "norm_dominance_ratio": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 1.5,
                        "max": 20.0,
                        "step": 0.5,
                        "tooltip": "Warn when any LoRA's effective ||dW||_F exceeds this multiple of the stack median norm (catching Wan2.1-style weight-norm imbalance before generation).",
                    },
                ),
                "precision": (
                    ["fp64", "fp32"],
                    {
                        "default": "fp64",
                        "tooltip": "Precision for exact low-rank Gram contractions.",
                    },
                ),
            },
            "optional": {
                "lora_stack": (
                    "ATLAS_LORA_STACK",
                    {"tooltip": "Chained stack of 2..17+ LoRAs from AtlasLoRAStackEntry nodes."},
                ),
                "lora_1": (choices, {"default": NONE_CHOICE}),
                "strength_1": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "lora_2": (choices, {"default": NONE_CHOICE}),
                "strength_2": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "lora_3": (choices, {"default": NONE_CHOICE}),
                "strength_3": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "lora_4": (choices, {"default": NONE_CHOICE}),
                "strength_4": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "extra_loras": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional newline-separated LoRA names or paths (with optional '|strength_model|strength_clip') to inspect up to 17+ LoRAs in one node.",
                    },
                ),
                "include_text_encoder": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Include text-encoder LoRA tensors alongside diffusion UNet/DiT modules.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("ATLAS_LORA_STACK", "STRING", "STRING", "BOOLEAN", "BOOLEAN")
    RETURN_NAMES = ("lora_stack", "report", "overlap_json", "has_collision", "has_norm_dominance")
    OUTPUT_TOOLTIPS = (
        "Combined ATLAS_LORA_STACK passed through cleanly to AtlasLoRAManifoldStacker.",
        "Human-readable pairwise |cos| matrix, participation ratio, norms, and pre-generation warnings.",
        "Machine-readable JSON overlap matrix and warning diagnostics.",
        "True if any LoRA pair has exact Frobenius |cos| >= collision_threshold.",
        "True if any LoRA dominates the stack Frobenius norm.",
    )
    FUNCTION = "inspect"
    OUTPUT_NODE = True
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Inspects 2..17+ LoRAs BEFORE generation using exact low-rank Frobenius |cos| Gram contractions, flagging "
        "near-duplicate/same-family collisions (|cos| >= 0.25) and weight-norm dominance without materializing dense "
        "weight matrices. See docs/LORA_EXPLAINER.md."
    )

    def inspect(
        self,
        collision_threshold: float = 0.25,
        norm_dominance_ratio: float = 3.0,
        precision: str = "fp64",
        lora_stack: Optional[Sequence[Mapping[str, Any]]] = None,
        lora_1: str = NONE_CHOICE,
        strength_1: float = 1.0,
        lora_2: str = NONE_CHOICE,
        strength_2: float = 1.0,
        lora_3: str = NONE_CHOICE,
        strength_3: float = 1.0,
        lora_4: str = NONE_CHOICE,
        strength_4: float = 1.0,
        extra_loras: str = "",
        include_text_encoder: bool = False,
    ) -> Dict[str, Any]:
        combined = _collect_stack_dicts(
            lora_stack,
            [(lora_1, strength_1), (lora_2, strength_2), (lora_3, strength_3), (lora_4, strength_4)],
            extra_loras,
        )
        if len(combined) < 2:
            raise ValueError(f"AtlasLoRAManifoldInspector requires at least 2 LoRAs, got {len(combined)}")

        states = [load_lora_safetensors(item["path"]) for item in combined]
        strengths = [float(item.get("strength_model", 1.0)) for item in combined]
        rep = inspect_lora_manifold(
            states,
            strengths,
            collision_threshold=float(collision_threshold),
            norm_dominance_ratio=float(norm_dominance_ratio),
            include_text_encoder=bool(include_text_encoder),
            precision=precision,
        )
        return {
            "ui": {"text": [rep.report_text]},
            "result": (
                combined,
                rep.report_text,
                rep.overlap_json,
                bool(rep.has_collision),
                bool(rep.has_norm_dominance),
            ),
        }


class AtlasLoRAManifoldStacker:
    """Stacks multiple LoRAs onto stock ComfyUI MODEL/CLIP with norm cap, low-overlap selection, band routing, and static OMC."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        choices = _get_lora_choices(include_none=True)
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Stock ComfyUI diffusion MODEL to patch."}),
                "max_total_norm": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "tooltip": "Fixed total Frobenius norm cap ||sum dW||_F (0 = disabled). In exploratory 4-prompt SDXL tests at k=17, capping total norm (e.g. 2.6) improved prompt alignment (0.214 vs 0.187) while weakening individual style activation; no universal stack-size cutoff exists (docs/LORA_EXPLAINER.md).",
                    },
                ),
                "selection_mode": (
                    ["keep_all", "greedy_low_overlap", "drop_collisions"],
                    {
                        "default": "keep_all",
                        "tooltip": "Subset selection policy. 'greedy_low_overlap' selects up to max_active_loras minimizing pairwise |cos| (in Stage 2b, swapping 3 correlated anime sliders for 3 tested low-overlap substitutes improved prompt alignment on 4/4 prompts). 'drop_collisions' skips later LoRAs colliding above collision_threshold.",
                    },
                ),
                "max_active_loras": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 32,
                        "step": 1,
                        "tooltip": "Maximum active LoRAs kept by selection_mode (0 = keep all).",
                    },
                ),
                "collision_threshold": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.05,
                        "max": 0.99,
                        "step": 0.01,
                        "tooltip": "Pairwise |cos| threshold used by 'drop_collisions' and active collision warnings.",
                    },
                ),
                "band_routing_preset": (
                    [
                        "off",
                        "custom_per_entry",
                        "split_first_two_down_mid_vs_up",
                        "split_first_two_up_vs_down_mid",
                    ],
                    {
                        "default": "off",
                        "tooltip": "EXPLORATORY U-Net down/mid/up layer-band routing. Dual-style blending is unverified (0/3 tested slider pairs qualified on solo strength). On colliding accelerators (TCD+LCM), routing cut clipping vs naive merging (23.99% vs 30.85%), but a single accelerator (Solo TCD 2.66%, 4-step Solo LCM 0.59%) was cleaner than merging both on all 4 prompts (docs/LORA_EXPLAINER.md).",
                    },
                ),
                "static_omc_mode": (
                    ["off", "disjoint_unscaled", "disjoint_preserve_norm"],
                    {
                        "default": "off",
                        "tooltip": "Deterministic STATIC disjoint output-channel masks across all denoising steps (not per-step dynamic Algorithm 2 OMC, which reversed sign across two mask seeds). Removes inter-LoRA prompt drop and reduces clipping on colliding adapters while lowering per-LoRA style activation (Zhang et al., arXiv:2510.03262; docs/LORA_EXPLAINER.md).",
                    },
                ),
                "omc_seed": (
                    "INT",
                    {
                        "default": 103951,
                        "min": 0,
                        "max": 2147483647,
                        "step": 1,
                        "tooltip": "Deterministic seed for static disjoint output-channel partition.",
                    },
                ),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "Optional stock ComfyUI CLIP text encoder to patch."}),
                "lora_stack": (
                    "ATLAS_LORA_STACK",
                    {"tooltip": "Optional stack from AtlasLoRAManifoldInspector or AtlasLoRAStackEntry (supports 1..17+ LoRAs and Atlas INT4 cartridges)."},
                ),
                "lora_1": (choices, {"default": NONE_CHOICE}),
                "strength_1": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "lora_2": (choices, {"default": NONE_CHOICE}),
                "strength_2": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "lora_3": (choices, {"default": NONE_CHOICE}),
                "strength_3": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "lora_4": (choices, {"default": NONE_CHOICE}),
                "strength_4": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "extra_loras": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional newline-separated LoRA names/paths (optional '|strength_model|strength_clip').",
                    },
                ),
                "anchor_first_lora": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "When selection_mode='greedy_low_overlap', always keep the first LoRA as the seed.",
                    },
                ),
                "band_preserve_norm": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Rescale each band-routed LoRA so its surviving Frobenius norm matches its pre-routing norm.",
                    },
                ),
                "precision": (["fp64", "fp32"], {"default": "fp64"}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING", "FLOAT")
    RETURN_NAMES = ("model", "clip", "report", "total_norm")
    OUTPUT_TOOLTIPS = (
        "Patched ComfyUI diffusion MODEL.",
        "Patched ComfyUI CLIP (or None if clip input was unconnected).",
        "Stacking summary: active/dropped LoRAs, Frobenius norm before/after cap, band counts, static OMC audit, and warnings.",
        "Final stacked diffusion-model Frobenius norm ||sum dW||_F after all transforms and capping.",
    )
    FUNCTION = "apply_stack"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Stacks multiple standard .safetensors LoRAs or Atlas INT4 cartridges onto stock ComfyUI MODEL/CLIP with "
        "optional fixed total Frobenius norm cap, greedy low-overlap selection, exploratory U-Net down/mid/up band "
        "routing, and deterministic static disjoint output-channel masks. Dual-style blending is exploratory; a single "
        "accelerator is cleaner than merging colliding accelerators (TCD+LCM). See docs/LORA_EXPLAINER.md."
    )

    def apply_stack(
        self,
        model: Any,
        max_total_norm: float = 0.0,
        selection_mode: str = "keep_all",
        max_active_loras: int = 0,
        collision_threshold: float = 0.25,
        band_routing_preset: str = "off",
        static_omc_mode: str = "off",
        omc_seed: int = 103951,
        clip: Any = None,
        lora_stack: Optional[Sequence[Mapping[str, Any]]] = None,
        lora_1: str = NONE_CHOICE,
        strength_1: float = 1.0,
        lora_2: str = NONE_CHOICE,
        strength_2: float = 1.0,
        lora_3: str = NONE_CHOICE,
        strength_3: float = 1.0,
        lora_4: str = NONE_CHOICE,
        strength_4: float = 1.0,
        extra_loras: str = "",
        anchor_first_lora: bool = False,
        band_preserve_norm: bool = False,
        precision: str = "fp64",
        patch_fn: Optional[Callable[[Any, Any, Dict[str, Any], float, float], Tuple[Any, Any]]] = None,
    ) -> Dict[str, Any]:
        combined = _collect_stack_dicts(
            lora_stack,
            [(lora_1, strength_1), (lora_2, strength_2), (lora_3, strength_3), (lora_4, strength_4)],
            extra_loras,
        )
        # Skip fully zero-strength entries cleanly, matching ComfyUI's LoraLoader.
        active_raw = [
            item
            for item in combined
            if float(item.get("strength_model", 1.0)) != 0.0 or float(item.get("strength_clip", 1.0)) != 0.0
        ]
        if not active_raw:
            msg = "Atlas LoRA Manifold Stacker: no active non-zero LoRAs provided; returning unmodified model/clip."
            return {"ui": {"text": [msg]}, "result": (model, clip, msg, 0.0)}

        specs: List[StackEntrySpec] = []
        for item in active_raw:
            specs.append(
                StackEntrySpec(
                    state=load_lora_safetensors(item["path"]),
                    strength_model=float(item.get("strength_model", 1.0)),
                    strength_clip=float(item.get("strength_clip", 1.0)),
                    band_down=float(item.get("band_down", 1.0)),
                    band_mid=float(item.get("band_mid", 1.0)),
                    band_up=float(item.get("band_up", 1.0)),
                )
            )

        plan = prepare_manifold_stack(
            specs,
            selection_mode=selection_mode,
            max_active_loras=int(max_active_loras),
            collision_threshold=float(collision_threshold),
            anchor_first_lora=bool(anchor_first_lora),
            band_routing_preset=band_routing_preset,
            band_preserve_norm=bool(band_preserve_norm),
            static_omc_mode=static_omc_mode,
            omc_seed=int(omc_seed),
            max_total_norm=float(max_total_norm),
            precision=precision,
        )

        if patch_fn is None:
            if comfy is None:
                raise RuntimeError(
                    "comfy.sd is unavailable outside ComfyUI. Run this node inside ComfyUI or pass a custom patch_fn."
                )
            patch_fn = comfy.sd.load_lora_for_models

        cur_model, cur_clip = model, clip
        for p_item in plan.patches:
            if p_item.strength_model == 0.0 and p_item.strength_clip == 0.0:
                continue
            cur_model, cur_clip = patch_fn(
                cur_model,
                cur_clip,
                p_item.state_dict,
                p_item.strength_model,
                p_item.strength_clip if cur_clip is not None else 0.0,
            )

        return {
            "ui": {"text": [plan.report_text]},
            "result": (cur_model, cur_clip, plan.report_text, float(plan.total_norm_after_cap)),
        }


NODE_CLASS_MAPPINGS = {
    "AtlasLoRACartridgeCompressor": AtlasLoRACartridgeCompressor,
    "AtlasLoRAManifoldInspector": AtlasLoRAManifoldInspector,
    "AtlasLoRAManifoldStacker": AtlasLoRAManifoldStacker,
    "AtlasLoRAStackEntry": AtlasLoRAStackEntry,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AtlasLoRACartridgeCompressor": "Atlas LoRA Cartridge Compressor",
    "AtlasLoRAManifoldInspector": "Atlas LoRA Manifold Inspector",
    "AtlasLoRAManifoldStacker": "Atlas LoRA Manifold Stacker",
    "AtlasLoRAStackEntry": "Atlas LoRA Stack Entry",
}
