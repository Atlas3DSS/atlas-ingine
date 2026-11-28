#!/usr/bin/env python3
"""Pinned reproducible micro-proof harness for docs/MULTIMODAL_SILENT_BUGS_AND_NATIVE_PLAN.md.

Separates evidence into three explicit categories:
  1. `whole_workload_mux_s_breakdown`: measures BOTH isolated sub-operations AND
     end-to-end wrapped runs of the exact `r == 0` `mux_s` block
     (`run_card_981_7stage.py:823-839`: `write_wav_pcm16`, `mux_mp4` including
     `TemporaryDirectory` PNG cleanup, midframe PNG save without SHA,
     `motion_l1`, and `audio_rms`) on 243 frames of 768x448 RGB24 + 10.125 s
     32 kHz stereo float32 audio, retaining and comparing MP4 SHA-256 digests.
  2. `comfyui_40c012d27_vae_rope_paths`: separately measures ALL THREE actual
     ComfyUI commit `40c012d27` `comfy/ldm/minimax/vae.py` RoPE coordinate paths:
       - `NonCausalViT3DDecoder` (Sol-H3-VAE): `vae.py:495` FP32 window-local
         ids (`tb=5, ws=16`) -> `:541` `.to(z.dtype)` BF16 cast -> `:271-281`.
       - `ViT3DDecoder` (causal video): `vae.py:252-260` `create_token_ids`
         global normalized `(T, H, W)` in BF16 -> `:416` -> `:271-281`.
       - `PH3ImageDecoder`: `vae.py:21, 438-440` global `(H, W)` via
         `create_token_ids` PLUS fixed temporal `PH3_IMAGE_FRAME_POSITION = -6/7`
         via `torch.full_like` in BF16 -> `:271-281`.
  3. `synthetic_arithmetic_microproofs`: isolated synthetic BF16 vs FP32
     arithmetic error micro-proofs (RoPE table orthogonality, AdaLN `(1+scale)`
     deadzone, 100-add residual stagnation, Diffusers 28-step Euler truncation,
     YuE2 32-step midpoint ODE & `_shift_t_value`, and `MiniMaxH3VideoVAE.blend`
     ramp sums for tiled causal paths). These measure isolated synthetic
     arithmetic error, NOT end-to-end rendered PSNR/SSIM/VMAF/FAD.

Usage:
  python3 scripts/repro_multimodal_microproofs.py --out /tmp/phase2_microproofs.json
  python3 scripts/repro_multimodal_microproofs.py --skip-mux  # fast arithmetic-only check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import wave

import numpy as np


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def f32_to_bf16_round_rne(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32 simulation in NumPy."""
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    nan_mask = (u & 0x7FFFFFFF) > 0x7F800000
    lsb = (u >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    rounded = np.where(nan_mask, u | np.uint32(0x00400000), rounded)
    return rounded.view(np.float32)


def _write_wav_pcm16(path: Path, aud_np: np.ndarray, sr: int) -> tuple[str, int]:
    interleaved = np.ascontiguousarray(np.round(np.clip(aud_np, -1.0, 1.0).T * 32767.0).astype("<i2"))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return _sha256_file(path), path.stat().st_size


def _mux_mp4_pil_baseline(
    ffmpeg_bin: str, frames_u8: np.ndarray, wav_p: Path, mp4_p: Path, fps: int
) -> tuple[str, int, dict[str, float]]:
    """Matches run_card_981_7stage.py:392-404 including TemporaryDirectory PNG cleanup inside timer."""
    from PIL import Image

    t_total0 = time.monotonic()
    with tempfile.TemporaryDirectory(dir=str(mp4_p.parent)) as td:
        tdir = Path(td)
        t_pil0 = time.monotonic()
        for i in range(frames_u8.shape[0]):
            Image.fromarray(frames_u8[i]).save(str(tdir / f"f_{i:04d}.png"))
        pil_save_s = time.monotonic() - t_pil0

        t_ff0 = time.monotonic()
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-loglevel", "error", "-framerate", str(fps),
                "-i", str(tdir / "f_%04d.png"), "-i", str(wav_p),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k", "-shortest", str(mp4_p),
            ],
            check=True,
        )
        ffmpeg_s = time.monotonic() - t_ff0
        t_rm0 = time.monotonic()
    cleanup_s = time.monotonic() - t_rm0
    sha = _sha256_file(mp4_p)
    total_s = time.monotonic() - t_total0
    return sha, mp4_p.stat().st_size, {
        "pil_png_save_243f_s": round(pil_save_s, 4),
        "ffmpeg_png_decode_x264_aac_s": round(ffmpeg_s, 4),
        "png_tempdir_cleanup_s": round(cleanup_s, 4),
        "mux_mp4_pil_total_incl_cleanup_and_sha_s": round(total_s, 4),
    }


def _mux_mp4_rawvideo_pipe(
    ffmpeg_bin: str, frames_u8: np.ndarray, wav_p: Path, mp4_p: Path, fps: int, preset: str | None = None
) -> tuple[str, int, float]:
    n_frames, height, width, _ = frames_u8.shape
    _ = n_frames
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(wav_p),
        "-c:v", "libx264",
    ]
    if preset:
        cmd.extend(["-preset", preset])
    cmd.extend(["-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-b:a", "192k", "-shortest", str(mp4_p)])
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(frames_u8.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    sha = _sha256_file(mp4_p)
    return sha, mp4_p.stat().st_size, time.monotonic() - t0


def _motion_l1_fp32_fullclip(frames_u8: np.ndarray) -> float:
    return round(float(np.mean(np.abs(frames_u8[1:].astype(np.float32) - frames_u8[:-1].astype(np.float32)))), 3)


def _motion_l1_stream_int16(frames_u8: np.ndarray) -> float:
    n_frames, height, width, channels = frames_u8.shape
    acc = 0
    for i in range(n_frames - 1):
        diff = frames_u8[i + 1].astype(np.int16) - frames_u8[i].astype(np.int16)
        acc += int(np.abs(diff).sum())
    return round(acc / float((n_frames - 1) * height * width * channels), 3)


def measure_whole_workload_mux_s_breakdown() -> dict:
    """Measure isolated sub-ops AND whole-block wrapped wall times for run_card_981_7stage.py:823-839 (r==0)."""
    from PIL import Image

    rng = np.random.default_rng(1003)
    n_frames, height, width = 243, 448, 768
    fps = 24
    sr = 32000
    n_audio = int(round((n_frames / fps) * sr))  # 324,000 samples (10.125 s)

    y_grad = np.linspace(0, 255, height, dtype=np.uint16)[:, None, None]
    x_grad = np.linspace(0, 255, width, dtype=np.uint16)[None, :, None]
    base = np.broadcast_to((y_grad + x_grad) // 2, (height, width, 3)).copy()
    noise = rng.integers(0, 32, size=(height, width, 3), dtype=np.uint16)
    frames_u8 = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for i in range(n_frames):
        frames_u8[i] = ((base + (i * 3) + noise) & 0xFF).astype(np.uint8)
    aud_np = (rng.standard_normal((2, n_audio)).astype(np.float32) * 0.05).clip(-1.0, 1.0)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")
    enc_out = subprocess.run([ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
    has_nvenc = "h264_nvenc" in enc_out.stdout

    with tempfile.TemporaryDirectory(prefix="repro_mux_1003_") as td:
        tdir = Path(td)

        # ---- Variant 1 (Baseline): Single wrapped r==0 block matching run_card_981_7stage.py:823-839 ----
        wav_base = tdir / "base.wav"
        mp4_pil = tdir / "base.mp4"
        mid_base = tdir / "base_mid.png"
        t_wrap_base0 = time.monotonic()

        t0 = time.monotonic()
        _write_wav_pcm16(wav_base, aud_np, sr)
        wav_s = time.monotonic() - t0

        mp4_pil_sha, mp4_pil_bytes, pil_parts = _mux_mp4_pil_baseline(ffmpeg_bin, frames_u8, wav_base, mp4_pil, fps)

        # Original run_card_981_7stage.py:827 saves midframe PNG without SHA inside mux_s
        t_mid0 = time.monotonic()
        Image.fromarray(frames_u8[n_frames // 2]).save(str(mid_base))
        midframe_png_s = time.monotonic() - t_mid0

        t_mot0 = time.monotonic()
        motion_l1 = _motion_l1_fp32_fullclip(frames_u8)
        motion_l1_fp32_s = time.monotonic() - t_mot0

        t_rms0 = time.monotonic()
        audio_rms = round(float(np.sqrt(np.mean(aud_np * aud_np))), 6)
        audio_rms_s = time.monotonic() - t_rms0

        wrapped_r0_baseline_s = time.monotonic() - t_wrap_base0

        # ---- Variant 2 (Pipe default only, keeping original FP32 motion_l1): wrapped r==0 block ----
        wav_v2 = tdir / "v2.wav"
        mp4_pipe_def = tdir / "v2.mp4"
        mid_v2 = tdir / "v2_mid.png"
        t_wrap_v2_0 = time.monotonic()
        _write_wav_pcm16(wav_v2, aud_np, sr)
        mp4_pipe_def_sha, mp4_pipe_def_bytes, pipe_default_s = _mux_mp4_rawvideo_pipe(
            ffmpeg_bin, frames_u8, wav_v2, mp4_pipe_def, fps, preset=None
        )
        Image.fromarray(frames_u8[n_frames // 2]).save(str(mid_v2))
        _ = _motion_l1_fp32_fullclip(frames_u8)
        _ = round(float(np.sqrt(np.mean(aud_np * aud_np))), 6)
        wrapped_r0_pipe_only_default_s = time.monotonic() - t_wrap_v2_0

        # ---- Variant 3 (Pipe default + streaming int16 motion_l1): wrapped r==0 block ----
        wav_v3 = tdir / "v3.wav"
        mp4_v3 = tdir / "v3.mp4"
        mid_v3 = tdir / "v3_mid.png"
        t_wrap_v3_0 = time.monotonic()
        _write_wav_pcm16(wav_v3, aud_np, sr)
        _, _, _ = _mux_mp4_rawvideo_pipe(ffmpeg_bin, frames_u8, wav_v3, mp4_v3, fps, preset=None)
        Image.fromarray(frames_u8[n_frames // 2]).save(str(mid_v3))
        t_ms0 = time.monotonic()
        motion_l1_stream = _motion_l1_stream_int16(frames_u8)
        motion_l1_stream_s = time.monotonic() - t_ms0
        assert motion_l1_stream == motion_l1, f"{motion_l1_stream} != {motion_l1}"
        _ = round(float(np.sqrt(np.mean(aud_np * aud_np))), 6)
        wrapped_r0_pipe_and_stream_default_s = time.monotonic() - t_wrap_v3_0

        # ---- Variant 4 (Pipe veryfast + streaming int16 motion_l1): wrapped r==0 block ----
        wav_v4 = tdir / "v4.wav"
        mp4_pipe_vf = tdir / "v4.mp4"
        mid_v4 = tdir / "v4_mid.png"
        t_wrap_v4_0 = time.monotonic()
        _write_wav_pcm16(wav_v4, aud_np, sr)
        mp4_pipe_vf_sha, mp4_pipe_vf_bytes, pipe_veryfast_s = _mux_mp4_rawvideo_pipe(
            ffmpeg_bin, frames_u8, wav_v4, mp4_pipe_vf, fps, preset="veryfast"
        )
        Image.fromarray(frames_u8[n_frames // 2]).save(str(mid_v4))
        _ = _motion_l1_stream_int16(frames_u8)
        _ = round(float(np.sqrt(np.mean(aud_np * aud_np))), 6)
        wrapped_r0_pipe_and_stream_veryfast_s = time.monotonic() - t_wrap_v4_0

        pil_total_s = pil_parts["mux_mp4_pil_total_incl_cleanup_and_sha_s"]
        return {
            "scope": "Wrapped end-to-end AND per-component timing of run_card_981_7stage.py:823-839 r==0 block (243f 768x448 RGB24 + 10.125s 32kHz stereo; TemporaryDirectory PNG cleanup inside mux_mp4; midframe save without SHA)",
            "baseline_components": {
                "write_wav_pcm16_s": round(wav_s, 4),
                **pil_parts,
                "midframe_png_save_no_sha_s": round(midframe_png_s, 4),
                "motion_l1_fp32_fullclip_s": round(motion_l1_fp32_s, 4),
                "audio_rms_calc_s": round(audio_rms_s, 4),
                "mux_mp4_share_of_wrapped_baseline_pct": round(100.0 * pil_total_s / wrapped_r0_baseline_s, 2),
                "motion_l1_share_of_wrapped_baseline_pct": round(100.0 * motion_l1_fp32_s / wrapped_r0_baseline_s, 2),
            },
            "isolated_replacement_components": {
                "rawvideo_pipe_x264_default_s": round(pipe_default_s, 4),
                "rawvideo_pipe_x264_veryfast_s": round(pipe_veryfast_s, 4),
                "motion_l1_stream_int16_s": round(motion_l1_stream_s, 4),
                "mux_only_speedup_pipe_default": round(pil_total_s / pipe_default_s, 2),
                "mux_only_speedup_pipe_veryfast": round(pil_total_s / pipe_veryfast_s, 2),
            },
            "wrapped_whole_r0_block_runs": {
                "baseline_pil_plus_fp32_motion_s": round(wrapped_r0_baseline_s, 4),
                "pipe_default_plus_fp32_motion_s": round(wrapped_r0_pipe_only_default_s, 4),
                "pipe_default_plus_stream_int16_motion_s": round(wrapped_r0_pipe_and_stream_default_s, 4),
                "pipe_veryfast_plus_stream_int16_motion_s": round(wrapped_r0_pipe_and_stream_veryfast_s, 4),
                "speedup_pipe_only_default": round(wrapped_r0_baseline_s / wrapped_r0_pipe_only_default_s, 2),
                "speedup_pipe_default_and_stream_motion": round(wrapped_r0_baseline_s / wrapped_r0_pipe_and_stream_default_s, 2),
                "speedup_pipe_veryfast_and_stream_motion": round(wrapped_r0_baseline_s / wrapped_r0_pipe_and_stream_veryfast_s, 2),
            },
            "mp4_output_parity": {
                "mp4_pil_bytes": mp4_pil_bytes,
                "mp4_pil_sha256": mp4_pil_sha,
                "mp4_pipe_default_bytes": mp4_pipe_def_bytes,
                "mp4_pipe_default_sha256": mp4_pipe_def_sha,
                "mp4_default_equal_bytes": mp4_pil_bytes == mp4_pipe_def_bytes,
                "mp4_default_sha256_identical": mp4_pil_sha == mp4_pipe_def_sha,
                "mp4_pipe_veryfast_bytes": mp4_pipe_vf_bytes,
                "mp4_pipe_veryfast_sha256": mp4_pipe_vf_sha,
            },
            "motion_l1_value": motion_l1,
            "audio_rms_value": audio_rms,
            "local_ffmpeg_has_h264_nvenc": has_nvenc,
        }


def measure_comfyui_40c012d27_vae_rope_paths() -> dict:
    """Exact math of ALL THREE ComfyUI commit 40c012d27 comfy/ldm/minimax/vae.py RoPE coordinate paths."""
    dim = 48
    n_dim = 3
    rotary_base = 100.0
    inv_freq = (1.0 / (rotary_base ** np.arange(0.0, 1.0, 2.0 * n_dim / dim, dtype=np.float32))).astype(np.float32)
    angle_scale = 2.0 * math.pi

    def eval_rope_table(ids_in: np.ndarray, cast_table_bf16: bool) -> np.ndarray:
        angles = (angle_scale * ids_in[..., None].astype(np.float32) * inv_freq[None, None, :]).reshape(ids_in.shape[0], -1)
        c, s = np.cos(angles), np.sin(angles)
        tab = np.stack([c, -s, s, c], axis=-1).astype(np.float32)
        return f32_to_bf16_round_rne(tab) if cast_table_bf16 else tab

    # Path 1: NonCausalViT3DDecoder (Sol-H3-VAE, vae.py:495 -> :541 -> :271-281)
    T, H, W = 61, 28, 48  # 768x448, 243 frames
    tb, ws = 5, 16
    t_axis_fp32 = (((np.arange(T, dtype=np.float32) % tb) + 0.5) / tb) * 2.0 - 1.0
    h_axis_fp32 = (((np.arange(H, dtype=np.float32) % ws) + 0.5) / ws) * 2.0 - 1.0
    w_axis_fp32 = (((np.arange(W, dtype=np.float32) % ws) + 0.5) / ws) * 2.0 - 1.0

    t_axis_bf16 = f32_to_bf16_round_rne(t_axis_fp32)
    h_axis_bf16 = f32_to_bf16_round_rne(h_axis_fp32)
    w_axis_bf16 = f32_to_bf16_round_rne(w_axis_fp32)

    t_coord_err = float(np.max(np.abs(t_axis_bf16 - t_axis_fp32)))
    s_coord_err = float(max(np.max(np.abs(h_axis_bf16 - h_axis_fp32)), np.max(np.abs(w_axis_bf16 - w_axis_fp32))))
    t_angle_err_deg = math.degrees(angle_scale * t_coord_err * float(inv_freq[0]))

    grid_fp32 = np.stack(np.meshgrid(t_axis_fp32, h_axis_fp32, w_axis_fp32, indexing="ij"), axis=-1).reshape(-1, 3)
    grid_bf16 = f32_to_bf16_round_rne(grid_fp32)
    tab_ref_nc = eval_rope_table(grid_fp32, cast_table_bf16=False)
    tab_actual_nc = eval_rope_table(grid_bf16, cast_table_bf16=True)
    det_nc = tab_actual_nc[..., 0] * tab_actual_nc[..., 3] - tab_actual_nc[..., 1] * tab_actual_nc[..., 2]

    # Path 2: Generic causal ViT3DDecoder (vae.py:252-260 create_token_ids -> :403-420 -> :271-281)
    t_glob_fp32 = (np.arange(0.5, T, dtype=np.float32) / float(T)) * 2.0 - 1.0
    t_glob_bf16 = f32_to_bf16_round_rne(
        f32_to_bf16_round_rne(
            f32_to_bf16_round_rne(np.arange(0.5, T, dtype=np.float32)) / f32_to_bf16_round_rne(np.float32(T))
        ) * np.float32(2.0)
        - np.float32(1.0)
    )
    glob_t_coord_err = float(np.max(np.abs(t_glob_bf16 - t_glob_fp32)))
    glob_t_angle_err_deg = math.degrees(angle_scale * glob_t_coord_err * float(inv_freq[0]))

    # Path 3: PH3ImageDecoder (vae.py:21 PH3_IMAGE_FRAME_POSITION = 2*(0.5/7)-1 = -6/7; :438-440 _token_ids)
    # Overrides _token_ids: global (H, W) via create_token_ids + fixed temporal coordinate -6/7 via full_like in BF16.
    hw64_fp32 = (np.arange(0.5, 64, dtype=np.float32) / 64.0) * 2.0 - 1.0
    hw64_bf16 = f32_to_bf16_round_rne(
        f32_to_bf16_round_rne(
            f32_to_bf16_round_rne(np.arange(0.5, 64, dtype=np.float32)) / np.float32(64.0)
        ) * np.float32(2.0)
        - np.float32(1.0)
    )
    ph3_hw64_coord_err = float(np.max(np.abs(hw64_bf16 - hw64_fp32)))
    ph3_t_exact = 2.0 * (0.5 / 7.0) - 1.0  # -6/7 = -0.8571428571428571
    ph3_t_bf16 = float(f32_to_bf16_round_rne(np.float32(ph3_t_exact)))
    ph3_t_coord_err = abs(ph3_t_bf16 - ph3_t_exact)
    ph3_t_angle_err_deg = math.degrees(angle_scale * ph3_t_coord_err * float(inv_freq[0]))

    ph3_grid_fp32 = np.stack(
        [np.full((64, 64), ph3_t_exact, dtype=np.float32), *np.meshgrid(hw64_fp32, hw64_fp32, indexing="ij")],
        axis=-1,
    ).reshape(-1, 3)
    ph3_grid_bf16 = np.stack(
        [np.full((64, 64), ph3_t_bf16, dtype=np.float32), *np.meshgrid(hw64_bf16, hw64_bf16, indexing="ij")],
        axis=-1,
    ).reshape(-1, 3)
    tab_ref_ph3 = eval_rope_table(ph3_grid_fp32, cast_table_bf16=False)
    tab_actual_ph3 = eval_rope_table(ph3_grid_bf16, cast_table_bf16=True)
    det_ph3 = tab_actual_ph3[..., 0] * tab_actual_ph3[..., 3] - tab_actual_ph3[..., 1] * tab_actual_ph3[..., 2]

    return {
        "comfyui_commit": "40c012d27",
        "source_file": "ComfyUI/comfy/ldm/minimax/vae.py",
        "noncausal_vit3d_decoder_sol_h3_vae": {
            "code_path": "vae.py:495 (_build_geometry FP32 window-local tb=5, ws=16) -> vae.py:541 (ids.to(z.dtype) BF16 cast) -> vae.py:271-281 (RotaryEmbeddingND BF16 table cast)",
            "temporal_block_tb": tb,
            "spatial_window_ws": ws,
            "temporal_max_coord_err_bf16": round(t_coord_err, 6),
            "temporal_max_pretrig_angle_err_deg": round(t_angle_err_deg, 4),
            "spatial_max_coord_err_bf16": round(s_coord_err, 6),
            "table_max_abs_err_vs_fp32": round(float(np.max(np.abs(tab_actual_nc - tab_ref_nc))), 6),
            "table_max_det_err": round(float(np.max(np.abs(det_nc - 1.0))), 6),
        },
        "causal_vit3d_decoder_create_token_ids": {
            "code_path": "vae.py:252-260 (create_token_ids global BF16 coords) -> vae.py:403-420 -> vae.py:271-281",
            "global_T61_max_coord_err_bf16": round(glob_t_coord_err, 6),
            "global_T61_max_pretrig_angle_err_deg": round(glob_t_angle_err_deg, 4),
        },
        "ph3_image_decoder": {
            "code_path": "vae.py:21 (PH3_IMAGE_FRAME_POSITION=-6/7) + vae.py:438-440 (_token_ids: create_token_ids((H,W)) + full_like(-6/7) in BF16) -> vae.py:271-281",
            "spatial_HW64_max_coord_err_bf16": round(ph3_hw64_coord_err, 6),
            "temporal_const_exact": round(ph3_t_exact, 9),
            "temporal_const_bf16": ph3_t_bf16,
            "temporal_coord_abs_err_bf16": round(ph3_t_coord_err, 9),
            "temporal_pretrig_angle_err_deg": round(ph3_t_angle_err_deg, 5),
            "table_max_abs_err_vs_fp32": round(float(np.max(np.abs(tab_actual_ph3 - tab_ref_ph3))), 6),
            "table_max_det_err": round(float(np.max(np.abs(det_ph3 - 1.0))), 6),
        },
    }


def measure_synthetic_arithmetic_microproofs() -> dict:
    """Isolated synthetic BF16 vs FP32 arithmetic micro-proofs (not rendered quality metrics)."""
    rng = np.random.default_rng(20261128)

    # 1. BF16 RoPE orthogonality across [-8, 8] rad
    angles = np.linspace(-8.0, 8.0, 100000, dtype=np.float32)
    c_bf = f32_to_bf16_round_rne(np.cos(angles))
    s_bf = f32_to_bf16_round_rne(np.sin(angles))
    det_err = np.abs(c_bf * c_bf + s_bf * s_bf - 1.0)
    ang_err = np.abs(np.arctan2(s_bf, c_bf) - np.arctan2(np.sin(angles), np.cos(angles)))
    ang_err = np.minimum(ang_err, 2.0 * math.pi - ang_err)

    # 2. BF16 AdaLN (1 + scale) swamping
    scales = np.linspace(-0.02, 0.02, 4001, dtype=np.float32)
    one_plus_bf = f32_to_bf16_round_rne(np.float32(1.0) + f32_to_bf16_round_rne(scales))
    zeroed = scales[one_plus_bf == 1.0]
    s01 = np.float32(0.01)
    s01_eff = float(f32_to_bf16_round_rne(np.float32(1.0) + f32_to_bf16_round_rne(s01)) - 1.0)
    rel_err_01 = abs(s01_eff - 0.01) / 0.01

    # 3. Synthetic 50-block (100 gated adds) BF16 residual stagnation
    x_fp32 = rng.standard_normal((1, 1024, 2560)).astype(np.float32) * 8.0
    x_bf16 = f32_to_bf16_round_rne(x_fp32)
    annihilated_total = 0
    elem_total = 0
    for _ in range(100):
        upd = rng.standard_normal(x_fp32.shape).astype(np.float32) * 0.02
        upd_bf = f32_to_bf16_round_rne(upd)
        x_fp32 = x_fp32 + upd
        x_next = f32_to_bf16_round_rne(x_bf16 + upd_bf)
        annihilated_total += int(np.sum((upd_bf != 0.0) & (x_next == x_bf16)))
        elem_total += int(np.sum(upd_bf != 0.0))
        x_bf16 = x_next
    res_rel_l2 = float(np.linalg.norm(x_bf16 - x_fp32) / np.linalg.norm(x_fp32))
    res_max_abs = float(np.max(np.abs(x_bf16 - x_fp32)))

    # 4. Synthetic 28-step Diffusers FlowMatchEuler BF16 state truncation
    lat_fp32 = rng.standard_normal((1, 16, 64, 64)).astype(np.float32)
    lat_bf16 = f32_to_bf16_round_rne(lat_fp32)
    sigmas = np.linspace(1.0, 0.0, 29, dtype=np.float32)
    late_stalled = []
    for step in range(28):
        dt = np.float32(sigmas[step + 1] - sigmas[step])
        v = rng.standard_normal(lat_fp32.shape).astype(np.float32) * 0.5
        lat_fp32 = lat_fp32 + dt * v
        prev = lat_bf16
        lat_bf16 = f32_to_bf16_round_rne(lat_bf16.astype(np.float32) + dt * f32_to_bf16_round_rne(v))
        if step >= 20:
            late_stalled.append(float(np.mean(lat_bf16 == prev)))
    euler_rel_l2 = float(np.linalg.norm(lat_bf16 - lat_fp32) / np.linalg.norm(lat_fp32))
    euler_max_abs = float(np.max(np.abs(lat_bf16 - lat_fp32)))

    # 5. Synthetic 32-step YuE2 CachedNAR midpoint ODE in BF16 + _shift_t_value
    y_fp32 = rng.standard_normal((1, 64, 512)).astype(np.float32)
    y_bf16 = f32_to_bf16_round_rne(y_fp32)
    dt32 = np.float32(1.0 / 32.0)
    half_stalls, full_stalls = [], []
    for _ in range(32):
        v1 = rng.standard_normal(y_fp32.shape).astype(np.float32) * 0.5
        v2 = rng.standard_normal(y_fp32.shape).astype(np.float32) * 0.5
        y_fp32 = y_fp32 + dt32 * v2
        mid_bf16 = f32_to_bf16_round_rne(
            y_bf16 + f32_to_bf16_round_rne(f32_to_bf16_round_rne(dt32 * np.float32(0.5)) * f32_to_bf16_round_rne(v1))
        )
        half_stalls.append(float(np.mean(mid_bf16 == y_bf16)))
        y_next = f32_to_bf16_round_rne(
            y_bf16 + f32_to_bf16_round_rne(f32_to_bf16_round_rne(dt32) * f32_to_bf16_round_rne(v2))
        )
        full_stalls.append(float(np.mean(y_next == y_bf16)))
        y_bf16 = y_next
    yue2_rel_l2 = float(np.linalg.norm(y_bf16 - y_fp32) / np.linalg.norm(y_fp32))
    yue2_max_abs = float(np.max(np.abs(y_bf16 - y_fp32)))

    # _shift_t_value on logit-normal grid (raw_t in [-4, 4])
    raw_t = np.linspace(-4.0, 4.0, 32, dtype=np.float32)
    shift = np.float32(3.0)
    sig_fp32 = 1.0 / (1.0 + np.exp(-raw_t))
    t_sh_fp32 = (shift * sig_fp32) / (1.0 + (shift - 1.0) * sig_fp32)
    sig_bf = f32_to_bf16_round_rne(1.0 / (1.0 + np.exp(-f32_to_bf16_round_rne(raw_t))))
    t_sh_bf16 = f32_to_bf16_round_rne(
        f32_to_bf16_round_rne(shift * sig_bf)
        / f32_to_bf16_round_rne(np.float32(1.0) + f32_to_bf16_round_rne(np.float32(shift - 1.0) * sig_bf))
    )

    # 6. ComfyUI MiniMaxH3VideoVAE.blend() exact weight_a + weight_b sum (for tiled causal paths calling blend())
    tile_blend = {}
    c07 = f32_to_bf16_round_rne(np.float32(0.7))
    for ext in (64, 80, 96, 112):
        pos = f32_to_bf16_round_rne(np.arange(ext, dtype=np.float32))
        wb = f32_to_bf16_round_rne(pos / f32_to_bf16_round_rne(np.float32(ext)))
        wa = f32_to_bf16_round_rne(np.float32(1.0) - wb)
        exact_sum_err = np.abs((wa + wb) - 1.0)
        blend_07 = f32_to_bf16_round_rne(f32_to_bf16_round_rne(c07 * wa) + f32_to_bf16_round_rne(c07 * wb))
        tile_blend[str(ext)] = {
            "exact_weight_sum_max_err": round(float(np.max(exact_sum_err)), 6),
            "exact_weight_sum_frac_non_unit": round(float(np.mean(exact_sum_err > 0.0)), 4),
            "const_0p7_patch_bf16_drift_frac": round(float(np.mean(blend_07 != c07)), 4),
            "const_0p7_patch_max_abs_err": round(float(np.max(np.abs(blend_07 - c07))), 6),
        }

    return {
        "evidence_class": "synthetic_arithmetic_only",
        "note": "Isolated synthetic BF16 vs FP32 arithmetic micro-proofs; NOT end-to-end rendered PSNR/SSIM/VMAF/FAD on production checkpoints.",
        "bf16_rope_orthogonality": {
            "max_det_err_1layer": round(float(np.max(det_err)), 6),
            "rms_det_err_1layer": round(float(np.sqrt(np.mean(det_err * det_err))), 6),
            "max_angle_phase_err_deg": round(float(math.degrees(np.max(ang_err))), 4),
        },
        "bf16_adaln_swamping": {
            "deadzone_neg_min_zeroed": round(float(np.min(zeroed)), 5),
            "deadzone_pos_max_zeroed": round(float(np.max(zeroed)), 5),
            "rel_err_at_scale_0p01": round(rel_err_01, 4),
        },
        "bf16_residual_stream_100adds_synthetic": {
            "distribution": "N(0, 8^2) state + 100 steps of N(0, 0.02^2) updates",
            "mean_annihilated_update_frac": round(annihilated_total / elem_total, 4),
            "final_rel_l2_drift_vs_fp32": round(res_rel_l2, 6),
            "final_max_abs_drift": round(res_max_abs, 4),
        },
        "diffusers_euler_bf16_truncation_28steps_synthetic": {
            "late_steps_20_27_stalled_elem_frac": round(float(np.mean(late_stalled)), 4),
            "final_rel_l2_drift_vs_fp32_state": round(euler_rel_l2, 6),
            "final_max_abs_drift": round(euler_max_abs, 4),
        },
        "yue2_midpoint_bf16_32steps_synthetic": {
            "mean_halfstep_stalled_frac": round(float(np.mean(half_stalls)), 4),
            "mean_fullstep_stalled_frac": round(float(np.mean(full_stalls)), 4),
            "final_rel_l2_drift_vs_fp32": round(yue2_rel_l2, 6),
            "final_max_abs_drift": round(yue2_max_abs, 4),
        },
        "yue2_shift_t_bf16_logit_grid": {
            "max_abs_t_err": round(float(np.max(np.abs(t_sh_bf16 - t_sh_fp32))), 6),
            "distinct_shifted_t_bf16_of_32": int(len(np.unique(t_sh_bf16))),
        },
        "vae_tile_blend_bf16_by_extent_tiled_causal_only": tile_blend,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce #1003 Phase 2 multimodal micro-proofs.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    ap.add_argument("--skip-mux", action="store_true", help="Skip 243-frame PIL/FFmpeg mux workload benchmark.")
    args = ap.parse_args()

    out: dict = {}
    if not args.skip_mux:
        out["whole_workload_mux_s_breakdown"] = measure_whole_workload_mux_s_breakdown()
    out["comfyui_40c012d27_vae_rope_paths"] = measure_comfyui_40c012d27_vae_rope_paths()
    out["synthetic_arithmetic_microproofs"] = measure_synthetic_arithmetic_microproofs()

    txt = json.dumps(out, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
