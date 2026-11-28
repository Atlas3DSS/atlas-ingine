# Acknowledgements

See [NOTICE](NOTICE) for full copyright, license, and upstream derivation details. Additional Track 2 Android/Vulkan and Arm64 components:

- **Arm KleidiAI (`v1.32.0`)** — https://github.com/ARM-software/kleidiai (Apache License 2.0): AArch64 BF16 NEON packing and MMLA/DOT matrix-multiplication microkernels (`kai_matmul_pack_lhs_mxk_x16p8x4_x16_neon`, `kai_matmul_pack_rhs_nxk_x16p12x4bx32_x16_x32_neon`, `kai_matmul_clamp_f32_bf16p8x4_bf16p12x4b_8x12_neon_mmla`, `kai_matmul_clamp_f32_bf16p1x4_bf16p12x4b_1x36_neon_dot`).
- **Khronos Vulkan Headers & `glslc` (Shaderc / glslang)** — https://github.com/KhronosGroup/Vulkan-Headers (Apache License 2.0): Vulkan C API definitions (`VK_NO_PROTOTYPES`) and build-time SPIR-V compute shader compilation (`decode_q4.comp`, `embed_q4.comp`, `exl3_dequant_row.comp`, `exl3_dequant_col.comp`, `exl3_moe_up.comp`, `exl3_moe_down.comp`, `exl3_moe_down_reduce.comp`, `fp8_row_gemv.comp`).
- **ExLlamaV3 (turboderp)** — https://github.com/turboderp-org/exllamav3 (MIT License): EXL3 MCG trellis codebook decode (`0xCBAC1FED` / `0x8fff8fff` / `0x3b603b60`) and `16x16` tail-biting ring bitstream layout extended to portable Vulkan SPIR-V and C++/NEON host kernels.
- **Escha W2 / Kintsugi-Inkling-2-Mini Map M2** (Apache License 2.0): 128-point normalized Sylvester Hadamard rotation convention (`W = diag(rout) * H_128 * W_hat^T * H_128 * diag(rin)`).
