#!/usr/bin/env python3
"""Static HIP portability audit for atlas-ingine native/.

Scans every source/header/CMake file compiled when INGINE_BACKEND=HIP to verify:
  1. Zero unguarded raw CUDA-only headers (<cuda_runtime.h>, <cuda_fp8.h>, <cuda_fp16.h>,
     <cuda_bf16.h>, <cublasLt.h>, <cooperative_groups.h>, <nccl.h>, <nvtx3/...>).
  2. Zero unguarded NVIDIA-only device/host intrinsics, PTX, or CUDA-12.8 conditional-graph APIs
     (__nv_cvt_*, __nv_fp8*, __float2bfloat16*, __floats2bfloat162*, __bfloat162*,
     __bfloat16_as_*, __nv_bfloat16*, __cvta_generic_to_shared, __trap(), __ldg on ActT/BF16,
     cudaLaunchKernelEx, cudaOccupancyMaxActiveClusters, cudaGraphConditionalHandleCreate,
     cudaGraphSetConditional, inline `asm` / `asm volatile` PTX) outside CUDA-only preprocessor guards.
  3. Zero single-compiler `#ifdef __CUDACC__` guards around `__host__`/`__device__` macro definitions
     that drop HIP (`__HIPCC__`).
  4. Zero hardcoded `CUDA::cudart` / `CUDA::cublasLt` links in shared CMakeLists paths
     that execute when INGINE_BACKEND=HIP, and required host link parity (e.g., `ingine_qwen38_cpu`
     into `ingine_model` under HIP).
  5. Zero definitions of `__CUDA_ARCH__` under HIP headers/build scripts.

Uses Python 3 standard library only; exits 0 iff 0 violations.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

CUDA_ONLY_FILES: set[str] = {
    # Compiled only when INGINE_BACKEND=CUDA (excluded from HIP CMakeLists).
    "native/src/core/arena.cu",
    "native/src/core/device.cu",
    "native/src/core/hal_cuda.cpp",
    "native/src/core/host_memory.cpp",
    "native/src/core/safetensors_upload_cuda.cpp",
    "native/src/core/ops_cuda.cpp",
    "native/src/core/platos_key_cuda.cu",
    "native/src/core/vmm_buffer.cu",
    "native/src/core/cuda_compat.h",
    "native/src/core/nvtx.h",
    "native/src/model/deepseek/cuda_ops.cu",
    "native/src/model/deepseek/cuda_ops.h",
    "native/src/model/deepseek/cuda_tc_gemm.cu",
    "native/src/model/deepseek/cuda_tc_gemm.h",
    "native/src/model/qsa_sidecar_cuda.cu",
}

NON_HIP_BACKEND_FILES: set[str] = {
    "native/src/core/hal_cpu.cpp",
    "native/src/core/hal_mlx.cpp",
    "native/src/core/hal_sycl.cpp",
    "native/src/core/hal_vulkan.cpp",
    "native/src/core/ops_cpu.cpp",
    "native/src/core/ops_mlx.cpp",
    "native/src/core/ops_sycl.cpp",
    "native/src/core/ops_vulkan.cpp",
    "native/src/core/safetensors_upload_cpu.cpp",
    "native/src/core/safetensors_upload_mlx.cpp",
    "native/src/core/safetensors_upload_sycl.cpp",
    "native/src/core/safetensors_upload_vulkan.cpp",
}

# Test directories/files gated strictly on INGINE_BACKEND == CUDA in CMakeLists.txt.
CUDA_ONLY_TEST_PREFIXES: tuple[str, ...] = (
    "native/tests/backends/",
    "native/tests/core/test_vmm_buffer.cu",
    "native/tests/deepseek/",
    "native/tests/embedding_gemma2/",
    "native/tests/glm5/",
    "native/tests/model/test_qsa_sidecar_gpu.cpp",
    "native/tests/serve/test_gpu_",
    "native/tests/serve/test_qwen4exp_http_",
)

GCC_SYMBOL_ALIAS_ASM_RE = re.compile(r'\basm\s*\(\s*"__(?:real|wrap)_')
COMPILER_BARRIER_ASM_RE = re.compile(r'\b(?:__asm__|asm)\s*(?:volatile\s*)?\(\s*""\s*:::\s*"memory"\s*\)')

RAW_CUDA_HEADER_RE = re.compile(
    r"^\s*#\s*include\s*<(cuda_runtime(?:_api)?\.h|cuda\.h|cuda_fp8\.h|cuda_fp16\.h|"
    r"cuda_bf16\.h|cublasLt\.h|cublas_v2\.h|cooperative_groups\.h|math_constants\.h|nccl\.h|nvtx3/[^>]+)>",
)

CUDA_ONLY_SYMBOL_RES: list[tuple[str, re.Pattern[str]]] = [
    ("nv_fp8_intrinsic", re.compile(r"\b__nv_(?:cvt_float|cvt_fp8|fp8)\w*")),
    ("cuda_bf16_float2bf16", re.compile(r"\b__float2bfloat16\w*")),
    ("cuda_bf16_floats2bf162", re.compile(r"\b__floats2bfloat162\w*")),
    ("cuda_bf16_conv", re.compile(r"\b__bfloat162\w*")),
    ("cuda_bf16_as", re.compile(r"\b__bfloat16_as_\w*")),
    ("cuda_nv_bf16_type", re.compile(r"\b__nv_bfloat16\w*")),
    ("cvta_generic_to_shared", re.compile(r"\b__cvta_generic_to_shared\b")),
    ("cuda_trap", re.compile(r"\b__trap\s*\(")),
    ("hip_ldg_bf16_act", re.compile(r"\bact::to_float\s*\(\s*__ldg\s*\(")),
    (
        "hip_ldg_bf16_cast",
        re.compile(r"\b__ldg\s*\(\s*(?:reinterpret_cast|static_cast)\s*<\s*const\s+(?:ActT|__nv_bfloat16|hip_bfloat16|__hip_bfloat16)\b"),
    ),
    ("cudaLaunchKernelEx", re.compile(r"\bcudaLaunchKernelEx\b")),
    ("cudaOccupancyMaxActiveClusters", re.compile(r"\bcudaOccupancyMaxActiveClusters\b")),
    ("cudaGraphConditionalHandleCreate", re.compile(r"\bcudaGraphConditionalHandleCreate\b")),
    ("cudaGraphSetConditional", re.compile(r"\bcudaGraphSetConditional\b")),
    ("inline_ptx_asm", re.compile(r"\b(?:__asm__|asm)\s*(?:volatile\s*)?\(")),
]

ACT_PTR_DECL_RE = re.compile(
    r"\b(?:ActT|__nv_bfloat16|hip_bfloat16|__hip_bfloat16)\s*\*\s*(?:__restrict__\s*)?(?:const\s+)?([A-Za-z_]\w*)\b"
)
TEMPLATE_TYPE_PARAM_RE = re.compile(r"\b(?:typename|class)\s+([A-Za-z_]\w*)\b")
LDG_ARG_IDENT_RE = re.compile(r"\b__ldg\s*\(\s*([A-Za-z_]\w*)(?:\s*(?:[\+\-\)]|,))")

CUDACC_ONLY_IF_RE = re.compile(
    r"^\s*#\s*(?:ifdef\s+__CUDACC__\s*$|if\s+defined\s*\(\s*__CUDACC__\s*\)\s*$)"
)
HD_MACRO_DEFINE_RE = re.compile(r"^\s*#\s*define\s+\w+.*\b(?:__host__|__device__)\b")

# Only guards true across BOTH HIP host and device passes exclude their `#else` branch from HIP compilation.
# `__HIP_DEVICE_COMPILE__` is undefined during the HIP host pass, so `#if defined(__HIP_DEVICE_COMPILE__) ... #else ...`
# compiles its `#else` branch under HIP and MUST NOT mark `#else` as CUDA-only.
HIP_ONLY_GUARD_RE = re.compile(
    r"^\s*#\s*(?:ifdef\s+(?:__HIP__|__HIPCC__)\s*$|"
    r"(?:if|elif)\b.*(?:defined\s*\(\s*(?:__HIP__|__HIPCC__)\s*\)|INGINE_BACKEND_HIP))"
)

CUDA_ONLY_GUARD_RE = re.compile(
    r"^\s*#\s*(?:ifndef\s+(?:__HIP__|__HIPCC__)\s*$|"
    r"(?:if|elif)\b.*("
    r"INGINE_BACKEND_CUDA"
    r"|__CUDA_ARCH__"
    r"|INGINE_TP_SIZE\s*>\s*1"
    r"|CUDART_VERSION\s*>=\s*12080"
    r"|!\s*defined\s*\(\s*(?:__HIP__|__HIPCC__)\s*\)"
    r"))",
)

NEGATED_CUDA_GUARD_RE = re.compile(
    r"!\s*(?:defined\s*\(\s*INGINE_BACKEND_CUDA\s*\)|INGINE_BACKEND_CUDA)"
    r"|INGINE_BACKEND_CUDA\s*==\s*0"
    r"|defined\s*\(\s*INGINE_BACKEND_HIP\s*\)"
    r"|INGINE_BACKEND_HIP",
)

DEFINE_CUDA_ARCH_RE = re.compile(r"^\s*#\s*define\s+__CUDA_ARCH__\b")


def _strip_comments_line(line: str, in_block_comment: bool) -> tuple[str, bool]:
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if in_block_comment:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            i = end + 2
            in_block_comment = False
        else:
            if line[i : i + 2] == "//":
                break
            if line[i : i + 2] == "/*":
                in_block_comment = True
                i += 2
            else:
                out.append(line[i])
                i += 1
    return "".join(out), in_block_comment


def _is_hip_only_guard(cond_line: str) -> bool:
    if not HIP_ONLY_GUARD_RE.search(cond_line):
        return False
    if "!" in cond_line:
        return False
    if "||" in cond_line and ("__CUDACC__" in cond_line or "INGINE_BACKEND_CUDA" in cond_line or "__CUDA_ARCH__" in cond_line):
        return False
    if "INGINE_BACKEND_HIP == 0" in cond_line or "INGINE_BACKEND_HIP==0" in cond_line:
        return False
    return True


def _is_cuda_only_guard(cond_line: str) -> bool:
    if not CUDA_ONLY_GUARD_RE.search(cond_line):
        return False
    # Reject negated CUDA guards like `#if !INGINE_BACKEND_CUDA` or `#if INGINE_BACKEND_CUDA || INGINE_BACKEND_HIP`.
    if "||" in cond_line and ("INGINE_BACKEND_HIP" in cond_line or "__HIP" in cond_line):
        return False
    if re.search(r"!\s*\(?\s*(?:defined\s*\(\s*INGINE_BACKEND_CUDA\s*\)|INGINE_BACKEND_CUDA)", cond_line):
        return False
    if "INGINE_BACKEND_CUDA == 0" in cond_line or "INGINE_BACKEND_CUDA==0" in cond_line:
        return False
    if "INGINE_BACKEND_HIP" in cond_line and "!" not in cond_line:
        return False
    return True


def audit_cpp_file(path: Path, rel: str) -> list[str]:
    violations: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # Check raw __CUDA_ARCH__ definition everywhere (even in compat headers).
    in_bc = False
    for lineno, raw in enumerate(lines, 1):
        code, in_bc = _strip_comments_line(raw, in_bc)
        if DEFINE_CUDA_ARCH_RE.search(code):
            violations.append(f"{rel}:{lineno}: forbidden #define __CUDA_ARCH__")

    if rel in CUDA_ONLY_FILES or rel in NON_HIP_BACKEND_FILES or rel.startswith(CUDA_ONLY_TEST_PREFIXES):
        return violations

    # Track nested #if stack: (is_hip_excluded, is_hip_only_branch, is_cudacc_only_if).
    # `#else` flips a pure `#ifdef __HIP__` / `INGINE_BACKEND_HIP` frame to hip_excluded=True (CUDA/non-HIP only).
    guard_stack: list[tuple[bool, bool, bool]] = []
    act_ptr_names: set[str] = set()
    template_type_names: set[str] = set()
    template_ptr_names: set[str] = set()
    brace_depth = 0
    template_scope_depth: int | None = None
    in_bc = False
    for lineno, raw in enumerate(lines, 1):
        code, in_bc = _strip_comments_line(raw, in_bc)
        stripped = code.strip()

        if re.match(r"^#\s*if(?:def|ndef)?\b", stripped):
            is_cuda_branch = _is_cuda_only_guard(stripped)
            is_hip_branch = _is_hip_only_guard(stripped)
            is_cudacc_only = bool(CUDACC_ONLY_IF_RE.match(stripped))
            guard_stack.append((is_cuda_branch, is_hip_branch, is_cudacc_only))
            continue
        if re.match(r"^#\s*elif\b", stripped):
            if guard_stack:
                _, prev_hip_only, _ = guard_stack[-1]
                is_cuda_branch = _is_cuda_only_guard(stripped) or prev_hip_only
                is_hip_branch = _is_hip_only_guard(stripped)
                guard_stack[-1] = (is_cuda_branch, is_hip_branch, False)
            continue
        if re.match(r"^#\s*else\b", stripped):
            if guard_stack:
                _, prev_hip_only, _ = guard_stack[-1]
                guard_stack[-1] = (prev_hip_only, False, False)
            continue
        if re.match(r"^#\s*endif\b", stripped):
            if guard_stack:
                guard_stack.pop()
            continue

        if guard_stack and guard_stack[-1][2] and HD_MACRO_DEFINE_RE.search(code):
            violations.append(
                f"{rel}:{lineno}: __host__/__device__ macro guarded by __CUDACC__ without __HIPCC__: {stripped}"
            )

        open_b = code.count("{")
        close_b = code.count("}")
        if not any(frame[0] for frame in guard_stack):
            tmpl_m = re.search(r"\btemplate\s*<([^>]*)>", code)
            if tmpl_m:
                params = set(TEMPLATE_TYPE_PARAM_RE.findall(tmpl_m.group(1)))
                if params:
                    template_type_names = params
                    template_ptr_names = set()
                    template_scope_depth = brace_depth
            if template_type_names:
                t_alt = "|".join(re.escape(t) for t in sorted(template_type_names))
                for pm in re.finditer(
                    rf"\b(?:{t_alt})\s*\*\s*(?:__restrict__\s*)?(?:const\s+)?([A-Za-z_]\w*)\b", code
                ):
                    template_ptr_names.add(pm.group(1))
            for m in ACT_PTR_DECL_RE.finditer(code):
                act_ptr_names.add(m.group(1))

            if RAW_CUDA_HEADER_RE.search(code):
                violations.append(f"{rel}:{lineno}: unguarded CUDA-only header include: {stripped}")
            matched_ldg_bf16 = False
            for label, pat in CUDA_ONLY_SYMBOL_RES:
                if pat.search(code):
                    if label == "inline_ptx_asm" and (
                        GCC_SYMBOL_ALIAS_ASM_RE.search(code) or COMPILER_BARRIER_ASM_RE.search(code)
                    ):
                        continue
                    if label in ("hip_ldg_bf16_act", "hip_ldg_bf16_cast"):
                        matched_ldg_bf16 = True
                    violations.append(f"{rel}:{lineno}: unguarded {label} in HIP-compiled path: {stripped}")
            if not matched_ldg_bf16:
                for m in LDG_ARG_IDENT_RE.finditer(code):
                    ident = m.group(1)
                    if ident in act_ptr_names:
                        violations.append(
                            f"{rel}:{lineno}: unguarded hip_ldg_bf16_ptr on '{ident}' in HIP-compiled path: {stripped}"
                        )
                        break
                    if ident in template_ptr_names:
                        violations.append(
                            f"{rel}:{lineno}: unguarded hip_ldg_template_ptr on '{ident}' in HIP-compiled path "
                            f"(missing hip_bfloat16 overload on HIP host/device pass): {stripped}"
                        )
                        break

        brace_depth = max(0, brace_depth + open_b - close_b)
        if template_scope_depth is not None and close_b > 0 and brace_depth <= template_scope_depth:
            template_type_names = set()
            template_ptr_names = set()
            template_scope_depth = None

    return violations


def audit_cmake_files(repo_root: Path) -> list[str]:
    violations: list[str] = []
    cmake_dirs = [
        repo_root / "native" / "src" / "kernels",
        repo_root / "native" / "src" / "model",
        repo_root / "native" / "apps",
    ]
    for base in cmake_dirs:
        if not base.exists():
            continue
        for cm in sorted(base.rglob("CMakeLists.txt")):
            rel = cm.relative_to(repo_root).as_posix()
            in_cuda_only_if = 0
            saw_qwen38_cuda = False
            saw_qwen38_cpu_in_hip = False
            for lineno, raw in enumerate(cm.read_text(encoding="utf-8").splitlines(), 1):
                line = raw.split("#", 1)[0].strip()
                if re.match(r"^if\s*\(\s*INGINE_BACKEND\s+STREQUAL\s+\"CUDA\"\s*\)", line):
                    in_cuda_only_if += 1
                    continue
                if in_cuda_only_if > 0 and re.match(r"^(?:else|elseif|endif)\s*\(", line):
                    in_cuda_only_if -= 1
                    continue
                if "ingine_qwen38_cuda" in line:
                    saw_qwen38_cuda = True
                if in_cuda_only_if == 0 and "ingine_qwen38_cpu" in line:
                    saw_qwen38_cpu_in_hip = True
                if in_cuda_only_if == 0 and ("CUDA::cudart" in line or "CUDA::cublasLt" in line):
                    violations.append(f"{rel}:{lineno}: hardcoded CUDA target in HIP-shared CMakeLists: {line}")
            if rel == "native/src/model/CMakeLists.txt" and saw_qwen38_cuda and not saw_qwen38_cpu_in_hip:
                violations.append(
                    f"{rel}: ingine_model links ingine_qwen38_cuda under CUDA without linking ingine_qwen38_cpu under HIP"
                )
    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Static HIP portability audit for atlas-ingine.")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--include-tests", action="store_true", help="Also scan native/tests/ for unguarded CUDA headers.")
    args = ap.parse_args(argv)
    repo_root = args.repo_root.resolve()

    scan_roots = [
        repo_root / "native" / "src" / "core",
        repo_root / "native" / "src" / "kernels",
        repo_root / "native" / "src" / "model",
        repo_root / "native" / "apps",
    ]
    if args.include_tests:
        scan_roots.append(repo_root / "native" / "tests")

    exts = {".h", ".hpp", ".cuh", ".cpp", ".cu", ".hip"}
    checked_files = 0
    violations: list[str] = []

    for root in scan_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix not in exts:
                continue
            rel = p.relative_to(repo_root).as_posix()
            checked_files += 1
            violations.extend(audit_cpp_file(p, rel))

    violations.extend(audit_cmake_files(repo_root))

    if violations:
        print(f"FAIL audit_hip_portability: {len(violations)} violation(s) across {checked_files} files:")
        for v in violations:
            print(f"  - {v}")
        return 1
    print(f"PASS audit_hip_portability: 0 violations across {checked_files} C++/CUDA/HIP files + shared CMakeLists")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
