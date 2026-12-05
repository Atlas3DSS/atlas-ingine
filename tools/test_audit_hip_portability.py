#!/usr/bin/env python3
"""Unit tests for tools/audit_hip_portability.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools import audit_hip_portability as audit


class TestAuditHipPortability(unittest.TestCase):
    def _audit_snippet(self, src: str, rel: str = "native/src/kernels/dense/sample.cu") -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(src, encoding="utf-8")
            return audit.audit_cpp_file(p, rel)

    def test_catches_unguarded_trap_and_allows_hip_guarded(self) -> None:
        bad = "__global__ void k() {\n  __trap();\n}\n"
        self.assertTrue(any("cuda_trap" in v for v in self._audit_snippet(bad)))

        good_hip_else = (
            "__global__ void k() {\n"
            "#ifdef __HIP__\n"
            "  __builtin_trap();\n"
            "#else\n"
            "  __trap();\n"
            "#endif\n"
            "}\n"
        )
        self.assertEqual(self._audit_snippet(good_hip_else), [])

        good_ifndef = (
            "__global__ void k() {\n"
            "#ifndef __HIP__\n"
            "  __trap();\n"
            "#endif\n"
            "}\n"
        )
        self.assertEqual(self._audit_snippet(good_ifndef), [])

    def test_catches_ldg_on_act_bf16_and_allows_hip_guarded(self) -> None:
        bad_act = (
            "__global__ void k(const ActT* x) {\n"
            "  const ActT* xm = x;\n"
            "  float v = act::to_float(__ldg(xm + 1));\n"
            "}\n"
        )
        self.assertTrue(any("hip_ldg_bf16" in v for v in self._audit_snippet(bad_act)))

        bad_ptr = (
            "__global__ void k(const ActT* xm) {\n"
            "  ActT v = __ldg(xm + 1);\n"
            "}\n"
        )
        self.assertTrue(any("hip_ldg_bf16_ptr" in v for v in self._audit_snippet(bad_ptr)))

        good_vec_cast = (
            "__global__ void k(const ActT* xm) {\n"
            "  uint4 v = __ldg(reinterpret_cast<const uint4*>(xm + 8));\n"
            "}\n"
        )
        self.assertEqual(self._audit_snippet(good_vec_cast), [])

        good_hip_else = (
            "__global__ void k(const ActT* xm) {\n"
            "#ifdef __HIP__\n"
            "  float v = act::to_float(xm[0]);\n"
            "#else\n"
            "  float v = act::to_float(__ldg(xm + 0));\n"
            "#endif\n"
            "}\n"
        )
        self.assertEqual(self._audit_snippet(good_hip_else), [])

    def test_catches_cudacc_only_hd_macro_and_allows_dual_guard(self) -> None:
        bad = (
            "#ifdef __CUDACC__\n"
            "#define FOO_HD __host__ __device__\n"
            "#else\n"
            "#define FOO_HD\n"
            "#endif\n"
        )
        self.assertTrue(any("__CUDACC__ without __HIPCC__" in v for v in self._audit_snippet(bad, "native/src/kernels/common/foo.h")))

        good = (
            "#if defined(__CUDACC__) || defined(__HIPCC__)\n"
            "#define FOO_HD __host__ __device__\n"
            "#else\n"
            "#define FOO_HD\n"
            "#endif\n"
        )
        self.assertEqual(self._audit_snippet(good, "native/src/kernels/common/foo.h"), [])

    def test_catches_hip_host_pass_ldg_in_gpu_compat_template(self) -> None:
        # Exact Pass-7 regression: `#if defined(__HIP_DEVICE_COMPILE__) ... #else return __ldg(ptr); #endif`
        # compiles the `#else` branch during the HIP host pass, where hip_ldg.h lacks a hip_bfloat16 overload.
        bad_compat = (
            "template <typename T>\n"
            "__device__ __forceinline__ T ld_mut(const T* ptr) noexcept {\n"
            "#if defined(__HIP_DEVICE_COMPILE__)\n"
            "  return *ptr;\n"
            "#else\n"
            "  return __ldg(ptr);\n"
            "#endif\n"
            "}\n"
        )
        vs = self._audit_snippet(bad_compat, "native/src/core/gpu_compat.h")
        self.assertTrue(any("hip_ldg_template_ptr" in v for v in vs), f"expected template __ldg catch, got {vs}")

        bad_host_else_trap = (
            "__device__ void f() {\n"
            "#if defined(__HIP_DEVICE_COMPILE__)\n"
            "  __builtin_trap();\n"
            "#else\n"
            "  __trap();\n"
            "#endif\n"
            "}\n"
        )
        vs_trap = self._audit_snippet(bad_host_else_trap, "native/src/core/gpu_compat.h")
        self.assertTrue(any("cuda_trap" in v for v in vs_trap), f"expected host-pass __trap catch, got {vs_trap}")

        good_compat = (
            "template <typename T>\n"
            "__device__ __forceinline__ T ld_mut(const T* ptr) noexcept {\n"
            "#if defined(__HIP_DEVICE_COMPILE__)\n"
            "  return *ptr;\n"
            "#elif defined(__CUDA_ARCH__)\n"
            "  return __ldg(ptr);\n"
            "#else\n"
            "  return *ptr;\n"
            "#endif\n"
            "}\n"
        )
        self.assertEqual(self._audit_snippet(good_compat, "native/src/core/gpu_compat.h"), [])
        self.assertNotIn("native/src/core/gpu_compat.h", audit.CUDA_ONLY_FILES)

    def test_cmake_qwen38_cpu_hip_link_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cm = root / "native" / "src" / "model" / "CMakeLists.txt"
            cm.parent.mkdir(parents=True, exist_ok=True)
            cm.write_text(
                'target_link_libraries(ingine_model PUBLIC ingine_core)\n'
                'if(INGINE_BACKEND STREQUAL "CUDA")\n'
                '  target_link_libraries(ingine_model PUBLIC ingine_qwen38_cuda)\n'
                'endif()\n',
                encoding="utf-8",
            )
            bad_v = audit.audit_cmake_files(root)
            self.assertTrue(any("ingine_qwen38_cpu" in v for v in bad_v))

            cm.write_text(
                'target_link_libraries(ingine_model PUBLIC ingine_core ingine_qwen38_cpu)\n'
                'if(INGINE_BACKEND STREQUAL "CUDA")\n'
                '  target_link_libraries(ingine_model PUBLIC ingine_qwen38_cuda)\n'
                'endif()\n',
                encoding="utf-8",
            )
            self.assertEqual(audit.audit_cmake_files(root), [])


if __name__ == "__main__":
    unittest.main()
