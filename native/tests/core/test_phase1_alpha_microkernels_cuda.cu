// SPDX-License-Identifier: Apache-2.0
// Unified Phase 1 Alpha CUDA Microkernels Suite (D2 consolidation: p6v2 + a1_a2 + a3 + a4 + a5 -> 1 target,
// 0 lost assertions). Supports optional `--stage p6v2|a1_a2|a3|a4|a5` dispatch or runs all 5 stages by default.
#include <cstdio>
#include <cstring>

extern int phase1_alpha_p6v2_cuda_main(int argc, char** argv);
extern int phase1_alpha_a1_a2_cuda_main(int argc, char** argv);
extern int phase1_alpha_a3_cuda_main(int argc, char** argv);
extern int phase1_alpha_a4_cuda_main(int argc, char** argv);
extern int phase1_alpha_a5_cuda_main(int argc, char** argv);

int main(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "--stage") == 0) {
    const char* st = argv[2];
    int sub_argc = argc - 2;
    char** sub_argv = argv + 2;
    if (std::strcmp(st, "p6v2") == 0) return phase1_alpha_p6v2_cuda_main(sub_argc, sub_argv);
    if (std::strcmp(st, "a1_a2") == 0) return phase1_alpha_a1_a2_cuda_main(sub_argc, sub_argv);
    if (std::strcmp(st, "a3") == 0) return phase1_alpha_a3_cuda_main(sub_argc, sub_argv);
    if (std::strcmp(st, "a4") == 0) return phase1_alpha_a4_cuda_main(sub_argc, sub_argv);
    if (std::strcmp(st, "a5") == 0) return phase1_alpha_a5_cuda_main(sub_argc, sub_argv);
    std::fprintf(stderr, "unknown --stage '%s'\n", st);
    return 2;
  }
  int rc = 0;
  if ((rc = phase1_alpha_p6v2_cuda_main(argc, argv)) != 0) return rc;
  if ((rc = phase1_alpha_a1_a2_cuda_main(argc, argv)) != 0) return rc;
  if ((rc = phase1_alpha_a3_cuda_main(argc, argv)) != 0) return rc;
  if ((rc = phase1_alpha_a4_cuda_main(argc, argv)) != 0) return rc;
  if ((rc = phase1_alpha_a5_cuda_main(argc, argv)) != 0) return rc;
  std::printf("PASS: core_phase1_alpha_microkernels_cuda (p6v2 + a1_a2 + a3 + a4 + a5 unified, 0 lost assertions)\n");
  return 0;
}
