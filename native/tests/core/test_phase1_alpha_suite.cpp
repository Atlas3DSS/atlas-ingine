// SPDX-License-Identifier: Apache-2.0
// Unified Phase 1 Alpha CPU Contract Suite (D2 consolidation: a0 + a1_a2 + a3 + a4 -> 1 target, 0 lost assertions).
#include <cstdio>

extern int phase1_alpha_stage_a0_main();
extern int phase1_alpha_stage_a1_a2_main();
extern int phase1_alpha_stage_a3_main();
extern int phase1_alpha_stage_a4_main();

int main() {
  int rc = 0;
  if ((rc = phase1_alpha_stage_a0_main()) != 0) return rc;
  if ((rc = phase1_alpha_stage_a1_a2_main()) != 0) return rc;
  if ((rc = phase1_alpha_stage_a3_main()) != 0) return rc;
  if ((rc = phase1_alpha_stage_a4_main()) != 0) return rc;
  std::printf("PASS: core_phase1_alpha_suite (a0 + a1_a2 + a3 + a4 unified, 0 lost assertions)\n");
  return 0;
}
