#!/bin/bash
# wait for bench to finish, then re-run the 3 suspicious GPU tests for determinism
while ! grep -q BENCH_EXIT /home/gpayton/bench_full.log 2>/dev/null; do sleep 60; done
sleep 15
cd /home/gpayton/atlas-ingine/native/build-hip-gfx1151
LOG=/home/gpayton/retest_run.log
echo "RETEST START $(date -Is)" > $LOG
for t in kernels_moe model_reuse spec_conditional_fallback; do
  echo "===== RUN $t $(date -Is) =====" >> $LOG
  ctest -R "^$t$" --output-on-failure >> $LOG 2>&1
  echo "RESULT $t rc=$?" >> $LOG
done
echo "RETEST_DONE $(date -Is)" >> $LOG
