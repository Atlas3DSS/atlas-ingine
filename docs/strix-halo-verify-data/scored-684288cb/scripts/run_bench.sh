#!/bin/bash
# full bench invocation used 2026-11-29 (run detached on the strix)
cd /home/gpayton/atlas-ingine
python3 tools/strix_halo_verify.py bench   --serve-bin native/build-hip-gfx1151/apps/serve/ingine-serve   --model-dir /home/gpayton/models/Inkling-2-Mini-ingine   --out /home/gpayton/bench_full.json > /home/gpayton/bench_full.log 2>&1
