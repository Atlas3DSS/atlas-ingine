#!/usr/bin/env bash
set -euo pipefail

export TELEM_TAG="run_100m_rung"
export TELEM_SPILL="/workspace/spill_100m_rtx5090.bin"
export TELEM_LOG="/workspace/out/run_100m_rung_telemetry.log"
rm -f "${TELEM_LOG}" "${TELEM_SPILL}" /workspace/out/run_100m_timeseries.log /workspace/out/run_100m_exit.code

echo "[run-100m] $(date -Is) START Live 100M (104,857,600 tok) Tier-3 NVMe Spill Proof on RTX 5090 (sm_120a)" | tee /workspace/out/run_100m.log

# Start lightweight 60s background telemetry sampler
(
  sleep 5
  while pgrep -f '/eval_thermal_kv_1021 ' >/dev/null 2>&1; do
    {
      TS="$(date -Is)"
      GPU="$(nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader,nounits | tr -d '\n')"
      PID="$(pgrep -n -f '/eval_thermal_kv_1021 ' || true)"
      RSS=""
      HWM=""
      if [[ -n "${PID}" && -r "/proc/${PID}/status" ]]; then
        RSS="$(awk '/^VmRSS:/{print $2}' "/proc/${PID}/status" 2>/dev/null || true)"
        HWM="$(awk '/^VmHWM:/{print $2}' "/proc/${PID}/status" 2>/dev/null || true)"
      fi
      SBYTES="$(stat -c %s "${TELEM_SPILL}" 2>/dev/null || echo 0)"
      SBLKS="$(stat -c %b "${TELEM_SPILL}" 2>/dev/null || echo 0)"
      AVAIL="$(df -BG /workspace | awk 'NR==2{print $4}')"
      echo "${TS} gpu=[${GPU}] rss_kb=${RSS:-0} hwm_kb=${HWM:-0} spill_bytes=${SBYTES} spill_512blks=${SBLKS} disk_avail=${AVAIL}"
    } >> /workspace/out/run_100m_timeseries.log 2>&1
    sleep 60
  done
) &
TS_PID=$!

set +e
/workspace/build-sm120a/tests/model/eval_thermal_kv_1021 \
  --model-dir /workspace/model \
  --pack /workspace/pack_100m/thermal_kv_1021_pack.json \
  --out /workspace/out/thermal_kv_100m_rtx5090_eval.json \
  --arms Arm3_Thermal_Ledger_DeepMetal \
  --scales 1048576,10485760,52428800,104857600 \
  --vram-max-tokens 65536 --vram-target-tokens 32768 --prefill-chunk 3072 \
  --rehydrate-top-k 4 \
  --v3-rare-idf-selectivity --v3-idf-df-power 1.0 --v3-min-idf-ratio 0.45 \
  --v3-two-hop-bridge --v3-two-hop-pass1-k 3 \
  --continuation-halo-pages 1 --max-rehydrate-pages 8 \
  --coarse-scan-threshold 24000 \
  --nvme-spill-file "${TELEM_SPILL}" --ram-q4-cap-gib 0 --host-ram-cap-gib 96 \
  --decode-speed-probe-tokens 128 --dense-fp8 1 \
  --rung-flush-cmd /workspace/capture_rung_telemetry.sh \
  --build-commit "main-965944cd-rtx5090-100m-proof" \
  >> /workspace/out/run_100m.log 2>&1
RC=$?
set -e

echo "${RC}" > /workspace/out/run_100m_exit.code
kill "${TS_PID}" 2>/dev/null || true
wait "${TS_PID}" 2>/dev/null || true

# Record final spill stat (if still present) then delete raw ~900 GiB spill binary cleanly
if [[ -e "${TELEM_SPILL}" ]]; then
  stat --printf="final_spill_before_rm=%n size_bytes=%s blocks_512=%b\n" "${TELEM_SPILL}" >> /workspace/out/run_100m_rung_telemetry.log 2>&1 || true
  rm -f "${TELEM_SPILL}"
fi
echo "[run-100m] $(date -Is) FINISHED rc=${RC}" | tee -a /workspace/out/run_100m.log
exit "${RC}"
