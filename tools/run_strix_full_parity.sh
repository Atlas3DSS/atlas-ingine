#!/usr/bin/env bash
# 1-Command AMD Strix Halo (gfx1151) Full Parity Verification Wrapper (PR #24 / 3-Strix Community Test).
#
# Usage:
#   ./tools/run_strix_full_parity.sh [MODEL_DIR] [OUT_DIR] [extra strix_halo_full_parity.py args...]
#
# Example:
#   ./tools/run_strix_full_parity.sh ~/models/Inkling-2-Mini-ingine ./strix_full_parity_$(hostname -s)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  echo "Usage: $0 [MODEL_DIR] [OUT_DIR] [extra strix_halo_full_parity.py args...]"
  echo ""
  exec python3 -B "${SCRIPT_DIR}/strix_halo_full_parity.py" --help
fi

MODEL_DIR="${INGINE_MODEL_DIR:-${HOME}/models/Inkling-2-Mini-ingine}"
if [ "$#" -ge 1 ] && [[ "$1" != -* ]]; then
  MODEL_DIR="$1"
  shift
fi

SHORT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short=8 HEAD 2>/dev/null || echo unknown)"
HOST_TAG="$(hostname -s 2>/dev/null || echo strix)"
OUT_DIR="${REPO_ROOT}/strix_full_parity_${HOST_TAG}_${SHORT_SHA}"
if [ "$#" -ge 1 ] && [[ "$1" != -* ]]; then
  OUT_DIR="$1"
  shift
fi

exec python3 -B "${SCRIPT_DIR}/strix_halo_full_parity.py" \
  --repo-root "${REPO_ROOT}" \
  --preset hip-strix-dev \
  --require-gfx1151 \
  --ctest-timeout 7200 \
  --model-dir "${MODEL_DIR}" \
  --out-dir "${OUT_DIR}" \
  --node-label "${HOST_TAG}" \
  "$@"
