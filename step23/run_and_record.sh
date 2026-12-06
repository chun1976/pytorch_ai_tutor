#!/usr/bin/env bash
# Step 23: run the capstone on a GPU notebook and *record everything*.
#
# Produces, under step23/results/:
#   logs/<platform>_<config>_<run_id>.log   full stdout+stderr, timestamps
#   run_manifest.json                       device / versions / git / config hash
#   handoff/step23_handoff.zip              report + stage jsons + logs + manifest
#
# Usage (same knobs as notebook_setup.sh):
#   bash run_and_record.sh
#   CONFIG=configs/cloud.yaml bash run_and_record.sh
#   PLATFORM=modelscope RUN_ID=run1 bash run_and_record.sh
#   WORKDIR=/home/aistudio/work PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash run_and_record.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ -z "${PYTHON:-}" ]; then
  if [ -x "$SCRIPT_DIR/../.env/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/../.env/bin/python"
  else
    PYTHON=python
  fi
fi

CONFIG="${CONFIG:-configs/cloud_smoke.yaml}"
CONFIG_NAME="$(basename "$CONFIG" .yaml)"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

PLATFORM="${PLATFORM:-auto}"
if [ "$PLATFORM" = "auto" ]; then
  PLATFORM="$("$PYTHON" run_manifest.py --detect-platform 2>/dev/null || echo unknown)"
fi

mkdir -p results/logs
LOG="results/logs/${PLATFORM}_${CONFIG_NAME}_${RUN_ID}.log"
GPU_CSV="results/logs/${PLATFORM}_${CONFIG_NAME}_${RUN_ID}_gpu.csv"
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Sample the GPU every 2s for the whole run: peak memory / utilisation are
# evidence that the job actually ran on the device the manifest claims.
GPU_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
    --format=csv,noheader,nounits -l 2 > "$GPU_CSV" 2>/dev/null &
  GPU_PID=$!
  trap 'kill "$GPU_PID" 2>/dev/null || true' EXIT
fi

# Tee everything (including the child script) into the log file.
exec > >(tee -a "$LOG") 2>&1

echo "== run_and_record =="
echo "  platform: $PLATFORM"
echo "  config:   $CONFIG"
echo "  run_id:   $RUN_ID"
echo "  log:      $LOG"
echo "  started:  $STARTED"
echo

bash "$SCRIPT_DIR/notebook_setup.sh"
STATUS=$?

echo
if [ -n "$GPU_PID" ]; then
  kill "$GPU_PID" 2>/dev/null || true
  wait "$GPU_PID" 2>/dev/null || true
  trap - EXIT
fi

echo "== manifest =="
"$PYTHON" run_manifest.py --config "$CONFIG" --log "$LOG" \
  --started "$STARTED" --exit-code "$STATUS" --gpu-csv "$GPU_CSV"

echo
echo "== report (with evidence + expectations) =="
"$PYTHON" capstone_report.py --results results || true

echo
echo "== history =="
"$PYTHON" history.py --append || true

echo
echo "== gpu samples (last 5) =="
tail -5 "$GPU_CSV" 2>/dev/null || echo "(no nvidia-smi samples)"
echo "  full series: $GPU_CSV"

echo
echo "== handoff =="
"$PYTHON" collect_results.py || true

echo
echo "exit=$STATUS  log=$LOG"
echo "download: $LOG, results/run_manifest.json, results/handoff/step23_handoff.zip"
exit "$STATUS"
