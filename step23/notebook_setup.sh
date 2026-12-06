#!/usr/bin/env bash
# Step 23 on a browser notebook (ModelScope / AI Studio / Colab / Kaggle / Cloud Studio)
# or any single-GPU box.
#
# Usage:
#   bash notebook_setup.sh                                  # cloud_smoke (<=10 min)
#   CONFIG=configs/cloud.yaml bash notebook_setup.sh         # full profile
#   WORKDIR=/home/aistudio/work bash notebook_setup.sh       # repo lives elsewhere
#   PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash notebook_setup.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKDIR="${WORKDIR:-$ROOT}"

# Use an explicit interpreter, else the repo venv, else system python.
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$ROOT/.env/bin/python" ]; then
    PYTHON="$ROOT/.env/bin/python"
  else
    PYTHON=python
  fi
fi
echo "== python: $PYTHON =="
cd "$WORKDIR/step23"

echo "== device =="
"$PYTHON" - <<'PY'
import sys
import torch

if getattr(torch.version, "hip", None):
    print("[fail] ROCm/DCU detected: this chapter targets CUDA/CPU only.")
    sys.exit(1)
try:                      # Ascend torch exposes torch_npu; we do not support it
    import torch_npu  # noqa: F401
    print("[fail] Ascend NPU detected: needs torch_npu adaptation, not covered here.")
    sys.exit(1)
except ImportError:
    pass

print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("[fail] no CUDA device; this script is for GPU notebooks.")
    sys.exit(1)

major, minor = torch.cuda.get_device_capability(0)
print(torch.cuda.get_device_name(0), "| capability", f"{major}.{minor}")
if major < 7:                      # P100 is 6.0: modern PyTorch wheels dropped it
    print(f"[fail] compute capability {major}.{minor} is too old for current PyTorch "
          f"wheels; pick T4/L4/A10/A100 instead (Kaggle: machine_shape NvidiaTeslaT4).")
    sys.exit(1)
PY

echo "== deps =="
PIP_ARGS=(-q)
if [ -n "${PIP_INDEX_URL:-}" ]; then
  PIP_ARGS+=(--index-url "$PIP_INDEX_URL")
fi
"$PYTHON" -m pip install "${PIP_ARGS[@]}" pyyaml fastapi httpx

echo "== data =="
if [ ! -f "$ROOT/step12/data/tokenizer.json" ]; then
  echo "tokenizer missing → rebuilding corpus/tokenizer (local sources, ~1 min)"
  ( cd "$ROOT/step12" \
    && "$PYTHON" prepare_corpus.py --source local --chars 200000 --out-dir data \
    && "$PYTHON" tokenizer.py --corpus data/train.txt --vocab-size 1024 --mode char \
         --out data/tokenizer.json )
fi

CONFIG="${CONFIG:-configs/cloud_smoke.yaml}"
echo "== config: $CONFIG =="
echo "== dry-run =="
"$PYTHON" pipeline.py --config "$CONFIG" --device cuda --dry-run

echo "== run =="
"$PYTHON" pipeline.py --config "$CONFIG" --device cuda

echo "== report =="
sed -n '1,90p' results/report.md || true
echo
echo "download step23/results/report.md and step23/results/*.json before the session ends."
