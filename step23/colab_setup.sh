#!/usr/bin/env bash
# Step 23 on Google Colab (or any single-GPU box).
# Usage:
#   bash colab_setup.sh                              # full cloud profile
#   CONFIG=configs/cloud_smoke.yaml bash colab_setup.sh   # first run (<=10 min)
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

echo "== GPU =="
nvidia-smi || { echo "no GPU visible"; exit 1; }
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
PY

echo "== deps =="
python -m pip install -q pyyaml fastapi httpx

echo "== data =="
if [ ! -f "$ROOT/step12/data/tokenizer.json" ]; then
  echo "tokenizer missing → rebuilding corpus/tokenizer (local sources)"
  ( cd "$ROOT/step12" \
    && python prepare_corpus.py --source local --chars 200000 --out-dir data \
    && python tokenizer.py --corpus data/train.txt --vocab-size 1024 --mode char \
         --out data/tokenizer.json )
fi

CONFIG="${CONFIG:-configs/cloud.yaml}"
echo "== config: $CONFIG =="

echo "== dry-run =="
python pipeline.py --config "$CONFIG" --device cuda --dry-run

echo "== run =="
python pipeline.py --config "$CONFIG" --device cuda

echo "== report =="
sed -n '1,80p' results/report.md
echo
echo "download: step23/results/report.md and step23/results/*.json"
