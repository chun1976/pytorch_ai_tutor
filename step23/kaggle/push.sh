#!/usr/bin/env bash
# Step 23: drive a Kaggle GPU run from the command line.
#
#   export KAGGLE_USERNAME=your-kaggle-username        # public, not a secret
#   export KAGGLE_API_TOKEN=KGAT_...                   # or legacy KAGGLE_KEY
#   bash push.sh --dry-run                             # show the plan
#   bash push.sh                                       # upload + run + download
#
# What it does:
#   1. packs the committed tree (git archive HEAD) into a dataset — no .env,
#      no checkpoints, no local data caches;
#   2. creates/updates that dataset, uploads the kernel script and pushes it;
#   3. polls until the kernel finishes, then downloads its output.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
STEP23="$(cd "$HERE/.." && pwd)"
DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

KAGGLE_BIN="${KAGGLE_BIN:-kaggle}"

# Blob uploads stall on some networks (the signed PUT endpoint is not the same
# host as the API). Set KAGGLE_PROXY=1 to route the CLI through proxychains4.
PROXY_PREFIX=()
if [ "${KAGGLE_PROXY:-0}" = "1" ] && command -v proxychains4 >/dev/null 2>&1; then
  PROXY_PREFIX=(proxychains4 -q)
  echo "[proxy] using proxychains4"
fi
kg() { "${PROXY_PREFIX[@]}" "$KAGGLE_BIN" "$@"; }
DATASET_SLUG="${DATASET_SLUG:-pytorch-ai-tutor-code}"
KERNEL_SLUG="${KERNEL_SLUG:-torch-ai-tutor-capstone}"
if [ -z "${KAGGLE_USERNAME:-}" ] && [ "$DRY_RUN" = "0" ]; then
  KAGGLE_USERNAME="$("$KAGGLE_BIN" datasets list --mine --csv 2>/dev/null \
    | tail -n +2 | head -1 | cut -d, -f1 | cut -d/ -f1)"
fi
: "${KAGGLE_USERNAME:?set KAGGLE_USERNAME (public username; needed for dataset/kernel ids)}"
DATASET_ID="$KAGGLE_USERNAME/$DATASET_SLUG"
KERNEL_ID="$KAGGLE_USERNAME/$KERNEL_SLUG"
CONFIG="${CONFIG:-configs/cloud_smoke.yaml}"
TITLE="${TITLE:-$(echo "$KERNEL_SLUG" | tr '-' ' ')}"
KERNEL_SRC="${KERNEL_SRC:-$HERE/kernel.py}"
POLL_SECONDS="${POLL_SECONDS:-30}"
POLL_LIMIT="${POLL_LIMIT:-60}"          # 60 × 30s = 30 min ceiling
STAGE="$STEP23/.kaggle_dataset"
KERNEL_DIR="$STEP23/.kaggle_kernel"
OUT_DIR="$STEP23/results/kaggle"

run() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "  [dry-run] $*"
  else
    echo "  $ $*"
    "$@"
  fi
}

echo "== 0. auth =="
if [ "$DRY_RUN" = "0" ]; then
  kg datasets list -s capstone --page-size 1 >/dev/null || {
    echo "[fail] Kaggle auth failed. Set KAGGLE_API_TOKEN (KGAT_...) or ~/.kaggle/kaggle.json"; exit 1; }
  echo "  auth ok"
else
  echo "  [dry-run] skip auth check"
fi

echo "== 1. stage committed tree =="
rm -rf "$STAGE" && mkdir -p "$STAGE"
git -C "$REPO_ROOT" archive HEAD | tar -x -C "$STAGE"
git -C "$REPO_ROOT" rev-parse --short HEAD > "$STAGE/VERSION"
cat > "$STAGE/dataset-metadata.json" <<JSON
{
  "title": "torch-ai-tutor code ($(git -C "$REPO_ROOT" rev-parse --short HEAD))",
  "id": "$DATASET_ID",
  "licenses": [{"name": "CC0-1.0"}]
}
JSON
echo "  files: $(find "$STAGE" -type f | wc -l | tr -d ' ')  size: $(du -sh "$STAGE" | cut -f1)"

echo "== 2. dataset create/version =="
if [ "${SKIP_DATASET:-0}" = "1" ]; then
  echo "  [skip] reusing $DATASET_ID (SKIP_DATASET=1)"
elif [ "$DRY_RUN" = "1" ]; then
# --dir-mode zip is required: the default ("skip") silently drops folders.
  echo "  [dry-run] kaggle datasets create -p $STAGE --dir-mode zip || version"
else
  kg datasets create -p "$STAGE" --dir-mode zip || \
    kg datasets version -p "$STAGE" --dir-mode zip \
      -m "commit $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
fi

echo "== 3. kernel =="
rm -rf "$KERNEL_DIR" && mkdir -p "$KERNEL_DIR"
cp "$KERNEL_SRC" "$KERNEL_DIR/kernel.py"
sed -i "s|^DEFAULT_CONFIG = .*|DEFAULT_CONFIG = \"$CONFIG\"|" "$KERNEL_DIR/kernel.py"
if [ -n "${SUITE_ONLY:-}" ]; then
  sed -i "s|^ONLY = .*|ONLY = \"$SUITE_ONLY\"|" "$KERNEL_DIR/kernel.py"
fi
sed -e "s|__KERNEL_ID__|$KERNEL_ID|" \
    -e "s|__DATASET_ID__|$DATASET_ID|" \
    -e "s|__TITLE__|$TITLE|" \
    "$HERE/kernel-metadata.json" > "$KERNEL_DIR/kernel-metadata.json"
if "$KAGGLE_BIN" kernels push --help 2>&1 | grep -q -- "--accelerator"; then
  run "${PROXY_PREFIX[@]}" "$KAGGLE_BIN" kernels push -p "$KERNEL_DIR" --accelerator NvidiaTeslaT4
else
  run "${PROXY_PREFIX[@]}" "$KAGGLE_BIN" kernels push -p "$KERNEL_DIR"
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "== dry-run: would now poll $KERNEL_ID and download to $OUT_DIR =="
  exit 0
fi

if [ "${NO_WAIT:-0}" = "1" ]; then
  echo "== NO_WAIT: pushed $KERNEL_ID, not polling =="
  exit 0
fi

echo "== 4. wait for the kernel =="
STATUS="unknown"
for _ in $(seq 1 "$POLL_LIMIT"); do
  STATUS="$(kg kernels status "$KERNEL_ID" 2>/dev/null | tail -1)"
  echo "  [$STATUS]"
  case "$STATUS" in
    *complete*|*error*|*failed*|*cancel*) break ;;
  esac
  sleep "$POLL_SECONDS"
done

echo "== 5. download output =="
rm -rf "$OUT_DIR" && mkdir -p "$OUT_DIR"
kg kernels output "$KERNEL_ID" -p "$OUT_DIR" || {
  echo "[warn] output download failed; try: kaggle kernels output $KERNEL_ID -p $OUT_DIR"; }

echo
echo "status: $STATUS"
find "$OUT_DIR" -maxdepth 3 -type f | head -20
echo
echo "next: python step23/collect_results.py --results $OUT_DIR  (or unzip the handoff there)"
