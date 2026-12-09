#!/usr/bin/env bash
# Execute the CPU smoke commands straight out of README.md.
#
# Parsing the README (instead of keeping a second copy) is the point: if the
# README drifts, this script runs the drifted command and fails.
#
#   scripts/smoke.sh                 # all commands
#   ONLY=step25 scripts/smoke.sh     # subset (substring match)
#   TIMEOUT=1800 scripts/smoke.sh    # per-command timeout (seconds)
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG_DIR="$ROOT/smoke_logs"
mkdir -p "$LOG_DIR"
if [ -z "${SMOKE_GPU:-}" ]; then
  export CUDA_VISIBLE_DEVICES=""      # "CPU smoke" means CPU
fi
TIMEOUT="${TIMEOUT:-900}"
ONLY="${ONLY:-}"

# Use the project venv when present, like the README assumes.
if [ -x "$ROOT/.env/bin/python" ]; then
  export PATH="$ROOT/.env/bin:$PATH"
fi

mkdir -p /tmp/opencode
python3 - <<'PY' > /tmp/opencode/smoke_cmds.txt
import re, sys
from pathlib import Path

text = Path("README.md").read_text(encoding="utf-8")
start = text.index("### 运行示例")
open_ = text.index("```bash", start) + len("```bash")
close = text.index("```", open_)
block = text[open_:close]

commands, buffer = [], ""
for raw in block.splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    buffer = f"{buffer} {line}".strip() if buffer else line
    if buffer.endswith("\\"):
        buffer = buffer[:-1].rstrip()
        continue
    commands.append(buffer)
    buffer = ""

for command in commands:
    print(command)
PY

mapfile -t CMDS < /tmp/opencode/smoke_cmds.txt
if [ "${#CMDS[@]}" -eq 0 ]; then
  echo "[fail] no commands parsed from README"
  exit 1
fi

pass=0; fail=0; skip=0
declare -a results

for index in "${!CMDS[@]}"; do
  cmd="${CMDS[$index]}"
  label="$(printf '%s' "$cmd" | sed -n 's/.*cd \([A-Za-z0-9_./-]*\).*/\1/p' | head -1)"
  [ -z "$label" ] && label="cmd$index"

  if [ -n "$ONLY" ] && [[ "$label" != *"$ONLY"* ]]; then
    continue
  fi

  log="$LOG_DIR/$(printf '%02d' "$((index + 1))")_${label//\//_}.log"
  echo "== [$((index + 1))/${#CMDS[@]}] $label"
  echo "   $cmd"
  started=$(date +%s)
  if timeout "$TIMEOUT" bash -c "$cmd" > "$log" 2>&1; then
    elapsed=$(( $(date +%s) - started ))
    echo "   [ok] ${elapsed}s  ($log)"
    results+=("ok|$label|${elapsed}s|$log"); pass=$((pass + 1))
  else
    status=$?
    elapsed=$(( $(date +%s) - started ))
    if [ "$status" -eq 124 ]; then
      echo "   [timeout] ${elapsed}s  ($log)"
      results+=("timeout|$label|${elapsed}s|$log")
    else
      echo "   [fail] exit=$status ${elapsed}s  ($log)"
      tail -5 "$log" | sed 's/^/      /'
      results+=("fail|$label|${elapsed}s|$log")
    fi
    fail=$((fail + 1))
  fi
done

echo
echo "== summary =="
printf '%-8s %-24s %8s\n' status chapter time
for row in "${results[@]}"; do
  IFS='|' read -r status label elapsed log <<< "$row"
  printf '%-8s %-24s %8s\n' "$status" "$label" "$elapsed"
done
echo
echo "pass=$pass fail=$fail (timeout=${TIMEOUT}s, logs in smoke_logs/)"
[ "$fail" -eq 0 ]
