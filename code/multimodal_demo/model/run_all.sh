#!/usr/bin/env bash
# Train all 12 runs of the multimodal demo, one after another (Git Bash on Windows).
#   bash code/multimodal_demo/model/run_all.sh
# Safe to restart: a run whose test predictions file already exists is skipped.
# Optional environment variables (defaults = the real run):
#   EPOCHS=25  OUT=runs/multimodal_demo/results  LIMIT=0 (smoke test: number of training ECGs)
#   RUNS="B:0 B:1 ..." (subset)  MIN_FREE_GB=12
set -u
cd "$(dirname "$0")/../../.." || exit 1           # project folder
PY=envs/stage1/Scripts/python.exe
EPOCHS=${EPOCHS:-25}
OUT=${OUT:-runs/multimodal_demo/results}
LIMIT=${LIMIT:-0}
MIN_FREE_GB=${MIN_FREE_GB:-12}
LOG=${LOG:-$OUT/train_all.log}
# quick tabular runs first, then the image runs interleaved A/C so partial results stay balanced
RUNS=${RUNS:-"B:0 B:1 B:2 Bflags:0 Bflags:1 Bflags:2 A:0 C:0 A:1 C:1 A:2 C:2"}
mkdir -p "$OUT"
echo "[$(date '+%F %T')] run_all start: EPOCHS=$EPOCHS LIMIT=$LIMIT OUT=$OUT commit=$(git rev-parse --short HEAD 2>/dev/null)" | tee -a "$LOG"
fail=0
for r in $RUNS; do
  v=${r%%:*}; s=${r##*:}
  if [ -f "$OUT/predictions_${v}_seed${s}.csv" ]; then
    echo "[$(date '+%F %T')] skip ${v} seed ${s} (predictions exist)" | tee -a "$LOG"; continue
  fi
  free_gb=$(df -BG --output=avail /c | tail -1 | tr -dc '0-9')
  if [ "${free_gb:-0}" -lt "$MIN_FREE_GB" ]; then
    echo "[$(date '+%F %T')] STOP: only ${free_gb} GB free on C: (< ${MIN_FREE_GB})" | tee -a "$LOG"; exit 2
  fi
  echo "[$(date '+%F %T')] start ${v} seed ${s} (free ${free_gb} GB)" | tee -a "$LOG"
  "$PY" -u code/multimodal_demo/model/train.py --version "$v" --seed "$s" --epochs "$EPOCHS" \
        --limit-train "$LIMIT" --out "$OUT" >> "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] FAILED ${v} seed ${s} (exit $rc); continuing with the next run" | tee -a "$LOG"; fail=1
  else
    echo "[$(date '+%F %T')] done ${v} seed ${s}" | tee -a "$LOG"
  fi
done
echo "[$(date '+%F %T')] run_all end (any failure: $fail)" | tee -a "$LOG"
exit $fail
