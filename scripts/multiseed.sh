#!/usr/bin/env bash
# Train the Section 6.7 ablations with 3 training seeds each (12 runs), then evaluate
# them on the dev seeds: results/multiseed*.csv. Safe to re-run; finished runs are skipped.
#
#   JOBS=2 scripts/multiseed.sh        # JOBS = trainings run at the same time on one GPU
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-2}
mkdir -p logs
for s in 0 1 2; do
  for p in dp_250 dp_obs1 dp_small dp_absolute; do
    [ -f "checkpoints/${p}_s$s/model.pt" ] || echo "$p $s"
  done
done | xargs -P "$JOBS" -L 1 sh -c \
  'echo "$(date +%T) start $0 seed $1"; uv run python scripts/train.py "$0" --seed "$1" --name "$0_s$1" > "logs/$0_s$1.log" 2>&1; echo "$(date +%T) done  $0 seed $1 (exit $?)"'
uv run python scripts/run_experiments.py multiseed 2>&1 | tee logs/multiseed_eval.log
echo "$(date +%T) all done"
