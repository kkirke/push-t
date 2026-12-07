#!/usr/bin/env bash
# dp_final with 3 new training seeds: train, select on dev, evaluate on test, precision comparison.
# Safe to re-run; finished trainings are skipped.   JOBS=3 scripts/final_seeds.sh
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-3}
mkdir -p logs
for s in 1 2 3; do [ -f "checkpoints/dp_final_s$s/model.pt" ] || echo "$s"; done | xargs -P "$JOBS" -I{} sh -c \
  'echo "$(date +%T) train seed {}"; uv run python scripts/train.py dp_final --seed {} --name dp_final_s{} > logs/dp_final_s{}.log 2>&1; echo "$(date +%T) trained seed {} (exit $?)"'
for s in 1 2 3; do echo "$s"; done | xargs -P "$JOBS" -I{} sh -c \
  'echo "$(date +%T) eval seed {}"; uv run python scripts/final_seeds.py {} > logs/final_seeds_eval_s{}.log 2>&1; echo "$(date +%T) evaluated seed {} (exit $?)"'
echo "$(date +%T) all done"
