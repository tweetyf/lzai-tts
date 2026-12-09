#!/usr/bin/env bash
# Run B (PLAN.md 2026-12-08 queue): nano3M capacity experiment on the 22 h corpus.
# One variable at a time vs the 1M baseline (35.6% WER): params 0.88M -> 2.48M.
# Same recipe: 536 epochs = 250k steps, batch 24, eval-every 4000, temp 0.2 eval.
# Resume after a pause: RESUME=1 bash scripts/big_nano3m.sh   (adds --resume last)
# detached: setsid nohup zsh -c 'RESUME=1 bash scripts/big_nano3m.sh' > /tmp/opencode/big3m.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/torch_env/bin/python
RUN=models/runs/nano3M_g4_big
echo "=== TRAIN nano3M $(date +%d-%H:%M) (~250k steps, ~33 h at ~21 ktok/s) ==="
$PY -m nano.train --variant nano3M --epochs 536 --batch 24 --eval-every 4000 --name big ${RESUME:+--resume last}
echo "=== EVAL nano3M $(date +%d-%H:%M) ==="
bash scripts/eval_run.sh "$RUN/best.pt" big_nano3M
echo NANO3M_DONE
