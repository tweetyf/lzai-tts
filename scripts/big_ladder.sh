#!/usr/bin/env bash
# P4 on the 22 h LJSpeech corpus: nano1M flagship only (100k/300k skipped per user).
# detached: setsid nohup zsh -c 'bash scripts/big_ladder.sh' > /tmp/opencode/ladder2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/torch_env/bin/python
echo "=== TRAIN nano1M $(date +%d-%H:%M) (~250k steps, ~17 h) ==="
$PY -m nano.train --variant nano1M --epochs 536 --batch 24 --eval-every 4000 --name big
echo "=== EVAL nano1M $(date +%d-%H:%M) ==="
bash scripts/eval_run.sh "models/runs/nano1M_g4_big/best.pt" "big_nano1M"
echo LADDER2_DONE
