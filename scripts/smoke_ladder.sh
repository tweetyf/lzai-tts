#!/usr/bin/env bash
# P4: ladder smoke run on the 100-utterance corpus, then held-out WER per variant.
# detached: setsid nohup zsh -c 'bash scripts/smoke_ladder.sh' > /tmp/opencode/ladder.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/torch_env/bin/python
for V in nano1M nano300k nano100k; do
  echo "=== TRAIN $V ==="
  $PY -m nano.train --variant "$V" --epochs 3000 --batch 24 --eval-every 500 --name smoke \
      2>&1 | grep -vE "^ep[0-9]+ step" | tail -12
  echo "=== EVAL $V ==="
  bash scripts/eval_run.sh "models/runs/${V}_g4_smoke/best.pt" "smoke_$V"
done
echo LADDER_DONE
