#!/usr/bin/env bash
# One nano training run on z270 (venv_m6000 = torch 2.6+cu124, runs on BOTH its GPUs).
#   GPU=1 VARIANT=nano3M NAME=all EPOCHS=109 CORPUS=dataall setsid nohup scripts/train_z270.sh >/tmp/train_3mall.log 2>&1 &
# Completion marker in the log: "^done. best val" (nano/train.py's final line).
set -uo pipefail
: "${GPU:?}"; : "${VARIANT:?}"; : "${NAME:?}"; : "${EPOCHS:?}"
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/venv_m6000/bin/python}
echo "=== TRAIN $VARIANT/$NAME gpu=$GPU epochs=$EPOCHS $(date +%d-%H:%M) ==="
CUDA_VISIBLE_DEVICES=$GPU $PY -m nano.train --variant "$VARIANT" --epochs "$EPOCHS" \
    --batch 24 --eval-every 4000 --name "$NAME" ${CORPUS:+--corpus-dir "$CORPUS"} \
    ${INIT:+--init-from "$INIT"} ${RESUME:+--resume last} \
  || echo "TRAIN FAILED rc=$?"
echo "=== END $VARIANT/$NAME $(date +%d-%H:%M) ==="
