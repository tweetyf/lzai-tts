#!/usr/bin/env bash
# P3/P4: (1) prove the pipeline scales with steps on the 90-utt split (nano1M 45k steps);
# (2) then synthesize+tokenize the full ~11.9k-sentence LJSpeech corpus on the big drive.
# detached: setsid nohup zsh -c 'bash scripts/ljs_prep.sh' > /tmp/opencode/prep.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/torch_env/bin/python

echo "=== DIAGNOSTIC TRAIN nano1M 90utt (45k steps) $(date +%H:%M) ==="
$PY -m nano.train --variant nano1M --epochs 11250 --batch 24 \
    --eval-every 2500 --name diag45k 2>&1 | grep -vE "^ep[0-9]+ step" | tail -30
echo "=== DIAGNOSTIC EVAL $(date +%H:%M) ==="
bash scripts/eval_run.sh models/runs/nano1M_g4_diag45k/best.pt diag45k

echo "=== CORPUS SYNTHESIS ~11.9k utts $(date +%H:%M) ==="
$PY scripts/make_teacher_corpus.py --texts data/texts_ljspeech.txt \
    --out-dir /run/media/pi/Data2/datasets-tts/corpus-libra-ljs
echo "=== ALL_DONE $(date +%H:%M) ==="
