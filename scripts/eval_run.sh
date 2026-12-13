#!/usr/bin/env bash
# P4: evaluate a trained variant on the held-out split (sample -> ASR -> WER).
#   scripts/eval_run.sh models/runs/nano3M_g4_big88/best.pt big88_nano3M
# temperature 0.2: small AR models ramble at the 0.7 default (measured on overfit16).
set -euo pipefail
CKPT=${1:?usage: eval_run.sh <best.pt> [name]}
NAME=${2:-$(basename "$(dirname "$CKPT")")}
PY=~/torch_env/bin/python
cd "$(dirname "$0")/.."
$PY -m nano.sample --ckpt "$CKPT" --texts-file data/eval_texts.txt \
    --out-dir "samples/$NAME" --temperature 0.2 2>&1 | grep -viE "sox|flash-attn|warning:|http|proceed|double-check|path var"
$PY -m nano.eval_wer --gen-dir "samples/$NAME" --refs data/refs.tsv \
    --out "samples/$NAME/wer.json" 2>&1 | grep -v "language parameter"
