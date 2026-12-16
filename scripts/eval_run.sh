#!/usr/bin/env bash
# P4: evaluate a trained variant on the held-out split (sample -> ASR -> WER).
#   scripts/eval_run.sh models/runs/nano10M_g4_all/best.pt all_nano10M
#   REFS=dataall/refs.tsv scripts/eval_run.sh <ckpt> <name>   # new-corpus era
# temperature: was 0.2 (small AR models ramble at the 0.7 default — measured on overfit16);
# raised to 0.3 on 2026-12-14 per user call (Libra ships 0.5+top-k50). Override with TEMP=...
: "${TEMP:=0.3}"
# Ruler = data/eval_texts.txt: 200 utts since 2026-12-14 (old +-2.5pp-noise 50-utt
# subset scores via scripts/wer_subset.py from the per-utt wer.json rows).
set -euo pipefail
CKPT=${1:?usage: eval_run.sh <best.pt> [name]}
NAME=${2:-$(basename "$(dirname "$CKPT")")}
TEXTS=${TEXTS:-data/eval_texts.txt}
REFS=${REFS:-data/refs.tsv}
MEANCODES=${MEANCODES:-data/mean_codes.npy}
WMODEL=${WMODEL:-base.en}      # zh runs: WMODEL=models/whisper-turbo-ct2 (repo-relative, both hosts)
LANG=${LANG:-english}         # zh runs: LANG=chinese (eval_wer maps to ISO zh, CER per char)
PY=~/torch_env/bin/python
cd "$(dirname "$0")/.."
$PY -m nano.sample --ckpt "$CKPT" --texts-file "$TEXTS" --mean-codes "$MEANCODES" \
    --out-dir "samples/$NAME" --temperature "$TEMP" 2>&1 | grep -viE "sox|flash-attn|warning:|http|proceed|double-check|path var"
$PY -m nano.eval_wer --gen-dir "samples/$NAME" --refs "$REFS" \
    --whisper-model "$WMODEL" --language "$LANG" \
    --out "samples/$NAME/wer.json" 2>&1 | grep -v "language parameter"
