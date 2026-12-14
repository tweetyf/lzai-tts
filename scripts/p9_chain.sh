#!/usr/bin/env bash
# P9 chain (x811, 2026-12-14): collect the 300k-step 130 h run (nano10M_g4_all300,
# launched manually on z270 GPU0) -> rsync ckpt -> eval on the 200-utt ruler at
# TEMP=0.3 (new default; the all_nano10M_t03 re-eval provides the temp bridge, P8's
# 12.30 % was sampled at 0.2) -> full + old-50 subset numbers.
# Log: p9_fleet.log.
set -uo pipefail
cd "$(dirname "$0")/.."
Z=pi@z270; ZR=/home/pi/projects/lzai-tts
LOGF=/tmp/opencode/p9_fleet.log
say() { echo "$(date '+%d %H:%M') $*" >>"$LOGF"; }
say "chain armed (waiting on /tmp/train_10mall300.log)"

while true; do
  s=$(timeout 20 ssh $Z "grep -m1 -E '=== END|TRAIN FAILED' /tmp/train_10mall300.log" 2>/dev/null || true)
  [ -n "$s" ] && { echo "$s" >>"$LOGF"; [[ "$s" == *FAILED* ]] && { say "TRAIN FAILED"; exit 1; }; break; }
  sleep 300
done
rsync -a $Z:$ZR/models/runs/nano10M_g4_all300/ models/runs/nano10M_g4_all300/ >>"$LOGF" 2>&1 \
  || { say "RSYNC ckpt FAILED"; exit 1; }
say "ckpt back; evaluating at TEMP=${TEMP:-0.3} (200 utts, ~2.5 h)"
REFS=dataall/refs.tsv bash scripts/eval_run.sh models/runs/nano10M_g4_all300/best.pt all300_nano10M >>"$LOGF" 2>&1 \
  && say "all300_nano10M: $(python3 scripts/wer_subset.py samples/all300_nano10M/wer.json | tail -c 120)" \
  || say "EVAL FAILED"
say "P9 CHAIN DONE"
