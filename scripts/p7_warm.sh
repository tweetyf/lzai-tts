#!/usr/bin/env bash
# P7b (x811): the REAL corpus-8x warm-start run. p7_chain's training step fired
# against a stale z270 checkout (old train_z270.sh -> no CORPUS/INIT passthrough),
# so "big160w" was actually a from-scratch 4x rerun (15.03%, kept as noise probe).
# This script pulls z270 FIRST, launches nano10M from the 84k best.pt on data8x,
# waits, collects, and runs the fixed-50 WER eval. Log: p7b_fleet.log.
set -uo pipefail
cd "$(dirname "$0")/.."
Z=pi@z270; ZR=/home/pi/projects/lzai-tts
LOGF=/tmp/opencode/p7b_fleet.log
say() { echo "$(date '+%d %H:%M') $*" >>"$LOGF"; }
say "p7b armed"

ssh $Z "cd $ZR && git pull -q --ff-only origin main" >>"$LOGF" 2>&1 \
  || { say "Z270 PULL FAILED"; exit 1; }
# guard: passthrough must actually exist in the script we are about to run
ssh $Z "grep -q -- '--corpus-dir' $ZR/scripts/train_z270.sh" \
  || { say "Z270 STILL STALE (no passthrough) — ABORT"; exit 1; }

E=$(python3 -c "import json,math;print(math.ceil(150000*24/len(json.load(open('data8x/split.json'))['train'])))")
say "launching warm run (epochs=$E, ~150k steps, init-from nano10M_g4_big88/best.pt)"
ssh $Z "cd $ZR && GPU=0 VARIANT=nano10M NAME=big88w EPOCHS=$E CORPUS=data8x \
  INIT=models/runs/nano10M_g4_big88/best.pt \
  setsid nohup bash scripts/train_z270.sh >/tmp/train_10mw2.log 2>&1 < /dev/null & sleep 5; echo launched" \
  >>"$LOGF" 2>&1
# sanity: the log MUST show init-from + the 8x split sizes, else the bug is back
sleep 240
h=$(timeout 20 ssh $Z "grep -m2 'init-from\|steps=' /tmp/train_10mw2.log" 2>/dev/null || true)
echo "$h" >>"$LOGF"
if ! { echo "$h" | grep -q "init-from" && echo "$h" | grep -q "train=66690"; }; then
  say "LAUNCH SANITY FAILED — warm start or data8x not active, CHECK BEFORE WAITING"
  exit 1
fi
say "sanity OK: warm start on data8x confirmed"

while true; do
  s=$(timeout 20 ssh $Z "grep -m1 -E '=== END|TRAIN FAILED' /tmp/train_10mw2.log" 2>/dev/null || true)
  [ -n "$s" ] && { echo "$s" >>"$LOGF"; [[ "$s" == *FAILED* ]] && { say "TRAIN FAILED"; exit 1; }; break; }
  sleep 300
done
rsync -a $Z:$ZR/models/runs/nano10M_g4_big88w/ models/runs/nano10M_g4_big88w/ >>"$LOGF" 2>&1 \
  || { say "RSYNC ckpt FAILED"; exit 1; }
say "ckpt back; evaluating"
bash scripts/eval_run.sh models/runs/nano10M_g4_big88w/best.pt big88w_nano10M >>"$LOGF" 2>&1 \
  && say "big88w_nano10M WER: $(python3 -c "import json;print(f\"{json.load(open('samples/big88w_nano10M/wer.json'))['wer']:.2%}\")" 2>/dev/null)" \
  || say "EVAL FAILED"
say "P7b DONE"
