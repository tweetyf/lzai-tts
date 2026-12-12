#!/usr/bin/env bash
# P6 fleet tail (x811): wait for the two z270 trainers to finish, rsync ckpts back,
# run the whisper eval on x811. Launches were manual this round (fleet aborted at
# the ruler fix before its launch stage), so this script is just the collect half
# of p6_fleet.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
Z=pi@z270
ZR=/home/pi/projects/lzai-tts
LOGF=/tmp/opencode/p6_fleet.log
say() { echo "$(date '+%d %H:%M') $*" >>"$LOGF"; }
wait_mark() {
  while true; do
    s=$(timeout 20 ssh $Z "grep -m1 -E '=== END|TRAIN FAILED' /tmp/$1" 2>/dev/null || true)
    if [ -n "$s" ]; then
      echo "$s" >>"$LOGF"
      if [[ "$s" == *FAILED* ]]; then say "$2 FAILED"; return 1; fi
      say "$2 trained"; return 0
    fi
    sleep 300
  done
}
collect_eval() {
  rsync -a $Z:$ZR/models/runs/$1/ models/runs/$1/ >>"$LOGF" 2>&1 || { say "$2 rsync FAILED"; return 1; }
  say "$2 ckpt back; evaluating"
  bash scripts/eval_run.sh "models/runs/$1/best.pt" "$2" >>"$LOGF" 2>&1 \
    && say "$2 WER: $(python3 -c "import json;print(f\"{json.load(open('samples/$2/wer.json'))['wer']:.2%}\")" 2>/dev/null)" \
    || say "$2 EVAL FAILED"
}
say "tail armed (trainers already running)"
ok1=0; ok2=0
wait_mark train_10m.log  nano10M/big88  && collect_eval nano10M_g4_big88 big88_nano10M && ok1=1
wait_mark train_3m88.log nano3M/big88   && collect_eval nano3M_g4_big88 big88_nano3M && ok2=1
say "FLEET DONE 10M=$ok1 3M=$ok2"
