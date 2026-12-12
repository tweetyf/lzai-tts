#!/usr/bin/env bash
# P6 fleet orchestrator (runs on x811, detached). Chain:
#   wait for 3 synthesis workers to COMPLETE -> merge_corpus_4x -> nano.data prepare
#   -> p6_ruler_fix (protect the 50-utt WER ruler) -> rsync artifacts to z270
#   -> launch nano10M on z270 GPU0 (2080 Ti) + nano3M retrain on GPU1 (M6000)
#   -> when each finishes, rsync best.pt back and eval on x811 (whisper ruler).
# Everything logged; each stage failure stops cleanly (no silent partial states).
set -uo pipefail
cd "$(dirname "$0")/.."
P=$HOME/torch_env/bin/python
Z=pi@z270
ZR=/home/pi/projects/lzai-tts
LOGF=/tmp/opencode/p6_fleet.log
say() { echo "$(date '+%d %H:%M') $*" >>"$LOGF"; }
wait_mark() { # $1=remote log, $2=run label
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
collect_eval() { # $1=run dir, $2=eval label
  rsync -a $Z:$ZR/models/runs/$1/ models/runs/$1/ >>"$LOGF" 2>&1 || { say "$2 rsync FAILED"; return 1; }
  say "$2 ckpt back; evaluating"
  bash scripts/eval_run.sh "models/runs/$1/best.pt" "$2" >>"$LOGF" 2>&1 \
    && say "$2 WER: $(python3 -c "import json;print(f\"{json.load(open('samples/$2/wer.json'))['wer']:.2%}\")" 2>/dev/null)" \
    || say "$2 EVAL FAILED"
}

say "fleet waiting for 3 synth COMPLETEs"
while true; do
  a=$(grep -c COMPLETE /tmp/synth_worker_2.log 2>/dev/null || echo 0)
  b=$(timeout 20 ssh $Z 'grep -c COMPLETE /tmp/synth_worker_0.log /tmp/synth_worker_1.log 2>/dev/null | grep -c ":1"' 2>/dev/null || echo 0)
  [ "$a" -ge 1 ] && [ "$b" -ge 2 ] && break
  sleep 300
done
say "all 3 synthesis workers COMPLETE"

$P scripts/merge_corpus_4x.py >>"$LOGF" 2>&1 && say "merged corpus-libra-4x" || { say "MERGE FAILED"; exit 1; }
$P -m nano.data prepare --corpus-dir /run/media/pi/Data2/datasets-tts/corpus-libra-4x --out-dir data >>"$LOGF" 2>&1 \
  && say "prepared 4x data" || { say "PREPARE FAILED"; exit 1; }
$P scripts/p6_ruler_fix.py >>"$LOGF" 2>&1 && say "ruler protected" || { say "RULER FIX FAILED"; exit 1; }

N=$($P -c "import json; print(len(json.load(open('data/split.json'))['train']))")
E3=$(( (250000 * 24 + N - 1) / N ))    # 3M retrain: same 250k-step budget
E10=$(( (400000 * 24 + N - 1) / N ))   # 10M: ~400k steps
say "train utts=$N -> epochs 3M=$E3, 10M=$E10"

rsync -a data/frames.pt data/vocab.json data/split.json data/mean_codes.npy data/refs.tsv $Z:$ZR/data/ >>"$LOGF" 2>&1 \
  && say "artifacts rsynced to z270" || { say "RSYNC FAILED"; exit 1; }
ssh $Z "cd $ZR && GPU=0 VARIANT=nano10M NAME=big88 EPOCHS=$E10 setsid nohup scripts/train_z270.sh >/tmp/train_10m.log 2>&1 </dev/null & sleep 8; pgrep -fc '[t]rain_z270.sh'" >>"$LOGF" 2>&1 && say "launched nano10M on GPU0"
ssh $Z "cd $ZR && GPU=1 VARIANT=nano3M NAME=big88 EPOCHS=$E3 setsid nohup scripts/train_z270.sh >/tmp/train_3m88.log 2>&1 </dev/null & sleep 8; pgrep -fc '[t]rain_z270.sh'" >>"$LOGF" 2>&1 && say "launched nano3M retrain on GPU1"

ok1=0; ok2=0
wait_mark train_10m.log  nano10M/big88  && collect_eval nano10M_g4_big88 big88_nano10M && ok1=1
wait_mark train_3m88.log nano3M/big88   && collect_eval nano3M_g4_big88 big88_nano3M && ok2=1
say "FLEET DONE 10M=$ok1 3M=$ok2"
