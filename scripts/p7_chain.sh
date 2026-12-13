#!/usr/bin/env bash
# P7 fleet chain (x811): corpus-8x synthesis -> merge -> prepare(data8x) -> ruler-fix ->
# rsync artifacts to z270 -> WARM-START nano10M from the 84k-optimal best.pt on 8x data
# (z270 GPU0, the 2080 Ti) -> rsync ckpt back -> fixed-50 WER eval.
# Arm any time before synthesis finishes; every stage waits in place. Log: p7_fleet.log.
set -uo pipefail
cd "$(dirname "$0")/.."
Z=pi@z270; ZR=/home/pi/projects/lzai-tts
SHARE=/run/media/pi/Data2/datasets-tts
LOGF=/tmp/opencode/p7_fleet.log
PY=~/torch_env/bin/python
TARGET_STEPS=150000   # data doubled: hold the step budget, let CE-best pick the optimum
say() { echo "$(date '+%d %H:%M') $*" >>"$LOGF"; }

say "chain armed"
while true; do   # 1. all three synthesis workers must print COMPLETE
  x=$(grep -c COMPLETE /tmp/synth_worker_2.log 2>/dev/null || true)
  z=$(timeout 20 ssh $Z "grep -l COMPLETE /tmp/synth_worker_0.log /tmp/synth_worker_1.log 2>/dev/null | wc -l" 2>/dev/null || echo 0)
  [ "${x:-0}" -ge 1 ] && [ "${z:-0}" -ge 2 ] && { say "synthesis COMPLETE (all 3 workers)"; break; }
  sleep 300
done

n=$(wc -l < "$SHARE/corpus-libra-gut2/corpus.jsonl")
say "gut2 corpus: $n records; merging"
[ "$n" -ge 28000 ] || say "WARNING: fewer records than expected (<28k) — a worker may have died"

# 2. merge (l+g+b -> corpus-libra-8x) + prepare into data8x + ruler protection
$PY scripts/merge_corpus_4x.py >>"$LOGF" 2>&1 || { say "MERGE FAILED"; exit 1; }
say "merged; preparing data8x"
$PY -m nano.data prepare --corpus-dir "$SHARE/corpus-libra-8x" --out-dir data8x >>"$LOGF" 2>&1 \
  || { say "PREPARE FAILED"; exit 1; }
say "prepared; ruler fix"
$PY scripts/p6_ruler_fix.py data8x >>"$LOGF" 2>&1 || { say "RULER FIX FAILED"; exit 1; }

# 3. artifacts to z270
E=$(python3 -c "import json,math;print(math.ceil($TARGET_STEPS*24/len(json.load(open('data8x/split.json'))['train'])))")
say "epochs=$E for ~$TARGET_STEPS steps; rsyncing data8x to z270"
ssh $Z "mkdir -p $ZR/data8x"
rsync -a data8x/frames.pt data8x/mean_codes.npy data8x/vocab.json data8x/split.json data8x/refs.tsv \
      $Z:$ZR/data8x/ >>"$LOGF" 2>&1 || { say "RSYNC data8x FAILED"; exit 1; }

# 4. warm-start training on the 2080 Ti
ssh $Z "cd $ZR && GPU=0 VARIANT=nano10M NAME=big160w EPOCHS=$E CORPUS=data8x \
  INIT=models/runs/nano10M_g4_big88/best.pt \
  setsid nohup bash scripts/train_z270.sh >/tmp/train_10mw.log 2>&1 < /dev/null & sleep 3; echo launched" \
  >>"$LOGF" 2>&1
say "train launched (nano10M_g4_big160w, init-from 84k best)"

# 5. wait, collect, eval on x811 (same ruler/refs as all big88 numbers)
while true; do
  s=$(timeout 20 ssh $Z "grep -m1 -E '=== END|TRAIN FAILED' /tmp/train_10mw.log" 2>/dev/null || true)
  [ -n "$s" ] && { echo "$s" >>"$LOGF"; [[ "$s" == *FAILED* ]] && { say "TRAIN FAILED"; exit 1; }; break; }
  sleep 300
done
rsync -a $Z:$ZR/models/runs/nano10M_g4_big160w/ models/runs/nano10M_g4_big160w/ >>"$LOGF" 2>&1 \
  || { say "RSYNC ckpt FAILED"; exit 1; }
say "ckpt back; evaluating"
bash scripts/eval_run.sh models/runs/nano10M_g4_big160w/best.pt big88w_nano10M >>"$LOGF" 2>&1 \
  && say "big88w_nano10M WER: $(python3 -c "import json;print(f\"{json.load(open('samples/big88w_nano10M/wer.json'))['wer']:.2%}\")" 2>/dev/null)" \
  || say "EVAL FAILED"
say "P7 CHAIN DONE"
