#!/usr/bin/env bash
# P8 chain (x811, 2026-12-14): the consolidated single corpus (corpus-libra-all:
# ljs+gutenberg x2, 78,011 utts, exact-deduped) -> prepare dataall -> 200-utt ruler
# protection -> rsync z270 (pull + staleness gate first) -> nano10M FROM SCRATCH on
# the 130 h corpus -> collect -> eval on the 200-utt ruler + old-50 subset.
# Preparation already done manually (merge_corpus_all.py, ruler_expand.py).
# Log: p8_fleet.log.
set -uo pipefail
cd "$(dirname "$0")/.."
Z=pi@z270; ZR=/home/pi/projects/lzai-tts
SHARE=/run/media/pi/Data2/datasets-tts
LOGF=/tmp/opencode/p8_fleet.log
PY=~/torch_env/bin/python
TARGET_STEPS=150000   # ~52 epochs, the empirical optimum of this recipe per epoch
say() { echo "$(date '+%d %H:%M') $*" >>"$LOGF"; }
say "chain armed"

# 1. artifacts + ruler protection
$PY -m nano.data prepare --corpus-dir "$SHARE/corpus-libra-all" --out-dir dataall >>"$LOGF" 2>&1 \
  || { say "PREPARE FAILED"; exit 1; }
$PY scripts/p6_ruler_fix.py dataall >>"$LOGF" 2>&1 || { say "RULER FIX FAILED"; exit 1; }
n_rule=$(python3 -c "import json;sp=json.load(open('dataall/split.json'));print(len(sp['val']))")
say "prepared; val=$n_rule (ruler included), rsyncing dataall"

# 2. z270: pull + gates, then ship artifacts
ssh $Z "cd $ZR && git pull -q --ff-only origin main && grep -q -- '--corpus-dir' $ZR/scripts/train_z270.sh" \
  >>"$LOGF" 2>&1 || { say "Z270 SETUP FAILED (stale?)"; exit 1; }
ssh $Z "mkdir -p $ZR/dataall"
rsync -a dataall/frames.pt dataall/mean_codes.npy dataall/vocab.json dataall/split.json dataall/refs.tsv \
      $Z:$ZR/dataall/ >>"$LOGF" 2>&1 || { say "RSYNC dataall FAILED"; exit 1; }

# 3. from-scratch training on the 2080 Ti (no INIT — scratch on the big corpus)
E=$(python3 -c "import json,math;print(math.ceil($TARGET_STEPS*24/len(json.load(open('dataall/split.json'))['train'])))")
ssh $Z "cd $ZR && GPU=0 VARIANT=nano10M NAME=all EPOCHS=$E CORPUS=dataall \
  setsid nohup bash scripts/train_z270.sh >/tmp/train_10mall.log 2>&1 < /dev/null & sleep 5; echo launched" \
  >>"$LOGF" 2>&1
sleep 240
h=$(timeout 20 ssh $Z "grep -m1 'steps=' /tmp/train_10mall.log" 2>/dev/null || true)
echo "$h" >>"$LOGF"
nt=$(echo "$h" | sed -n 's/.*train=\([0-9]*\).*/\1/p')
[ "${nt:-0}" -ge 60000 ] || { say "LAUNCH SANITY FAILED (train=${nt:-?}) — CHECK"; exit 1; }
say "sanity OK: scratch nano10M on dataall (train=$nt, epochs=$E)"

# 4. wait, collect, eval (200-utt ruler; subset scorer keeps the old-50 comparable)
while true; do
  s=$(timeout 20 ssh $Z "grep -m1 -E '=== END|TRAIN FAILED' /tmp/train_10mall.log" 2>/dev/null || true)
  [ -n "$s" ] && { echo "$s" >>"$LOGF"; [[ "$s" == *FAILED* ]] && { say "TRAIN FAILED"; exit 1; }; break; }
  sleep 300
done
rsync -a $Z:$ZR/models/runs/nano10M_g4_all/ models/runs/nano10M_g4_all/ >>"$LOGF" 2>&1 \
  || { say "RSYNC ckpt FAILED"; exit 1; }
say "ckpt back; evaluating (200 utts, ~2.5 h on this fleet)"
REFS=dataall/refs.tsv bash scripts/eval_run.sh models/runs/nano10M_g4_all/best.pt all_nano10M >>"$LOGF" 2>&1 \
  && say "all_nano10M: $(python3 scripts/wer_subset.py samples/all_nano10M/wer.json | tail -c 120)" \
  || say "EVAL FAILED"
say "P8 CHAIN DONE"
