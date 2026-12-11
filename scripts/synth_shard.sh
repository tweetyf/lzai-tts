#!/usr/bin/env bash
# One teacher-synthesis shard, pinned to one GPU. Restart-safe by design:
# make_teacher_corpus.py resumes from corpus.jsonl, and shard membership is a
# pure function of the (frozen) texts file, so this loop can die and rejoin.
# If the sshfs share drops, the loop remounts and continues.
#
#   SHARD=0 NSHARD=2 GPU=0 nohup scripts/synth_shard.sh >> /tmp/synth_shard_0.log 2>&1 &
set -u
: "${SHARD:?}"; : "${NSHARD:?}"; : "${GPU:?}"
REPO=${REPO:-$HOME/projects/lzai-tts}
PY=${PY:-$HOME/venv_m6000/bin/python}
TEXTS=${TEXTS:-$REPO/data/texts_gutenberg.txt}
OUT=${OUT:-$HOME/datasets-tts/corpus-libra-gut}
SHARE=${SHARE:-$HOME/datasets-tts}
REMOTE=${REMOTE:-pi@192.168.10.184:/run/media/pi/Data2/datasets-tts}
LOG=/tmp/synth_shard_$SHARD.log
cd "$REPO"
export HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=$GPU
while true; do
  mountpoint -q "$SHARE" || \
    $HOME/bin/sshfs -o reconnect,ServerAliveInterval=15,ServerAliveCountMax=3 \
      "$REMOTE" "$SHARE" >>"$LOG" 2>&1 || true
  if ! mountpoint -q "$SHARE"; then   # never write into an unmounted mountpoint
    echo "$(date '+%H:%M:%S') share not mounted — retrying in 15s" >>"$LOG"; sleep 15; continue
  fi
  "$PY" scripts/make_teacher_corpus.py --texts "$TEXTS" --out-dir "$OUT" \
      --shard-k "$SHARD" --shard-n "$NSHARD" --no-compile >>"$LOG" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] && { echo "shard $SHARD COMPLETE" >>"$LOG"; break; }
  echo "$(date '+%H:%M:%S') shard $SHARD rc=$rc — restarting in 15s" >>"$LOG"
  sleep 15
done
