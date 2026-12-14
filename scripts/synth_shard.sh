#!/usr/bin/env bash
# One teacher-synthesis worker, pinned to one GPU. Restart-safe by design:
# make_teacher_corpus.py resumes from corpus.jsonl, and worker membership is a
# pure function of the (frozen) texts file, so this loop can die and rejoin.
# If the sshfs share drops, the loop remounts and continues.
#
# Uniform split:   SHARD=0 NSHARD=2 GPU=0 scripts/synth_shard.sh
# Speed-weighted:  WEIGHTS=23,14,6 WORKER=0 GPU=0 scripts/synth_shard.sh
# (WEIGHTS = utts/min per worker; each worker then owns a proportional residue
#  bucket of the GLOBAL text index, so all workers finish at the same time.)
# NOTE (x811 970M worker, 2026-12-14): SHARE must be the *actual mountpoint*
# (/run/media/pi/Data2), not a dir under it — mountpoint -q would otherwise spin
# the remount loop forever. OUT may live below SHARE. Progress goes to $LOG
# (/tmp/synth_worker_<TAG>.log), independent of wherever nohup's stdout points.
set -u
: "${GPU:?}"
SHARD=${SHARD:-0}; NSHARD=${NSHARD:-1}
REPO=${REPO:-$HOME/projects/lzai-tts}
PY=${PY:-$HOME/venv_m6000/bin/python}
TEXTS=${TEXTS:-$REPO/data/texts_gutenberg.txt}
OUT=${OUT:-$HOME/datasets-tts/corpus-libra-gut}
SHARE=${SHARE:-$HOME/datasets-tts}
REMOTE=${REMOTE:-pi@192.168.10.184:/run/media/pi/Data2/datasets-tts}
TAG=${WORKER:-$SHARD}
LOG=${LOG:-/tmp/synth_worker_$TAG.log}
if [ -n "${WEIGHTS:-}" ]; then SPLIT=(--weights "$WEIGHTS" --worker "$WORKER");
else SPLIT=(--shard-k "$SHARD" --shard-n "$NSHARD"); fi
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
      "${SPLIT[@]}" --no-compile >>"$LOG" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] && { echo "worker $TAG COMPLETE" >>"$LOG"; break; }
  echo "$(date '+%H:%M:%S') worker $TAG rc=$rc — restarting in 15s" >>"$LOG"
  sleep 15
done
