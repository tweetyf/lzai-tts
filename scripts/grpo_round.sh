#!/usr/bin/env bash
# One GRPO round: pool (sample G + whisper reward) -> policy update -> eval.
# Run AFTER a supervised run finishes and only if its WER is decent (docs/GRPO_NOTES.md
# gate: ~<=28%): RL polishes a working base, it does not fix a broken one.
#   scripts/grpo_round.sh <ckpt> [name] [n_texts] [G]
#   detached: setsid nohup zsh -c 'bash scripts/grpo_round.sh <ckpt> nano3M 600 4' \
#       > /tmp/opencode/grpo.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT=${1:?usage: grpo_round.sh <ckpt> [name] [n_texts] [G]}
NAME=${2:-$(basename "$(dirname "$CKPT")")}
NT=${3:-200}
G=${4:-4}
PY=~/torch_env/bin/python
POOL="pools/$NAME"
echo "=== POOL $NAME $(date +%d-%H:%M) (texts=$NT G=$G; GPU sample + CPU whisper, hours) ==="
$PY -m nano.grpo pool --ckpt "$CKPT" --pool-dir "$POOL" --n "$G" --n-texts "$NT"
echo "=== TRAIN $NAME $(date +%d-%H:%M) ==="
$PY -m nano.grpo train --pool-dir "$POOL" --name "$NAME" --ckpt "$CKPT"
NEW="models/runs/${NAME}_grpo/best.pt"
echo "=== EVAL $NAME $(date +%d-%H:%M) ==="
bash scripts/eval_run.sh "$NEW" "${NAME}_grpo"
echo GRPO_ROUND_DONE
