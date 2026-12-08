#!/usr/bin/env bash
# Exposure-bias probe: are P4's 35.6% WER caused by sampler luck or by model ceiling?
# Samples extra candidates (temp 0.6, seeds 1..3) for the same 50 eval texts, ASRs each,
# then reports the ORACLE best-of-k WER (min over candidates per utt, words-weighted).
# Candidate set 0 = the committed eval samples/big_nano1M (temp 0.2, seed 0).
#   detached: setsid nohup zsh -c 'bash scripts/bestof_probe.sh' > /tmp/opencode/bestof.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/torch_env/bin/python
BASE=samples/bestof
for S in 1 2 3; do
  echo "=== sample seed=$S $(date +%d-%H:%M) ==="
  $PY -m nano.sample --ckpt models/runs/nano1M_g4_big/best.pt \
      --texts-file data/eval_texts.txt --out-dir "$BASE/s$S" \
      --temperature 0.6 --seed "$S" 2>&1 | grep -viE "sox|flash-attn|warning:|http|proceed|double-check|path var"
  $PY -m nano.eval_wer --gen-dir "$BASE/s$S" --refs data/refs.tsv \
      --out "$BASE/s$S/wer.json" 2>&1 | grep -v "language parameter"
done
echo "=== oracle merge $(date +%d-%H:%M) ==="
$PY - <<'EOF'
import json
sets = [json.load(open("samples/big_nano1M/wer.json"))] + \
       [json.load(open(f"samples/bestof/s{s}/wer.json")) for s in (1, 2, 3)]
w = {r["id"]: r["ref_words"] for r in sets[0]["rows"]}
tot = sum(w.values())
print("per-set overall WER (temp 0.2 seed 0 | temp 0.6 seeds 1-3):")
for i, s in enumerate(sets):
    print(f"  set{i}: {s['wer']*100:.2f}%")
best = {r["id"]: r["wer"] for r in sets[0]["rows"]}
curve = []
for s in sets:
    for r in s["rows"]:
        best[r["id"]] = min(best[r["id"]], r["wer"])
    errs = sum(best[i] * w[i] for i in best)
    curve.append(errs / tot)
    print(f"  oracle best-of-{len(curve)+0}: {errs/tot*100:.2f}%")
json.dump({"per_set_wer": [s["wer"] for s in sets],
           "oracle_bestof_curve": curve},
          open("samples/bestof/probe.json", "w"), indent=1)
EOF
echo BESTOF_DONE
