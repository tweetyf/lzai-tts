#!/usr/bin/env python
"""Expand the WER ruler from 50 to 200 utts (2026-12-14).

Motivation: the 50-utt ruler carries +-2.5 pp noise (measured via the same-config
4x rerun: equal val CE, WER 15.03 vs 12.49). 200 utts cuts that to ~+-1 pp.

The new 150 are drawn seeded (reproducible) in proportion to each source's share
of the merged corpus; none collide with the existing 50 texts. The original 50
stay first in the file, and per-utt wer.json rows mean one eval scores BOTH the
200-ruler and the old-50 subset (continuity with pre-Dec-14 numbers).
Caveat logged: old runs trained on the 4x/8x train split, so the 150 new ruler
utts were IN THEIR TRAIN — old-run comparisons use the 50-subset only.

Every later prepare() must evict all 200 from train: scripts/p6_ruler_fix.py
already reads data/eval_texts.txt, so it does this automatically.

Sampling rules (19 utts were re-drawn on 2026-12-14 when the first draw hit them):
a utt must (a) not text-collide with the existing 50, (b) be <=172 characters —
the text window sample.py enforces, so a longer id can never be scored.
Corpus-wide exact-text dedup
(merge_corpus_all.py) plus prepare()'s id eviction then keep the ruler leak-free
against train — verified 0/200 leaks into dataall train.

  ~/torch_env/bin/python scripts/ruler_expand.py
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = Path("/run/media/pi/Data2/datasets-tts/corpus-libra-all/corpus.jsonl")
ET = ROOT / "data" / "eval_texts.txt"
N_NEW = 150
SEED = 20261214

cur = [l.rstrip("\n").split("\t") for l in open(ET) if l.strip()]
if len(cur) != 50:
    raise SystemExit(f"expected the 50-utt ruler, found {len(cur)} — already expanded?")
cur_ids = {cid for cid, _ in cur}
cur_texts = {t.lower() for _, t in cur}

by_src = defaultdict(list)
n_total = 0
for line in open(CORPUS):
    r = json.loads(line)
    if r["id"] in cur_ids or r["text"].lower() in cur_texts:
        continue
    if len(r["text"].lower().replace("\u2019", "'")) > 172:  # text window; longer utts never score
        continue
    by_src[r["id"][:2]].append(r)
    n_total += 1

rng = random.Random(SEED)
picked = []
budget = N_NEW
srcs = sorted(by_src, key=lambda s: -len(by_src[s]))
alloc = {}
for i, s in enumerate(srcs):
    if i == len(srcs) - 1:
        alloc[s] = budget
    else:
        alloc[s] = round(N_NEW * len(by_src[s]) / n_total)
        budget -= alloc[s]
for s in srcs:
    pool = by_src[s]
    alloc[s] = min(alloc[s], len(pool))
    picked += rng.sample(pool, alloc[s])
picked.sort(key=lambda r: r["id"])
assert len(picked) == N_NEW, f"sampled {len(picked)} != {N_NEW}"
assert not ({r["id"] for r in picked} & cur_ids)

with open(ET, "w") as f:
    for cid, t in cur:
        f.write(f"{cid}\t{t}\n")
    for r in picked:
        f.write(f"{r['id']}\t{r['text']}\n")
per = defaultdict(int)
for r in picked:
    per[r["id"][:2]] += 1
print(f"ruler: 50 + {N_NEW} = 200 utts (seed {SEED}); new by source: {dict(per)}")
