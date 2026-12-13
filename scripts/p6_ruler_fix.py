#!/usr/bin/env python
"""P6 ruler protection: keep the fixed 50-utt eval set comparable on corpus-4x.

Two problems after `nano.data prepare` on the merged root:
1. ids shifted — the old ljs ids in data/eval_texts.txt (t#####) are now
   l_t##### (merge prefixes sources). Rewrite by matching the TEXT against the
   fresh refs.tsv.
2. the fresh 5 % random val split can place ruler utts into TRAIN -> WER ruler
   would leak. Move every ruler id out of train (into val) in split.json.

Idempotent: if ids are already prefixed, step 1 is skipped; step 2 is a no-op
the second time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data"   # artifacts dir (data8x for 8x era)
et_path = root / "data" / "eval_texts.txt"                         # ruler file is shared, not per-era

et = [l.rstrip("\n").split("\t") for l in open(et_path) if l.strip()]
if all(not cid.startswith(("lt", "gt")) for cid, _ in et):
    text2id = {}
    for line in open(data / "refs.tsv"):
        cid, _, txt = line.rstrip("\n").partition("\t")  # rstrip FIRST: refs.tsv lines end in \n
        text2id.setdefault(txt, cid)
    new = []
    for cid, text in et:
        nc = text2id.get(text)
        if nc is None:
            raise SystemExit(f"ruler text vanished from 4x corpus: {text[:60]!r}")
        new.append((nc, text))
    with open(et_path, "w") as f:
        for nc, t in new:
            f.write(f"{nc}\t{t}\n")
    print(f"eval ids rewritten: {new[0][0]} .. {new[-1][0]}")
else:
    print("eval ids already 4x-prefixed — skip rewrite")

ruler = {l.split("\t")[0] for l in open(et_path) if l.strip()}
assert ruler, "empty ruler set"
sp_path = data / "split.json"
sp = json.load(open(sp_path))
train = [i for i in sp["train"] if i not in ruler]
moved = len(sp["train"]) - len(train)
sp["train"] = train
sp["val"] = sorted(set(sp["val"]) | ruler)
sp_path.write_text(json.dumps(sp, indent=0))
print(f"ruler: {len(ruler)} utts, {moved} moved out of train; train={len(train)} "
      f"val={len(sp['val'])}")
