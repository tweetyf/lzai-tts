#!/usr/bin/env python
"""Word-weighted WER for a SUBSET of a wer.json (default: the legacy 50-utt ruler,
i.e. the first 50 ids of data/eval_texts.txt). Continuity scorer since the ruler
grew to 200 on 2026-12-14 — old runs are only comparable on this subset.

  python3 scripts/wer_subset.py samples/all_nano10M/wer.json [ruler_file] [n_first]
"""
import json
import sys

p = sys.argv[1]
et = sys.argv[2] if len(sys.argv) > 2 else "data/eval_texts.txt"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
ids = [l.split("\t")[0] for i, l in enumerate(open(et)) if l.strip() and i < n]
rows = {r["id"]: r for r in json.load(open(p))["rows"]}
have = [i for i in ids if i in rows]
wer = sum(rows[i]["wer"] * rows[i]["ref_words"] for i in have)
den = sum(rows[i]["ref_words"] for i in have)
full = json.load(open(p))["wer"]
print(f"{p}: full {full:.2%} ({len(rows)} utts) | first-{n} subset {wer / den:.2%} ({len(have)} utts)")
