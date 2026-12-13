#!/usr/bin/env python
"""Merge corpus roots into one prepare()-able root (corpus-4x).

Each source keeps its own corpus.jsonl with local ids (t#####); we rewrite into
one merged jsonl with a unique prefix per source and ABSOLUTE npz/wav paths, so
nano.data.prepare(corpus_dir=merged) works unmodified (pathlib join keeps
absolute paths). No files are copied — the big npz/wav stay where they are.

  ~/torch_env/bin/python scripts/merge_corpus_4x.py
  # then: ~/torch_env/bin/python -m nano.data prepare \
  #         --corpus-dir /run/media/pi/Data2/datasets-tts/corpus-libra-4x
"""

from __future__ import annotations

import json
from pathlib import Path

SOURCES = [("l", "/run/media/pi/Data2/datasets-tts/corpus-libra-ljs"),   # 22 h LJSpeech texts
           ("g", "/run/media/pi/Data2/datasets-tts/corpus-libra-gut"),   # ~52 h Gutenberg round 1
           ("b", "/run/media/pi/Data2/datasets-tts/corpus-libra-gut2")]  # ~50 h Gutenberg round 2
OUT = Path("/run/media/pi/Data2/datasets-tts/corpus-libra-8x")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen, n = set(), 0
    with open(OUT / "corpus.jsonl", "w") as f:
        for pfx, root in SOURCES:
            root = Path(root)
            count = 0
            for line in open(root / "corpus.jsonl"):
                r = json.loads(line)
                rid = f"{pfx}{r['id']}"
                if rid in seen:
                    continue
                seen.add(rid)
                r["id"], count = rid, count + 1
                for k in ("npz", "wav"):
                    if k in r:
                        r[k] = str(root / r[k])          # absolute: prepare joins safely
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{root.name}: {count} records")
    n = sum(1 for _ in open(OUT / "corpus.jsonl"))
    print(f"merged {n} records -> {OUT/'corpus.jsonl'}")


if __name__ == "__main__":
    main()
