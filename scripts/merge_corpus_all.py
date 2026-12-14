#!/usr/bin/env python
"""Consolidate the three teacher roots into ONE physical corpus root (2026-12-14).

corpus-libra-{ljs,gut,gut2} + corpus-libra-8x (a pure pointer jsonl) become
corpus-libra-all: one corpus.jsonl in the STANDARD prepare() layout (relative
corpus/<rid>.npz, wav/<rid>.wav), files MOVED (same filesystem -> renames), exact
text dedupe enforced (harvest already deduped; this is the guard). Ids keep the
merge prefixes (lt/gt/bt*) because the 200-utt ruler is keyed by those ids.

Resumable: existing moved files are skipped. Run once, verify, then delete the
old roots (this script does NOT delete anything).

  ~/torch_env/bin/python scripts/merge_corpus_all.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

SHARE = Path("/run/media/pi/Data2/datasets-tts")
SOURCES = [("l", SHARE / "corpus-libra-ljs"),
           ("g", SHARE / "corpus-libra-gut"),
           ("b", SHARE / "corpus-libra-gut2")]
OUT = SHARE / "corpus-libra-all"


def main() -> None:
    (OUT / "corpus").mkdir(parents=True, exist_ok=True)
    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    if (OUT / "corpus.jsonl").exists():
        raise SystemExit(f"{OUT/'corpus.jsonl'} exists — merge already done (delete it to redo)")
    seen_id, seen_text, n, n_dedup = set(), set(), 0, 0
    for pfx, root in SOURCES:
        count = 0
        for line in open(root / "corpus.jsonl"):
            r = json.loads(line)
            rid = f"{pfx}{r['id']}"
            if rid in seen_id or r["text"].lower() in seen_text:
                n_dedup += 1
                continue
            seen_id.add(rid)
            seen_text.add(r["text"].lower())
            for key in ("npz", "wav"):                           # t#####.<ext> -> <rid>.<ext>
                rel = Path(r[key])                               # "corpus/t00000.npz" etc
                src = root / rel
                dst = OUT / rel.parent / f"{rid}{rel.suffix}"
                if not dst.exists() and src.exists():
                    os.rename(src, dst)
            if not (OUT / "corpus" / f"{rid}.npz").exists():
                raise SystemExit(f"missing npz for {rid} — source layout changed?")
            r["id"], r["npz"], r["wav"] = rid, f"corpus/{rid}.npz", f"wav/{rid}.wav"
            r.pop("_id", None)
            n += 1
            count += 1
            if count % 10000 == 0:
                print(f"{root.name}: {count} moved", flush=True)
        print(f"{root.name}: {count} records done", flush=True)
    tmp = OUT / "corpus.jsonl.tmp"
    with open(tmp, "w") as f:
        for pfx, root in SOURCES:                                # rewrite pass (cheap, jsonl only)
            for line in open(root / "corpus.jsonl"):
                r = json.loads(line)
                rid = f"{pfx}{r['id']}"
                if rid not in seen_id:
                    continue
                r["id"], r["npz"], r["wav"] = rid, f"corpus/{rid}.npz", f"wav/{rid}.wav"
                r.pop("_id", None)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                seen_id.remove(rid)
    os.rename(tmp, OUT / "corpus.jsonl")
    print(f"corpus-libra-all: {n} records, {n_dedup} dedup drops -> {OUT/'corpus.jsonl'}")


if __name__ == "__main__":
    main()
