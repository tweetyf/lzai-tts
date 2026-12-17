#!/usr/bin/env python
"""Consolidate teacher roots into ONE physical corpus root (2026-12-14, append 2026-12-17).

Default (no args): the original one-shot merge. corpus-libra-{ljs,gut,gut2} become
corpus-libra-all: one corpus.jsonl in the STANDARD prepare() layout (relative
corpus/<rid>.npz, wav/<rid>.wav), files MOVED (same filesystem -> renames), exact
text dedupe enforced (harvest already deduped; this is the guard). Ids keep the
merge prefixes (lt/gt/bt*) because the 200-utt ruler is keyed by those ids.

Append mode (--append ROOT PREFIX, repeatable): fold NEWER roots (gut3 -> "q",
zh1 -> "z") INTO an existing corpus-libra-all. Existing rows are untouched;
new files are moved under the new prefix, exact-text dedupe guards against the
whole existing corpus, and the merged corpus.jsonl is rewritten atomically from
old rows + accepted new rows (so reruns are resumable and gut3's ghost-worker
duplicate ids collapse).

  ~/torch_env/bin/python scripts/merge_corpus_all.py
  ~/torch_env/bin/python scripts/merge_corpus_all.py --append \
      /run/media/pi/Data2/datasets-tts/corpus-libra-gut3 q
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


def _norm(r: dict, rid: str) -> dict:
    r["id"], r["npz"], r["wav"] = rid, f"corpus/{rid}.npz", f"wav/{rid}.wav"
    r.pop("_id", None)
    return r


def _move_pass(root: Path, pfx: str, seen_id: set, seen_text: set, OUT: Path) -> list:
    """Move accepted rows' files under OUT; return their normalized records (in order)."""
    accepted, n_dedup = [], 0
    for line in open(root / "corpus.jsonl"):
        r = json.loads(line)
        rid = f"{pfx}{r['id']}"
        if rid in seen_id or r["text"].lower() in seen_text:
            n_dedup += 1
            continue
        seen_id.add(rid)
        seen_text.add(r["text"].lower())
        for key in ("npz", "wav"):
            rel = Path(r[key])
            src = root / rel
            dst = OUT / rel.parent / f"{rid}{rel.suffix}"
            if not dst.exists() and src.exists():
                os.rename(src, dst)
        if not (OUT / "corpus" / f"{rid}.npz").exists():
            raise SystemExit(f"missing npz for {rid} — source layout changed or move incomplete?")
        accepted.append(_norm(r, rid))
        if len(accepted) % 10000 == 0:
            print(f"{root.name}: {len(accepted)} moved", flush=True)
    print(f"{root.name}: {len(accepted)} records done, {n_dedup} dedup drops", flush=True)
    return accepted


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--append", nargs=2, action="append", metavar=("ROOT", "PREFIX"),
                    help="fold ROOT into existing corpus-libra-all prefixing ids with PREFIX")
    args = ap.parse_args()

    (OUT / "corpus").mkdir(parents=True, exist_ok=True)
    (OUT / "wav").mkdir(parents=True, exist_ok=True)

    if not args.append:                                   # original one-shot merge
        if (OUT / "corpus.jsonl").exists():
            raise SystemExit(f"{OUT/'corpus.jsonl'} exists — merge already done (or use --append)")
        seen_id, seen_text, n = set(), set(), 0
        for pfx, root in SOURCES:
            acc = _move_pass(root, pfx, seen_id, seen_text, OUT)
            n += len(acc)
        with open(OUT / "corpus.jsonl.tmp", "w") as f:
            for pfx, root in SOURCES:                     # rewrite pass (cheap, jsonl only)
                for line in open(root / "corpus.jsonl"):
                    r = json.loads(line)
                    rid = f"{pfx}{r['id']}"
                    if rid not in seen_id:
                        continue
                    f.write(json.dumps(_norm(r, rid), ensure_ascii=False) + "\n")
                    seen_id.remove(rid)
        os.rename(OUT / "corpus.jsonl.tmp", OUT / "corpus.jsonl")
        print(f"corpus-libra-all: {n} records -> {OUT/'corpus.jsonl'}")
        return

    # ---- append mode: keep every existing row, fold new roots behind it ----
    if not (OUT / "corpus.jsonl").exists():
        raise SystemExit(f"{OUT/'corpus.jsonl'} missing — run the base merge first")
    old_rows = [json.loads(l) for l in open(OUT / "corpus.jsonl")]
    seen_id = {r["id"] for r in old_rows}
    seen_text = {r["text"].lower() for r in old_rows}
    if len(seen_id) != len(old_rows):
        raise SystemExit("existing corpus.jsonl has duplicate ids — fix before appending")
    new_rows = []
    for root_s, pfx in args.append:
        root = Path(root_s)
        new_rows += _move_pass(root, pfx, seen_id, seen_text, OUT)
    tmp = OUT / "corpus.jsonl.tmp"
    with open(tmp, "w") as f:
        for r in old_rows + new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.rename(tmp, OUT / "corpus.jsonl")
    print(f"appended: {len(new_rows)} new rows onto {len(old_rows)} -> {OUT/'corpus.jsonl'}")


if __name__ == "__main__":
    main()
