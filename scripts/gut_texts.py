#!/usr/bin/env python
"""Harvest ~35k clean English sentences from Project Gutenberg for corpus-4x.

LJSpeech is itself a read of public-domain classics, so Gutenberg keeps the
register/distribution consistent (and its books are disjoint from LJSpeech's).
Plain-text fetches are tiny (~1 MB/book) and retry per book for flaky Wi-Fi.

  ~/torch_env/bin/python scripts/gut_texts.py --target 35000 -o data/texts_gutenberg.txt

Same filter family as the LJSpeech harvest: 10..200 chars, printable-ASCII
charset, dedupe exact, dedupe vs data/texts_ljspeech.txt + refs.tsv.
Output: one sentence per line (make_teacher_corpus.py derives ids itself).
"""

from __future__ import annotations

import argparse
import random
import re
import time
import urllib.request
from pathlib import Path

# stable public-domain classics (gutenberg ebook ids), LJSpeech-era fiction/essays
BOOK_IDS = [
    1342, 2701, 84, 345, 120, 11, 55, 1260, 768, 98,      # P&P, Moby Dick, Frankenstein,
    76, 74, 1400, 194, 820, 1430, 161, 747, 2542,         # Dracula, Treasure, Alice, Oz...
    28054, 2814, 5200, 4363, 883, 1232, 36, 1080, 1727, 2148,
    3207, 1250, 158, 25344, 6130, 236, 514, 1680, 4300, 3300,
    6957, 25525, 12247, 1497, 3659, 411, 730, 30254, 60, 23700,
]
URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"

OK_CHARS = re.compile(r"^[A-Za-z0-9 ,.;:'\"()\!?—\-]+$")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(A-Z0-9])")


def fetch_book(pid: int, retries: int = 4) -> str:
    for a in range(retries):
        try:
            with urllib.request.urlopen(URL.format(id=pid), timeout=60) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            print(f"  book {pid} try {a+1} failed: {e!r}", flush=True)
            time.sleep(5 * (a + 1))
    return ""


def sentences(raw: str) -> list[str]:
    a, b = raw.find("*** START OF"), raw.find("*** END OF")
    body = raw[a:b] if a > 0 and b > a else raw
    body = re.sub(r"[ _\-]{4,}", " ", body)                       # page headers/tears
    body = re.sub(r"\s+", " ", body)
    out = []
    for s in SENT_SPLIT.split(body):
        s = s.strip(" \t\"'“”‘’()")
        s = s.replace("’", "'").replace("“", '"').replace("”", '"')
        if not (10 <= len(s) <= 200) or not OK_CHARS.match(s):
            continue
        if not re.search(r"[A-Za-z]{3}", s):                       # not a fragment
            continue
        if s.count("'") % 2:                                       # clipped quotes
            continue
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=35000)
    ap.add_argument("--per-book-cap", type=int, default=12000)
    ap.add_argument("--o", default="data/texts_gutenberg.txt")
    args = ap.parse_args()

    seen = set()
    files = sorted(str(p) for p in Path("data").glob("texts_*.txt")) + ["data/refs.tsv"]
    for f in files:                             # never resynthesize anything already harvested
        p = Path(f)
        if p.exists():
            for l in p.read_text().splitlines():
                seen.add(l.split("\t", 1)[-1].strip().lower())

    books: list[list[str]] = []
    for pid in BOOK_IDS:
        raw = fetch_book(pid)
        if not raw:
            continue
        sents = [s for s in sentences(raw) if s.lower() not in seen]
        seen.update(s.lower() for s in sents)
        if len(sents) < 500:
            continue
        books.append(sents[: args.per_book_cap])
        print(f"book {pid}: {len(books[-1])} kept (total {sum(map(len, books))})", flush=True)
        if sum(map(len, books)) >= args.target * 1.2:
            break

    random.Random(7).shuffle(books)
    out, i = [], 0
    while len(out) < args.target and any(i < len(b) for b in books):   # round-robin
        for b in books:
            if i < len(b) and len(out) < args.target:
                out.append(b[i])
        i += 1
    Path(args.o).parent.mkdir(parents=True, exist_ok=True)
    Path(args.o).write_text("\n".join(out) + "\n")
    print(f"wrote {args.o}: {len(out)} sentences from {len(books)} books")


if __name__ == "__main__":
    main()
