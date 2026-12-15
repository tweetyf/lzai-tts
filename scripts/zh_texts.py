#!/usr/bin/env python3
"""Chinese text supply from the Chinese Wikipedia dump (queued 2026-12-15, zh campaign).

  python scripts/zh_texts.py --dump /path/zhwiki-latest-pages-articles.xml.bz2 \
      --out data/texts_zh_1.txt [--target 220000] [--seed N]

Pipeline: bz2-stream the XML; strip wiki markup; split on CJK sentence marks;
keep plain-Hanzi sentences; phonemize with nano.text (espeak cmn -> pinyin-IPA)
and enforce the SAME text-window cap prepare() uses (LTEXT-4 phonemes), so every
line that survives here survives prepare() later. Dedup against the en corpus and
each other. Register: encyclopedic modern prose -- deliberately close to the
teacher's read-aloud style.
"""
from __future__ import annotations

import argparse
import bz2
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nano import text as nano_text  # noqa: E402
from nano.data import LTEXT  # noqa: E402  (window cap must match prepare())

CJK = re.compile(r"[\u4e00-\u9fff]")
SENT_SPLIT = re.compile(r"[。！？；!?;]+")
MIN_HAN, MAX_HAN = 10, 40          # pre-filter in HANZI; the real cap is phonemes
PH_MAX = LTEXT - 4                 # prepare() skips len(ph) > this
PH_MIN = 8
BAD = set("{}[]<>#$%&*_|~\\^`+=《》「」『』（）()［］")


def strip_markup(t: str) -> str:
    t = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", " ", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    for _ in range(6):  # templates nest
        t2 = re.sub(r"\{\{[^{}]*\}\}", " ", t)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"\{\{[^{}]*\}\}", " ", t)
    t = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", t)   # [[target|display]]
    t = re.sub(r"\[\[([^\]|]*)\]\]", r"\1", t)            # [[target]] keeps target
    t = re.sub(r"\[[^\]]*\]", " ", t)                     # [url label]
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"'''*|====*[^\n]*====*|__AUC[^ ]*__", " ", t)
    t = re.sub(r"[!|#*];", " ", t)
    t = re.sub(r";\s", " ", t)
    return t


def keep_sentence(s: str) -> str | None:
    s = s.strip().strip("：: ,，、.。！？；\"'“”‘’")
    s = re.sub(r"\s+", "", s)            # zh prose carries no spaces; stray blanks = markup holes
    if not s:
        return None
    han = len(CJK.findall(s))
    if not (MIN_HAN <= han <= MAX_HAN):
        return None
    if han / max(len(s), 1) < 0.55:                       # prose must be mostly Hanzi
        return None
    if any(c in BAD for c in s):
        return None
    if re.search(r"[A-Za-z]{5,}", s):                     # long latin runs = table cruft
        return None
    ph = nano_text.phonemes(s)
    if not ph.startswith(">") or not (PH_MIN <= len(ph) <= PH_MAX):
        return None
    if not any(c.isdigit() for c in ph[1:]):              # espeak must carry tones
        return None
    return s


def iter_pages(path: Path):
    """Yield (title, text) from a pages-articles XML (bz2 or plain), line-streamed.
    Robust to one-line pages and multi-line <text> blocks."""
    if str(path).endswith(".bz2"):
        import bz2 as _b
        fh = _b.open(path, "rt", encoding="utf-8", errors="replace")
    else:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    title, buf, in_text = None, [], False
    with fh:
        for line in fh:
            opened = False
            if not in_text:
                m = re.search(r"<title>(.*?)</title>", line)
                if m and "<" not in m.group(1):
                    title = m.group(1)
                i = line.find("<text")
                if i < 0:
                    continue
                j = line.find(">", i)
                if j < 0:
                    continue
                in_text = True
                opened = True
                buf = [line[j + 1:]]
            if "</text>" in line:
                if opened:                # <text...>...</text> on one line
                    buf[0] = buf[0].split("</text>")[0]
                else:
                    buf.append(line.split("</text>")[0])
                yield title or "", "".join(buf)
                title, buf, in_text = None, [], False
            else:
                buf.append(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=220_000,
                    help="sentences to collect (300 h at ~4.9 s/utt)")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--skip-pages", type=int, default=0,
                    help="deterministic prefix skip for parallel workers")
    ap.add_argument("--corpus-jsonl", default=str(Path(
        "/run/media/pi/Data2/datasets-tts/corpus-libra-all/corpus.jsonl")))
    ap.add_argument("--no-corpus", action="store_true")
    args = ap.parse_args()

    seen: set[str] = set()
    if not args.no_corpus:
        import json
        cp = Path(args.corpus_jsonl)
        if cp.exists():
            for line in open(cp, encoding="utf-8"):
                try:
                    seen.add(json.loads(line)["text"].strip())
                except Exception:
                    continue
            print(f"corpus text keys: {len(seen):,}")
        else:
            print(f"WARN: no corpus at {cp}")

    rng = random.Random(args.seed)
    out: list[str] = []
    n_pages = n_sent = 0
    pages = iter_pages(Path(args.dump))
    for _ in range(args.skip_pages):
        next(pages, None)
    for title, txt in pages:
        n_pages += 1
        if n_pages % 10_000 == 0:
            print(f"  pages={n_pages:,} cand={n_sent:,} kept={len(out):,}", flush=True)
        if len(CJK.findall(txt[:400])) < 40 or len(txt) < 400:
            continue
        if any(k in title for k in ("讨论", "帮助", "分类:", "模板:", "Template", "Talk:",
                                    "Portal:", "Help:", "Category:", "模块", "Module",
                                    "维基", "Wiki")):
            continue
        for s in SENT_SPLIT.split(strip_markup(txt)):
            k = keep_sentence(s)
            if k is None:
                continue
            n_sent += 1
            if k in seen:
                continue
            seen.add(k)
            out.append(k)
        if len(out) >= args.target:
            break
    rng.shuffle(out)
    out = out[: args.target]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")

    lens = [len(CJK.findall(s)) for s in out]
    phl = [len(nano_text.phonemes(s)) for s in out[:2000]]
    print(f"pages={n_pages:,} candidates={n_sent:,} kept={len(out):,}")
    print(f"hanzi mean={sum(lens)/max(len(lens),1):.1f} "
          f"phoneme mean={sum(phl)/max(len(phl),1):.1f} (cap {PH_MAX})")
    print(f"est hours @4.9 s = {len(out)*4.9/3600:.1f}  -> {args.out}")
    h = Counter(l // 5 * 5 for l in lens)
    for b in sorted(h):
        print(f"  hanzi {b:>3}-{b+4:<3}: {'#'*min(h[b]//1000,70)} {h[b]:,}")


if __name__ == "__main__":
    main()
