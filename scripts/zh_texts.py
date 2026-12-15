#!/usr/bin/env python3
"""Chinese text supply from the Chinese Wikipedia dump (queued 2026-12-15, zh campaign).

  python scripts/zh_texts.py --dump /path/zhwiki-latest-pages-articles.xml.bz2 \
      --out data/texts_zh_1.txt [--target 220000] [--seed N]

Pipeline: bz2-stream the XML; strip wiki markup; split on CJK sentence marks;
keep plain-Hanzi sentences; REPRESENTATION = Hanzi-as-tokens (nano.text passes
them through; the teacher G2Ps Hanzi itself, the LM learns char->codes), so the
filters below guarantee the passed-through string equals what prepare() sees.
Dedup against the en corpus and each other. Register: encyclopedic modern prose.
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


_EDGE = "：: ,，、.。！？；\"'“”‘’"

_T2S = None
_T2S_ON = False


def to_simplified(s: str) -> str:
    global _T2S
    if _T2S is None:
        from opencc import OpenCC
        _T2S = OpenCC("t2s")
    return _T2S.convert(s)


def keep_sentence(s: str) -> str | None:
    s = s.strip().strip(_EDGE)
    if _T2S_ON:
        s = to_simplified(s)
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
    if re.search(r"[A-Za-z]", s):                         # Hanzi pass-through drops
        return None                                       # latin -> refs would drift
    ph = nano_text.phonemes(s)                            # ">"+Hanzi, 1 slot per char
    if not ph.startswith(">") or not (PH_MIN <= len(ph) <= PH_MAX):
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
                    help="sentences to collect (300 h at ~5.2 s/utt)")
    ap.add_argument("--max-chars", type=int, default=3000,
                    help="Hanzi vocab budget (coverage-ranked); +1 token per char")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--skip-pages", type=int, default=0,
                    help="deterministic prefix skip for parallel workers")
    ap.add_argument("--corpus-jsonl", default=str(Path(
        "/run/media/pi/Data2/datasets-tts/corpus-libra-all/corpus.jsonl")))
    ap.add_argument("--no-corpus", action="store_true")
    ap.add_argument("--dedup-file", action="append", default=[],
                    help="extra text files to dedupe against (eval rulers!)")
    ap.add_argument("--t2s", action="store_true",
                    help="OpenCC traditional->simplified: one script for train AND ruler")
    args = ap.parse_args()

    global _T2S_ON
    _T2S_ON = args.t2s

    seen: set[str] = set()
    for fp in args.dedup_file:
        for line in open(fp, encoding="utf-8"):
            if s := line.strip().strip(_EDGE):
                seen.add(s)
        print(f"dedup-file {fp}: seen={len(seen):,}")
    if not args.no_corpus:
        import json
        cp = Path(args.corpus_jsonl)
        if cp.exists():
            for line in open(cp, encoding="utf-8"):
                try:
                    seen.add(json.loads(line)["text"].strip().strip(_EDGE))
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
        if len(out) >= int(args.target * 1.25):           # slack for the coverage cut
            break

    # Hanzi coverage cap: rank chars by corpus frequency, drop sentences using
    # out-of-budget Hanzi -- the embedding table stays ~max_chars rows (+~1.2M params).
    freq = Counter(c for s in out for c in s if CJK.match(c))
    ranked = {c for c, _ in freq.most_common(args.max_chars)}
    before = len(out)
    out = [s for s in out if all(not CJK.match(c) or c in ranked for c in s)]
    tail = freq.most_common(args.max_chars)[-1]
    print(f"coverage cap {args.max_chars} Hanzi: kept {len(out):,}/{before:,} "
          f"({len(ranked):,} distinct used, rarest kept freq={tail[1]})")

    rng.shuffle(out)
    out = out[: args.target]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")

    lens = [len(CJK.findall(s)) for s in out]
    print(f"pages={n_pages:,} candidates={n_sent:,} kept={len(out):,}")
    print(f"hanzi mean={sum(lens)/max(len(lens),1):.1f} "
          f"distinct-in-budget={len(ranked):,} (window cap {PH_MAX} chars/utt)")
    print(f"est hours @5.2 s = {len(out)*5.2/3600:.1f}  -> {args.out}")
    h = Counter(l // 5 * 5 for l in lens)
    for b in sorted(h):
        print(f"  hanzi {b:>3}-{b+4:<3}: {'#'*min(h[b]//1000,70)} {h[b]:,}")


if __name__ == "__main__":
    main()
