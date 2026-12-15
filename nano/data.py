"""Data prep + batching for nano.

Raw corpus (from scripts/make_teacher_corpus.py; default root
`/run/media/pi/Data2/datasets-tts/corpus-libra-tts` when mounted):
  corpus.jsonl    records: {"id", "text", "npz", "wav", "n_frames"}
  corpus/*.npz    codes: uint16 (T, 16) raw tokenizer ids (frame-first)

prepare() reads the raw corpus and produces (all under data/):
  vocab.json      chars, n_text, n_codes per group (raw_max + 3: shift +2, EOS=0,
                  DPAD=1 slots), cps estimate (phonemes/sec), group stats
  mean_codes.npy  uint16 (16,) per-group most-frequent code (for unmodeled groups)
  frames.pt       list of {"id", "ph": LongTensor ids,
                  "codes": LongTensor (T+16, 16) DELAY-PATTERN matrix D}
  split.json      {"train": [ids], "val": [ids]}
  refs.tsv        id<TAB>text (for eval)

Delay pattern (MusicGen-style, makes conditionally-independent frame heads work):
D[p, g] = code[p - g, g] (shifted ids); t >= T -> EOS (0); p - g < 0 -> DPAD (1).
At row p the model has already seen columns < g of frame p-g+1 before predicting
column g, so frame-parallel heads form a proper AR chain over groups.

Ids: EOS = 0, DPAD = 1, code c stored as c+2. Text: pad=0 bos=1 sep=2, chars from 3.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from . import text as nano_text

EOS = 0
DPAD = 1
FRAME_RATE = 12.5
LTEXT = 176  # fixed text window: every sequence is [text->LTEXT][audio...], so audio
             # RoPE positions are identical in training (any batch size) and inference.
             # Sized for LJSpeech: 99.7% of utterances fit (p99 = 167 phones).


def delay_matrix(codes: np.ndarray) -> torch.Tensor:
    """Raw (T,16) codes -> delay-pattern ids (T+16, 16): D[p,g] = code[p-g]+2,
    EOS (0) for p-g >= T, DPAD (1) for p-g < 0. Training targets are the rows
    shifted by one (collate), so predicting row p+1 sees columns < g of row p+1
    in the input — conditionally-independent heads become a group-AR chain."""
    T = codes.shape[0]
    C = np.concatenate([codes.astype(np.int64) + 2, np.zeros((16, 16), np.int64)])
    p = np.arange(T + 16)[:, None]
    g = np.arange(16)[None, :]
    idx = np.clip(p - g, 0, T + 15)
    vals = np.take_along_axis(C, np.broadcast_to(idx, (T + 16, 16)), axis=0)
    return torch.from_numpy(np.where(p - g < 0, DPAD, vals))


def prepare(corpus_dir: str | None = None, out_dir: str = "data", val_frac: float = 0.05,
            max_seconds: float = 12.0, min_frames: int = 25) -> None:
    """Read raw corpus (corpus_dir: corpus.jsonl + corpus/*.npz, default: the big drive),
    write small training artifacts to out_dir (default: ./data)."""
    if corpus_dir is None:
        import os

        corpus_dir = (os.environ.get("CORPUS_DIR")
                      or ("/run/media/pi/Data2/datasets-tts/corpus-libra-tts"
                          if os.path.isdir("/run/media/pi/Data2/datasets-tts/corpus-libra-tts")
                          else "data"))
    d, o = Path(corpus_dir), Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in open(d / "corpus.jsonl")]
    print(f"corpus: {len(recs)} records from {d}")

    max_frames = int(max_seconds * FRAME_RATE)
    codes_cache: dict[str, np.ndarray] = {}
    ph_all: dict[str, str] = {}
    chars: set[str] = set()
    texts: dict[str, str] = {}
    codes_max = np.zeros(16, np.uint16)
    counters: list[Counter] = [Counter() for _ in range(16)]
    total_frames = 0
    n_ph_chars = 0
    lang_ph: dict[str, list[int]] = {}   # lang -> [ph chars, frames]; per-lang cps (zh/en pace differ ~3x)
    dropped = 0

    for r in recs:
        codes = np.load(d / r["npz"])["codes"]  # (T,16) raw
        T = codes.shape[0]
        if T < min_frames or T > max_frames:
            dropped += 1
            continue
        ph = nano_text.phonemes(r["text"])
        if not ph:
            print(f"  skip {r['id']}: no phonemes")
            dropped += 1
            continue
        if len(ph) > LTEXT - 4:
            print(f"  skip {r['id']}: phonemes exceed text window ({len(ph)})")
            dropped += 1
            continue
        codes = codes[:max_frames]
        codes_cache[r["id"]] = codes
        ph_all[r["id"]] = ph
        texts[r["id"]] = r["text"]
        chars.update(ph)
        codes_max = np.maximum(codes_max, codes.max(axis=0))
        for g in range(16):
            counters[g].update(codes[:, g].tolist())
        total_frames += T
        n_ph_chars += len(ph) + 1
        st = lang_ph.setdefault(nano_text.lang_of(r["text"]), [0, 0])
        st[0] += len(ph) + 1
        st[1] += T

    if not codes_cache:
        raise SystemExit("no usable records — check corpus.jsonl / npz files")

    cps = n_ph_chars / (total_frames / FRAME_RATE)
    cps_by_lang = {lg: pc / (fr / FRAME_RATE) for lg, (pc, fr) in lang_ph.items()}
    mean_codes = np.array([c.most_common(1)[0][0] for c in counters], np.uint16)
    n_codes = [int(m) + 3 for m in codes_max]  # +2 shift, + EOS(0) & DPAD(1) slots
    chars_sorted = sorted(chars)
    char2id = {c: i + 3 for i, c in enumerate(chars_sorted)}

    store = []
    for cid, codes in codes_cache.items():
        store.append({"id": cid,
                      "ph": torch.tensor([1] + [char2id[c] for c in ph_all[cid]] + [2],
                                         dtype=torch.long),
                      "codes": delay_matrix(codes)})  # (T+16, 16)

    ids = [s["id"] for s in store]
    rng = random.Random(0)
    val_n = max(10, int(len(ids) * val_frac))
    val = set(rng.sample(ids, min(val_n, len(ids))))

    vocab = {
        "chars": chars_sorted,
        "n_text": 3 + len(chars_sorted),
        "n_codes": n_codes,
        "cps_phonemes": round(cps, 2),
        "cps_by_lang": {k: round(v, 2) for k, v in cps_by_lang.items()},
        "mean_codes": mean_codes.tolist(),
        "kept": len(store),
        "dropped": dropped,
        "total_hours": round(total_frames / FRAME_RATE / 3600, 3),
    }
    (o / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1))
    np.save(o / "mean_codes.npy", mean_codes)
    torch.save(store, o / "frames.pt")
    (o / "split.json").write_text(json.dumps(
        {"train": [i for i in ids if i not in val], "val": sorted(val)}, indent=0))
    with open(o / "refs.tsv", "w") as f:
        for cid in ids:
            f.write(f"{cid}\t{texts[cid]}\n")

    print(f"kept {vocab['kept']} ({vocab['total_hours']} h) dropped {vocab['dropped']}")
    print(f"n_text={vocab['n_text']}  n_codes[:4]={n_codes[:4]}  cps(phones/s)={vocab['cps_phonemes']}  cps_by_lang={vocab['cps_by_lang']}")
    print("wrote vocab.json mean_codes.npy frames.pt split.json refs.tsv")


class FrameDataset(Dataset):
    def __init__(self, store: list[dict], ids: set[str] | None = None):
        self.items = [s for s in store if ids is None or s["id"] in ids]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_loader(store, ids, batch: int, shuffle: bool, groups: int, num_workers: int = 0):
    ds = FrameDataset(store, ids)

    def collate(batch_items):
        Lt = LTEXT
        Ta = max(b["codes"].shape[0] for b in batch_items) - 1
        text = torch.full((len(batch_items), Lt), 0, dtype=torch.long)
        text_tgt = torch.full((len(batch_items), Lt, groups), -100, dtype=torch.long)
        ain = torch.zeros(len(batch_items), Ta, groups, dtype=torch.long)
        atg = torch.full((len(batch_items), Ta, groups), -100, dtype=torch.long)
        for i, b in enumerate(batch_items):
            p, c = b["ph"], b["codes"]
            assert p.shape[0] <= Lt, f"phonemes too long ({p.shape[0]} > {Lt})"
            text[i, Lt - p.shape[0] :] = p           # LEFT-pad: SEP always at Lt-1
            text_tgt[i, Lt - 1] = c[0, :groups]      # SEP -> row_0 (fixed position)
            t = c.shape[0] - 1
            ain[i, :t] = c[:t, :groups]
            atg[i, :t] = c[1 : t + 1, :groups]
        return text, ain, atg, text_tgt

    return DataLoader(ds, batch_size=batch, shuffle=shuffle, collate_fn=collate,
                      num_workers=num_workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="prepare",
                    help="only 'prepare' exists today (matches README wording)")
    ap.add_argument("--corpus-dir", default=None, help="raw corpus root (default: big drive if mounted)")
    ap.add_argument("--out-dir", default="data", help="where to write training artifacts")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--max-seconds", type=float, default=12.0)
    args = ap.parse_args()
    if args.command != "prepare":
        raise SystemExit(f"unknown command {args.command!r} (only 'prepare')")
    prepare(args.corpus_dir, args.out_dir, args.val_frac, args.max_seconds)
