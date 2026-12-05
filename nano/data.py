"""Data prep + batching for nano.

Raw corpus (from scripts/make_teacher_corpus.py):
  data/corpus.jsonl   records: {"id", "text", "npz", "wav", "n_frames"}
  data/corpus/*.npz   codes: uint16 (16, T) raw tokenizer ids

prepare() produces (all under data/):
  vocab.json      chars, n_text, n_codes per group (raw_max + 2: +1 shift & EOS slot),
                  cps estimate (phonemes/sec), group stats
  mean_codes.npy  uint16 (16,) per-group most-frequent code (for unmodeled groups)
  frames.pt       list of {"id", "ph": LongTensor ids, "codes": LongTensor (T+1,16) shifted w/ EOS}
  split.json      {"train": [ids], "val": [ids]}
  refs.tsv        id<TAB>text (for eval)

Ids: EOS = 0; audio code c is stored as c+1. Text: pad=0 bos=1 sep=2, chars from 3.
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
FRAME_RATE = 12.5


def prepare(corpus_dir: str = "data", val_frac: float = 0.05,
            max_seconds: float = 12.0, min_frames: int = 25) -> None:
    d = Path(corpus_dir)
    recs = [json.loads(l) for l in open(d / "corpus.jsonl")]
    print(f"corpus: {len(recs)} records")

    max_frames = int(max_seconds * FRAME_RATE)
    codes_cache: dict[str, np.ndarray] = {}
    ph_all: dict[str, str] = {}
    chars: set[str] = set()
    texts: dict[str, str] = {}
    codes_max = np.zeros(16, np.uint16)
    counters: list[Counter] = [Counter() for _ in range(16)]
    total_frames = 0
    n_ph_chars = 0
    dropped = 0

    for r in recs:
        codes = np.load(d / r["npz"])["codes"]  # (16,T) raw
        T = codes.shape[1]
        if T < min_frames or T > max_frames:
            dropped += 1
            continue
        ph = nano_text.phonemes(r["text"])
        if not ph:
            print(f"  skip {r['id']}: no phonemes")
            dropped += 1
            continue
        codes = codes[:, :max_frames]
        codes_cache[r["id"]] = codes
        ph_all[r["id"]] = ph
        texts[r["id"]] = r["text"]
        chars.update(ph)
        codes_max = np.maximum(codes_max, codes.max(axis=1))
        for g in range(16):
            counters[g].update(codes[g].tolist())
        total_frames += T
        n_ph_chars += len(ph) + 1

    if not codes_cache:
        raise SystemExit("no usable records — check corpus.jsonl / npz files")

    cps = n_ph_chars / (total_frames / FRAME_RATE)
    mean_codes = np.array([c.most_common(1)[0][0] for c in counters], np.uint16)
    n_codes = [int(m) + 2 for m in codes_max]  # +1 shift, + EOS slot
    chars_sorted = sorted(chars)
    char2id = {c: i + 3 for i, c in enumerate(chars_sorted)}

    store = []
    for cid, codes in codes_cache.items():
        shifted = torch.from_numpy(codes.astype(np.uint32) + 1).T.contiguous()  # (T,16)
        eos_row = torch.full((1, 16), EOS, dtype=torch.long)
        ph_ids = torch.tensor([1] + [char2id[c] for c in ph_all[cid]] + [2], dtype=torch.long)
        store.append({"id": cid, "ph": ph_ids,
                      "codes": torch.cat([shifted, eos_row], dim=0)})  # (T+1,16)

    ids = [s["id"] for s in store]
    rng = random.Random(0)
    val_n = max(10, int(len(ids) * val_frac))
    val = set(rng.sample(ids, min(val_n, len(ids))))

    vocab = {
        "chars": chars_sorted,
        "n_text": 3 + len(chars_sorted),
        "n_codes": n_codes,
        "cps_phonemes": round(cps, 2),
        "mean_codes": mean_codes.tolist(),
        "kept": len(store),
        "dropped": dropped,
        "total_hours": round(total_frames / FRAME_RATE / 3600, 3),
    }
    (d / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1))
    np.save(d / "mean_codes.npy", mean_codes)
    torch.save(store, d / "frames.pt")
    (d / "split.json").write_text(json.dumps(
        {"train": [i for i in ids if i not in val], "val": sorted(val)}, indent=0))
    with open(d / "refs.tsv", "w") as f:
        for cid in ids:
            f.write(f"{cid}\t{texts[cid]}\n")

    print(f"kept {vocab['kept']} ({vocab['total_hours']} h) dropped {vocab['dropped']}")
    print(f"n_text={vocab['n_text']}  n_codes[:4]={n_codes[:4]}  cps(phones/s)={vocab['cps_phonemes']}")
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
        Lt = max(b["ph"].shape[0] for b in batch_items)
        Ta = max(b["codes"].shape[0] for b in batch_items) - 1
        text = torch.full((len(batch_items), Lt), 0, dtype=torch.long)
        ain = torch.zeros(len(batch_items), Ta, groups, dtype=torch.long)
        atg = torch.full((len(batch_items), Ta, groups), -100, dtype=torch.long)
        for i, b in enumerate(batch_items):
            p, c = b["ph"], b["codes"]
            text[i, : p.shape[0]] = p
            t = c.shape[0] - 1
            ain[i, :t] = c[:t, :groups]
            atg[i, :t] = c[1 : t + 1, :groups]
        return text, ain, atg

    return DataLoader(ds, batch_size=batch, shuffle=shuffle, collate_fn=collate,
                      num_workers=num_workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="data")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--max-seconds", type=float, default=12.0)
    args = ap.parse_args()
    prepare(args.corpus_dir, args.val_frac, args.max_seconds)
