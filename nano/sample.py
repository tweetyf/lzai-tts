"""Synthesize wav files from a trained nano checkpoint.

  python -m nano.sample --ckpt models/runs/nano10M_g4_all/best.pt \
      --texts-file data/eval_texts.txt --out-dir samples/all_nano10M \
      --mean-codes dataall/mean_codes.npy
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import text as nano_text
from . import tokenizer as nano_tok
from .data import LTEXT
from .model import NanoTTS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(ckpt_path: str):
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    from .model import NanoConfig

    cfg = NanoConfig(**ck["cfg"])
    model = NanoTTS(cfg).to(DEVICE).eval()
    model.load_state_dict(ck["model"])
    vocab = json.loads((Path(ckpt_path).parent / "vocab.json").read_text())
    return model, cfg, vocab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", default="")
    ap.add_argument("--texts-file", default="")
    ap.add_argument("--out-dir", default="samples/nano")
    ap.add_argument("--mean-codes", default="",
                    help="per-group mean codes npy (default: data/mean_codes.npy — point at "
                         "the CURRENT era's artifacts, e.g. dataall/mean_codes.npy)")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap-factor", type=float, default=1.5, help="length cap = factor * cps_prior frames")
    args = ap.parse_args()

    # items: (id, text). --texts-file lines may be "id<TAB>text" (e.g. a subset of
    # data/refs.tsv) or bare text; --text gets id "custom".
    items = []
    if args.text:
        items.append(("custom", args.text))
    if args.texts_file:
        for i, line in enumerate(filter(str.strip, open(args.texts_file))):
            cid, _, txt = line.partition("\t")
            items.append((cid, txt) if txt else (f"t{i:03d}", cid))
    if not items:
        raise SystemExit("--text or --texts-file required")

    model, cfg, vocab = load_model(args.ckpt)
    char2id = {c: i + 3 for i, c in enumerate(vocab["chars"])}
    mean_codes = np.load(args.mean_codes or "data/mean_codes.npy")
    cps = vocab.get("cps_phonemes", 5.0)  # phonemes/sec — data-derived, not Libra's 13.8 chars/s
    cps_by_lang = vocab.get("cps_by_lang") or {}  # mixed-corpus pacing: zh runs ~3x slower

    tok = None
    if not args.no_decode:
        try:
            tok = nano_tok.load_tokenizer(args.tokenizer_dir or None, device=DEVICE)
        except Exception as e:
            print(f"WARNING: tokenizer unavailable ({e!r}); saving codes only")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, (cid, text) in enumerate(items):
        ph = nano_text.phonemes(text)
        unk = [c for c in ph if c not in char2id]
        if unk:
            print(f"  note: {i:02d} drops unknown phones {set(unk)}")
        ids = torch.tensor([1] + [char2id[c] for c in ph if c in char2id] + [2], dtype=torch.long)
        if not ids.numel() or ids.numel() > LTEXT:
            print(f"  note: {cid} skipped (text window {ids.numel()})")
            continue
        # left-pad exactly like training collate: SEP must land at position LTEXT-1
        ids = torch.cat([torch.zeros(LTEXT - ids.numel(), dtype=torch.long), ids])
        cps_u = cps_by_lang.get(nano_text.lang_of(text), cps)
        max_frames = int(args.cap_factor * (len(ph) / max(cps_u, 0.5)) * 12.5) + 12
        with torch.no_grad():
            grid_D = model.sample(ids.to(DEVICE).unsqueeze(0), min(max_frames, 150),
                                  args.temperature, args.top_k,
                                  min_frames=max(8, int(max_frames * 0.35)),
                                  seed=args.seed + i)[0].cpu().numpy()
        # un-delay: generated row p held code[p-g] in column g; true length = first
        # EOS in column 0. Unmodeled groups (and invalid slots) keep mean codes.
        S = grid_D.shape[0]
        eos0 = np.where(grid_D[:, 0] == 0)[0]
        T = min(int(eos0[0]) if eos0.size else S, S)
        grid = np.tile(mean_codes, (T, 1)).astype(np.uint16) if T else np.zeros((0, 16), np.uint16)
        for g in range(cfg.groups):
            col = np.pad(grid_D[g : g + T, g], (0, max(g + T - S, 0)), constant_values=0)
            code = col.astype(np.int32) - 2          # EOS/DPAD -> negative -> mean
            vals = np.full(T, mean_codes[g], np.uint16)
            ok = np.where(code >= 0)[0]
            vals[ok] = code[ok].astype(np.uint16)
            grid[:, g] = vals
        np.savez(out / f"{cid}.npz", codes=grid.astype(np.uint16))  # (T,16)
        if tok is not None and T:
            try:
                wav, sr = nano_tok.decode_to_wav(tok, grid)
                sf.write(out / f"{cid}.wav", wav, sr)
                print(f"{cid}: {len(wav)/sr:.1f}s  ({T} frames)  '{text[:48]}...'" if len(text) > 48 else f"{cid}: {len(wav)/sr:.1f}s '{text}'")
            except Exception as e:
                print(f"{cid}: decode failed ({e!r}) — codes saved, wav skipped")
    print("done ->", out)


if __name__ == "__main__":
    main()
