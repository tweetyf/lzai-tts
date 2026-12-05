"""Synthesize wav files from a trained nano checkpoint.

  python -m nano.sample --ckpt models/runs/nano1M/best.pt \
      --texts-file data/eval_texts.txt --out-dir samples/nano1M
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
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap-factor", type=float, default=1.5, help="length cap = factor * cps_prior frames")
    args = ap.parse_args()

    texts = []
    if args.text:
        texts.append(args.text)
    if args.texts_file:
        texts += [l.strip() for l in open(args.texts_file) if l.strip()]
    if not texts:
        raise SystemExit("--text or --texts-file required")

    model, cfg, vocab = load_model(args.ckpt)
    char2id = {c: i + 3 for i, c in enumerate(vocab["chars"])}
    mean_codes = np.load("data/mean_codes.npy")
    cps = vocab.get("cps_phonemes", 5.0)  # phonemes/sec — data-derived, not Libra's 13.8 chars/s

    tok = None
    if not args.no_decode:
        try:
            tok = nano_tok.load_tokenizer(args.tokenizer_dir or None, device=DEVICE)
        except Exception as e:
            print(f"WARNING: tokenizer unavailable ({e!r}); saving codes only")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(texts):
        ph = nano_text.phonemes(text)
        unk = [c for c in ph if c not in char2id]
        if unk:
            print(f"  note: {i:02d} drops unknown phones {set(unk)}")
        ids = torch.tensor([1] + [char2id[c] for c in ph if c in char2id] + [2], dtype=torch.long)
        if not ids.numel():
            continue
        max_frames = int(args.cap_factor * (len(ph) / max(cps, 0.5)) * 12.5 / 12.5 * 12.5) + 12
        with torch.no_grad():
            frames = model.sample(ids.to(DEVICE).unsqueeze(0), min(max_frames, 150),
                                  args.temperature, args.top_k, seed=args.seed + i)  # (1,T,G) shifted
        T = frames.shape[1]
        grid = np.tile(mean_codes, (T, 1)) if T else np.zeros((0, 16), np.uint16)
        if T:
            f = frames[0].cpu().numpy() - 1  # back to raw
            for g in range(cfg.groups):
                grid[:, g] = np.clip(f[:, g], 0, None).astype(np.uint16)
        cid = f"t{i:03d}"
        np.savez(out / f"{cid}.npz", codes=grid.T.astype(np.uint16))
        if tok is not None and T:
            try:
                wav, sr = nano_tok.decode_to_wav(tok, grid.T)
                sf.write(out / f"{cid}.wav", wav, sr)
                print(f"{cid}: {len(wav)/sr:.1f}s  ({T} frames)  '{text[:48]}...'" if len(text) > 48 else f"{cid}: {len(wav)/sr:.1f}s '{text}'")
            except Exception as e:
                print(f"{cid}: decode failed ({e!r}) — codes saved, wav skipped")
    print("done ->", out)


if __name__ == "__main__":
    main()
