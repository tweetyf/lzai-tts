#!/usr/bin/env python3
"""zh tone probe (queued 2026-12-15): does mean-filling groups 4-15 survive Mandarin?

English WER is tone-blind, but in Mandarin a wrong tone is a wrong word. Our design
synthesizes only groups 0-3 and tiles per-group mean codes into 4-15; this probe
decodes the TEACHER'S OWN zh codes that way and lets a Chinese ASR grade it.
GO  (CER low, oracle-analogous):  the 300 h zh harvest needs no residual modeling.
NO-GO (CER blows up):             zh needs modeled groups / bigger group count.

  1) synth the probe texts:   (GPU, ~10 min)
     PY scripts/make_teacher_corpus.py --texts data/texts_zh_probe.txt \
         --out-dir <drive>/corpus-libra-zh-probe --no-compile --min-chars 10 --max-chars 30
  2) this script (same GPU):  decode mean-filled codes -> probe_meanfill/*.wav
  3) judge on any machine with large-v3:
     python -m nano.eval_wer --gen-dir <out>/probe_meanfill \
         --refs <out>/refs.tsv --whisper-model large-v3 --language chinese
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True, help="synth root with corpus.jsonl")
    ap.add_argument("--mean-codes", default="dataall/mean_codes.npy")
    ap.add_argument("--groups", type=int, default=4, help="groups kept from the teacher")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    d = Path(args.corpus_dir)
    out = Path(args.out or d / "probe_meanfill")
    out.mkdir(parents=True, exist_ok=True)
    mean = np.load(args.mean_codes)
    recs = [json.loads(l) for l in open(d / "corpus.jsonl", encoding="utf-8")]
    print(f"{len(recs)} records, groups 0-{args.groups-1} real, "
          f"{args.groups}-15 mean-filled")

    from nano import tokenizer as nano_tok

    tok = nano_tok.load_tokenizer(None, device=args.device)
    with open(out.parent / "refs.tsv", "w", encoding="utf-8") as rf:
        for i, r in enumerate(recs):
            codes = np.load(d / r["npz"])["codes"].astype(np.uint16)
            dec = codes.copy()
            dec[:, args.groups:] = mean[args.groups:]
            audio, sr = nano_tok.decode_to_wav(tok, dec)
            sf.write(out / f"{r['id']}.wav", audio, sr)
            rf.write(f"{r['id']}\t{r['text']}\n")
            if i % 5 == 0:
                print(f"  {r['id']}: {codes.shape} -> {len(audio)/sr:.2f}s", flush=True)
    print(f"wrote {len(recs)} wavs to {out}")


if __name__ == "__main__":
    main()
