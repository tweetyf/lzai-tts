#!/usr/bin/env python
"""Build the teacher corpus: text -> Libra-TTS audio -> Qwen3-TTS-12Hz codes.

  ~/torch_env/bin/python scripts/make_teacher_corpus.py --texts data/seed_texts_100.txt

Writes (resume-safe; rerun to continue):
  {out}/wav/{id}.wav        teacher audio (24 kHz)
  {out}/corpus/{id}.npz     codes uint16 (T, 16) raw, frame-first
  {out}/corpus.jsonl        one record per completed item
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# everything (Libra weights + tokenizer) is already cached locally; skip HF metadata
# round-trips so flaky Wi-Fi captive portals can't break long corpus runs.
if "--online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from nano import tokenizer as nano_tok  # noqa: E402

# raw teacher corpus (wavs + codes, 10s of GB at scale) lives on the big drive
DEFAULT_CORPUS = "/run/media/pi/Data2/datasets-tts/corpus-libra-tts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True, help="one sentence per line")
    ap.add_argument("--out-dir", default=DEFAULT_CORPUS if os.path.isdir(DEFAULT_CORPUS) else "data")
    ap.add_argument("--voice", default="nina")
    ap.add_argument("--style", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-k", type=int, default=0, help="this worker's shard (0-based)")
    ap.add_argument("--shard-n", type=int, default=1, help="number of shards: texts go to "
                    "index %% shard_n == shard_k; ids stay GLOBAL, so shards never collide")
    ap.add_argument("--worker", type=int, default=-1, help="worker index when using --weights")
    ap.add_argument("--weights", default="", help="comma-separated relative speeds, e.g. "
                    "'23,14,6' (GPU utts/min): worker k owns indices whose mod-sum residue "
                    "falls in its proportional bucket, so all workers finish together")
    ap.add_argument("--min-chars", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=200)
    ap.add_argument("--no-wav", action="store_true", help="delete wavs after encoding")
    ap.add_argument("--tokenizer-dir", default="")
    ap.add_argument("--backend", default="cuda", choices=["auto", "cuda", "onnx"])
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--online", action="store_true", help="allow HF hub network calls")
    args = ap.parse_args()

    texts = [l.strip() for l in open(args.texts) if l.strip()]
    texts = [t for t in texts if args.min_chars <= len(t) <= args.max_chars]
    if args.limit:
        texts = texts[: args.limit]

    indexed = list(enumerate(texts))  # GLOBAL indices -> stable ids across shards/reruns
    if args.weights:
        ws = [max(1, int(x)) for x in args.weights.split(",")]
        if not 0 <= args.worker < len(ws):
            sys.exit(f"--worker must be in 0..{len(ws) - 1} for --weights {ws}")
        acc, cuts = 0, []
        for w in ws:
            acc += w
            cuts.append(acc)
        total = acc
        lo = 0 if args.worker == 0 else cuts[args.worker - 1]
        hi = cuts[args.worker]
        indexed = [(i, t) for i, t in indexed if lo <= i % total < hi]
        print(f"weights {ws} (mod {total}): worker {args.worker} owns residues [{lo},{hi})")
    elif args.shard_n > 1:
        indexed = [(i, t) for i, t in indexed if i % args.shard_n == args.shard_k]

    out = Path(args.out_dir)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    (out / "corpus").mkdir(parents=True, exist_ok=True)
    done = set()
    jl = out / "corpus.jsonl"
    if jl.exists():
        for line in open(jl):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    my_done = sum(1 for i, _ in indexed if f"t{i:05d}" in done)  # ETA counts only my bucket
    print(f"{len(indexed)} texts for this worker (of {len(texts)} total), "
          f"{len(done)} already done")

    from libra_tts import LibraTTS

    kwargs = {} if not args.no_compile else {"compile": False}
    try:
        tts = LibraTTS(backend=args.backend, **kwargs)
    except TypeError:
        tts = LibraTTS()

    tok = nano_tok.load_tokenizer(args.tokenizer_dir or None, device="cuda")

    t_start = time.time()
    n_new = 0
    with open(jl, "a") as f:
        for i, text in indexed:
            cid = f"t{i:05d}"
            if cid in done:
                continue
            kw = {"voice": args.voice, "seed": i}
            if args.style:
                kw["style"] = args.style
            audio = np.asarray(tts.synthesize(text, **kw), dtype=np.float32)
            wav_path = out / "wav" / f"{cid}.wav"
            sf.write(wav_path, audio, 24000)
            codes = nano_tok.encode_to_codes(tok, str(wav_path))  # (T,16) raw uint16
            npz_path = out / "corpus" / f"{cid}.npz"
            np.savez_compressed(npz_path, codes=codes.astype(np.uint16))
            if args.no_wav:
                wav_path.unlink()
            rec = {"id": cid, "text": text,
                   "npz": f"corpus/{cid}.npz", "wav": f"wav/{cid}.wav",
                   "n_frames": int(codes.shape[0]), "audio_s": round(len(audio) / 24000, 2)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            if n_new % 10 == 0:
                rate = n_new / (time.time() - t_start)
                eta = (len(indexed) - my_done - n_new) / max(rate, 1e-9)
                print(f"{cid}: {len(audio)/24000:.1f}s audio, {codes.shape} codes | "
                      f"{n_new} done, {rate*60:.0f}/min, ETA {eta/60:.0f} min", flush=True)
    print("corpus done. next: python -m nano.data prepare")


if __name__ == "__main__":
    main()
