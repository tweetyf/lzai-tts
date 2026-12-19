#!/usr/bin/env python
"""P11 quality metric: log-spectral distance (LSD, dB) of decoded wavs vs the
TEACHER decode of the same utterance = crispness proxy (WER is provably blind to
groups 4-15 — oracle mean-fill = 0 % WER).

  ~/torch_env/bin/python scripts/res_quality.py \
      --cand samples/all2_res --cand2 samples/all2_ruler \
      --ids samples/all2_ruler --ref-root /run/media/pi/Data2/datasets-tts/corpus-libra-all

Decodes the teacher codes (--ids basenames -> ref-root/corpus/<id>.npz) once,
then reports mean LSD of --cand and (optional baseline) --cand2 wavs against it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR = 24000
WIN, HOP = 512, 256
NFFT, NMEL = 1024, 80


def _melbank():
    fmin, fmax = 0.0, SR / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = np.linspace(mel(fmin), mel(fmax), NMEL + 1)
    fr = (10 ** (edges / 2595) - 1) * 700
    bins = np.floor(NFFT / SR * fr).astype(int)
    B = np.zeros((NMEL, NFFT // 2 + 1))
    for i in range(NMEL):
        for j, k in [(bins[i], bins[i + 1])]:
            pass
        for b in range(j, k):
            B[i, b] = 1.0
    return B


BANK = _melbank()


def lsd_seq(wa, wb):
    """Alignment-free spectral-envelope distance (dB): ||d(mean)|| + ||d(std)|| of
    utterance log-mel features — frame timing drift between decodes would wreck a
    per-frame LSD, these are robust."""
    def feats(x):
        x = x[: (len(x) // HOP) * HOP]
        fr = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), WIN)[::HOP] * np.hanning(WIN)
        P = np.abs(np.fft.rfft(fr, NFFT, axis=1)) ** 2 + 1e-6
        S = 10 * np.log10((BANK @ P.T).T)  # (frames, mel)
        return S.mean(axis=0), S.std(axis=0)
    ma, sa, mb, sb = *feats(wa), *feats(wb)
    return float(np.sqrt(((ma - mb) ** 2).sum()) + np.sqrt(((sa - sb) ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, help="wav dir under test (res-decode)")
    ap.add_argument("--cand2", default="", help="baseline wav dir (e.g. mean-fill decode)")
    ap.add_argument("--ids", required=True, help="dir whose *.wav basenames name the corpus ids")
    ap.add_argument("--ref-root", default="/run/media/pi/Data2/datasets-tts/corpus-libra-all")
    ap.add_argument("--decode-refs", action="store_true", help="decode teacher codes to cache first")
    args = ap.parse_args()

    ref_dir = Path("/tmp/opencode/teacher_decode")
    ref_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in Path(args.ids).glob("*.wav"))
    if args.decode_refs:
        from nano.tokenizer import load_tokenizer, decode_to_wav
        tok = load_tokenizer(device="cuda")
        for k, i in enumerate(ids):
            out = ref_dir / f"{i}.wav"
            if out.exists():
                continue
            codes = np.load(Path(args.ref_root) / "corpus" / f"{i}.npz")["codes"]
            w, sr = decode_to_wav(tok, codes)
            sf.write(out, w, sr)
            if k % 20 == 0:
                print(f"teacher-decoded {k}/{len(ids)}", flush=True)

    def mean_lsd(d):
        vals = [i for i in ids if (Path(d) / f"{i}.wav").exists()]
        out = []
        for i in vals:
            r, _ = sf.read(ref_dir / f"{i}.wav")
            w, _ = sf.read(Path(d) / f"{i}.wav")
            out.append(lsd_seq(w, r))
        v = np.array(out)
        return v.mean(), np.percentile(v, [10, 50, 90]), len(v)

    for d in [x for x in (args.cand, args.cand2) if x]:
        m, p, n = mean_lsd(d)
        print(f"envelope-dist vs TEACHER decode  {d}: mean {m:.2f}  "
              f"p10/p50/p90 {p[0]:.2f}/{p[1]:.2f}/{p[2]:.2f}  ({n} utts)")
    if args.cand2:
        common = [i for i in ids if (Path(args.cand) / f"{i}.wav").exists()
                  and (Path(args.cand2) / f"{i}.wav").exists()]
        vals = []
        for i in common:
            wa, _ = sf.read(Path(args.cand) / f"{i}.wav")
            wb, _ = sf.read(Path(args.cand2) / f"{i}.wav")
            vals.append(lsd_seq(wa, wb))
        print(f"cand-vs-cand2 (isolates groups 4-15): mean {np.mean(vals):.2f}  ({len(common)} utts)")


if __name__ == "__main__":
    main()
