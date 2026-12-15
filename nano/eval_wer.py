"""WER evaluation: ASR (faster-whisper) the generated wavs vs reference text.

  python -m nano.eval_wer --gen-dir samples/all_nano10M --refs dataall/refs.tsv
  python -m nano.eval_wer --gen-dir samples/zh1 --refs data/refs_zh.tsv \
      --whisper-model large-v3 --language chinese     # zh rows -> character-level WER (CER)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import soundfile as sf

_PUNCT = re.compile(r"[^a-z0-9' ]+")
_CJK_CH = re.compile(r"[\u4e00-\u9fff]")


def normalize(s: str) -> list[str]:
    """Chinese-dominant refs compare per HANZI (CER); English word-level as ever."""
    if len(_CJK_CH.findall(s)) * 2 > len(s.replace(" ", "")):
        return list("".join(_CJK_CH.findall(s)))
    s = s.lower().replace("’", "'")
    return _PUNCT.sub(" ", s).split()


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--refs", default="data/refs.tsv")
    ap.add_argument("--whisper-model", default="base.en")
    ap.add_argument("--language", default="english")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    refs = {}
    for line in open(args.refs):
        i, t = line.rstrip("\n").split("\t", 1)
        refs[i] = t

    # faster-whisper takes ISO codes; accept the friendly names too
    args.language = {"english": "en", "chinese": "zh"}.get(args.language, args.language)

    wavs = sorted(Path(args.gen_dir).glob("*.wav"))
    if not wavs:
        raise SystemExit(f"no wavs in {args.gen_dir}")

    from faster_whisper import WhisperModel

    if args.device == "auto":
        try:  # large-v3 on CPU int8 is painful; use the GPU when ct2 supports it
            asr = WhisperModel(args.whisper_model, device="cuda", compute_type="float16")
        except Exception:
            asr = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")
    elif args.device == "cuda":
        asr = WhisperModel(args.whisper_model, device="cuda", compute_type="float16")
    else:
        asr = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")

    rows, tot_w, tot_n = [], 0, 0
    for w in wavs:
        cid = w.stem
        if cid not in refs:
            continue
        audio = sf.read(w)[0]
        segs, _ = asr.transcribe(audio, language=args.language, beam_size=1)
        hyp = normalize(" ".join(s.text for s in segs))
        ref = normalize(refs[cid])
        if not ref:
            continue
        d = edit_distance(ref, hyp)
        wer = d / len(ref)
        tot_w += d
        tot_n += len(ref)
        rows.append({"id": cid, "wer": round(wer, 4), "ref_words": len(ref), "hyp": " ".join(hyp)})
        print(f"{cid} wer {wer:6.2%}  ref='{refs[cid][:40]}'")

    wer = tot_w / max(tot_n, 1)
    print(f"\nOVERALL WER {wer:.2%} over {len(rows)} utts ({tot_n} ref words)")
    rows.sort(key=lambda r: -r["wer"])
    print("worst:", [f"{r['id']} {r['wer']:.2f}" for r in rows[:10]])
    out = args.out or str(Path(args.gen_dir) / "wer.json")
    Path(out).write_text(json.dumps({"wer": wer, "rows": rows}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
