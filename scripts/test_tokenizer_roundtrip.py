#!/usr/bin/env python
"""P0 gate: encode one existing Libra sample with the Qwen3-TTS tokenizer and
decode it back. Verifies the wrapper + prints real code stats (vocab bounds).

  ~/torch_env/bin/python scripts/test_tokenizer_roundtrip.py [some.wav]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nano import tokenizer as nano_tok  # noqa: E402


def main() -> None:
    wav = sys.argv[1] if len(sys.argv) > 1 else "samples/hello_cuda.wav"
    print("loading tokenizer...")
    tok = nano_tok.load_tokenizer(device="cuda")
    print("encoding", wav)
    codes = nano_tok.encode_to_codes(tok, wav)  # (T,16)
    print("codes:", codes.shape, codes.dtype, "min", codes.min(), "max", codes.max())
    gmin, gmax = codes.min(axis=0), codes.max(axis=0)
    print("per-group min:", gmin.tolist())
    print("per-group max:", gmax.tolist())
    print("=> vocab per group = max+1 (auto-detected in nano.data prepare)")
    Path("data").mkdir(exist_ok=True)
    np.savez_compressed("data/roundtrip_codes.npz", codes=codes)

    print("decoding back...")
    audio, sr = nano_tok.decode_to_wav(tok, codes)
    sf.write("samples/roundtrip_tokenizer.wav", audio, sr)
    print(f"wrote samples/roundtrip_tokenizer.wav: {len(audio)/sr:.2f}s @ {sr} Hz")
    orig, osr = sf.read(wav)
    print(f"original was {len(orig)/osr:.2f}s @ {osr} Hz")
    print("P0 PASS: listen to it — should match the original Libra clip")


if __name__ == "__main__":
    main()
