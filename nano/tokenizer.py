"""Thin wrapper around Qwen3-TTS-Tokenizer-12Hz (qwen-tts package).

Verified API (qwen-tts 0.1.1):
  enc = tok.encode(path_or_wav_or_list)   -> ModelOutput with .audio_codes:
        list of LongTensor (codes_len, 16)  — frame-first, 16 code groups
  wavs, sr = tok.decode({"audio_codes": t})  with t (T,16) or (B,T,16) long

We store/serve codes as uint16 numpy arrays shaped **(T, 16)** ("frame-first"),
the tokenizer's native layout — nano/data.py + nano/sample.py follow this.
"""

from __future__ import annotations

import os

import numpy as np
import torch

DEFAULT_LOCAL = "models/Qwen3-TTS-Tokenizer-12Hz"
DEFAULT_REPO = "Qwen/Qwen3-TTS-Tokenizer-12Hz"


def load_tokenizer(path: str | None = None, device: str = "cuda"):
    from qwen_tts import Qwen3TTSTokenizer

    src = path or (DEFAULT_LOCAL if os.path.isdir(DEFAULT_LOCAL) else DEFAULT_REPO)
    return Qwen3TTSTokenizer.from_pretrained(src, device_map=device)


def encode_to_codes(tok, wav_path: str) -> np.ndarray:
    """wav path -> uint16 codes (T, 16), frame-first like enc.audio_codes."""
    enc = tok.encode(wav_path)
    codes = enc.audio_codes
    if isinstance(codes, (list, tuple)):
        if len(codes) != 1:
            raise ValueError(f"expected 1 clip, got batch of {len(codes)}")
        codes = codes[0]
    if isinstance(codes, torch.Tensor):
        codes = codes.detach().cpu()
    a = np.asarray(codes)
    if a.ndim != 2 or a.shape[1] != 16:
        raise ValueError(f"unexpected audio_codes shape {a.shape}, want (T, 16)")
    return a.astype(np.uint16)


def decode_to_wav(tok, codes: np.ndarray):
    """codes: uint16 (T, 16). Returns (float32 waveform, sample_rate)."""
    t = torch.from_numpy(np.ascontiguousarray(codes, dtype=np.int64))
    out = tok.decode({"audio_codes": t})
    wavs, sr = out
    w = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    if isinstance(w, torch.Tensor):
        w = w.detach().cpu()
    return np.asarray(w, dtype=np.float32).reshape(-1), int(sr)
