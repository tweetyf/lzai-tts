"""Thin wrapper around Qwen3-TTS-Tokenizer-12Hz (qwen-tts package).

encode/decode APIs are wrapped defensively: the first encode() dumps the raw
return type into `data/tokenizer_api.log` so shapes can be inspected, and
`extract_codes` normalizes the common payload shapes to an int array (G, T).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

DEFAULT_LOCAL = "models/Qwen3-TTS-Tokenizer-12Hz"
DEFAULT_REPO = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
_LOGGED = [False]


def load_tokenizer(path: str | None = None, device: str = "cuda"):
    from qwen_tts import Qwen3TTSTokenizer

    src = path or (DEFAULT_LOCAL if os.path.isdir(DEFAULT_LOCAL) else DEFAULT_REPO)
    return Qwen3TTSTokenizer.from_pretrained(src, device_map=device)


def _log_once(enc, log_dir: str = "data") -> None:
    if _LOGGED[0]:
        return
    _LOGGED[0] = True
    Path(log_dir).mkdir(exist_ok=True)
    lines = [f"type: {type(enc)!r}"]
    if isinstance(enc, dict):
        for k, v in enc.items():
            lines.append(f"key {k!r}: {type(v)} {getattr(v, 'shape', '')}")
    else:
        for attr in dir(enc):
            if attr.startswith("_"):
                continue
            try:
                v = getattr(enc, attr)
            except Exception:
                continue
            if isinstance(v, (torch.Tensor, np.ndarray, list)):
                lines.append(f"attr {attr}: {type(v)} {getattr(v, 'shape', len(v) if isinstance(v, list) else '')}")
    Path(log_dir, "tokenizer_api.log").write_text("\n".join(lines))


def extract_codes(enc) -> np.ndarray:
    """Normalize whatever encode() returns to a (G, T) int array of codebook ids."""
    _log_once(enc)

    def to_np(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu()
        return np.asarray(x)

    cand = None
    if isinstance(enc, dict):
        for k in ("codes", "audio_codes", "codebooks", "quantized_codes"):
            if k in enc:
                cand = enc[k]
                break
    elif isinstance(enc, (torch.Tensor, np.ndarray)):
        cand = enc
    else:
        for k in ("codes", "audio_codes", "codebooks", "quantized_codes"):
            if hasattr(enc, k):
                cand = getattr(enc, k)
                break
    if cand is None:
        raise NotImplementedError(
            f"cannot extract codes from {type(enc)!r}; inspect data/tokenizer_api.log"
        )
    a = to_np(cand)
    if a.ndim == 4:  # (B, G, T, ?) style collapse
        a = a.squeeze(-1)
    if a.ndim == 3:
        if a.shape[0] == 1:
            a = a[0]
        elif a.shape[2] == 16:  # (B, T, G)
            a = a[0].T
        a = a[0] if a.ndim == 3 else a
    if a.ndim == 2 and a.shape[0] != 16 and a.shape[1] == 16:
        a = a.T
    if a.ndim != 2 or a.shape[0] != 16:
        raise NotImplementedError(f"unexpected codes shape {a.shape}; expected (16, T)")
    return a.astype(np.uint16)


def encode_to_codes(tok, wav_path: str) -> np.ndarray:
    enc = tok.encode(wav_path)
    codes = extract_codes(enc)
    if not getattr(tok, "_keep_enc", True):
        return codes
    # keep the raw object for building decode payloads later
    tok._sample_enc = enc  # type: ignore[attr-defined]
    return codes


def decode_to_wav(tok, codes: np.ndarray, sr: int = 24000):
    """codes: (16, T) raw ids. Returns (float32 waveform, sr). Best-effort payloads."""
    t = torch.from_numpy(np.asarray(codes))
    attempts = [t, t.unsqueeze(0), t.unsqueeze(0).to(getattr(tok, "device", "cpu"))]
    sample = getattr(tok, "_sample_enc", None)
    if sample is not None:
        try:
            import copy

            enc = copy.deepcopy(sample)
            for k in ("codes", "audio_codes"):
                if isinstance(sample, dict) and k in sample:
                    enc[k] = attempts[1]
                    attempts.insert(0, enc)
                elif hasattr(sample, k):
                    setattr(enc, k, attempts[1])
                    attempts.insert(0, enc)
        except Exception:
            pass
    last = None
    for arg in attempts:
        try:
            out = tok.decode(arg)
            wavs, rate = out if isinstance(out, tuple) else (out, sr)
            if isinstance(wavs, (list, tuple)):
                wavs = wavs[0]
            w = wavs.detach().cpu().numpy() if isinstance(wavs, torch.Tensor) else np.asarray(wavs)
            w = np.squeeze(w)
            return w.astype(np.float32), int(rate)
        except Exception as e:  # try next payload shape
            last = e
    raise RuntimeError(f"decode failed for all payload attempts: {last!r}")
