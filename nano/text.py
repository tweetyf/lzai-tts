"""English text -> phoneme string, via piper_phonemize or phonemizer (espeak-ng).

Both backends ship their own espeak-ng data, so no system install is needed if
`piper-phonemize` or `espeakng-loader` is installed. Output is a single string of
IPA symbols separated by single spaces; char-level vocab is built from these.
"""

from __future__ import annotations

import re
import unicodedata

# IPA letters/diacritics + espeak stress markers + word boundary + space.
_ALLOWED = re.compile(r"[^ˈˌːθðʃʒŋæɐɑɒɔɕðɛɜɣɪʎøɹɚɛɝʊʌʒχβçɡɫɯɥʁʃʰʷ̃ˑa-zɒɤɘɞɶʌ0-9 #_]")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"\s+", " ", s).strip()
    return "".join(ch for ch in s if _ALLOWED.match(ch))


def _piper(text: str) -> str:
    from piper_phonemize import phonemize_espeak

    words = phonemize_espeak(text, "en-us")[0]
    return " ".join(w for w in words if w)


def _phonemizer(text: str) -> str:
    from phonemizer import phonemize

    out = phonemize(
        text,
        language="en-us",
        backend="espeak-ng",
        strip=True,
        preserve_punctuation=False,
        njobs=1,
    )
    return out[0] if isinstance(out, list) else out


_BACKENDS = (("piper", _piper), ("phonemizer", _phonemizer))
_active: list[str | None] = [None]


def phonemes(text: str) -> str:
    """Return IPA phoneme string for English text. Raises RuntimeError if no backend."""
    if _active[0] is None:
        for name, fn in _BACKENDS:
            try:
                _norm(fn("hello world"))
                _active[0] = name
                break
            except Exception:
                continue
        if _active[0] is None:
            raise RuntimeError(
                "no espeak-ng backend found. Tried: pip install piper-phonemize "
                "or pip install phonemizer espeakng-loader (or apt install espeak-ng)"
            )
    fn = dict(_BACKENDS)[_active[0]]
    return _norm(fn(text))


def backend() -> str:
    phonemes("")  # trigger probe
    return _active[0] or "?"


if __name__ == "__main__":
    import sys

    print(backend(), "->", phonemes(" ".join(sys.argv[1:]) or "Hello, this is a test."))
