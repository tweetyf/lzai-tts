"""English text -> phoneme string (IPA), espeak-ng powered.

Primary backend: the `espeakng-loader` wheel's libespeak-ng via ctypes -- no system
binary needed. Fallbacks: piper_phonemize, phonemizer (both need their own setup).
espeak_TextToPhonemes() returns ONE clause per call and advances the text pointer;
we loop until it returns NULL. Output ids WORD_PAUSES as '_' which we map to spaces.
"""

from __future__ import annotations

import ctypes
import re
import unicodedata

_ALLOWED = re.compile(
    r"[0-9 a-z\u0250-\u02af\u02b0-\u02ff\u0300-\u036f\u00e6\u00f0\u0259"
    r"ˈˌːθðʃʒŋæɐɑɒɔɕɛɜɣɪʎøɹɚɝʊʌʒχβçɡɫɯɥʁʰʷ̃]"
)

# --- bilingual routing (2026-12-15, zh campaign; user call: HANZI-AS-TOKEN) ---
# English -> espeak IPA (unchanged). Chinese -> the Hanzi themselves, one token
# per character: the teacher's own front-end G2Ps Hanzi, so the LM is fed the
# exact string the teacher reads and learns char->codes (tones included) itself.
# Cost: +~3k embedding rows, capped corpus-side by zh_texts.py's coverage filter.
# Each string is prefixed with a language token: '<' = en, '>' = zh. Both chars
# are outside _ALLOWED, so they are guaranteed dedicated vocab entries.
_CJK = re.compile(r"[㐀-鿿]")
LANG_PREFIX = {"en": "<", "zh": ">"}
_ZH_KEEP = set("，。！？、；：“”‘’（）0123456789%°×")


def lang_of(text: str) -> str:
    return "zh" if _CJK.search(text) else "en"


def _norm_zh(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", "", s)
    return "".join(c for c in s if "㐀" <= c <= "鿿" or c in _ZH_KEEP)


def _norm(s: str) -> str:
    # espeak IPA mode joins phonemes within a word with '_' (e.g. m_ˈɔːɹ_n_ɪ_ŋ);
    # drop the joiners so each char IS one phoneme, and keep ' ' as the word boundary.
    s = unicodedata.normalize("NFC", s).replace("_", "")
    s = re.sub(r"\s+", " ", s).strip()
    return "".join(ch for ch in s if _ALLOWED.match(ch))


class _Espeak:
    def __init__(self) -> None:
        import espeakng_loader as L

        self.lib = L.load_library()
        if self.lib is None:
            raise RuntimeError("libespeak-ng from espeakng-loader failed to load")
        self.lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.espeak_Initialize.restype = ctypes.c_int
        self.lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        self.lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        self.lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        rate = self.lib.espeak_Initialize(2, 0, L.get_data_path().encode(), 0)  # AUDIO_OUTPUT_RETRIEVAL
        if rate < 0 and rate != -1:
            raise RuntimeError(f"espeak_Initialize failed: {rate}")
        if self.lib.espeak_SetVoiceByName(b"en-us") != 0:
            raise RuntimeError("espeak voice en-us unavailable")

    def phones(self, text: str, voice: bytes = b"en-us") -> str:
        if not text.strip():
            return ""
        if voice != getattr(self, "_voice", b"en-us"):
            if self.lib.espeak_SetVoiceByName(voice) != 0:
                raise RuntimeError(f"espeak voice {voice!r} unavailable")
            self._voice = voice
        t = ctypes.c_char_p(text.encode("utf-8"))
        ptr = ctypes.cast(ctypes.pointer(t), ctypes.POINTER(ctypes.c_char_p))
        # mode 0x02 = IPA phonemes; high byte = separator inside words ('_'),
        # words separated by ' '. One clause per call until the pointer is NULLed.
        mode = ord("_") << 8 | 0x02
        parts: list[str] = []
        while ptr[0]:
            out = self.lib.espeak_TextToPhonemes(ptr, 0, mode)
            if out:
                parts.append(out.decode("utf-8", "ignore"))
        return " ".join(parts)


_espeak: _Espeak | None = None


def _backend_espeak_loader(text: str, voice: str) -> str:
    global _espeak
    if _espeak is None:
        _espeak = _Espeak()
    return _espeak.phones(text, voice.encode())


def _backend_piper(text: str, voice: str) -> str:
    from piper_phonemize import phonemize_espeak

    return " ".join(w for w in phonemize_espeak(text, voice)[0] if w)


def _backend_phonemizer(text: str, voice: str) -> str:
    from phonemizer import phonemize

    out = phonemize(text, language=voice, backend="espeak-ng", strip=True,
                    preserve_punctuation=False, njobs=1)
    return out[0] if isinstance(out, list) else out


# espeak voice names differ from the language labels piper/phonemizer expect:
VOICE_ESPEAK = {"en": "en-us", "zh": "cmn"}
VOICE_LABEL = {"en": "en-us", "zh": "zh"}

_BACKENDS = (("espeakng-loader", _backend_espeak_loader),
             ("piper", _backend_piper),
             ("phonemizer", _backend_phonemizer))
_active: list[str | None] = [None]


def phonemes(text: str) -> str:
    """Lang-prefixed IPA phoneme string; script decides the voice (Hanzi -> cmn).
    Probes backends once; raises if none work."""
    lang = lang_of(text)
    if _active[0] is None:
        for name, fn in _BACKENDS:
            try:
                _norm(fn("hello world", VOICE_LABEL["en"]))
                _active[0] = name
                break
            except Exception:
                continue
        if _active[0] is None:
            raise RuntimeError(
                "no espeak-ng backend found. pip install espeakng-loader "
                "(recommended) or piper-phonemize, or apt install espeak-ng"
            )
    if lang == "zh":
        return LANG_PREFIX["zh"] + _norm_zh(text)      # Hanzi pass-through, no espeak
    fn = dict(_BACKENDS)[_active[0]]
    voice = VOICE_ESPEAK[lang] if _active[0] == "espeakng-loader" else VOICE_LABEL[lang]
    return LANG_PREFIX["en"] + _norm(fn(text, voice)) if text.strip() else ""


def backend() -> str:
    phonemes("")  # trigger probe
    return _active[0] or "?"


if __name__ == "__main__":
    import sys

    print(backend(), "->", phonemes(" ".join(sys.argv[1:]) or "Hello, this is a test."))
