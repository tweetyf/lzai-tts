"""Quick RTF benchmark and sample generation for Libra-TTS (lzai-tts study)."""
import time
from pathlib import Path

import soundfile as sf

from libra_tts import LibraTTS

OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)

try:
    tts = LibraTTS()  # auto: mlx > cuda > onnx; compiles layers on linux
    engine = "auto"
except Exception as e:  # torch.compile can fail on old GPUs (e.g. Maxwell)
    print(f"auto init failed ({e!r}), retry compile=False")
    tts = LibraTTS(compile=False)
    engine = "auto (eager)"

t0 = time.perf_counter()
audio = tts.synthesize("Hello world.")  # warmup
warm = time.perf_counter() - t0
dur = len(audio) / 24000
print(f"warmup: {dur:.2f}s audio in {warm:.2f}s -> {dur / warm:.2f}x realtime\n")

cases = [
    ("hello_nina_en.wav", "Some days, the smallest moments are the ones we remember.", dict(voice="nina")),
    ("secret_nina_whisper.wav", "It can keep a secret.", dict(voice="nina", style="whispering")),
    ("aliya_zh.wav", "今天天气很好，我们去公园散步吧。", dict(voice="aliya")),
    ("omar_de.wav", "Guten Morgen! Wie geht es dir heute?", dict(voice="omar", lang="de")),
    ("bob_punjabi.wav", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?", dict(voice="bob")),
]
for name, text, kw in cases:
    t0 = time.perf_counter()
    audio = tts.synthesize(text, seed=0, **kw)
    wall = time.perf_counter() - t0
    dur = len(audio) / 24000
    sf.write(OUT / name, audio, 24000)
    print(f"{name:28s} {dur:5.1f}s audio in {wall:5.1f}s -> {dur / wall:5.2f}x rt")

para = ("Libra TTS reads text in sixteen languages. Numbers, dates and times "
        "like 3:47 pm or $1,234.56 need no preprocessing. It can keep a "
        "secret, tell a bedtime story, or narrate a documentary. Some days, "
        "the smallest moments are the ones we remember. Tomorrow? Light rain, "
        "with a high of eighteen degrees.")
t0 = time.perf_counter()
audio = tts.synthesize(para, seed=0, voice="jon", style="documentary")
wall = time.perf_counter() - t0
dur = len(audio) / 24000
sf.write(OUT / "long_documentary_jon.wav", audio, 24000)
print(f"{'long_documentary_jon.wav':28s} {dur:5.1f}s audio in {wall:5.1f}s -> {dur / wall:5.2f}x rt")
