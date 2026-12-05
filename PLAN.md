# lzai-tts nano — plan

**Goal:** train a tiny (~1M params, English, single voice) TTS model **from scratch** by
**distilling local Libra-TTS** (307M), reusing the frozen Qwen3-TTS-12Hz codec decoder for
waveform output. Evaluate as a **parameter-scaling ladder: 100k → 300k → 1M → 3M**.

Background reading: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) (Libra's recipe,
our measured local RTFs). This project is literally Libra's recipe applied one level down:
Qwen3-TTS → (SVD + distill + GRPO) → Libra → **(distill + rejection sampling) → nano**.

## Scope

| In | Out |
|---|---|
| English only, one voice (Libra `nina`, calm baseline) | multilingual, styles, cloning |
| short declarative sentences (≤ ~12 s) | paragraphs, long-form prosody |
| AR transformer over codec tokens, ~1M trainable params | training the 114M codec decoder |
| teacher = local Libra-TTS generating clean labels | real-world noisy audio |
| WER + listening as success criteria | MOS/UTMOS (maybe later) |

**"1M params" convention** = trainable LM only; the frozen Qwen3-TTS codec decoder (114M) is
infrastructure — the same convention HF's model table uses for small TTS comparisons.

## Environment (as of Dec 2026)

- `~/torch_env`: Python 3.12, torch 2.6.0+cu124, `libra-tts[cuda,ja]`, `qwen-tts`,
  `faster-whisper`, `piper-phonemizer` (bundled espeak-ng data — no system espeak-ng needed).
- GPU: GTX 970M (sm_52, bf16 emulated → train in fp32). Teacher synth ≈ 1× realtime.
- Model artifacts: Libra in HF cache; tokenizer → `models/Qwen3-TTS-Tokenizer-12Hz` (682 MB).

## Architecture (nano)

AR transformer over **frames** (12.5 frames/s). Sequence = `[BOS] phonemes [SEP] frames…`.
Each frame = one code per modeled codebook group; prediction is **frame-parallel,
conditionally-independent heads** (group 0 first; groups 1–3 optional heads). Unmodeled
groups 4–15 are filled at decode time with per-group **mean codes** from the training corpus.
The frozen tokenizer decoder turns the 16×T grid into 24 kHz audio.

Token space: chars/phones have their own table; audio vocab per group = observed max code
**+ 1 (EOS=0, codes shifted by +1)** — note the tokenizer's *first* quantizer may be a
"semantic" codebook of size 4096 while the rest are 2048; we **auto-detect vocab from the
corpus** instead of trusting configs.

Shared low-rank vocabulary interface (input table `(V·g)×r`, per-group in/out adapters) is
what makes even 100k possible; at 1M it costs ~30% of the budget instead of ~90%.

Variant ladder (params are checked and printed at startup, adjusted once vocab is known):

| variant | d | layers | heads/kv | ffn | emb rank | groups |
|---|---|---|---|---|---|---|
| nano100k | 64 | 2 | 4/1 | 128 | 16 | 1 |
| nano300k | 96 | 3 | 6/2 | 256 | 32 | 1 |
| nano1M | 96 | 5 | 6/2 | 384 | 64 | 1 |
| nano3M | 192 | 6 | 8/4 | 512 | 128 | 4 |

Training: AdamW, cosine LR with warmup, label smoothing 0.1, fp32, CE on frame positions.
Sampling: temperature + top-k, **EOS + length cap** `1.5 × (chars / 13.8 cps) × 12.5` (the
13.8 cps constant is taken from Libra's own config.json for English).

## Data pipeline

```
text list ──Libra synth──> 24kHz wav ──Qwen3-TTS-Tokenizer-12Hz──> codes (16,T)
   data/corpus.jsonl + data/corpus/*.npz  (resume-safe, keyed by id)
python -m nano.data prepare   → vocab.json + mean_codes.npy + data/frames.pt + split.json
```

Text sources: `data/seed_texts_100.txt` (self-written, smoke tests); scale-up: LJSpeech
metadata transcripts (~13k sentences → ~30–35 h teacher audio) or any clean English corpus.

## Phases

- **P0 — tokenizer round-trip** ✅ gate: encode `samples/hello_cuda.wav`, decode, listen.
  `python scripts/test_tokenizer_roundtrip.py`
- **P1 — smoke corpus** (~100 sentences): `python scripts/make_teacher_corpus.py
  --texts data/seed_texts_100.txt` (≈ 25 min on GPU).
- **P2 — overfit test**: `nano.train --overfit 16` on nano100k; gate = the 16 utterances
  reproduce near-exactly (loss → ~0). If not, the model/data is broken, not the budget.
- **P3 — ladder**: train all four variants on the smoke corpus, then on the full corpus for
  nano1M + nano3M. Expected wall time: minutes–hours per run on the 970M.
- **P4 — evaluate**: `nano.sample` → wav for held-out 200 + OOD set; `nano/eval_wer.py`
  (faster-whisper base.en on CPU). Deliverable: **WER vs params table + samples/**.
- **P5 — (optional) rejection sampling**: resynthesize training texts ×4 with different
  seeds, ASR-filter, retrain best variant on winners (our cheap stand-in for GRPO).

## Success criteria

1. P2 overfit reaches near-zero CE and audio round-trips audibly.
2. nano1M held-out WER < ~25% at first attempt (target < 15% after tuning) → "intelligible".
3. The scaling table shows a clean monotone WER-vs-params curve (this is the publishable
   artifact even if 100k hums along at 40%).

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| semantic quantizer = 4096-code vocab blows the budget | auto-detect vocab; low-rank shared table; ladder absorbs the finding |
| first-quantizer "semantic" stream may be less predictable than acoustic 0 | we model whatever is group 0 as emitted by the encoder; report per-group loss |
| tiny model rambles / never emits EOS | hard length cap + forced-EOS at cap (Libra uses the same cps-prior idea) |
| qwen-tts encode() API shape unknown until installed | defensive wrapper in `nano/tokenizer.py`, P0 round-trip gate |
| teacher corpus too small → OOD wobble | report smoke-corpus numbers separately from full-corpus |
| Maxwell GPU quirks (bf16, compile) | train fp32; Libra already runs eager fine (measured) |

## Repo layout

```
PLAN.md, README.md
docs/TECHNICAL_REPORT.md      # Libra analysis (done)
scripts/                      # corpus builder, tokenizer round-trip test, bench
nano/                         # text, tokenizer wrapper, data prep, model, train, sample, eval
data/                         # corpus + vocab artifacts (gitignored except seed texts)
models/                       # downloaded tokenizer + training runs (gitignored)
samples/                      # listening samples (tracked)
```

## Log

- 2026-12-05: Libra installed + benchmarked on GTX 970M (see report §7); 1M-param scope
  chosen over 100k after budget analysis; scaffold + P0/P1 scripts committed; tokenizer
  encoder downloaded.
