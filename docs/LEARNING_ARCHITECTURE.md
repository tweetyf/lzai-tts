# How nano-TTS Works — a Q&A Walkthrough

*Learning notes for the lzai-tts project, Dec 2026. Companion to `docs/TECHNICAL_REPORT.md`
(the teacher model) and `PLAN.md` (the experiment plan). All numbers are from this repo's
own measurements, on the 22 h LJSpeech-distilled corpus.*

---

## Q1. How does the *tokenizer* work in a TTS model?

A TTS model cannot emit raw waveform — 24 000 samples/s is far too much to predict
one-by-one. A **neural audio codec** compresses audio into discrete tokens that behave
like a vocabulary. Ours is `Qwen3-TTS-Tokenizer-12Hz` (frozen, wrapper in
`nano/tokenizer.py`):

```
waveform (24 kHz)                     12.5 frames/s, 16 codes each
  ~24 000 floats/s   ──encoder──►  continuous vectors ──RVQ──►  16 ints/frame ──decoder──►  waveform
                                  (one per 80 ms)    (codebooks)   (each 0..2047)            (24 kHz)
```

- **Encoder**: a strided conv net summarizing ~80 ms of audio into one continuous vector
  per frame → **12.5 frames/s** (hence "12Hz"; `T = seconds × 12.5`).
- **Residual Vector Quantization (RVQ)**: codebook 0 finds its nearest of 2048 entries,
  *subtracts* it, and passes the leftover residual to codebook 1, which quantizes that
  residual... through 16 codebooks. Each group therefore means something different:
  **group 0 ≈ coarse sketch** (which phoneme/prosody), later groups = refinements,
  down to fine acoustic texture at group 15.
- **Decoder** (~114M params, our frozen "infrastructure"): 16 codes per frame → 24 kHz audio.

**Why the coarse→fine ordering matters.** Dropping late groups degrades quality gradually;
dropping early groups destroys intelligibility. Our oracle experiment (keep real codes
0..n-1, fill the rest with each group's most-frequent code, then decode + ASR):

| modeled groups | 1 | 2 | 3 | **4** | 8 |
|---|---|---|---|---|---|
| WER | 85% | 62% | 38% | **0%** | 0% |

So every nano variant models **groups 0–3**; groups 4–15 are filled with per-group mode
codes (`data/mean_codes.npy`) — muffled but intelligible.

**Bitrate sanity check**: 12.5 frames/s × 16 codes × 11 bits = **~2.2 kbps**, vs 384 kbps
for an MP3 of the same audio — ~170× compression. The LM only has to predict 2050-way
tokens 12.5 times per second, not 24 kHz amplitudes.

---

## Q2. How does the data flow work (text → model → speech)?

We are **distilling** Libra-TTS (the teacher, too large to train here) into a tiny
student; since Libra only exposes text→audio, it becomes our data factory.

```
OFFLINE (once):
  text ──Libra-TTS──► wav ──tokenizer.encode──► (T,16) uint16 codes     scripts/make_teacher_corpus.py
       (nina voice)          corpus-libra-ljs/*.npz + corpus.jsonl        → 11,761 utts / 22.2 h

PREPARE (nano/data.py prepare):
  text ──espeak-ng──► IPA phonemes ──char2id──► LongTensor (≤176)        43-phone vocab (n_text=50)
  codes (T,16) ──+2 shift, delay pattern──► D: LongTensor (T+16, 16)    ids: 0=EOS, 1=DPAD, code→code+2
  + vocab.json / mean_codes.npy / split.json (95/5) / refs.tsv

TRAIN (nano/data.py collate + nano/train.py):
  [PAD…] phonemes [SEP]  |  D₀ D₁ … D_{S-1}          one transformer sequence
   └── left-padded to LTEXT=176 ──┘   └── input rows   targets = rows shifted by 1
                                        0..S-2         SEP → D₀, D_p → D_{p+1}
  loss = cross-entropy per column-head at every audio position (+ SEP's one target)

INFER (nano/sample.py):
  text → phonemes → pad → forward from *empty audio prefix* (SEP generates D₀)
  → AR loop: sample next row until column 0 says EOS (+3-row flush), capped by
    a length prior: 1.5 × (phones / 15.2 phones/s) × 12.5 rows
  → UN-delay the rows → (T,16) grid, groups 4–15 = mean codes
  → tokenizer.decode ──► 24 kHz wav          (frozen decoder does the "synthesis")

EVAL (nano/eval_wer.py): wav ──faster-whisper──► transcript ──► WER vs refs.tsv
```

Two bookkeeping rules that cost real debugging days (both measured, see `PLAN.md` log):

1. **Fixed window + left-padding.** RoPE makes attention sensitive to where phonemes sit
   relative to the audio start. With batch-variable or right-padded text, teacher-forced
   accuracy depended on batch layout (CE 0.11 at batch-16 vs 3.79 at batch-1 on *identical*
   data — the model had memorized padded positions, not the mapping). Left-padding to a
   constant `LTEXT=176` makes "text ends at position 175, audio starts at 176" a physical
   invariant of every sequence, in training and inference alike.
2. **SEP predicts row 0.** The next-item shift happens *across* the modality boundary:
   the last text token carries the audio-generation job. Inference starts from text alone
   — no start-of-audio token, and no "never trained to produce the first frame" trap.

---

## Q3. How is the architecture built?

A small causal decoder-only transformer + **one output head per modeled group**
(`nano/model.py`, nano1M = 0.883M trainable params):

```
  row emb h_p = Σ_g Wg_in · E_g[id]         text: char emb          d=96, 6 layers,
  ┌────────────────────────────────────────────┐                    GQA 6q/2kv heads,
  │  causal self-attention (RoPE)              │                    FFN 384, fp32,
  │  + feed-forward, residuals, RMSNorm        │  ×6                dropout 0.1
  └────────────────────────────────────────────┘
        h_p (96-d) ──► head g₀   head g₁   head g₂   head g₃   (4 × 2050 logits)
```

**The parameter trick — shared low-rank vocabulary.** A naive embedding+output-projection
for 4×2050 codes costs 4×2050×96×2 ≈ 1.6M params — *twice the whole model*. All groups
instead share one `(ΣV_g) × rank` table (rank 32 for nano1M) with tiny per-group
adapters. Rank is the ladder's budget knob: rank 8 → 0.126M, 16 → 0.370M,
32 → 0.882M, 64 → 2.477M. The heads learn *which direction in rank space* each code
means, rather than owning a private 96-d vector each.

**The delay pattern — why 4 independent heads can work.** Sampling all 4 groups from the
same hidden state assumes conditional independence, which is false (group 1 depends on
group 0). The MusicGen fix shears the grid: column g lags by g rows, turning the within-
frame dependency into a time dependency the AR model handles naturally:

```
 true frame codes c[t,g]        delay matrix D[p,g] = c[p-g,g]     (input row p)
 t0: g0 g1 g2 g3                p0:  c0g0   PAD    PAD    PAD      ← DPAD while p<g
 t1: g0 g1 g2 g3                p1:  c1g0   c0g1   PAD    PAD
 t2: g0 g1 g2 g3                p2:  c2g0   c1g1   c0g2   PAD
                                 p3:  c3g0   c2g1   c1g2   c0g3
                                 ...
                                 p≥T: column 0 turns EOS first, the rest follow
```

Row p+1's column g₁ is predicted *after* row p exposed column g₀ of that same frame —
head g₁ never guesses group 0 blindly. (Measured effect: drift on two overfit utterances
went WER 277% → 62% from the delay pattern alone; the full fix chain reached 8.67%.)

**Stopping is engineered, not only learned.** The sampler structurally masks impossible
ids (DPAD past its diagonal, EOS in columns > 0, EOS before ~35% of the length cap),
and stops on **column-0 EOS + a 3-row flush** so the lagging columns finish their final
frames. The length cap uses corpus-measured speech rate (15.2 phones/s), not the model.

**Where the ~1M params go**: the shared vocab interface dominates (~53%+); the 6×96-d
trunk is ~350k. Per-group loss curves (`models/runs/*/loss.png` right panel) show all
four heads tracking each other — the shared interface works as intended. (The apparent
"loss plateau" in overfit runs was the SEP→row₀ position: predicting the *exact first
frame from text alone* is near-irreducible when the teacher had many renditions per
sentence.)

---

## Q4. Is this similar to a transformer LLM? Does it have attention? What differs?

Yes — it's a genuine GPT-style decoder-only LM at ~1/8000th scale. A text-LLM engineer
would recognize most of `nano/model.py`:

| Component | nano1M | Llama-class LLM |
|---|---|---|
| Attention | causal multi-head self-attention, 6 heads | same, 32+ heads |
| KV trick | GQA: 6 query heads share 2 KV heads | same technique |
| Positions | RoPE | same |
| Blocks | pre-norm → attn → FFN(384) → residuals ×6 | same recipe, ×32 |
| Objective | next-thing cross-entropy, label smoothing, AdamW + cosine | same |
| Inference | temperature + top-k, teacher forcing in training | same |
| Tokenizer | discrete ids from a learned compression (RVQ) | BPE ≈ text analogue |

Text and audio rows sit in **one stream**, so cross-modal attention *is* the
text→speech conditioning — no separate encoder.

The real differences:

1. **4 tokens per step, not 1.** Each time step emits 4 parallel logits (one head per
   codebook column); the delay pattern repairs the conditional-independence lie. This is
   the defining feature of codec LMs (VALL-E, SoundStorm, MusicGen); text LLMs have no
   analogue.
2. **Factorized, shared vocabulary.** A full V×d embed + softmax at 4×2050×96 would be
   180% of the budget. The shared low-rank interface is a miniature cousin of real-LLM
   tricks (weight tying, adaptive softmax, AECA-style compact embeddings) — here it is
   not an optimization nicety but survival.
3. **Conditional, not completion.** Text positions carry loss *only at SEP*: the model
   reads text but never generates it. TTS is "always continue after a prompt"; text LLMs
   train as unconditional completers. Text tokens are raw espeak IPA phones (50-symbol
   vocab), not learned BPE.
4. **Position layout is a correctness constraint**, not an implementation detail —
   see Q2.1 (the codec decoder downstream punishes position drift; text LLMs forgive it).
5. **Stop rule + length prior are engineered** (structural masks, EOS-with-flush,
   duration prior from corpus stats). A text LLM just waits for EOS.
6. **A step buys time at a strange exchange rate**: 1 step = one 80 ms frame (~44 bits of
   heavily redundant audio); ~60 steps synthesize ~5 s. Cheap per step; the whole model
   runs fp32 on a 2014 Maxwell GPU because the sequences are ~300 long — we recompute the
   full prefix per step (no KV-cache), skip flash-attention, bf16, MoE and speculative
   decoding. None change the theory; they are infra this project budgets away.

**Lineage for the mental shelf**: VALL-E (2023) established AR-over-codec-tokens TTS;
MusicGen (2023) contributed the delay pattern; "TTS is language modeling" (phoneme
conditioning) completes the trio. nano = that architecture squeezed under a 1M parameter
budget with a shared low-rank vocab — and the experiment is precisely how much of the
recipe survives.

---

## Q5. sanoTTS ships an iSTFT decoder, we ship the Qwen3-TTS codec decoder — what's the fundamental difference?

Two axes: **what the interface between "model" and "audio" is made of**, and **where the
learn/physics boundary sits**.

**Axis 1 — the input contract: discrete symbols vs. continuous spectrum.**

| | Qwen3-TTS codec decoder (ours) | sanoTTS iSTFT decoder |
|---|---|---|
| Input | **16 streams of integer tokens** (12.5 frames/s × 16 groups × 2048-way codebook) | **Continuous feature map** — teacher's 192-d latent (piperlite), or mel-100 (nano lineage) |
| Nature | a **lossy quantized bottleneck**: ~1,800 bit/s, hard information ceiling, fixed 80 ms timing grid | smooth and dense, essentially no bottleneck — every real value survives |
| Consequence | anything that can *emit tokens* (our 0.88M LM, Libra's 307M LM, an LLM) drives it — "speech as text" | only something that can *regress* that exact latent/spectrum drives it — the interface is a contract with one teacher's geometry |

This is the deep one. The codec decoder is the **synthesis half of an autoencoder**: its
whole job is to *hallucinate the fine detail quantization threw away*, from 11 sampled
bits per frame (trained adversarially, so "plausible" beats "exact"). The iSTFT vocoder
is a **renderer**: given a nearly-complete spectrum it only reconstructs phase +
resynthesizes. Much less to learn — and much less generality.

**Axis 2 — learn vs. physics: iSTFT is free, exact math.**

- iSTFT decoder: the network predicts ~N magnitudes (+ phase) per frame; the
  spectrum→waveform step is the **fixed, parameter-free** inverse Fourier transform.
  The basis functions (sinusoids) are *known physics*, so the learned part collapses to
  47k–1M params — their harmonic+noise stack is literally learned excitation parameters
  fed into classic signal synthesis.
- Codec decoder: no fixed basis at all — *every* structural decision (frame rate,
  codebook geometry, 1→1920 upsampling, fine texture) lives in weights. Hence 114M
  params / ~680 MB doing the same job.

So the trade is: **sanoTTS spends its parameter budget where physics is unknown (the
LM-side prediction) and gets resynthesis for free; the codec route spends most of its
budget on resynthesis and gets a trivially samplable LM interface in exchange.**

**What each choice makes easy or hard:**

1. *Codec route (us)*: LM target = cross-entropy over 2048 ids — samplable,
   temperature-tunable, RL-able (Libra's GRPO), exposure-bias-attackable (delay
   pattern), compactly storable. Sampling *is* stochastic, so fricatives/noise come
   out naturally. Cost: a 680 MB infrastructure floor — nano's honest "tiny" claim is
   3.4 MB model + 680 MB infrastructure.
2. *iSTFT/latent route (sanoTTS)*: whole voice fits in 187 KB–9 MB, real-time on one
   CPU thread / an ESP32. Cost: **regression to the mean** — the network predicts the
   *expected* spectrum, and the mean of fricative noise is a dull whistle; that is
   architectural, unfixable by training, hence their teacher-calibrated sibilant noise
   injection patch. The codec route never has this problem: the decoder can't average,
   the tokens already carry the choice. And the student is locked to one teacher's
   latent space — why sanoTTS ships 1 voice/1 accent per model while Libra does
   16×8×12 through the same frozen decoder.

**The punchline connecting to our oracle experiment**: groups 0–3 carry all
intelligibility, 4–15 mean-fill fine — i.e. most of the 16-stream contract is acoustic
*texture*. sanoTTS, from the opposite direction, kept exactly that information
(spectral envelope + excitation) and synthesized the texture classically. Same
conclusion, opposite constructions: **below ~2M parameters, paying 114M params to
discretize-and-rebuild the texture is the wrong trade.**

---

## Q6. What is WER and how do we measure it?

**WER (Word Error Rate)** is the standard TTS *intelligibility* metric: what fraction of
words does a mechanical listener get wrong when transcribing the generated audio?

$$WER = \frac{S + D + I}{N}$$

the minimum word edits (S=substitutions, D=deletions, I=insertions) between the ASR
transcript and the reference text, over N reference words. It's Levenshtein distance at
word level — the DP table in `nano/eval_wer.py`. I count double-sided: this is why WER
can exceed 100% (our old 117% run rambled extra words).

Our pipeline (`scripts/eval_run.sh` → `nano/eval_wer.py`):

1. `nano.sample` free-runs the model on 50 held-out val sentences (`data/eval_texts.txt`).
2. **faster-whisper base.en** (CPU int8, `language="english"`, beam 1) transcribes each
   wav — whisper is the mechanical listener.
3. Normalize both sides: lowercase, curly→straight apostrophes, all other punctuation
   stripped — so casing/punctuation never count as errors.
4. Headline number is **corpus-level**: total errors / total ref words (word-weighted,
   e.g. 865 words across the 50 utts), not the mean of per-utt WERs.

Caveats we treat as known (the sanoTTS eval-honesty lesson in practice):

- **WER sees intelligibility, not quality/naturalness** — it literally cannot hear the
  "fuzzy" complaint; a muffled but correctly-pronounced sentence scores ~0. UTMOS or
  ears cover that axis; WER never will.
- **Proxy of a proxy**: whisper base.en has its own errors (numbers-as-digits confusions)
  — a floor of ~1–3% exists even for perfect audio, and *cross-paper comparisons need the
  same judge* (Libra's 1.64% used Qwen3-ASR on Seed-TTS/CV3 sets, a different ruler).
- What we actually rely on is **paired comparison**: same 50 sentences, same judge, same
  normalization, only the model changes — deltas (117% → 35.6%) are trustworthy even when
  the absolute is not.

## Q7. Libra gets WER 1.64%, we got 35.6% — does scaling to 3M close the gap?

Direction: almost certainly yes; magnitude: only a fraction of the gap. The gap is
**three axes multiplied**, not one:

| axis | us (nano1M) | Libra | ratio |
|---|---|---|---|
| params | 0.88M (Run B: 2.48M) | **307M** | 124× |
| teacher data | 22 h | 9,000+ h | 400× |
| polish | none | GRPO RL on ASR reward | the last ~10% |
| init | scratch | SVD surgery from a 1.7B teacher | — |

Plus the ruler differs: their 1.64% = Qwen3-ASR over Seed-TTS/CV3 test sets; our 35.6% =
whisper base.en over 50 LJSpeech sentences. Only in-project paired numbers are
trustworthy (Q6).

Why the *direction* is near-certain: train≈val loss (zero overfit gap → capacity-starved),
the best-of-4 oracle probe (35.6→27.9%, ruling out sampler-only causes), and WER lives
entirely in groups 0–3 — exactly what extra capacity sharpens. Why the *magnitude* is
sub-linear: the usual scaling law, roughly WER ∝ params^(−α) with α ≈ 0.3–0.5 in this
regime — Run B's ×2.8 params buys ×~0.6, i.e. an honest expectation of **~22–30%**, not
single digits; single digits would need ×30–100 params, which is out of reach on 4 GB
VRAM. That's the same curvature the case study (docs/CASE_STUDY_SANOTTS.md) shows from
sanoTTS's side: the frontier advances ~60× out in size.

Decision rule attached to Run B: WER ~20–28% ⇒ capacity scaling confirmed → combine
axes (bigger + 4× corpus + groups 8). WER barely moves (~33%+) ⇒ 22 h saturates what
params can buy → the corpus becomes *the* justified lever. Either outcome kills one
hypothesis — which is the point.

---

## One-sentence summary of it all

The system is one idea at three scales — **predicting the next step under a fixed
position convention**: the codec compresses 40M samples/h into 1.6M codes/h; the
0.88M-param LM learns P(next delay-row | text + past rows) in LLM style (val CE 7.63 =
uniform; at 22 h/322k steps: g0 1.15, g1 2.55, g2 3.07, g3 3.68 per group on unseen
sentences); the
frozen decoder turns rows back into waveform — so the only thing that must *learn*
anything is the tiny LLM-shaped part, which is exactly what makes the WER-vs-parameter
ladder the scientific heart of this project.

---

## Q8. ASR/TTS "encoders" vs real-time speech-transmission encoders (Opus etc.) — what's the difference?

Both compress audio and both throw information away — but they optimize for
**opposite objectives**. Three axes separate them.

**1. Who consumes the output.**
- Transmission codecs (Opus, AAC, AMR/EVRC) serve a *human ear*: perceptual coding,
  psychoacoustic masking, keep everything audible, delete what the ear can't punish.
  A sneeze and a syllable are equal-rights signals. Goal: reconstruct waveform ≈
  original at lowest audible bitrate.
- Neural speech codecs (our Qwen3-TTS-12Hz, EnCodec/SoundStream under VALL-E-style
  models) serve a *language model*: they deliberately preserve phonetic content,
  prosody, speaker identity, and discard whatever doesn't help next-token prediction
  — which turns out to be most acoustic fine detail. That is *why* §Q1's group
  hierarchy exists and why groups 0–3 + mean-fill still decoded to 0 % oracle WER:
  the RVQ was trained (reconstruction + GAN, semantic variants add a distillation
  loss) so that later codebooks are nearly-optional detail layers.

Analogy: transmission codecs are JPEG for the ear; TTS codecs are "sketch the
sentence so an artist (the decoder LM) can finish it."

**2. Invertible vs generatable.** A transmission codec must be *invertible* —
signal statistics, near-Shannon, every frame reconstructable including noise. A TTS
codec must be *modelable* — the codes are categorical samples from a learned
quantized latent an LM can autoregress over. LM-friendliness forces choices
transmission coders never make: very low frame rate (12.5 Hz), small codebooks
(2048 — our whole ladder lives in that space), and monotone group importance (our
delay-pattern g0–3 trick only works because importance is ordered).

**3. Operating regime.**

| | transmission codec | TTS/ASR codec |
|---|---|---|
| latency | ~5–26 ms hard, per-frame streaming | offline/batch fine |
| packet loss | central (FEC, PLC, DTX) | irrelevant |
| rate | adaptive 6–510 kbps (Opus) | fixed by architecture |
| channel | noise/echo/3G artifacts — must be robust | clean studio audio — trained to ignore |
| loss | perceptual distortion, ETSI tests | reconstruction + GAN + distillation |

One conflation to unwind: classic ASR (whisper) has *no learned PCM encoder at all* —
its front end is log-mel spectrograms, fixed DSP; "encoder" there means the
transformer's spectrogram→representation half. A learned PCM→codes quantizer is
specifically a *generative* thing.

Where the worlds touch: carriers are now shipping semantic/NeuralTTS-style codecs
for transmission — send 1–3 kbps of linguistic skeleton, hallucinate the voice at
the receiver — which is exactly our nano synthesizing a full voice from 4 groups +
mean-filled residuals. Same failure mode too: it is precisely the discarded groups
that cost us the zh tone tax measured 2026-12-15 (teacher zh codes mean-filled =
6.36 % CER vs 2.69 % full-code floor — tones rode in the discarded residual
groups). The tone-probe question "what is safe to throw away?" is literally the
rate–distortion question transmission coders always asked, with an LM as the
distortion metric instead of an ear.
