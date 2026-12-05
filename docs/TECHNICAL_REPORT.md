# Libra-TTS — Technical Report

*A study prepared for the lzai-tts learning project, Dec 2026.*

**Model:** [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) · **Code:** [ekambrar100/Libra-TTS](https://github.com/ekambrar100/Libra-TTS) · **License:** Apache-2.0
**Headline:** 16 languages, 8 voices, 0.3B parameters, faster-than-real-time on a laptop CPU/GPU; 1.64% English WER — lowest of the open models its author tested, at a fraction of the size of much larger baselines.

---

## 1. Executive summary

Libra-TTS is an **autoregressive language model over discrete speech codec tokens** — essentially "a small GPT that predicts audio tokens" — wrapped with a **residual-code predictor** and a **frozen neural codec decoder** that turns token streams into 24 kHz waveform.

The key fact, and the main lesson of this report: **Libra-TTS was not trained from scratch.** It is a *distillation* of a fine-tuned [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) teacher. The student was (a) **initialized from the teacher's own weights reduced by SVD**, (b) **post-trained on 9,000+ hours of teacher-generated speech**, and (c) **polished with online RL (GRPO)** scored by an ASR. This recipe — not architecture novelty — is why 0.3B parameters beat a 1.7B model.

Its 12 Hz codec (12.5 frames/s × 16 codebooks of 2048 entries) is inherited from Qwen3-TTS ("Qwen3-TTS-Tokenizer-12Hz"), and the student reuses the teacher's codec *decoder* unchanged.

---

## 2. What you get

| File | Contents | Precision | Size |
|---|---|---|---|
| `model.safetensors` | talker + residual-code predictor (≈307M params) | bfloat16 | 614 MB |
| `codec.safetensors` | Qwen3-TTS 12 Hz codec decoder (114M params) | fp32 head, fp16 body | 373 MB |
| `onnx/` | same three components as ONNX graphs (talker 1.11 GB, predictor 175 MB, decoder 456 MB) | float32 | 1.74 GB |
| `tokenizer.json` | Qwen3 BPE text tokenizer | — | 11.4 MB |
| `config.json` | full architecture/sampling spec (analyzed below) | — | 5 KB |
| `frontend/` | English lexicon + abbreviation list, Chinese rare-token list | — | — |

Three interchangeable runtimes: **MLX** (Apple silicon), **PyTorch + CUDA graphs** (NVIDIA ≥ RTX 20), **ONNX Runtime** (any CPU). The Python package (`libra-tts`) picks the first available. The repo layout mirrors this: `mlx_backend.py`, `torch_backend.py`, `onnx_backend.py`, plus `prompt.py` (chat-template construction), `frontend.py` (text normalization), `sampling.py`, `api.py`, `cli.py`.

---

## 3. Architecture (read from `config.json`)

### 3.1 Speech representation

| Property | Value | Meaning |
|---|---|---|
| `sample_rate` | 24,000 Hz | waveform output rate |
| `frame_rate` | 12.5 Hz | one audio "frame" per 80 ms |
| `num_code_groups` | 16 | 16 quantizer streams per frame (RVQ-style) |
| `codebook_size` | 2,048 | entries per codebook |
| `max_frames` | 1,200 | 96 s of audio per generation window |
| `decode_upsample_rate` | 1,920 | samples per frame = 24,000 / 12.5 ✓ |

So a 10-second utterance is 125 frames × 16 code groups. The per-frame bitrate works out to 16 × log2(2048) × 12.5 = **1,800 bit/s** — a strongly compressed representation that Qwen3-TTS's report claims preserves paralinguistic information ("semantic modeling of speech signals… lightweight non-DiT reconstruction").

### 3.2 The two LM components

| | Talker (main LM) | Predictor (residual codes) |
|---|---|---|
| Layers | 14 | 5 |
| Hidden | 2,048 | 1,024 |
| Attention | 16 heads × 128 dim, **GQA** with 8 KV heads | 16 heads × 128, GQA 8 KV |
| FFN | 6,144 | 3,072 |
| Vocab | 3,072 | 2,048 |
| RoPE θ | 1e6 | 1e6 |
| Role | consumes text + predicts **codebook-0** stream | conditioned on codebook-0, fills the **other 15 code groups** |

Inference per frame: talker samples one codebook-0 token; the tiny predictor then emits the 15 residual group IDs (with its own `sub_temperature`/`sub_top_k` sampling). This "big LM + tiny code-fill network" split is what makes generation cheap: only 12.5 big-LM steps per second of audio.

**Size sanity check (our own arithmetic, not from the card):** a *dense* 14×2048/6144 transformer would hold ≈530M params, but the ONNX talker graph is 1.11 GB fp32 ≈ **278M params**. The ≈half-size checkpoint is consistent with the card's claim that the talker is **low-rank (SVD-factorized)**: weight matrices are stored as rank-decomposed products. The predictor graph measures ≈44M.

### 3.3 Codec decoder (`codec` block)

A **transformer decoder, not a DiT and not a classic conv GAN vocoder**: 8 layers, hidden 512, 16×64 heads GQA, sliding window of 72 frames, upsample rates [8, 5, 4, 3] (product 480) plus two ×2 ratios → 1,920× upsampling per frame. 114M params, run in fp16 body / fp32 head. This is the Qwen3-TTS tokenizer's decoder shipped verbatim — Libra trains no decoder at all.

### 3.4 Conditioning: prompts are ChatML, not embeddings

`config.json` shows the prompt is built with the **Qwen3 chat-template tokens** (`im_start` 151644 / `im_end` 151645, `assistant` 77091, `user` 872) plus TTS specials `tts_pad/tts_bos/tts_eos` (151671–73). Conditioning tokens:

- **Voices** are *token IDs* (nina=3062 … sam=3071), not speaker embeddings.
- **Languages** are token IDs (2050–2071) with a per-language `chars_per_second` prior (13.8 for English, 4.3 for Chinese — used to normalize pacing, and to detect script-based language per sentence).
- **Styles are natural language**: 12 styles, each with 3 English phrases ("warm and gentle", "hushed, almost whispering"…), plus pace words ("slowly"/"quickly"). i.e., *instruct*-style control rides through the text channel, exactly like Qwen3-TTS CustomVoice.
- **22 non-verbal tags** are in the model's vocabulary: `<laugh>`, `<sigh>`, `<gasp>`, `<long pause>`, `<shout>`, …
- Codec specials include `think`/`nothink`/`think_bos`/`think_eos` (2154–57) — vestiges of the Qwen3-TTS reasoning-style interface, suggesting the sequence format keeps optional "thinking" segments.

Output filtering: `suppressed_code0: [2048, 3072]` masks the talker's logits so it can only emit real codebook-0 codes (0–2047) plus control IDs; language/voice tokens are **input-only**.

Default sampling (ship-to-run defaults): `temperature 0.5, top_k 50, repetition_penalty 1.05`, predictor `sub_temperature 0.5, sub_top_k 50`, `min_new_frames 2`. Note how *low* the temperature is — 0.5 with top-k 50 gives the stable, conservative readings the benchmark numbers reflect, at the cost of some expressiveness.

---

## 4. Training recipe

The card's "How it was made" is terse; the full pipeline, separating **documented facts** from **reasonable inference**:

### Stage 0 — the teacher ✅ documented
A fine-tuned `Qwen3-TTS-12Hz-1.7B-CustomVoice`. The stock teacher covers 10 languages / 9 built-in timbres; Libra advertises **16 languages** (adds Arabic, Hindi, Punjabi, Bengali, Urdu, Indonesian) and **8 new voice names** (nina…sam, not the teacher's Vivian/Ryan/…). *Inference:* the fine-tune extended the teacher to the 6 extra languages (likely low-resource corpora or pseudo-labeled data) and re-voiced/re-trained the persona set so every voice speaks every language. *(How exactly the teacher was fine-tuned is not published.)*

### Stage 1 — build the student by surgery, not random init ✅ documented
"A 14-layer low-rank talker and a 5-layer residual-code predictor **built from the teacher's own weights through SVD**." Depth is cut (1.7B → 0.3B) and each retained matrix is rank-factorized. This is the well-established structured-slimming approach (cf. Sheared-LLaMA, Minitron, LLM-pruner lines of work): starting from compressed *teacher* weights instead of random init dramatically shortens post-training and transfers the teacher's inductive biases — for TTS that includes orthography→phonology→prosody mapping and codec-token fluency.

*Inference:* the predictor likely reuses the teacher's code-prediction pathway (its own 1.7B talker must also resolve 16 code groups somehow); how the Qwen dual-track design maps onto "talker + predictor" is not documented.

### Stage 2 — distillation post-training on 9,000+ h of the teacher's speech ✅ documented (setup), unknown (hyperparams)
The teacher generates >9,000 h of audio across 16 languages × 8 voices (× 12 styles?), and the student is trained on those (text → teacher-audio-tokens) pairs with the usual next-token cross-entropy. Notable properties of this design:

- **Labels are synthetic but perfectly clean and consistent** — no transcription noise, no session/channel variability, no label alignment errors; a tiny model can chase a consistent target.
- **Distribution match**: the student learns *its teacher's* codec-token distribution exactly, so it doesn't have to model real-world acoustic variability — only the teacher's behavior. Error rate therefore stays bounded by the teacher's.
- 9,000 h × 12.5 frames/s ≈ **405M codebook-0 tokens**; even at 3–5 epochs that's only ~1–2B tokens — a post-training job of a few days on 8×A100/3090-class GPUs (our estimate).
- Unknown: optimizer, LR schedule, batch token budget, curriculum over languages, whether style prompts were injected during distillation.

### Stage 3 — codec: zero training ✅ documented
The Qwen3-TTS 12 Hz codec decoder (114M) is reused as-is. The tokenizer/decoder is by far the hardest component to train well (it must preserve paralinguistic detail at 1.8 kbit/s) — reusing a proven one is the single biggest shortcut in the recipe.

### Stage 4 — online GRPO polish ✅ documented (headline), partially inferred (reward)
"A final round of online reinforcement learning (**GRPO**) on the model's own readings in all 16 languages" lowered the 10-language average WER **1.93% → 1.77%** (−0.16 pt ≈ 8% relative). *Inference:* the reward is the evaluation metric itself — generate readings, run ASR (Whisper-large-v3 / Paraformer-zh / Omnilingual ASR), reward low character/word error; GRPO's group-relative advantages make this cheap without a value network. This stage is what pushed it from "near teacher" to **better than the 1.9B teacher** (1.77% vs 1.91%) on the 10-language average: RL optimizes the human-relevant objective (intelligibility) directly, something the next-token loss never did.

### Why the recipe works (summary)

1. **Distillation removes data quality as a variable** — teacher audio is clean, aligned, and stylistically consistent by construction.
2. **SVD init transfers decades of "speech engineering"** for the price of a fine-tune — no cold-start on text→sound mapping.
3. **The 12 Hz codec does the perceptual heavy lifting** and is imported, not retrained.
4. **Low temperature sampling + RL on the deployment metric** makes the last few percent of WER cheap to win.
5. Consequence: **the student's ceiling is roughly the teacher's floor.** Libra beats its teacher on WER only on the RL-optimized metric; naturalness/expressiveness likely still favors the teacher (not benchmarked in the card — our caveat).

---

## 5. Benchmarks (as reported by the author, seed-tts-eval methodology)

WER of an ASR transcribing the generated audio; lower is better. Each model on its own defaults, one read per sentence.

| model | params | English WER | 10-lang avg |
|---|---|---|---|
| **Libra-TTS** | **0.3B** | **1.64%** | **1.77%** |
| Qwen3-TTS 1.7B (teacher, 1.9B released) | 1.9B | 2.74% | 2.75% |
| Qwen3-TTS 0.6B | 0.9B | 3.21% | 2.62% |
| Magpie-357M | 357M | 1.77% | – |
| Kokoro-82M | 82M | 1.80% | – |
| MOSS-TTS-Nano | 100M | 3.06% | 8.83% |
| Soprano-1.1 | 80M | 3.45% | – |
| PocketTTS | 100M | 3.81% | – |
| KittenTTS mini 0.8 | 74M | 4.33% | – |

Per-language (MiniMax multilingual test, 100 sentences/language): Libra is ≤ teacher everywhere except **zh (0.98 vs 0.75)** and **ja (3.84 vs 3.47)**, where the teacher still leads. Author reports 95% CIs excluding zero on the aggregate wins.

**Caveats we note as learners:** single ASR per language measures *intelligibility*, not naturalness; WER conflates ASR errors (author admits this for pa/bn/ur); no MOS/speaker-similarity numbers published; one pass per sentence (no best-of-N cherry-picking, which is good practice).

## 6. Speed (reported)

| setup | metric |
|---|---|
| MacBook Pro M5 Max, MLX | 7.7× realtime single-sentence, 44× long-text (batched 64), 2.0 GB peak |
| RTX 3090, PyTorch + CUDA graphs | 8.7× / 72×, 2.4 GB |
| CPU (ONNX Runtime) | 2.4× realtime |
| vs. teacher on same MLX engine | 0.6B: 5.1×, 1.7B: 3.6× |

Speed comes from: 12.5 Hz frames (few LM steps/s), GQA, 307M student, CUDA graphs / MLX graph mode, and batching 64 utterances through the decoder.

---

## 7. Local build & validation on our machine

*(run on this project's machine, Dec 2026 — everything below is measured, not quoted)*

**Machine:** x86_64 Linux, 31 GB RAM, NVIDIA **GTX 970M** (Maxwell, compute capability 5.2; nvidia-smi reports 6144 MiB) — **below Libra's stated CUDA minimum (RTX 20-series+)**, so the PyTorch-CUDA path is officially unsupported here; ONNX Runtime is the documented fallback.
**Environment:** existing `~/torch_env` (Python 3.12.16, torch 2.6.0+cu124, onnxruntime-gpu 1.20.2). No new venv.

```bash
uv pip install --python ~/torch_env/bin/python \
  "libra-tts[cuda,ja] @ https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"
```

Adds 16 light packages (libra-tts 0.1.1, huggingface-hub, tokenizers, soundfile, safetensors, hf-xet, pyopenjtalk for Japanese, …); torch is reused. Longest step: building `pyopenjtalk` from source (~10 min).

### Install & model download

- First synthesis fetches a 7-file HF snapshot (~1 GB: bf16 model + codec fp32/fp16 + tokenizer + frontend files) → took **6 min 47 s** unauthenticated (rate-limited), then cached under `~/.cache/huggingface`.
- CLI sanity run: `libra-tts "Some days, the smallest moments are the ones we remember." -v nina --backend cuda -o samples/hello_cuda.wav` → *"4.3 s of audio in 5.2 s (cuda)"*. **The PyTorch-CUDA path works fine on Maxwell** despite the RTX-20 minimum — the model's ops are ordinary bf16 GEMMs + attention that sm_52 runs via emulation paths; only `torch.compile`/CUDA-graph-specific optimizations might legitimately need newer hardware.

### Measured speed on this GPU (warm cache, `scripts/bench_libra.py`, seed 0)

| sample | audio | wall | RTF |
|---|---|---|---|
| EN nina (README sentence) | 4.3 s | 4.1 s | 1.06× |
| EN nina `whispering` | 2.1 s | 1.9 s | 1.07× |
| ZH aliya | 3.4 s | 3.1 s | 1.10× |
| DE omar | 2.8 s | 2.6 s | 1.09× |
| PA (Gurmukhi) bob | 2.6 s | 2.4 s | 1.08× |
| long text, 6 sentences, `documentary` | 30.7 s | 78.6 s | **0.39×** |

Findings:
1. Single-sentence generation is roughly **real-time on a 2015 Maxwell laptop GPU** (vs the reported 8.7× on an RTX 3090) — fully usable for a learning project.
2. The **batched long-text path is counterproductive on this GPU** (6 sentences batched together cost ~13 s/sentence vs ~1 s solo): on sm_52 the wide padded batch bf16 GEMMs lose to sequential decoding. On modern GPUs the same path is where the 44–72× comes from.
3. The default `LibraTTS()` Linux `torch.compile` path loaded without error on sm_52, i.e. Dynamo fell back gracefully.

### Artifacts in this repo

- `samples/*.wav` — the six clips above (24 kHz), including whispering style, Chinese, German and Punjabi; listening to these is the fastest way to internalize what the §5 WER numbers do and don't capture (e.g., style fidelity, non-verbal pacing).
- `scripts/bench_libra.py` — the benchmark script, re-runnable; add `--backend onnx` once the 1.74 GB ONNX graphs are cached for a CPU comparison (not yet downloaded).

### Repro commands

```bash
~/torch_env/bin/python scripts/bench_libra.py          # regenerate samples + RTF table
~/torch_env/bin/libra-tts --list                       # voices / languages / styles / tags
~/torch_env/bin/libra-tts "Hola, ¿qué tal?" -v jon -l es -s wry -o samples/wry_es.wav
```

---

## 8. What's public vs. unknown

| Known (documented) | Unknown (not published) |
|---|---|
| Distilled from FT'd Qwen3-TTS-12Hz-1.7B-CustomVoice | How the teacher was fine-tuned (data for the 6 new languages, voice training) |
| SVD-built 14-layer low-rank talker + 5-layer predictor | Optimization hyperparameters of the distillation run |
| Trained on >9,000 h of teacher speech | Exact GRPO reward (WER only? + length penalties? + speaker consistency?) and KL anchors |
| Reuses Qwen3-TTS 12 Hz codec decoder (114M) | Whether styles/voices were mixed into Stage-2 data by prompt design |
| GRPO: 10-lang WER 1.93%→1.77% | MOS / human preference vs teacher; streaming support (card shows none) |
| Full architecture in `config.json`; inference code open | Training code is **not** released (repo is inference-only) |

## 9. Lessons for our own tiny-TTS project

1. **A 0.3B model is not a from-scratch achievement — it's a distillation achievement.** If we want comparable quality cheaply, our fastest route is *the same route*: fine-tune a Qwen3-TTS (or use it directly) as teacher → SVD-slim → distill on teacher speech → RL on ASR-WER.
2. **Reusing a strong 12 Hz codec is non-negotiable** for a small-budget project; train our own only for science.
3. **Sequence design matters more than exotic losses**: ChatML-style prompt, voice/language as vocabulary tokens, styles as natural-language instructions, per-frame residual code predictor — all simple, all effective, all implementable in ~30 KB of Python (their whole `torch_backend.py`).
4. **RL against your eval metric is cheap ROI** (−8% relative WER in one round).
5. **Low temperature (0.5) + top-k 50** is a good default once the model is well-distilled; instability is a data problem, not a sampling problem.

## 10. References

- Model card: https://huggingface.co/Ekam/Libra-TTS ("How it was made", benchmarks)
- Code (inference-only): https://github.com/ekambrar100/Libra-TTS
- Teacher: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
- Qwen3-TTS Technical Report, arXiv:2601.15621 (tokenizer-12Hz, dual-track streaming, CustomVoice interface)
- Our local copy of `config.json` (repo file analyzed §3), HF file tree (file sizes §2)
