# Case Study: sanoTTS vs. Libra-TTS vs. our nano — three ways to build a small TTS

*Research notes, Dec 2026. Sources: the [ampixa/sanoTTS model card](https://huggingface.co/ampixa/sanoTTS)
and its [distillation recipe](https://github.com/Ampixa/sanoTTS/blob/master/docs/distillation-recipe.md);
our `docs/TECHNICAL_REPORT.md` (Libra-TTS deep-dive); this repo's own measurements (`PLAN.md` log).*

---

## 0. TL;DR

Three systems, three points of the same design space:

| | **sanoTTS** (Ampixa) | **Libra-TTS** (Ekam) | **nano** (this repo) |
|---|---|---|---|
| paradigm | **NAR cascade**: phonemes → duration → acoustic latents → signal decoder | **AR codec LM** (talker + residual predictor) + frozen RVQ codec decoder | **AR codec LM**, trained from scratch + same frozen decoder |
| trainable size | **104k – 2.27M** | 307M (SVD-slimmed from a 1.7B teacher) | 0.126M – 2.477M (ladder) |
| decoder cost | **47k** (harmonic+noise) … ~1M (piperlite iSTFT); whole voice **187 KB – 9 MB** | 114M frozen codec, ~600 MB | **114M frozen codec, ~680 MB** ← dwarfing our 3.4 MB LM |
| teacher | Piper/VITS (~15M) or Kokoro (82M) | fine-tuned Qwen3-TTS-1.7B | **Libra-TTS itself** (voice `nina`) |
| distilled thing | the teacher's **latent interface** (its `generator_input` / mel) | the teacher's **audio tokens** (codebook streams) | the teacher's audio tokens too — groups 0–3 only |
| training data | ~**8k utterances** (acoustic); a few hundred (decoder) | **9,000+ h** of teacher speech | 22.2 h (11.8k utts), LJSpeech texts |
| extra stages | adversarial de-metaling, sibilant noise injection | GRPO RL on ASR reward (WER 1.93→1.77%) | (P5 rejection sampling, planned) |
| scope | English + 16 langs, 31 voices, 1 voice/size | **16 langs, 8 voices, 12 styles, nonverbals** | 1 language, 1 voice, 0 styles |
| headline metric | **WER 0.92 %** @ 201k params, TTFA **2.1 ms**, RTFx **173 on one CPU thread**, runs on a $3 ESP32-S3 | **WER 1.64 %** English, beats its 1.9B teacher, 8.7× RT on RTX 3090 | TBD (ladder running; overfit gate passed, val CE 1.41 on g0) |
| license | GPL-3.0 (espeak-ng/Piper lineage) | Apache-2.0 | — |

The deep lesson: **at ≤2M parameters, the non-autoregressive "distill against the teacher's
interface" route is measurably ahead** (0.92 % WER at 201k is *better than Libra at 307M*),
while the autoregressive codec-LM route pays a premium — but buys the flexibility that makes
Libra able to do 16 languages, styles and above-human consistency at scale. We chose the AR
route for learning reasons; the study below is honest about what that costs.

---

## 1. What sanoTTS actually is

`sano` (Nepali: *small*) is a family of 104k–2.27M-parameter voices that run **without
torch, without a GPU, without an NPU** — NumPy/C/WASM, real-time on an ESP32-S3
microcontroller driving a speaker through an LM386 amp. Two lineages live in one repo:

```
piperlite (amy 1.46M, hfc 1.83M, …)     nano (heart 2.27M, heart-nano 104k)
  espeak-ng/piper frontend                 espeak-ng frontend (+96k distilled G2P)
  duration student                         duration student (~57k, int8, local context)
  acoustic student → 192-d teacher latent  acoustic student → mel-100 (local context)
  piperlite iSTFT decoder ~1M              harmonic-plus-noise decoder 47k (24 kHz)
  (22.05 kHz, teacher-channel-sliced)      (iSTFT stack distilled via frozen Vocos)
```

The published recipe is a goldmine of small-model engineering; its one-sentence thesis:

> *"Do not try to relearn text→acoustics at 1M parameters — it memorizes and cannot speak
> held-out text. Instead treat a good open teacher as a fixed oracle, and distill three
> small students against its latent interface."*

Five techniques worth stealing (paraphrased from their recipe doc):

1. **Distill against the interface, not through it.** The students predict the teacher's
   *internal latent* (`generator_input`, 192-d) rather than raw audio. The latent is a
   smooth, low-entropy, already-decodable contract — a 359k-param regressor can hit it;
   the same-size net predicting a waveform or tokens from scratch "memorizes".
2. **Teacher-init the decoder; it's the part you can't afford to learn.** Their decoder
   is channel-sliced out of Piper's generator, then fine-tuned (recovery → z-mix → joint).
   *"From-scratch sub-400k decoders are a dead class."*
3. **Data provisioning is per-student.** The acoustic student is the data hog (~8k
   sentences of *text variety*); the decoder needs only a few hundred (it learns a fixed
   signal transform). Under-provision either and the model caps out.
4. **Deterministic acoustics can't emit noise.** A regressor predicts the *mean* latent;
   the mean of a fricative's broadband noise is a dull whistle. No amount of training fixes
   it — it's architectural. Fix at inference: teacher-calibrated noise injection on
   sibilant frames. (Our AR sampler solves this for free: sampling *is* stochastic.)
5. **Your metric has blind spots; build the probe that sees them.** Held-out gates,
   per-phoneme-class spectral attribution (acoustic vs. decoder lanes), paired bootstrap
   CIs, evidence JSONs in the repo, and "the ear breaks ties". Templates inflate scores by
   ~1.3 naturalness points; a metallic artifact scores *high* on one metric and *low* on
   another. Their CV3-eval numbers were run **once** on a frozen checkpoint.

And the culture line we most want to imitate: **"Size does not order this table, and we
are not going to pretend it does."** (amy at 1.46M outscores heart at 2.27M on
naturalness — different teachers/architectures, and they say so plainly.)

## 2. What Libra-TTS is (recap of our technical report)

0.3B **AR codec LM**: a 14-layer low-rank *talker* streaming codebook-0 tokens (12.5/s) +
a 5-layer *predictor* filling the other 15 RVQ groups, decoding through the **frozen
Qwen3-TTS-12Hz codec decoder (114M)**. Built by SVD surgery on a 1.7B teacher,
post-trained on 9,000+ h of the teacher's own speech, polished with **GRPO RL whose reward
is the ASR error itself**. ChatML-style conditioning: voices/languages are token ids,
styles are English phrases, 22 non-verbal tags, per-language chars-per-second length
priors, logits hard-masked to valid codes. 16 languages, 8 voices, 12 styles; WER 1.64 %
English — *better than its 1.9B teacher on the RL'd metric*.

## 3. Where the three designs genuinely differ

**3.1 What "next thing" means.**
- sanoTTS: no AR at all at the audio level. Duration + acoustic students are **local-window
  regressors** (only nearby phonemes visible) → streaming, bounded memory, no exposure bias,
  TTFA 2.1 ms. Sequence decisions (how long each phoneme lasts) are explicit and auditable.
- Libra/nano: the model *itself* decides timing and content placement by emitting audio
  tokens autoregressively; when to stop is learned (EOS) — which is exactly where our
  debugging pain lived (EOS calibration, flush rules, length priors).

**3.2 Where entropy goes.**
- Codec-LM route: every frame is 4×11 sampled bits; we fight exposure bias
  (0.9^50 ≈ 0.5 % sequence survival at even 10 %-wrong positions) and had to invent the
  delay pattern, structural masking, left-padded fixed windows. Libra fights the same war
  at 300M and wins with a 400× bigger LM + RL polish.
- Regression route: entropy is *removed* by the L1/MSE objective (predict the mean), and
  the missing variance is patched where it audibly matters (sibilant injection). Their
  own tables show the cost honestly: heart's int8 export *failed a 0.98 fidelity gate*
  (ships fp32), and earlier nano decoders scored UTMOS 2.36 before the harmonic+noise
  redesign jumped it to 3.88.

**3.3 The decoder question — who carries the audio?**
- Both codec routes (Libra, nano) lean on the same **114M frozen decoder**: superb audio
  quality "for free", but our entire 0.88M LM rides on a ~680 MB dependency — the honest
  "tiny" claim for nano is *model 3.4 MB + infrastructure 680 MB*.
- sanoTTS deliberately **left the codec space** at small size: 47k harmonic-plus-noise
  synthesizer (learned excitation + classic signal synthesis), whole voice 187 KB. Our own
  oracle experiment (groups 0–3 needed for intelligibility, 4–15 mean-fillable) is
  independent evidence that most of the 16-stream contract is *acoustic texture* — a
  classically-synthesizable kind of information. Two groups of researchers, same
  conclusion from opposite directions.

**3.4 Distillation depth.**
- Libra distills at the **token** level (next-token CE on teacher audio) — preserves
  generality (styles transfer through text), needs mountains of teacher data (9k h) and RL.
- sanoTTS distills at the **interface** level (predict the teacher's latent) — maximally
  parameter-efficient, but the student can only ever be what the teacher's frontend+latent
  describe: one voice, one accent per model, no in-between styles.
- nano is *both at once* (token-level distillation at sanoTTS-scale data), which is why
  the honest expectation for nano1M is low-single-digit WER, not 0.9 %: we are paying the
  AR premium without Libra's 9k h.

**3.5 Data scale — the uncomfortable column.** Their acoustic student's sweet spot is
**~8,000 sentences**; ours is 11,761. A 201k-param NAR voice reaches 0.92 % WER on roughly
the data we have. That strongly implies our ladder will be *data-satisfied but
architecture-limited*: if nano1M lands at a few % WER, the gap to 0.92 % is design, not
corpus — and the case for trying a nano-NAR sibling (predict a frozen decoder's latent
instead of codes) becomes the natural next experiment, not more training hours.

## 4. What we should adopt from sanoTTS (concrete, this project)

1. **Evaluation honesty kit** — currently we have one number (WER on 50 held-out utts).
   Add: UTMOS alongside WER (their tables show the two disagree by design); paired
   bootstrap CIs on WER before claiming any variant "wins"; `evidence/*.json` artifacts
   with checkpoint hashes, commands and per-sentence scores committed beside results
   (their whole repo is auditable; ours mostly isn't yet).
2. **Held-out discipline we're already following** (95/5 split, best-ckpt by val loss) —
   but their warning about *templated* eval text inflating scores applies to our LJSpeech
   reads; keep eval sentences from the same gate forever, never mix.
3. **Per-slice attribution probes**: they attribute defects to acoustic-vs-decoder by
   phoneme class; our analog is attributing WER to *group* (oracle experiments — done) and
   to sampler-vs-model (the batch1-vs-batch16 probe — done). Generalize: any future
   "the model is bad" claim must name its probe.
4. **A lesson for the ladder report**: report *quality per parameter including the frozen
   decoder*, or state the split explicitly — that's the axis where sanoTTS wins the
   deployment story and where we must be honest.
5. **The P5 idea upgrades**: their (and Libra's GRPO) stage-4 polish suggests ASR-reward
   fine-tuning is the cheapest last 30–50 % of WER. Our planned rejection-sampling is the
   poor-man's version; worth remembering GRPO worked at 300M — nothing says it can't work
   at 1M.

## 5. Positioning statement (for PLAN.md and the final report)

> We deliberately chose the *harder* point of the design space: an AR codec LM trained
> **from scratch** (Libra skipped this with SVD surgery; sanoTTS skips it by regression),
> on a 2014 laptop GPU, to learn what the machinery actually is. sanoTTS proves the
> engineering ceiling of the sub-1M class (0.92 % WER at 201k, MCU-real-time) and Libra
> proves what the AR codec route costs and buys at 300M (16×8×12 generality, teacher-
> beating RL polish). nano sits between as the experiment: how much of Libra's mechanism
> survives at sanoTTS's budget when nothing is inherited but the frozen decoder — and if
> the answer is "not much", the case study points directly at the fallback that does work
> at that size: distilling against a latent interface instead of over it.

---

## Appendix: quick fact sheet — ampixa/sanoTTS (from the model card, Dec 2026)

- **Params:** 104,215 (heart-nano voice) + 96,511 (distilled OOV G2P) = **200,726 end-to-end**;
  up to 2,272,145 (heart). Two lineages: piperlite (Piper/VITS teacher, 22.05 kHz) and
  nano (Kokoro teacher, 24 kHz, mel-100 → ConvNeXt1D → iSTFT via frozen Vocos).
- **Open TTS Leaderboard (CPU streaming, one thread):** heart-nano TTFA **p50 2.1 ms /
  p95 2.8 ms**, RTFx 173, **WER 0.92 %**, UTMOS 3.88; heart (2.27M): WER 0.91 %, RTFx 131;
  amy (1.46M): WER 1.12 %, RTFx 15. WER = Qwen3-ASR over Seed-TTS + CV3-Eval + MiniMax.
- **Footprints:** voice folders 187 KB (heart-nano f16) → 8.7 MB; espeak-ng included;
  int8 quantization gates (a 0.98 fidelity gate rejected heart's int8 export).
- **Deployment:** ESP32-S3 real-time (GPIO → LM386 → speaker), WASM in-browser (no server),
  pure NumPy Python, C runtime for MCUs; 17 languages / 31 voices in the live demo.
- **Honest-eval artifacts:** `evidence/*.json` per release (per-sentence scores, hashes);
  checkpoint selection on held-out Wikipedia, CV3 run once; paired bootstraps published
  (e.g. WER −0.27 pp CI [−0.50, −0.07], UTMOS +1.36 CI [+1.33, +1.39]).
- **License:** GPL-3.0 (inherited from espeak-ng + Piper) — note our teacher Libra is
  Apache-2.0 while its *tokenizer* lineage may differ; check licenses before shipping.
