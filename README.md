# lzai-tts

Learning project: train a tiny English TTS model **from scratch** (AR transformer over
codec tokens) by **distilling local [Libra-TTS](https://huggingface.co/Ekam/Libra-TTS)**,
reusing the frozen Qwen3-TTS-12Hz codec decoder (114M — infrastructure, not counted in
our budget). We climb a parameter × data scaling ladder on a 2014 GTX 970M, measuring
every step; the flagship so far is **nano3M (2.48M trainable params)**.

## Performance so far (held-out gate: unseen utts, faster-whisper base.en, temp 0.2; the ruler grew 50→200 utts on 2026-12-14 — rows below marked 200-utt use the new ruler, all others are the legacy 50-utt ruler)

| model | trainable params | held-out WER | notes |
|---|---|---|---|
| **nano10M** (130 h `dataall`, from scratch, 152k steps) | 10.93M | **12.3 %** (200-utt) / 13.6 % (old-50 subset) | first 200-ruler baseline (noise ~±1 pp); 57/200 utts perfect; val CE still falling at cutoff (under-trained); paired Δ vs 74 h best on the shared 50 = +1.2 pp CI [−1.2,+3.5] ⇒ ties the honest 74 h plateau, does not yet beat it |
| **nano3M** (22 h corpus, 282k steps) | 2.48M | **22.3 %** | median 18 %, 22/50 utts ≤ 15 %, one perfect; intelligible + still fuzzy (groups 4–15 mean-filled) |
| **nano3M** (74 h corpus, 251k steps) | 2.48M | **15.7 %** | pure data axis ×3.3 h: prediction ~14 %, landed 15.7 % (α_data≈0.30); median 11 %, 30/50 ≤ 15 %, 10/50 perfect |
| **nano10M** (74 h corpus, 401k steps) | 10.93M | **12.5 %** | prediction ~8 % — **missed**: params ×4.4 → WER only ×0.795, α_params drops to **0.16**; val CE bottoms at step 84k (4.197, *better* than 3M's 4.230) then climbs — data-bound overfit, capacity outruns corpus. Final ckpt (401k) evals at 14.8 % — overfit costs exactly +2.3 pp |
| **nano10M** (130 h corpus, warm-start, 150k steps) | 10.93M | **15.4 %** | prediction ~10.4 % — **falsified**: +56 h same-books Gutenberg adds ~zero information (warm training never beat the pre-training val CE 4.065); paired Δ vs 12.49 = +2.6 pp [−0.5, +5.0] ⇒ within noise. 10M plateau here is ~14–15 % (see noise note below) |
| **nano10M** (130 h NOVEL corpus, from scratch, best@152k) | 10.93M | **12.30 %** full / 13.64 % old-50 (t 0.2); **11.80 %** full at t 0.3 | P8: 43 new Gutenberg books; paired vs 74 h plateau CI crosses 0 ⇒ tie — but under-trained (CE still falling at schedule end), so the novelty verdict deferred to P9 |
| **nano10M** (same 130 h, resume to ~345k, best@188k) | 10.93M | **11.92 %** full / 13.29 % old-50 (t 0.3) | P9: 2.3× the steps bought nothing — WER tracks the CE floor (4.0917@188k vs 4.0865@152k, val climbing past it ⇒ overfit onset ~188k); **steps beyond the data ceiling ≈ free-to-slightly-negative: data-over-steps confirmed at WER level** |
| **nano10M** (400 h NOVEL corpus = corpus-libra-all+gut3 → dataall2, from scratch, 152k steps/20 ep, best 3.9864) | 10.93M | **10.21 %** full / **10.40 %** old-50 (t 0.3) | **P10 = the data-NOVELTY payoff: −1.7 pp vs the 130 h ceiling** (both ruler variants moved together ⇒ beyond noise); val CE fell monotonically to the last step — P9's 4.09 "floor" was data starvation, not a training pathology; 7.8 h wall at 360 steps/min on the 2080 Ti |
| **nano10M_g4_dataall3** (bilingual first: 735 h en+zh, from scratch, 318,480 steps/20 ep, best val 3.9431) | 11.81M | EN **13.57 %** / ZH **CER 9.09 %** (t 0.3) | **P12 verdict (Dec 21): paying ~1.4× params for bilingual = +3.4 pp EN WER** vs the EN-only record; Chinese from zero gets 9.09 % CER first try (worst utt 29 %) — real but not free. Hanzi vocab grew params 10.93→11.81M inside the 15M budget |
| **nano30M_g4_dataall3b** (748.8 h complete corpus, from scratch, 648,560 steps/40 ep, best val 3.8617) | 30.52M | EN **10.85 %** / ZH CER **6.49 %** (t 0.3) | **P13 verdict (Dec 24): the bilingual penalty was a CAPACITY tax, ~cost-free at 30M** — EN recovered 13.57→10.85 (closing 2.7 of the 3.4 pp gap; residual +0.64 pp is within ruler noise ±1 pp) and ZH CER fell 9.09→6.49 (−28 %). New ladder record: best EN-with-zh + best ZH. d384/18L/ff1536/rank128, 69 h on the 2080 Ti, zero restarts |
| nano3M + GRPO round 1 | 2.48M | 23.9 % | honest null (paired bootstrap CI crosses 0) — RL polish shelved at this scale |
| oracle reference: teacher codes, groups 0–3 modeled + 4–15 mean-filled | — | **0 %** | proves our 4-group delay-pattern design can be sufficient — the gap is learning, not architecture |
| teacher context: Libra-TTS (307M, 9,000 h, RL) | 307M | 1.64 % | different judge/test set — context only |

Measured scaling: data ×3.3 → WER ×0.705 (**α_data≈0.30**); params ×4.4 at 74 h →
only ×0.795 (**α_params≈0.16**) — the param slope flattens once the corpus is
saturated. **P7 falsified the naive data axis**: doubling to 130 h with the *same* 60
Gutenberg books' leftovers changed nothing (paired CI crosses 0) — more data must mean
*different* data. And the 50-utt ruler itself carries **±2.5 pp noise** (measured via a
same-config rerun at identical CE), so single-point gaps < ~3 pp are not real. All legacy
points use the fixed 50-utt ruler (whisper base.en, word-weighted); since 2026-12-14 the
ruler is 200 utts (~±1 pp) with the old 50 kept as comparable subset. **P8** (130 h novel
data, from scratch) landed 12.30 % full / 13.64 % subset — a statistical tie with the 74 h
plateau, but under-trained at the step budget, so the novelty axis stays open pending a
longer run. **P9 answered it the other way**: running that same 130 h corpus 2.3× longer
(345.6k steps) still peaked at ~188k and landed 11.92 % — tied with (indeed a hair behind)
the 150k run's t0.3 bridge of 11.80 %. The 130 h ceiling for 10M is real and sits ~12 %:
more data (gut3 → ~400 h, low-repetition regime) is now the only lever that can move it.
**P10 closed that bet (2026-12-18): tripling NOVEL data to 400 h moved the ruler to
10.21 % (old-50: 13.29→10.40, −2.9 pp)** — the biggest gain yet on the data axis, with val CE still falling at
schedule end ⇒ the 400 h ceiling is itself not yet reached. But note the slope:
α_data = ln(11.92/10.21)/ln(400/130) ≈ **0.14**, half the 74→130 h slope (0.30) —
novel data still pays (~1 pp per doubling at current levels) with clear diminishing
returns; the next big jump should come from capacity/codec-detail (residual-group
predictor), not from another data triple.

## Docs

- 📄 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — how Libra-TTS works and was
  trained (architecture decoded from its config.json, recipe analysis, our local benchmarks)
- 🧭 [PLAN.md](PLAN.md) — the project plan, phases with live statuses, and the dated
  experiment log (every bug, gate, and measurement)
- 🧠 [docs/LEARNING_ARCHITECTURE.md](docs/LEARNING_ARCHITECTURE.md) — Q&A: tokenizer/RVQ,
  delay pattern, LLM comparison, iSTFT vs codec decoders, what WER measures, scaling
- ⚖️ [docs/CASE_STUDY_SANOTTS.md](docs/CASE_STUDY_SANOTTS.md) — sanoTTS vs Libra-TTS vs
  nano: three points of the small-TTS design space, and what we adopted from each
- 🎯 [docs/GRPO_NOTES.md](docs/GRPO_NOTES.md) — GRPO research + our cached-round recipe
  (nano/grpo.py) and the honest round-1 null

## Layout

```
nano/       model + train + sample + eval + grpo (phonemes, tokenizer wrapper, data prep)
scripts/    teacher corpus builder + harvesters (ljs/gutenberg), eval + GRPO round wrappers
data/       shared text assets: harvest baselines (texts_*.txt) + THE RULER (eval_texts.txt,
            200 utts since 2026-12-14; old 50 = first 50 lines, subset scorer wer_subset.py)
dataall/    current-era training artifacts (all data, ~130 h; frames gitignored)
/run/media/pi/Data2/datasets-tts/corpus-libra-all/   THE teacher corpus: one physical root,
            78,011 deduped utts (ljs 22 h + gutenberg x2), prefixed ids = ruler keys
                                    (old roots corpus-libra-{ljs,gut,gut2,4x,8x,tts} were
                                     consolidated into it and deleted 2026-12-14)
models/     tokenizer download + training runs — one dir per run (gitignored)
samples/    one dir per EVAL run (name = era_tag + variant, e.g. all_nano10M): sampled wavs +
            wer.json — evidence lives here on disk; NOT committed since 2026-12-08
pools/      GRPO rollout pools (pool.json evidence tracked)
```

## Quickstart (uses `~/torch_env`)

```bash
cd ~/Projects/lzai-tts
~/torch_env/bin/python scripts/test_tokenizer_roundtrip.py             # P0 gate
~/torch_env/bin/python -m nano.data prepare --corpus-dir /run/media/pi/Data2/datasets-tts/corpus-libra-all --out-dir dataall
~/torch_env/bin/python -m nano.train --variant nano3M --overfit 16      # sanity gate
GPU=0 VARIANT=nano10M NAME=all EPOCHS=55 CORPUS=dataall setsid nohup bash scripts/train_z270.sh >/tmp/train.log 2>&1 &  # on z270
~/torch_env/bin/python -m nano.sample --ckpt models/runs/nano10M_g4_all/best.pt \
    --text "Hello there." --mean-codes dataall/mean_codes.npy          # listen
REFS=dataall/refs.tsv bash scripts/eval_run.sh models/runs/nano10M_g4_all/best.pt all_nano10M  # held-out WER
bash scripts/wer_subset.py samples/all_nano10M/wer.json                # + legacy-50 subset

# --- zh campaign (bilingual: Hanzi-as-token, `<`/`>` lang prefixes) ----------
# judge: openai/whisper-large-v3-turbo -> ct2 int8 at
#   models/whisper-turbo-ct2 (in-repo, like the tokenizer: metadata tracked, model.bin local
#   per host; CPU int8; large-v3 fp16 too big for us). Run evals from the repo root.
WMODEL=models/whisper-turbo-ct2 LANG=chinese REFS=data/eval_texts_zh.refs.tsv \
    TEXTS=data/eval_texts_zh.txt bash scripts/eval_run.sh <ckpt> zh_run  # zh sub-ruler -> CER
# harvest more zh text (wiki dump on Data2; t2s + 3k-Hanzi budget + ruler dedupe):
~/torch_env/bin/python scripts/zh_texts.py --dump /run/media/pi/Data2/datasets-tts/zhwiki-latest-pages-articles.xml.bz2 \
    --out data/texts_zh_2.txt --t2s --dedup-file data/eval_texts_zh.txt
# synth fleet for zh: same synth_shard.sh workers with TEXTS=data/texts_zh_1.txt,
#   OUT=.../corpus-libra-zh1 -- the teacher auto-detects Hanzi -> its zh track (no --lang flag).
# tone-probe gate result (2026-12-15): teacher zh codes mean-filled groups 4-15 = 6.36 % CER
#   vs 2.69 % full-code floor -> GO, but expect zh to sit ~4 pp above en; scripts/probe_zh_oracle.py.
```
