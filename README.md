# lzai-tts

Learning project: train a tiny English TTS model **from scratch** (AR transformer over
codec tokens) by **distilling local [Libra-TTS](https://huggingface.co/Ekam/Libra-TTS)**,
reusing the frozen Qwen3-TTS-12Hz codec decoder (114M — infrastructure, not counted in
our budget). We climb a parameter × data scaling ladder on a 2014 GTX 970M, measuring
every step; the flagship so far is **nano3M (2.48M trainable params)**.

## Performance so far (held-out gate: 50 unseen utterances, faster-whisper base.en, temp 0.2)

| model | trainable params | held-out WER | notes |
|---|---|---|---|
| nano1M (22 h corpus, 322k steps) | 0.88M | **35.6 %** | first from-scratch point; overfit16 sanity gate: 8.7 % |
| **nano3M** (22 h corpus, 282k steps) | 2.48M | **22.3 %** | median 18 %, 22/50 utts ≤ 15 %, one perfect; intelligible + still fuzzy (groups 4–15 mean-filled) |
| nano3M + GRPO round 1 | 2.48M | 23.9 % | honest null (paired bootstrap CI crosses 0) — RL polish shelved at this scale |
| oracle reference: teacher codes, groups 0–3 modeled + 4–15 mean-filled | — | **0 %** | proves our 4-group delay-pattern design can be sufficient — the gap is learning, not architecture |
| teacher context: Libra-TTS (307M, 9,000 h, RL) | 307M | 1.64 % | different judge/test set — context only |

Measured scaling law: params ×2.8 → WER ×0.63 (**α≈0.48**); data α≈0.36 (0.12 h→22 h
gave 117 %→35.6 %). **P6 campaign (Dec 2026, in flight): 4× corpus (Gutenberg, ~88 h)
→ retrain 3M (expect ~13–16 %) → nano10M on the new corpus (expect ~8–9 %).**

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
data/       training artifacts (texts/vocab/splits tracked; heavy stuff gitignored)
/run/media/pi/Data2/datasets-tts/   raw teacher corpora (wavs + codes; ljs 22 h, gut 4x in flight)
models/     tokenizer download + training runs (gitignored)
samples/    eval outputs — wer.json is COMMITTED (evidence rule)
```

## Quickstart (uses `~/torch_env`)

```bash
cd ~/Projects/lzai-tts
~/torch_env/bin/python scripts/test_tokenizer_roundtrip.py             # P0 gate
~/torch_env/bin/python -m nano.data prepare                            # vocab, splits
~/torch_env/bin/python -m nano.train --variant nano1M --overfit 16     # P2 gate
RESUME=1 bash scripts/big_nano3m.sh                                    # P4 training run (detached)
~/torch_env/bin/python -m nano.sample --ckpt models/runs/nano3M_g4_big/best.pt \
    --text "Hello there." --temperature 0.2                            # listen
bash scripts/eval_run.sh models/runs/nano3M_g4_big/best.pt big_nano3M  # held-out WER
bash scripts/grpo_round.sh models/runs/nano3M_g4_big/best.pt nano3M 200 4   # P5 GRPO round
```
