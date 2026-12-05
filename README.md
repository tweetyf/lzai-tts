# lzai-tts

Learning project: train a tiny English TTS model **from scratch** (AR transformer over
codec tokens) by **distilling local [Libra-TTS](https://huggingface.co/Ekam/Libra-TTS)**,
reusing the frozen Qwen3-TTS-12Hz codec decoder. Flagship size: **~1M trainable params**,
evaluated on a 100k → 3M parameter scaling ladder.

- 📄 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — how Libra-TTS works and was
  trained (architecture decoded from its config.json, recipe analysis, our local benchmarks)
- 🧭 [PLAN.md](PLAN.md) — the nano project plan, architecture budget, phases, risks

## Layout

```
nano/       model + train + sample + eval (phonemes, tokenizer wrapper, data prep)
scripts/    teacher corpus builder, tokenizer round-trip test, libra RTF bench
data/       training artifacts (seed texts + vocab/splits tracked; heavy stuff gitignored)
/run/media/pi/Data2/datasets-tts/corpus-libra-tts   ← raw teacher corpus (wavs + codes)
models/     tokenizer download + training runs (gitignored)
samples/    listening samples (tracked)
```

## Quickstart (uses `~/torch_env`)

```bash
cd ~/Projects/lzai-tts
~/torch_env/bin/python scripts/test_tokenizer_roundtrip.py         # P0 gate
~/torch_env/bin/python scripts/make_teacher_corpus.py --texts data/seed_texts_100.txt
~/torch_env/bin/python -m nano.data prepare                        # vocab, splits
~/torch_env/bin/python -m nano.train --variant nano100k --overfit 16   # P2 gate
~/torch_env/bin/python -m nano.train --variant nano1M --epochs 20      # P3
~/torch_env/bin/python -m nano.sample --ckpt models/runs/nano1M/best.pt --text "Hello there."
bash scripts/eval_run.sh models/runs/nano1M_g4_smoke/best.pt nano1M   # held-out WER
~/torch_env/bin/python -m nano.eval_wer --gen-dir samples/nano1M --refs data/refs.tsv
```
