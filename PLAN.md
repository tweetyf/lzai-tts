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

AR transformer over **delay-pattern rows** (12.5 rows/s; MusicGen-style). Sequence =
`[BOS] phonemes [SEP] D_0 D_1 …`; SEP predicts row 0, row p predicts row p+1, so
generation starts from text alone. Each row = one code per modeled column with
**conditionally-independent heads** — the delay (column g lags by g rows) is what
makes that assumption sound: column 1 is predicted after seeing column 0 of the
same frame, etc. All variants model **columns/groups 0–3**; groups 4–15 are filled
at decode time with per-group **mean codes** from the training corpus. The frozen
tokenizer decoder turns the (T,16) grid into 24 kHz audio.

Why 4 groups: measured oracle (teacher codes 0..n-1 kept, rest mean-filled, decode+ASR):
n=1 → 85% WER ("The The The…"), n=3 → 38%, **n=4 → 0%**, flat above. Group-0-only
("phase 1" in the first draft of this plan) is not viable.

Token space: chars/phones have their own table; audio ids per group: **0 = EOS,
1 = DPAD (delay pad), raw code c → c+2**; vocab size auto-detected from the corpus
(all groups saturate at the real 2048-code codebooks). Shared low-rank vocabulary
interface (input table `(ΣV_g)×r`, per-group in/out adapters) is what makes even
sub-million budgets possible; rank is the main budget knob once groups are fixed.

Variant ladder (params measured at vocab 4×2050, verified at startup; the first three
rungs — nano100k/nano300k/nano1M — were retired Dec 13, their history lives in the Log):

| variant | d | layers | heads/kv | ffn | emb rank | groups | params |
|---|---|---|---|---|---|---|---|
| nano3M | 192 | 6 | 8/4 | 512 | 64 | 4 | 2.477M |
| nano10M | 288 | 12 | 16/4 | 1024 | 128 | 4 | 10.93M |

Training: AdamW, cosine LR with warmup, label smoothing 0.1, fp32, CE on rows
(text part: only SEP carries a target). Sampling: temperature + top-k with
**structural masking** (no DPAD once in-range, no EOS in columns > 0, no EOS
before ~35% of the length cap), stop on **column-0 EOS + 3-row flush**; hard cap
`1.5 × (phones / cps) × 12.5 + 12` rows (cps auto-measured: 14.9 phones/s).

## Data pipeline

```
text list ──Libra synth──> 24kHz wav ──Qwen3-TTS-Tokenizer-12Hz──> codes (T,16)
   RAW corpus (big drive): /run/media/pi/Data2/datasets-tts/corpus-libra-tts
     corpus.jsonl + corpus/*.npz + wav/    (resume-safe, keyed by id)
   → python -m nano.data prepare → small artifacts in data/
     (vocab.json, mean_codes.npy, frames.pt, split.json, refs.tsv)
```

Text sources: `data/seed_texts_100.txt` (self-written, smoke tests); scale-up: LJSpeech
metadata transcripts (~13k sentences → ~30–35 h teacher audio ≈ 10–15 GB raw) or any
clean English corpus. Override the raw root with `--out-dir` / `--corpus-dir` /
`CORPUS_DIR` env var if the drive is not mounted.

## Phases

- **P0 — tokenizer round-trip** ✅ gate: encode `samples/hello_cuda.wav`, decode, listen.
  `python scripts/test_tokenizer_roundtrip.py`
- **P1 — smoke corpus** (~100 sentences): `python scripts/make_teacher_corpus.py
  --texts data/seed_texts_100.txt` (≈ 25 min on GPU).
- **P2 — overfit test**: `nano.train --overfit 16`; gate = the 16 utterances
  reproduce near-exactly (loss → ~0). If not, the model/data is broken, not the budget.
- **P3 — ladder** ✅: current rungs — 2.48M/22.3 % (22 h) → 15.7 % (74 h) → 10.93M/12.5 %.
  The bottom rungs (0.09/0.30/0.88M) were measured and retired; see Logs 2026-12-07→13.
- **P4 — evaluate** ✅: `nano.sample` → wav for the held-out 50-utt gate; `nano/eval_wer.py`
  (faster-whisper base.en on CPU); eval JSONs committed under samples/ (evidence rule).
- **P5 — RL polish** ✅ attempted: full cached-round GRPO (`nano/grpo.py`, docs/GRPO_NOTES.md)
  rather than rejection sampling — round 1 null (CI crosses 0); shelved at this scale,
  literature-consistent (RL wins are ≥100M). See Log 2026-12-10.
- **P6/P7 — scale-out campaign (✅ done Dec 13)**: data-first worked at 22→74 h (22.3→15.7 %,
  α_data≈0.29, prediction band hit); then both axes failed honestly — nano10M@74 h overfit
  (α_params≈0.16, CE bottoms at 84k) and the 8x warm-start showed *same-books* data doubling
  changes nothing (15.4 %, CI crosses 0). Ruler noise ±2.5 pp measured; true 10M plateau
  ~14–15 %. Verdict: we are data-**novelty**-bound, not data-bound. Logs 2026-12-11→14.

## Success criteria

1. P2 overfit reaches near-zero CE and audio round-trips audibly. ✅ (WER 8.67% on overfit16)
2. Held-out WER < ~25% at first attempt (target < 15% after tuning) → "intelligible".
   ✅ ladder reached 12.5 % (nano10M @ 74 h, Dec 13); 3M @ 22 h = 22.3 %, 3M @ 74 h = 15.7 %.
3. The scaling table shows a clean monotone WER-vs-(params × data) curve ✅
   (22.3 → 15.7 → 12.5 %; P6 found the axes interact: α_params 0.48 → 0.16 once the
   corpus is saturated — Log 2026-12-13).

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
docs/                       # technical report + learning/case-study notes
scripts/                    # corpus builder/harvesters, fleet chains, eval + GRPO wrappers
nano/                       # text, tokenizer wrapper, data prep, model, train, sample, eval
data/                       # shared text assets: harvest baselines + THE RULER (200 utts)
dataall/                    # current-era artifacts (frames.gitignored; one dir per corpus era)
models/runs/<variant_g4_era_tag>/   # one dir per training run (gitignored)
samples/<era_tag>_<variant>/        # one dir per eval run: wavs + wer.json (untracked since 2026-12-08)
pools/                      # GRPO rollout pools (evidence tracked)
/run/media/pi/Data2/datasets-tts/corpus-libra-all/   # THE teacher corpus, one physical root
                                    # (x811 drive; z270 mounts via sshfs) — 78,011 deduped utts
```

Era tags: live = `all` (consolidated 130 h), `all300` (same corpus, 300k-step run).
Historic (artifacts deleted 2026-12-14, numbers live in the dated log below): `big` = 22 h,
`big88` = 74 h, `big88w` = warm-start on 8x. (2026-12-14: corpus roots corpus-libra-{ljs,gut,gut2,4x,8x,tts}
consolidated into corpus-libra-all and deleted; ruler grew 50→200 utts, noise ±2.5→~±1 pp.)

## Log

- 2026-12-24 18:0x (**P13 VERDICT: capacity tax, not dilution — `nano30M_g4_dataall3b`**):
  648,560 steps/40 ep in 69 h (154-168 steps/min steady), best val CE **3.8617** (-0.081 vs
  P12 on the matched split). Dual eval: **EN ruler 10.85 %** (vs 13.57 % bilingual-11.8M:
  -2.7 pp, recovering 80 % of the bilingual penalty; +0.64 pp vs the EN-only record 10.21 %
  = inside the +-1 pp ruler noise band) and **ZH CER 6.49 %** (-2.6 pp / -28 % vs 9.09 %).
  => Bilingual at 2.6x params is essentially FREE for EN and big-positive for ZH. Scaling
  note: alpha between 11.8M (13.57) and 30.5M (10.85) on the bilingual axis ~= 0.79 steeper
  than the old EN-only alpha_params (0.16-0.48)?? - treat as one datapoint, but it says
  CAPACITY was the binding constraint, echoing P10's "no data floor" lesson. New overall
  record holder. Next candidates (user pick): 30M EN-only control (clean decomposition),
  60M rung, or zh ruler enlarged to 200 utts to sharpen the CER ruler (it is +-2 pp at n=50).
- 2026-12-21 19:4x (**P12 BILINGUAL VERDICT + P13 launch**): `nano10M_g4_dataall3` (735 h,
  11.81M, 20 ep/318k steps, best val CE 3.9431) dual-evaluated: **EN ruler 13.57 %**
  (+3.36 pp vs the 10.21 % EN-only record = the price of Chinese at fixed 11.8M params) and
  **ZH 50-ruler CER 9.09 %** — first-ever Chinese score from the ladder, from scratch, zero
  zh-specific design (worst utt 29 %, top failures t040/t018). zh1 tail closed the corpus:
  corpus-libra-all = 445,568 rows FINAL, dataall3b = 409,607 utts = 748.8 h (tracked).
  P13 launched 19:43 on the 2080 Ti: `nano30M` (new variant d384/18L/GQA16-4/ff1536/rank128
  = 30.52M, budget raised 15M->32M per user), dataall3b, **40 epochs** = 648,560 steps
  (~140 steps/min measured -> ETA ~Dec 25 01:00). Question it answers: is the +3.4 pp a
  capacity tax (recoverable at 30M) or a dilution tax (not)?
- 2026-12-20 22:50 (**P12 BILINGUAL flagship launched**, z270 2080 Ti): zh1 frozen at 213,470
  synthesis rows (97.0 %; tail ~6.5 k deferred to a later dataall3b) -> merged as prefix `z`
  (895 dedupe drops) -> **corpus-libra-all = 438,169 rows** -> `dataall3`: kept **402,285 utts
  = 734.8 h** (dropped 35,884 = 8.2 %), cps_by_lang en 14.25 / zh 3.93 (sanity OK), train/val
  382,171 / 20,114. Run = nano10M g4 from scratch, **11.811 M params** (Hanzi vocab grew it vs
  10.93 M EN-only, still under 15 M budget), 20 ep = 318,480 steps. Measured clean-GPU speed
  ~33 ktok/s -> ETA ~16 h (finish ~Dec 21 15:00), then dual eval: en 200-ruler + zh 50-ruler.
  Ops notes: (a) pkill via ssh sh -c self-killed the chain shell when the pattern matched the
  shell's own cmdline - orphan pythons survived, kill by PID instead; (b) the silent stall of
  the Dec-20 relay chain B = same subshell-mystery, fired manually at 16:11.
- 2026-12-20 16:1x (**P11 CLOSED - res predictor NOT adopted**): noise-augmented v2/v3 trained
  (20 M, --noise 0.1/0.3, x811 970M). WER trend 18.27 -> 15.63 -> 15.86 (plateau), envelope
  45.8/45.7 (crispness win vs mean-fill holds at -20 % but slightly below clean-trained v1).
  Decision gate was WER <= ~11 %: not met, trend flat at p=0.3, and crispness degrades with p.
  Conclusion: next-code CE on residual groups does NOT equal decoder-preferred residuals;
  closing the gap needs training on nano's own sampled streams (true scheduled sampling,
  requires 182k nano-sampled 0-3 corpora - expensive) - not worth it against the ladder's
  10.21 % mean-fill baseline. Bolt-on modules stay experimental; ladder unchanged.
- 2026-12-19 02:5x (**P11 res-predictor pilot verdict**): bolt-on stage predicting groups 4-15
  conditioned on nano's sampled 0-3 stream (Libra's talker+predictor split; frames.pt reused
  as-is, delay rows in, delay semantics in trainer + `scripts/eval_res.py`). Trained 42 M
  (dim384) and 20 M (dim256) x 6 layers, 2 ep each (37/25 min on z270). Results (200-ruler):
  * crispness vs teacher decode (alignment-free log-mel envelope distance, `scripts/res_quality.py`):
    **56.9 -> 41.8 (-27 %)** — user ears: "some improvement" ✓
  * WER: **10.21 -> 19.1 %** (42 M); 18.3 % (20 M). Temperature sweep t=0.7/0.3/0.05:
    19.1/19.5/19.3 % — temperature-invariant, so the damage is CONTENT not sampling
    => exposure bias: trainer only ever saw clean teacher 0-3 rows; at inference it faces
    nano's sampled (slightly wrong) 0-3 plus its own misaligned residual history, and the
    decoder punishes misaligned RVQ detail.
  * size 42 -> 20 M: identical quality (envelope 41.77 vs 41.81, WER even a hair better)
    => **19.4 M predictor is enough — Libra-scale confirmed**.
  * ladder impact: NONE — 10.9 M ladder model stays frozen/valid; res is a post-hoc module,
    no full retrain needed either way.
  Next (v2): `--noise` flag (corrupt input 0-3 codes ~10 % during training = cheap
  scheduled-sampling), ~1 h, host = 970M once w2's zh bucket closes ~Dec 20 midday. Adopt as
  quality layer only if v2 reaches WER <= ~11 % while keeping the crispness win.
- 2026-12-18 21:55 (**P10 VERDICT: data-NOVELTY pays - `nano10M_g4_all2` = 10.21 % full /
  10.40 % old-50 @t0.3**): 400 h corpus (dataall2, train 182,432) from scratch, 152,020 steps,
  best val 3.9864 near schedule end, 7.8 h wall on the 2080 Ti (360-373 steps/min measured -
  earlier multi-day ETAs were wildly conservative). vs P9 (130 h, best 11.92): **-1.71 pp
  full / -2.89 pp old-50, both rulers agree => real**. alpha_data for 130->400 h = 0.14
  (half the 74->130 slope): novel data pays with diminishing returns; next quality axis is
  capacity/residual-groups, not another data triple. README table + scaling paragraph updated.
  Eval artifacts: samples/all2_ruler/ + wer.json (untracked), run folder models/runs/
  nano10M_g4_all2/ (vocab+logs now synced to BOTH hosts - gotcha logged earlier today).

- 2026-12-18 evening (**`nano10M_g4_all2` control run DONE** 152,040 steps/20 ep at 20:24,
  7.8 h wall — 360-373 steps/min, way faster than old-era ETA guesses):
  * val CE fell monotonically to the end: best **3.9864** near the finish, no overfit plateau
    at all (P9's 4.09-floor-at-188k on dataall was DATA starvation, not a training pathology -
    400 h just keeps paying). eval_log/loss curve/`vocab.json` in `models/runs/nano10M_g4_all2/`.
  * GOTCHA: `nano/sample.py` loads `vocab.json` from the CKPT's parent dir - the eval chain
    died because I rsynced only best.pt. Fix = rsync whole small files set (vocab.json +
    logs, ~KB-MB). Rerun launched manually at 21:35 (970M sampling + whisper CPU,
    MEANCODES=dataall2/mean_codes.npy REFS=dataall2/refs.tsv, log /tmp/opencode/all2_eval2.log).
    Verdict (200-ruler WER @t0.3) expected ~23:15.
  * zh1: 100,647/220,000 @ 21/min (w1+w2); w2 bucket closes ~Dec 20 morning.

- 2026-12-18 ~13:15 (user: free the 2080 Ti -> EN control run starts): killed w0's zh worker
  at 53,870 utts (loop pid 2029148 before python 2029151 - retry-loop-first, no respawn),
  GPU0 idle, M6000+970M keep synthesizing. Launched the from-scratch control on z270 GPU0:
  `GPU=0 VARIANT=nano10M NAME=all2 EPOCHS=20 CORPUS=dataall2 scripts/train_z270.sh`
  (20 epochs x 7,601 steps = 152,020 steps on train=182,432; log /tmp/train_10mall2.log,
  marker `done. best val`). Healthy at 52.9 ktok/s ep00. zh1 w0 bucket left unfinished
  (~56k of its 110k share) - catch-up run later on any freed GPU; merge is resumable.

- 2026-12-17 evening (gut3 COMPLETE -> dataall2 armed; cleanup per user):
  * **gut3 done** (150,478 lines; w1 closed ~13:00, M6000 relayed to zh1 same minute -
    user decision logged above). zh1 full trio ~46/min, ~33k/220k at 16:35.
  * **`dataall2` built** (CPU chain, 5 min): merge rerun folded gut3 tail -> corpus-libra-all
    **225,568 rows**; `nano.data prepare` kept **192,231 utts** (225,568-192,231 dropped by
    per-lang cps/duration filters - new bilingual pacing rules bite; train=182,432 val=9,799,
    p6_ruler_fix moved 188 ruler utts out of train, ids already prefixed); rsynced to z270.
    NOTE eval refs for the all2 era = `dataall2/refs.tsv`.
  * **Deleted** (user OK): `corpus-libra-gut3/` root (285 MB dedup-drop leftovers) and
    `dataall/` on both hosts (915 MB each; the 3 git-tracked metadata files `git rm`'d -
    recoverable via `git show <old-sha>:dataall/refs.tsv` if an old-era split is ever needed).
    Data2 now 572 GB free.
  * Training launch (`nano10M_g4_all2`, ~150k steps) waits for the 2080 Ti to be freed from
    zh1 - user's call, natural at zh1 ~150-180k (~Dec 19).

- 2026-12-17 (user decision: M6000 joins zh1 after gut3): all three GPUs go full-zh when
  w1's English tail closes (~12:30; its relay is already armed). The `dataall2` low-rep
  training run therefore WAITS for GPU availability - zh1 is the priority until it closes
  (~Dec 20 evening). Consequence + option: merge + `nano.data prepare` + ruler-fix for
  dataall2 run TODAY on x811 CPUs (no GPU needed), train scripts rsynced to z270, and the
  training launch (2080 Ti, 56 ktok/s, ~150k steps ~2.5 d) starts when we choose to cut a
  worker loose - natural point is when zh1 reaches ~150-180k utts (already a huge harvest)
  or at zh1 completion. Decision on THAT timing stays open; nothing else changes.

- 2026-12-17 02:40 (gut3 94 % + first zh1 hours + ghost-worker catch):
  * **zh1 is LIVE**: w0's gut3 bucket hit COMPLETE ~01:24, its relay fired within 5 min and the
    2080 Ti has been synthesizing Chinese since (25/min, `corpus-libra-zh1` already >1.7k utts).
    Relay design (baseline-counted COMPLETE watch) works. w2's gut3 ETA ~04:30 -> zh next.
  * **Ghost worker caught**: gut3 showed 449 duplicate ids. Cause: the Dec-15 z270 launcher
    chained `setsid nohup bash -c "w0 synth" && setsid nohup bash -c "w1 synth"` WITHOUT
    `</dev/null` on the first setsid -> it held the ssh alive (foreground), and when w0's
    synth_shard finally exited at 01:24, the chain ADVANCED and re-launched w1's gut3 shard.
    For ~70 min two `--worker 1` processes wrote the same shard (wav files overwritten in
    place, jsonl got dup lines). Killed loop-then-python (2028989/2028992); original w1
    (1800128) + zh w0 (2029151) untouched, GPUs healthy. Lesson repeated: one launch per
    `ssh -n -f '... </dev/null >log 2>&1'`, NEVER chain two synth launches with &&.
  * Dup lines are harmless: merge dedups by id; gut3 line count is briefly inflated by ~7/min
    per ghost - trust unique-id counts when near completion.

- 2026-12-16 (judge model moved into repo, user request): `whisper-turbo-ct2` now lives at
  **`models/whisper-turbo-ct2/` in the repo on both hosts** - same pattern as
  `models/Qwen3-TTS-Tokenizer-12Hz`: metadata (config/tokenizer/vocab/merges/normalizer,
  ~5 MB) is git-tracked, only `model.bin` (814 MB, ct2 int8) is local per host
  (`.gitignore` entry, copied there manually once per box). Old homes deleted
  (x811 Data2/models/, z270 ~/models/). Evals run from repo root (`eval_run.sh` cd's itself),
  so zh runs are now just `WMODEL=models/whisper-turbo-ct2` on BOTH hosts - README updated.
  Load+transcribe smoke tests pass x811 (X811-IN-REPO-JUDGE-OK) and z270
  (Z270-IN-REPO-JUDGE-OK, venv_m6000 fw 1.2.1/ct2 4.9.2, CPU int8, language=zh).
  Note: z270 `git pull` refuses over identical untracked files - `rm` the 7 metadata
  files first, git restores them; model.bin (md5 1a68d225..) untouched.

- 2026-12-16 (z270 zh synth/eval environment set up, verified end to end):
  * git synced (main@9547c9b), `venv_m6000` gained `faster-whisper==1.2.1` +
    `ctranslate2==4.9.2` (exact x811 pins) via pip.
  * zh judge staged at `~/models/whisper-turbo-ct2` (782 MB, LAN scp of the local ct2 int8
    dir, all vocab/tokenizer metadata present) — loads CPU int8 and transcribes corpus audio
    correctly (Z270-JUDGE-OK smoke test). On z270 pass `WMODEL=/home/pi/models/whisper-turbo-ct2`.
  * zh teacher synthesis verified on z270 GPUs: Hanzi sentence through `LibraTTS()` (venv,
    auto-detects CUDA) -> 3.8 s nina audio, rms 0.154. The zh relays' command shape is exactly
    what was tested.
  * GOTCHAS confirmed: ct2 4.9.2 wants ISO lang codes (`en`/`zh`, not `english`) — eval_wer's
    friendly mapping already handles this, but raw faster-whisper calls on z270 must pass `en`;
    old `corpus-libra-all/corpus.jsonl` stores wav paths RELATIVE to the jsonl dir (and newer
    rows carry x811-absolute paths) — anything judging corpus audio directly must resolve
    relative paths against the jsonl directory.
  * zh1 auto-relay armed on all three workers: each polls its own gut3 log for a NEW
    `worker N COMPLETE` (baseline-counted: stale COMPLETE lines from Dec 14 exist, plain grep
    would fire immediately) then starts `synth_shard.sh` on `data/texts_zh_1.txt` ->
    `corpus-libra-zh1` on the same GPU/weight. Zero idle GPU time between campaigns.

- 2026-12-16 (user probe: add CPU synth workers?): **NO-GO, benched honestly.** The torch
  backend does run pure-CPU on the safetensors (device=cpu bf16 via CUDA_VISIBLE_DEVICES=""
  -- format was never the question, the autoregressive per-frame path is). Marginal rates
  over 6 real corpus utts: z270 i7-7700K 6-thread **0.41 utts/min** (RTF~27), x811
  i7-4710MQ 5-thread **0.28 utts/min** (RTF~31) -- +0.9 % / +0.6 % of the 47/min GPU fleet.
  7.5 s of audio: 3.5 s on the 2080 Ti vs 7.7 min on the desktop CPU. The ONNX CPU backend
  (1.74 GB graphs, download cancelled per user) might give 3-8x, still ~2-6 % of fleet ->
  skip. Lesson: an ~90-step/frame talker is launch-latency-bound on CPU; only batch-parallel
  hardware earns this model. Fleet stays 23,14,9.

- 2026-12-15 21:0x: **P9 result: all300_nano10M WER 11.92 % full / 13.29 % old-50 (t 0.3,
  200-ruler)** — vs 150k-run best@152k bridge 11.80 % at same temp. 2.3x steps on the same
  130 h = statistical tie (slightly behind, directionally consistent with its slightly worse
  CE 4.0917@188k vs 4.0865). Overfit onset ~188k steps on 130 h is now confirmed at WER
  level, not just CE. Consequence: the 10M/130 h ceiling ~= 12 %; only the data axis (gut3
  ~400 h, ~17-24 epochs regime) can move it. Eval temp finally actually 0.3 (bug fix
  69695ef). Samples: samples/all300_nano10M (untracked as always).
- Synth after eval: trio complete -- worker0 25/min, worker1 13/min, worker2 9/min
  (auto-armed post-eval, p10_chain pattern works); fleet 47/min; gut3 done ~Dec 17 midday;
  zh1 (220k utts -> corpus-libra-zh1) queues next with identical fleet, TEXTS/OUT swapped.

- 2026-12-15 20:0x: **z270 back (no reboot -- 18d uptime; all300 survived the outage**
  and had run 216k->345.6k by itself; share still mounted, pull clean). User call: stop
  the 109-epoch schedule, evaluate last result, resume synth.
  - all300 stopped at ~345.6k (val 4.1022@344k vs best 4.0917@188k -- overfit thesis
    holds); best.pt rsynced to x811; **eval running at t=0.3** (p9 chain had died in the
    outage, replaced by direct eval; WER ETA ~22:30).
  - synth resumed: worker0 2080Ti + worker1 M6000 live (corpus-libra-gut3 at 53.5k/150k
    = 104 h); x811 worker2 auto-arms when the eval frees the 970M (~22:30, chain
    /tmp/opencode/p10_chain.log). Full fleet 46/min -> gut3 done ~Dec 17 early hours;
    zh1 (220k utts) queues behind it.
  - launch gotchas nailed: (a) `setsid nohup bash -c ... &` WITHOUT & runs FOREGROUND:
    an `A && B` ssh chain executes only A; the second worker silently never started.
    (b) reliable remote detach = `ssh -n -f host 'cd repo && ENV=... setsid nohup cmd
    </dev/null >log 2>&1'` (verified launching worker1). (c) old /tmp/synth_worker_N.log
    tails survive reconnects -- don't mistake pre-pause lines for fresh progress
    (check corpus.jsonl growth instead).

- 2026-12-15 (evening): **zh tone probe VERDICT = GO (with eyes open)** on x811.
  - judges: openai/whisper-large-v3-turbo -> ct2 int8, CPU (user call: large-v3 fp16
    too big for our GPUs; turbo = same accuracy, 8x cheaper; hf-mirror manual pull +
    ct2-transformers-converter; faster-whisper now gets friendly lang-code mapping).
  - **teacher-own codes, groups 4-15 MEAN-FILLED -> 6.36 % CER** (24 utts, nina zh);
    control same codes FULL (16 groups) -> **2.69 % CER = judge floor**. So mean-fill
    costs ~3.7 pp in zh: tones DO live partly in the discarded groups (hyp shows
    shihou->shehou, xinqin->xinjing tone swaps) but speech stays intelligible --
    0-3 carry content. NOT the catastrophe case; harvest proceeds.
  - consequences: (1) ~300 h zh harvest is SAFE to synthesize now (synthesis is
    representation-independent). (2) honest zh budget: nano-zh WER floor ~= 6-9 %
    vs en ~4 % at oracle; if the zh number later bugs us, the cheap fix is more
    modeled groups (g8) or a tiny residual predictor -- logged as an option, not a task.
  - harvest #1 committed: data/texts_zh_1.txt = 220,000 zh wiki sentences (t2s via
    OpenCC -> one script, coverage-capped to 3,000 Hanzi (87 % survival after t2s),
    deduped vs 78k en corpus + the 50-utt zh ruler data/eval_texts_zh.txt), est 318 h.

- 2026-12-15 (setup done, z270 still offline): **zh groundwork landed while waiting**
  - **Representation decision (user call, overrides my pinyin-IPA preference):
    HANZI-AS-TOKEN.** `nano/text.py` routes by script: English -> espeak IPA
    (byte-identical to before, plus the `<` lang prefix); Chinese -> the Hanzi
    themselves with `>` prefix (NFKC, spaces/latin stripped, punctuation kept).
    The teacher G2Ps Hanzi internally, so the LM is fed exactly what the teacher
    reads and learns char->codes (tones included) on its own. Vocab: data-grown,
    corpus-side coverage cap 3,000 Hanzi (~+1.2M embedding rows at 10M).
    `nano/data.py` / `nano/model.py` still need ZERO changes (vocab.json drives
    everything; prepare() smoke-tested: zh Hanzi + `<`/`>` auto-enter vocab).
  - `scripts/zh_texts.py`: Chinese-Wikipedia harvest pipeline (markup strip,
    Hanzi-ratio + pure-Hanzi filters — latin rejected so pass-through == refs,
    coverage-ranked 3k-Hanzi budget cut, phoneme-window cap now = char cap,
    dedupe vs corpus). Mini-XML tests pass. Source dump downloading (~1.8 GB,
    slow link ~80 KB/s, ETA overnight).
  - density: Hanzi tokens are 1 slot/char -> window allows ~40-char utts easily;
    zh runs ~5 s/utt, 300 h = ~220k utts (script default).
  - `nano/eval_wer.py`: CJK refs -> character-level (CER), en path untouched;
    whisper device auto-picks cuda float16 (large-v3 on CPU is too slow).
  - whisper large-v3: hf-mirror flaky (502s), retry loops armed for large-v3 AND
    multilingual small as interim judge (/tmp/opencode/whisper_large3|small.log).
  - **TONE PROBE (independent of representation choice): synth DONE** (24 zh
    utts, nina, mean 4.9 s -> reconfirms 300 h = ~220k utts); mean-fill decode
    DONE (`corpus-libra-zh-probe/probe_meanfill`, 24 wavs, groups 4-15 = mean
    codes); **judging waits on large-v3** (or small as interim). Gate for the
    whole 300 h spend: does mean-filling residuals wreck Mandarin tones?
- 2026-12-15 (queued, z270 offline): **bilingual campaign — nina × (en+zh), target ~300 h
  Chinese harvest** (user call). Ordered backlog, cheapest falsifier first:
  1. **Tone/oracle probe (~1 GPU-h, can run on x811 970M alone, anytime)** — teacher-synth
     ~20 nina zh utterances, decode teacher-own-codes with groups 4–15 mean-filled
     (oracle_meanfill pattern), judge with a *Chinese* ASR. GO if zh oracle WER stays low;
     if tones collapse in the mean-filled groups, zh needs modeled residuals (small
     predictor / more groups) BEFORE spending 300 h of synthesis.
  2. **zh text supply** (~1 day script work): new `scripts/zh_texts.py` — Hanzi-range filter,
     sentence split, 10..172-char window, dedupe; target ~170k sentences (300 h at zh's
     ~6.4 s/utt; zh is ~3× denser than en per char). Register: plain modern prose/news.
  3. **Harvest 300 h** (fleet): same synth_shard workers, voice=nina, Hanzi text ->
     lang auto-zh in the teacher (no flag needed; make_teacher_corpus passes through).
     ~220k utts (~5 s each) at ~60/min full fleet ≈ 2.5–3 days — run it
     AFTER gut3 finishes (Thursday) to keep the single synth queue simple.
     Corpus stays single-source: new root corpus-libra-zh1, merged later with zh prefix.
  4. **Architecture diff** — DONE 2026-12-15 (see entry above): Hanzi-as-tokens
     w/ `<`/`>` lang prefixes, 3k-Hanzi coverage budget; no model/data code changes.
  5. **Prepare+train**: dataall4 = ~400 h en + 300 h zh, from-scratch 150k steps
     (~zh share ~40 % — expect some en regression, measure it on the frozen 200-ruler).
  6. **Eval**: keep the en 200-ruler untouched; add a 50-utt zh sub-ruler judged by
     faster-whisper large-v3 (needs download; CPU too slow — run zh judging on 2080 Ti
     when z270 is back). Report en-WER and zh-WER side by side, never merged.
  Also still in flight/queued around this: all300 resume finished? -> P9 chain collects +
  evals when z270 returns (log /tmp/train_10mall300.log; chain armed x811-side, its ssh
  waits will ride through the outage); gut3 synth paused at 50,885/150,000 utts — resume
  on z270 return with the trio (WEIGHTS=23,14,9).

- 2026-12-14: **P8 — one corpus + 200-utt ruler + 130 h from-scratch 10M: 12.30 % full / 13.64 %
  old-50 subset ⇒ ties the 74 h plateau, does not yet beat it.** Chain (p8_chain.sh) ran
  unattended: prepare `dataall` kept 70,092 utts / 124.7 h, ruler evicted from train
  (train=66,417 val=3,694) → z270 2080 Ti 152,240 steps (55 epochs, ~6.6 h, sanity gate passed).
  Val CE best 4.0865 @152k = *the final step* — under-trained at cutoff (train→val gap +0.18 nats,
  no overfit sign yet, unlike big88's +0.63 with val rising after 84k). Eval first covered only
  181/200: 3 ruler utts exceed sample.py's 172-char window (194/203/204), 16 more sampled but
  never scored; repaired by re-drawing all 19 seeded (20261214+1) with a ≤172-char filter added
  to ruler_expand.py — leak check 0/200 exact texts in dataall train (corpus dedup keys on
  text.lower(), prepare evicts ruler ids; both guards verified). Bug: nano.sample hardcoded
  data/mean_codes.npy and died post-consolidation — fixed (--mean-codes flag + MEANCODES env in
  eval_run.sh; data copy restored as symlink into dataall).
  - **Result on the new ruler: 12.30 %** (3,448 ref words; bt 11.1 / gt 12.2 / lt 13.4 %;
    57/200 utts at 0 % WER) — first point on the 200 ruler, noise ~±1 pp by construction.
    Old-50 subset **13.64 %** vs big88-best 12.49 %: paired bootstrap Δ +1.16 pp
    CI [−1.19, +3.52] crosses 0 ⇒ vs the honest ~14–15 % 74 h plateau this is a tie at best —
    and confounded by exposure: same 150k-step budget = 55 epochs on 130 h vs ~110 on 74 h.
    The data-novelty axis is *not* falsified, it's under-measured; the clean follow-up is
    extending the 130 h run to ~300k steps (removes the under-training confound; the model
    shows zero overfit at 152k).
  - Ruler provenance: first 50 lines = legacy subset (scripts/wer_subset.py scores both);
    dataall/{vocab,split,refs.tsv} committed; full-200 and subset must be quoted together.
  - Open axes after P8: (a) 130 h × 300k steps; (b) groups-8 fuzziness axis (~7 h, idle GPUs);
    (c) 30M capacity probe (α_params≈0.16 predicts ~2 pp at best).
- 2026-12-14 (evening, P9 aborted + cleanup): **300k run stopped at ~218k steps by user call** —
  synthesis speedup of the Gutenberg-3 harvest (150k new sentences, corpus+dedup-guarded, into
  corpus-libra-gut3 with 3-GPU weighted fleet at 43/min) outweighed finishing the steps axis.
  Evidence it was the right trade: by 216k the 300k run's val CE best was **4.0917@188k — slightly
  WORSE than the 150k run's 4.0865@152k** — and val was climbing (4.0984@216k) while train_ema kept
  falling (3.88 vs 3.90): mild overfit had begun on 130 h too, so more steps on a fixed corpus was
  already past its payoff point. (Initial same-evening note claimed "4.0586@116k, CE improving" —
  misread from memory; corrected against eval_log.tsv: exposure helps CE only up to ~188k.)
  Temp 0.3 bridge eval of all_nano10M: **11.80 %** (vs 12.30 % at 0.2) — temp raise is free.
  **Era retirement**: run dirs + sample dirs of nano3M_g4_big, nano3M_g4_big88, nano10M_g4_big88,
  nano10M_g4_big88w deleted on both hosts (~1.6 GB); era-only scripts deleted (big_nano3m.sh,
  p6_fleet.sh, p6_tail.sh, p7_chain.sh, p7_warm.sh, merge_corpus_4x.py); live-code usage examples
  repointed at the all-era. Their numbers survive only in this log + the README table — precedent
  from the Dec-13 ladder-rung retirement: history in docs, not in live code.

- 2026-12-11: **corpus-4x + 10M campaign launched** (goal: 22.31% → single digits; 22 h/3M is
  now the proven ceiling of that corpus, GRPO round-1 was null, so the two remaining axes are
  data and capacity — one at a time, data first per the opened overfit gap).
  (a) Harvested 35,000 Gutenberg classic sentences (scripts/gut_texts.py: same register
  LJSpeech was read from, 10–200 chars + charset filters, deduped vs LJSpeech, mean 93 ch)
  → data/texts_gutenberg.txt.
  (b) Synthesis RUNNING detached into corpus-libra-gut (make_teacher_corpus.py, resume-safe,
  ~12/min → ETA ~Dec 13–14, log gut_synth.log).
  (c) scripts/merge_corpus_4x.py merges ljs+gut roots (l/g-prefixed ids, absolute paths) →
  prepare() unmodified.
  Runbook when synthesis lands: merge → prepare (expect ~46k utts / ~88 h) → retrain nano3M
  same 250k steps = pure data-gain attribution, expect ~13–16% (data-α≈0.36 measured
  0.12h→22h) → then new nano10M VARIANTS entry (d≈256, 8L — fits 4 GB fp32, ~8–10 ktok/s ⇒
  budget ~400k steps) on the 88 h corpus, expect another ×~0.55 ⇒ ~8–9%.
  Honest ceiling statement: even both axes ≈ single-digit WER, not Libra's 1.64% — that
  distance is 300M scale + 9k h + RL, all measured as worth little at our size.
- 2026-12-13: **P6 results — data axis lands (+6.6 pp), capacity axis MISSES (−3.2 pp vs
  prediction)** on the fixed 50-utt ruler. Corpus-4x: 46,882 raw utts → prepare kept
  **73.7 h / 40,917** (dropped 5,965: 976 Gutenberg sentences blow the 176-phoneme text
  window despite passing 200-char filter — harvest-filter bug worth remembering; rest > 12 s).
  3-GPU weighted synthesis (~44/min, corpus in ~14 h vs 4 d) and fleet auto-chain (merge→
  prepare→ruler-protect→train→eval) both worked unattended. Ruler comparability: ids re-prefixed
  (lt*/gt*), 48/50 evicted from the fresh random train split.
  - **nano3M @ 74 h: WER 15.72 %** (pred ~14 %, band 13–16 ✓) — data ×3.35 → ×0.705 ⇒
    **α_data≈0.29** (shallower than the 0.36 extrapolation). best val 4.230, g0 0.92,
    10/50 perfect, 30/50 ≤ 15 %.
  - **nano10M @ 74 h: WER 12.49 %** (pred ~8 %, miss). params ×4.4 → ×0.795 ⇒ **α_params≈0.16**
    at 74 h vs 0.48 at 22 h — capacity slope collapses on saturated data. Direct evidence:
    10M val CE bottoms at step 84k (4.197, better than 3M's best 4.230!) then +0.12 overfit
    climb over 320k steps; the 12.49 % WER came from that 84k CE-best ckpt. Median 8.3 %,
    14/50 perfect.
  - **10M-last (401k) control eval: WER 14.80 %** — the overfit price tag is exactly **+2.3 pp**
    vs best.pt's 12.49 %. So much of the "prediction miss" is a *schedule* miss (step budget
    derived from params, but on a fixed corpus bigger models need FEWER epochs: 10M peaked at
    52 ep, 3M was still improving at 155 ep). Checkpoint discipline (CE-best) was load-bearing.
  - Interpretation (one line): the two axes are not separable — past ~3M params the corpus,
    not the model, binds; joint scaling would demand data ∝ params (α_p/α_d≈0.5/0.3≈1.7×).
    Next levers, in order: more data (corpus-8x / fix the 976-sentence window loss), then
    capacity; tuning 10M's LR/steps could claw a bit but is not the binding constraint.
  - **P7b — nano10M warm-start on 8x (150k steps, LR 3e-4): WER 15.38 %** (pred ~10.4 % —
    falsified, but read the curve first): val CE on 8x-val was **4.0651 at step 4000** — i.e.
    what the *original* 4x-84k model scored upon first seeing 8x val — jumped to ~4.10 (full-LR
    warm shock), recovered to a 4.082 plateau, **never back below the starting 4.0651**. So
    150k steps on +56 h of brand-new training data could not beat the model that had never seen
    it; best.pt therefore = the step-4000 shock-phase ckpt. Paired bootstrap vs the 12.49 run:
    **+2.58 pp, 95 % CI [−0.52, +5.04] — crosses 0** (noise probe: 4x rerun 15.03 at equal CE).
  - **The real P7 finding**: the second Gutenberg harvest is ~information-free — same 60 books'
    leftovers, same voice, same register, same length profile. **The data axis is saturated at
    ~74 h for this harvest strategy**; marginal data ≠ new data. Second-order lessons: CE-best
    ckpt selection is fragile when the *ruler* lives in a narrower register (LJS-era) than the
    val mix; and full-LR warm starts shock a converged model (warmup 200, lr 3e-4 → +0.035 CE
    spike before recovery) — use lr/3 + longer warmup if warm-starting again.
  - **Ladder correction under noise**: 10M@74 h now has three points — 12.49 / 15.03 / 15.38.
    Treat 12.49 as the lucky tail; the honest 10M plateau on this corpus is ~14–15 %, so the
    3M→10M param gain (15.7 → ~14.8) is *inside* the ±2.5 pp noise band. All future A/B claims
    need paired tests, and the ruler should grow from 50 utts (±2.5 pp) to ~200 (±~1 pp)
    before small gaps are trusted.
- 2026-12-13 (P7 misfire + a ruler-noise discovery): p7_chain completed end-to-end but its
  **training step silently ran the wrong experiment** — z270's repo was still at `bcb0261` when
  the chain launched (the passthrough commit `0f874ac` was pushed but the z270 pull in that
  command had already run; reflog proved it), so the *old* train_z270.sh ate CORPUS/INIT →
  10M from scratch on the old 4x corpus for 87k steps. Eval 15.03 % (numbers captured here in
  the log; run + sample dirs deleted after renaming, `big160w` mislabel gone with them).
  The rerun is actually a **free robustness probe**: its best CE 4.1988@68k ≈ the original
  4.1967@84k, yet ruler WER 15.03 % vs 12.49 % ⇒ **the fixed-50 ruler carries ~±2.5 pp noise**;
  treat single-point WER diffs < ~3 pp as seed noise (CE must be a poor proxy at this scale,
  or the ruler is — probably both, consistent with the GRPO bootstrap CI).
  Fixed process: `scripts/p7_warm.sh` now (a) pulls z270 + greps the passthrough before launch,
  (b) asserts the train log shows `init-from` AND `train=66690` within 4 min or aborts.
  Real warm run `nano10M_g4_big88w` launched 19:07 (150k steps, ~6.6 h, WER ≈ 02:30–03:00);
  prediction unchanged at ~10.4 % but now with an honest ±2.5 pp error bar.
- 2026-12-13 (cleanup): **retired the bottom ladder rungs** — nano100k/nano300k/nano1M removed
  from VARIANTS/budgets, dead scripts deleted (smoke_ladder, big_ladder, ljs_prep, bestof_probe),
  models/runs/nano1M_g4_big deleted; README results table + PLAN variant ladder now start at
  nano3M. The numbers stay in the dated logs and learning docs (0.88M→35.6 % is still the basis
  of the 22 h α_params≈0.48 estimate) — history without live code.
  Folder tidy: `pools/samples/` (an old archive of 22 h-era eval dirs + teacher demo wavs that
  had drifted out of sync with every script path) merged back into `samples/`; `pools/` now holds
  only GRPO pools. Convention documented in both layout sections: models/runs/<variant_g4_era>/,
  samples/<era_tag>_<variant>/ with era tags big (22 h) / big88 (74 h) / big88w (8x-warm).
- 2026-12-11 (later): **3-GPU weighted scale-out (final config)** — added --weights/--worker
  to make_teacher_corpus: worker k owns a residue bucket of the GLOBAL text index sized to
  its measured utts/min, so all workers end simultaneously. Rebalanced once from the
  23/14/6 estimate to measured **26,14,9** (970M = 8–9/min, not 6 — worth ~3 k extra
  texts/night vs its old solo share). Live: 2080 Ti 24/min ETA ~11.7 h, M6000 12–14/min
  ETA ~13 h, 970M 8/min ETA ~11.7 h — all GPUs pegged, combined ~44/min vs 6/min solo.
  Corpus 2,640/35,000, ETA ~06:00 Dec 12 (was Dec 15 single-970M). Verified bucket math:
  equal 3-way split would strand the 970M at 32 h and M6000 at 21 h; weighted mod-49 has
  every worker's ETA within 15 %.
- 2026-12-11 (later): **synthesis scale-out moved to z270, both GPUs live** (2080 Ti + M6000)
  at ~37/min (6/min→23/min GPU0 + 14/min GPU1), ETA ~15 h for the remaining 33.7k. Infra
  findings, all verified: (1) corpus stays single-source on the Data2 drive — z270 mounts it
  over sshfs (sshfs binary extracted from .deb into ~/bin, no sudo; reconnect opts +
  mountpoint-guard in scripts/synth_shard.sh, which restarts shards automatically);
  (2) shard-id stability via --shard-k/--shard-n (ids stay GLOBAL post-filter indices,
  verified 604/604 of the 1,208 done items rejoin their shards); (3) runtime rule:
  M6000 = Maxwell sm_52 = same arch as the 970M, so it needs an old-CUDA torch — cu130
  (~/venv, torch 2.13) has no sm_52 kernels at all; venv_m6000's torch 2.6.0+cu124 runs
  both GPUs fine; (4) both z270 venvs shipped transformers 5.x, which qwen_tts 0.1.1
  rejects (@check_model_inputs() signature break) — resolved per user call by installing
  transformers==4.57.3 straight into venv_m6000 (pip swap: tokenizers 0.22.2, hub 0.36.2,
  +accelerate; E2E synthesize→encode verified on the M6000). Known cost: datasets 5.2.0
  in that venv wants hub>=1.31 and now fails to import — when that work resurfaces,
  `pip install "datasets<4"` (3.x runs on hub 0.36). ~/venv (py3.12, torch 2.13+cu130,
  tf 5.15) untouched.
- 2026-12-10: **GRPO pilot round = honest null** — first round (pool 200 texts×G4 at temp 0.7:
  all 800 candidates sampled+ASR'd in 26 min, far cheaper than the 6 h estimate; update 198
  groups, |adv|≈0.75, KL≈0.01) lands WER **23.93%** vs base 22.31%: paired bootstrap
  +1.62 pp CI [−2.54, +5.90] → indistinguishable, not a regression. Two real bugs fixed en
  route: grpo pre-pass collate size-mismatch (batches padded to per-batch max → global TA) and
  meta.json vanishing before train (now re-written at pool completion + --ckpt fallback).
  Evidence hygiene lesson (sanoTTS' point, learned the hard way): a cleanup sweep during the
  Dec 9 server restart deleted every untracked wer.json — all eval JSONs are now COMMITTED
  (big_nano3M rebuilt from console log, verified to reproduce 22.31% exactly). Next: round 2
  with real steps (lr 2e-4, β 0.01, epochs 3, G 8) — if also null, shelve GRPO at this scale
  and pivot to Run C (--groups 8, fuzziness axis) / corpus-4x (the pre-declared data lever).
- 2026-12-09: **Run B — capacity axis confirmed** — nano3M (2.478M, groups 4, same 22 h +
  250k-step recipe, two user pauses via RESUME=1): val CE 4.391 (g0 **1.00**, g1 2.44,
  g2 2.92, g3 3.38, frame_acc 0.715), held-out **WER 22.31%** vs 1M's 35.61% — params ×2.8
  → WER ×0.63 ⇒ α≈0.48, at the top of the α~0.3–0.5 band predicted in Q7
  (docs/LEARNING_ARCHITECTURE.md). Distribution much healthier: per-utt median 17.8%
  (was 33%), 22/50 ≤15%, one perfect 0.0%; no rambling (mean 7.0 s). But train EMA 4.08
  vs val 4.39 — overfit gap OPENED (1M had zero gap): the data axis now also bites, the
  pre-declared signal that corpus-4× becomes justified. GRPO gate (≤28%) passed → pilot
  round launched: scripts/grpo_round.sh models/runs/nano3M_g4_big/best.pt nano3M 200 4.
- 2026-12-08: **P4 flagship result (22 h corpus)** — nano1M from scratch, 322k steps total
  (250k after a 72k-step user pause; ~21 h GPU wall). Final val: CE 4.519, g0 **1.146**,
  g1 2.55, g2 3.07, g3 3.68, frame_acc 0.690, val ppl 92 — plateaued over the last ~8k steps
  (two final evals identical to 0.0001), g0/g1/g2/g3 gradient confirms RVQ coarse→fine.
  Held-out **free-run WER 35.61%** (50 utts, temp 0.2; `samples/big_nano1M/`). Diagnosis:
  NOT length collapse — gen secs mean 6.9 / max 11.8 s vs LJSpeech ~10 s, only 3 utts <4 s;
  errors are in-utterance substitutions (worst 10 utts: 50–79% WER). Progression: 117% (0.12 h)
  → 35.6% (22 h) = corpus moved us 80+ pp, as the data-bound diagnosis predicted.
  Verdict: teacher-forced g0 CE 1.15 (~3.2 bits/frame) but 35.6% WER free-run = the residual
  is **exposure bias at 0.88M**, exactly the AR premium the case study (docs/CASE_STUDY_SANOTTS.md)
  quantifies from the other side (sanoTTS: 0.92% WER at 201k NAR on ~same data).
  Next levers, ranked: (1) listen test + ASR-reward rejection sampling (P5) — cheapest,
  and GRPO-style polish is proven at 300M; (2) nano-NAR sibling predicting a frozen
  decoder's latent instead of codes; (3) more steps = low value (val plateaued).

- 2026-12-05: Libra installed + benchmarked on GTX 970M (see report §7); 1M-param scope
  chosen over 100k after budget analysis; scaffold + P0/P1 scripts committed; tokenizer
  encoder downloaded.
- 2026-12-05: raw teacher corpus relocated to `/run/media/pi/Data2/datasets-tts/corpus-libra-tts`
  (916 GB drive, 774 GB free) per user; small artifacts stay in repo `data/`.
- 2026-12-05: **P0 passed** — tokenizer encode/decode round-trip exact length
  (`samples/roundtrip_tokenizer.wav`); codes are **(T,16) frame-first**, all 16 groups
  max ≤2047 → vocab ≈2048/group (the 4096-semantic-codebook risk did not materialize).
  espeak-ng via `espeakng-loader` ctypes (mode 0x02 = IPA). Train loop smoke-tested on
  1 utterance; ladder measured at 0.09/0.30/0.88/3.09M params (nano1M spec → 6L, rank 128).
  Corpus script defaults to `HF_HUB_OFFLINE=1` (captive-portal-proof; `--online` opt-out).
- 2026-12-05: **P1 passed** — 100-sentence corpus synthesized+tokenized in 7 min onto the
  big drive (`nano.data prepare`: 0.122 h kept, 43-phone vocab, cps 14.9).
- 2026-12-05: **oracle group-count experiment rewrites phase 1**: WER vs modeled groups
  1/2/3/4 = 85/62/38/**0**% → ALL variants model groups 0–3 with the **delay pattern**;
  mean-fill only groups 4–15. (Old g=1 runs/checkpoints superseded; ladder re-specced
  to 0.126/0.370/0.882/2.477M via emb rank 8/16/32/64.)
- 2026-12-05: **position-consistency bug found** — teacher-forced accuracy depended on batch
  layout: batch16 CE 0.11/acc 1.000 vs batch1 CE 3.79/acc 0.415 on identical data (audio
  RoPE positions drift with batch max text length; inference never matches). Fix: fixed
  LTEXT=96 window (text padded to constant length; audio positions batch-invariant and
  identical at inference). Overfit WER was 104% (greedy too) before the fix → retraining.
- 2026-12-07: **diagnostic confirms data-bound regime** — nano1M 45k steps on 90 utts: val g0 CE
  6.80→5.91 (12k→45k), frame_acc 0.30, held-out WER 117% at temp 0.2: more compute deepens
  memorization, not generalization. 0.11 h of audio is the wall; corpus is the fix (in flight:
  LJSpeech synthesis 9/min — longer utterances than the toy 100 — ETA ~13 h). Also: train.py
  now writes loss_log/eval_log TSVs + loss.png on every checkpoint save.
- 2026-12-05: **P4 smoke ladder run** (90-utt corpus, 3000 ep, held-out WER): all variants
  ~100% WER at temperature 0.7 while overfit16 was 8.67% at 0.2 — two causes, both real:
  (a) decoding temp (small AR models ramble at 0.7; eval_run.sh now uses 0.2), (b) pure
  memorization: 0.12 h audio is ~nothing for a codec LM (val frame_acc ~0.29, g0 CE 6.8 vs
  7.63 uniform). Verdict: the ladder cannot differentiate until the corpus grows; next step
  is the ~13k-sentence corpus, then rerun. (Diagnosis: train-utt WER vs val-utt WER at 0.2.)
- 2026-12-05: **P2 passed** — overfit16 free-run sampling reaches **WER 8.67%** (11/16 utts
  ≤ 15%, several perfect) after fixing the alignment: right-padding still let phoneme→audio
  RoPE distances vary with text length while inference saw none of it; **left-padding**
  (SEP last, right-aligned local context) fixed it. Teacher-forced g0 CE 0.11/acc 1.000 now
  identical at batch 16 and 1. Residual WER = acoustic ambiguity (4/16 groups modeled, mean
  fill), not drift. Fitting runs at rank 32/dropout 0 to isolate exposure bias — default
  nano100k (rank 8) to be measured on the ladder.
- 2026-12-05: three real bugs found+fixed: GQA repeat on the wrong axis; frame_0 never
  predicted from text (→ SEP predicts row 0, empty-prefix generation); frame-sync heads
  drifting → delay pattern + structural EOS/DPAD masking + col-0-EOS+flush stop rule.
  Overfit16: t000 reproduces at **WER 0%** (teacher-forced acc 1.0); t001/t002 still
  underfit-drifting → 50k-step fit run in flight.
