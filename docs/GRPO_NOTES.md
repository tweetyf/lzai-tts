# GRPO for nano — research notes and the post-Run-B recipe

*Dec 2026. Sources: DeepSeekMath / GRPO (Shao et al. 2024, arXiv:2402.03300) and its
retrospectives (ICLR'26 "Revisiting GRPO", GSPO, Dr.GRPO, DAPO); TTS applications:
F5R-TTS (2504.02407), Liu et al. LLM-TTS-GRPO (2509.18798), Align2Speak/NVIDIA
(2509.21718), GLM-TTS (2512.14291), Multi-Reward single-codebook GRPO (2511.21270),
DiffRO (Interspeech'25, arXiv:2509.18569) — and Libra-TTS's own model card (online
GRPO, WER 1.93→1.77%). Implementation in this repo: `nano/grpo.py` +
`scripts/grpo_round.sh`.*

---

## 1. What GRPO is

PPO needs two networks: the **policy** π (our LM) and a **critic** V (≈ another
copy of the policy) predicting "how good should this partial answer be" — the
baseline that keeps policy-gradient variance sane. GRPO's move: **delete the
critic**. For each prompt sample a **group** of G responses, score each *whole*
response with any reward function (no gradients needed through it), and use the
group's own statistics as the baseline:

  1. sample G responses y₁…y_G ~ π_old(·|x)     (TTS: G sampled utterances per text)
  2. reward r_i = R(x, y_i)                       (TTS: r = 1 − WER(ref, whisper(y_i)))
  3. advantage Â_i = (r_i − mean r) / (std r + ε) — every token of y_i inherits Â_i
  4. update with PPO's clipped ratio + a KL leash to the round-start weights π_ref:

     max_θ  E[ min(ρ_θ Â, clip(ρ_θ, 1±ε) Â) ] − β·KL(π_θ ‖ π_ref),
     ρ_θ = π_θ(y_t | x, y_<t) / π_old(y_t | x, y_<t)

Ignore clipping on the first update and the gradient is literally
**advantage-weighted next-token CE**: push up every token of above-average
samples, push down every token of below-average ones. Three properties matter:

- **Advantages sum to zero in a group.** A group where all G samples score the
  same contributes exactly nothing — a *homogeneous group is wasted compute*
  (GLM-TTS literally re-samples such batches, up to 3×).
- **It's "grading on a curve":** absolute judge bias cancels within the group
  (all siblings are judged by the same whisper on the same reference text).
  Whisper being a mediocre absolute judge hurts GRPO much less than it hurts
  absolute WER reporting.
- **Clip + KL leash** bound how far one round can move the model — the guard
  against RL destroying the voice while chasing the metric.

Known gotchas from the follow-up literature: dividing by std adds a
prompt-difficulty bias (Dr.GRPO drops it); per-token 1/|y| normalization adds a
length bias (DAPO/GSPO variants); all minor at our scale — we keep the original
form with the ε floor.

## 2. GRPO in TTS — the 2025–26 map (this is a proven pattern, not a bet)

| system | base | rewards | gain |
|---|---|---|---|
| Libra-TTS (our teacher) | 307M codec LM | ASR WER | 1.93→1.77% (≈8% rel — near the ASR floor) |
| F5R-TTS | F5-TTS flow-matching | 1−WER + speaker SIM | **29.5% relative WER cut** from a weaker base |
| Liu et al. (USTC) | LLM-TTS | ASR CER + NLL composite | intelligibility + naturalness up, no reward model needed |
| Align2Speak (NVIDIA) | AR multilingual TTS | ASR + speaker + quality | GRPO beats DPO (offline) on all three axes |
| GLM-TTS | industrial LLM-TTS | CER+SIM+emotion+laughter, dynamic resampling | beats commercial baselines on emotion |
| Multi-Reward single-codebook | compact TTS LLM | WER+SIM+**length penalty**+entropy | fixes prosody/drift instability at scale |

Contrast: **DiffRO** (Alibaba, CosyVoice2 WER 6.9→5.6) makes the reward
*differentiable* via Gumbel-Softmax through a token-level ASR — better gradient
signal but needs a trained token→text model. GRPO fits our hardware far better:
rollouts, decode and whisper all run offline, cacheable, resumable; the reward
needs no gradients at all.

## 3. Why nano needs it (and why rejection sampling is dead)

CE optimizes teacher-forced next-token likelihood; WER measures free-run
outcomes. Our numbers prove the gap is the whole remaining story: g0 CE 1.15
(~3.2 bits/frame) yet free-run WER 35.6%, and the **best-of-4 oracle is only
27.9%** — imitating our own best samples (RFT) can never beat ~27.9%. GRPO can:
it *also* pushes probability mass away from bad samples (negative Â) and each
round re-samples with the improved policy, so the ceiling itself moves.
Libra's GRPO polish is exactly stage 4 of that pattern.

## 4. Our recipe — cached rounds (nano/grpo.py)

Online GRPO per the papers (sample→reward→update in the loop) is GPU-hostile
here: one rollout = LM sample + codec decode (GPU) + whisper (CPU). We split it
into **rounds**: all sample+reward first (cache), then all updates, then a new
round refreshes the policy. One round is one `pool` + one `train`:

```bash
bash scripts/grpo_round.sh models/runs/nano3M_g4_big/best.pt nano3M 200 4
#  pool : 200 train texts × G=4 at temp 0.7 -> decode -> whisper -> r = 1-WER
#         cached pools/nano3M/{id}/c{j}.npz + pool.json (resume-safe per candidate)
#  train: per-text group-relative advantage (skip std≈0 groups); teacher-force the
#         sampled delay rows exactly like nano.data.collate (same LTEXT window,
#         same SEP->row_0, same masks), then advantage-weighted clipped update +
#         k3 KL leash. pi_old AND pi_ref = round-start weights, computed once in
#         a no_grad pre-pass and cached — no resident second model.
#  eval : eval_run.sh on models/runs/nano3M_grpo/best.pt (same 50-utt gate)
```

Design notes:

- **temp 0.7, not 0.2.** Sampling at eval temperature collapses the group
  (std≈0 → zero signal); exploration is part of the algorithm. Measured on the
  1M ckpt: spread within groups was real (rewards 0.52/0.72, 0.29/0.00).
- **Rows, not wavs, are the training data.** `pool` saves both the un-delayed
  16-group grid (for decode) and the raw delay rows (for teacher-forcing). The
  update sees precisely the sequence the sampler emitted, under identical
  structural layout — no re-derivation, no drift between sample and loss.
- **Dropout off during updates** (eval mode): log-probs must be comparable to
  π_old, dropout would inject pure noise into ρ.
- **lr 5e-5, ≤2 epochs over the pool, β=0.02** — a round should move the model
  a little; rounds iterate that, epochs don't.
- Cost: pool ≈ (sample 20 s + decode 5 s + whisper 35 s) × G × texts ≈ **6 h per
  200-text round** at 3M (resumable, mostly CPU/whisper); train ≈ 10–20 min.

## 5. Gate and expectations

Run GRPO only **after** Run B lands at ≲28% WER — RL polishes a working base,
it doesn't fix a broken one. Expectation, calibrated by the table above: at
our maturity level the reward is far from the ASR floor (unlike Libra's 8%
relative), so ~20–30% relative WER cut per few rounds is realistic (F5R
analogy): ~25% → ~18–20%. What RL will *not* fix: the fuzziness (that's the
groups-4–15 mean-fill axis — Run C's `--groups 8` experiment), and naturalness
(UTMOS can even dip — RL spends exactly what you measure; keep the ears on).

## 6. Risks (all seen in the literature) and our mitigations

| risk | mechanism | mitigation |
|---|---|---|
| reward hacking: short contentless mumble | deletions are cheap for whisper | WER already charges insertions+deletions; length penalty available (multi-reward paper); min_frames in sampler |
| judge noise → advantage noise | whisper errors are per-text systematic | group-relative cancels text-level judge bias; G≥4 averages within-text noise |
| voice drift / monotone collapse | chasing WER with too-big steps | KL leash β, clip ε, few steps, compare against base ckpt by ear before adopting |
| homogeneous groups waste the round | low-temp or saturated prompts | std filter (skip), higher temp, bigger G |
| overfitting the 200-text pool | RL memorizes "say this text well" | use train-split texts, eval on the same held-out 50 gate only |

## 7. Checklist when Run B finishes

1. Gate: Run B WER ≤ ~28%?  (yes → continue; no → corpus lever first)
2. Pilot round: `grpo_round.sh <runB best.pt> nano3M 200 4` (~overnight).
3. Compare WER **and** listen (voice drift, monotone check) vs Run B best.
4. If positive: 2–3 more rounds (each starts from the previous round's best —
   the cached-round scheme is literally one policy refresh per round), maybe
   G=8, maybe add the length-penalty reward term.
5. Log everything to PLAN.md; update CASE_STUDY (their GRPO stage is now ours too).
