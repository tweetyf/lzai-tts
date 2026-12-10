"""GRPO fine-tuning for nano — cached-round offline variant (docs/GRPO_NOTES.md).

One round = two commands (each resumable; a round refreshes the sampling policy):

  python -m nano.grpo pool  --ckpt models/runs/nano3M_g4_big/best.pt   # sample+ASR
  python -m nano.grpo train --pool-dir pools/nano3M_g4_big             # policy update

pool:  for each TRAIN-split text, sample G candidates at high temperature
       (0.7 — low temp collapses the group, std 0, no signal), un-delay + mean-fill
       exactly like nano.sample, decode to wav, score with the same whisper judge
       as nano.eval_wer: reward r = 1 - WER. Cached under pools/<run>/.
train: the GRPO math (Shao et al. 2024). For each text group:
       advantage A_i = (r_i - mean r) / std r  (skip std 0 — no signal);
       teacher-force candidate rows exactly like nano.data.collate (same delay
       layout, same LTEXT window, same masks), then
         loss_i = -mean_valid min(rho*A_i, clip(rho, 1+-eps) * A_i) + beta * KL_k3
       with rho = exp(logp_theta - logp_old); pi_old AND pi_ref are the round-start
       weights, computed once in a no_grad pre-pass and cached (no resident models).
       Updates run in eval() mode so log-probs stay comparable to pi_old
       (dropout on would inject pure noise into the ratio).
       Checkpoints are eval_run.sh-compatible: cfg + model + vocab.json.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import LTEXT
from .model import NanoConfig
from .sample import load_model
from . import tokenizer as nano_tok

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EOS, DPAD = 0, 1


def pool_dir_for(ckpt: str) -> str:
    return f"pools/{Path(ckpt).parent.name}"


def un_delay(grid_D: np.ndarray, groups: int, mean_codes: np.ndarray) -> tuple[np.ndarray, int]:
    """sample() rows -> (16-group grid for decode, true length T). Same rule as
    nano.sample.main: first EOS in column 0 ends the utterance; invalid/EOS slots
    in modeled groups fall back to mean codes."""
    S = grid_D.shape[0]
    eos0 = np.where(grid_D[:, 0] == EOS)[0]
    T = min(int(eos0[0]) if eos0.size else S, S)
    grid = np.tile(mean_codes, (T, 1)).astype(np.uint16) if T else np.zeros((0, 16), np.uint16)
    for g in range(groups):
        col = np.pad(grid_D[g: g + T, g], (0, max(g + T - S, 0)), constant_values=DPAD)
        code = col.astype(np.int32) - 2  # EOS/DPAD -> negative -> mean
        vals = np.full(T, mean_codes[g], np.uint16)
        ok = np.where(code >= 0)[0]
        vals[ok] = code[ok].astype(np.uint16)
        grid[:, g] = vals
    return grid, T


# ---------------------------------------------------------------- pool command

def cmd_pool(args) -> None:
    model, cfg, vocab = load_model(args.ckpt)
    store = {s["id"]: s for s in torch.load("data/frames.pt", weights_only=False)}
    split = json.loads(Path("data/split.json").read_text())
    refs = dict(l.rstrip("\n").split("\t", 1) for l in open("data/refs.tsv"))
    ids = [i for i in split[args.source] if i in store and i in refs and len(store[i]["ph"]) <= LTEXT]
    random.Random(args.seed).shuffle(ids)
    ids = ids[: args.n_texts]

    pdir = Path(args.pool_dir or pool_dir_for(args.ckpt))
    pdir.mkdir(parents=True, exist_ok=True)
    meta = pdir / "meta.json"
    meta.write_text(json.dumps({"ckpt": args.ckpt, "cfg": cfg.to_dict(),
                                "temperature": args.temperature, "top_k": args.top_k,
                                "n": args.n, "source": args.source, "seed": args.seed}))
    pool_f = pdir / "pool.json"
    pool = json.loads(pool_f.read_text()) if pool_f.exists() else {}

    mean_codes = np.load("data/mean_codes.npy")
    cps = vocab.get("cps_phonemes", 15.0)

    tok = nano_tok.load_tokenizer(args.tokenizer_dir or None, device=DEVICE)
    from faster_whisper import WhisperModel  # judge = same model as nano.eval_wer
    from .eval_wer import edit_distance, normalize
    asr = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")

    for n, cid in enumerate(ids, 1):
        ph_len = store[cid]["ph"].numel()
        max_frames = min(int(args.cap_factor * (ph_len / max(cps, 0.5)) * 12.5) + 12, 150)
        rec = pool.setdefault(cid, {"text": refs[cid], "cands": []})
        for j in range(args.n):
            npz = pdir / cid / f"c{j}.npz"
            if npz.exists() and any(c["j"] == j for c in rec["cands"]):
                continue
            text = store[cid]["ph"]
            text = torch.cat([torch.zeros(LTEXT - text.numel(), dtype=torch.long), text])
            text = text.to(DEVICE)
            with torch.no_grad():
                grid_D = model.sample(text.unsqueeze(0), max_frames, args.temperature,
                                      args.top_k, min_frames=max(8, int(max_frames * 0.35)),
                                      seed=args.seed + 7919 * n + j)[0].cpu().numpy()
            grid, T = un_delay(grid_D, cfg.groups, mean_codes)
            if T < 8:  # degenerate early-EOS sample: keep for honesty, skip ASR cost
                npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez(npz, codes=grid, rows=grid_D.astype(np.int16))
                rec["cands"].append({"j": j, "wer": 1.0, "reward": 0.0, "T": int(T)})
                continue
            wav, sr = nano_tok.decode_to_wav(tok, grid)
            segs, _ = asr.transcribe(wav, language="english", beam_size=1)
            hyp = normalize(" ".join(s.text for s in segs))
            ref = normalize(rec["text"])
            wer = edit_distance(ref, hyp) / max(len(ref), 1)
            npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez(npz, codes=grid, rows=grid_D.astype(np.int16))
            rec["cands"].append({"j": j, "wer": round(wer, 4), "reward": round(max(0.0, 1 - wer), 4),
                                 "T": int(T)})
            pool_f.write_text(json.dumps(pool))  # incremental: crash costs one candidate
            print(f"[{n}/{len(ids)}] {cid} c{j}: wer {wer:6.2%}  T={T}")
        pool_f.write_text(json.dumps(pool))
    meta.write_text(json.dumps({"ckpt": args.ckpt, "cfg": cfg.to_dict(),
                                "temperature": args.temperature, "top_k": args.top_k,
                                "n": args.n, "source": args.source, "seed": args.seed}))  # again: a vanished early write shouldn't kill train
    print("pool done ->", pdir)


# ---------------------------------------------------------------- train command

def cand_tensors(pool_dir: Path, cid: str, j: int):
    rows = np.load(pool_dir / cid / f"c{j}.npz")["rows"]  # (S, G) delay rows, shifted ids
    rows = torch.from_numpy(rows.astype(np.int64))
    if rows.shape[0] < 3:
        return None
    return rows  # ain = rows[:-1], atg = rows[1:] at the caller


def batch_of(store, cid, rows):
    text = torch.zeros(LTEXT, dtype=torch.long)
    ph = store[cid]["ph"]
    text[LTEXT - ph.numel():] = ph
    return text, rows[:-1], rows[1:]


def collate(items, ta_max=None):
    B = len(items)
    Ta = ta_max or max(int(a.shape[0]) for _, a, _ in items)
    G = items[0][2].shape[1]
    text = torch.stack([t for t, _, _ in items])
    ain = torch.zeros(B, Ta, G, dtype=torch.long)
    atg = torch.full((B, Ta, G), -100, dtype=torch.long)
    ttgt = torch.full((B, LTEXT, G), -100, dtype=torch.long)
    for i, (t, a, tg) in enumerate(items):
        ain[i, : a.shape[0]] = a
        atg[i, : tg.shape[0]] = tg
        ttgt[i, LTEXT - 1] = a[0]  # SEP -> row_0, like nano.data.collate
    return text, ain, atg, ttgt


def seq_logps(model, batch):
    """Per-token logp of the teacher-forced candidate rows: returns (B, LTEXT+Ta, G)
    plus validity mask — same supervised positions as NanoTTS.loss."""
    text, ain, atg, ttgt = (t.to(DEVICE) for t in batch)
    outs = model(text, ain)
    lt = text.shape[1]
    lp = torch.zeros(*atg.shape[:1], lt + ain.shape[1], atg.shape[2], device=text.device)
    mask = torch.zeros_like(lp, dtype=torch.bool)
    for g, logits in enumerate(outs):
        lpg = F.log_softmax(logits, -1)
        # text part: only the SEP row is supervised (predicts row_0)
        tp = lpg[:, lt - 1, :]                # (B, n_codes) logits AT SEP position
        tgt = ttgt[:, lt - 1, g].clamp(min=0)
        m = ttgt[:, lt - 1, g] != -100
        v = tp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        lp[:, lt - 1, g] = torch.where(m, v, lp[:, lt - 1, g])
        mask[:, lt - 1, g] = m
        # audio part: position lt+p predicts target row p+1
        ap = lpg[:, lt:, :]
        ap = torch.gather(ap, 2, atg[..., g].clamp(min=0).unsqueeze(2)).squeeze(2)
        am = atg[..., g] != -100
        lp[:, lt:, g] = torch.where(am, ap, lp[:, lt:, g])
        mask[:, lt:, g] = am
    return lp, mask


def cmd_train(args) -> None:
    pdir = Path(args.pool_dir)
    meta_f = pdir / "meta.json"
    if args.ckpt and not meta_f.exists():  # fallback: train needs only ckpt+cfg
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        meta = {"ckpt": args.ckpt, "cfg": ck["cfg"]}
    else:
        meta = json.loads(meta_f.read_text())
    pool = json.loads((pdir / "pool.json").read_text())
    model, cfg, vocab = load_model(meta["ckpt"])  # round-start weights = pi_old AND pi_ref
    assert cfg == NanoConfig(**meta["cfg"]), "pool/train cfg mismatch"
    store = {s["id"]: s for s in torch.load("data/frames.pt", weights_only=False)}

    groups = []  # (cid, [(j, adv), ...]) after group-relative advantage
    for cid, rec in pool.items():
        cands = rec["cands"]
        if len(cands) < 2:
            continue
        r = torch.tensor([c["reward"] for c in cands])
        std = r.std()
        if std < args.min_std:
            continue  # homogeneous group: zero signal by construction, skip
        adv = (r - r.mean()) / (std + 1e-8)
        groups.append((cid, [(c["j"], float(adv[i])) for i, c in enumerate(cands)]))
    random.Random(0).shuffle(groups)
    print(f"groups usable: {len(groups)} / {len(pool)} (min_std={args.min_std})")

    samples = []  # flat (cid, j, adv)
    for cid, lst in groups:
        for j, adv in lst:
            rows = cand_tensors(pdir, cid, j)
            if rows is not None:
                samples.append((cid, j, adv, rows))
    items = [batch_of(store, cid, rows) for cid, _, _, rows in samples]
    advs = torch.tensor([a for _, _, a, _ in samples], dtype=torch.float)
    if not items:
        raise SystemExit("no usable samples — all groups homogeneous (raise --n or lower --min-std)")
    TA = max(int(a.shape[0]) for _, a, _ in items)  # global pad: pre-pass tensors concat cleanly

    run = Path(args.run_dir) / f"{args.name}_grpo"
    run.mkdir(parents=True, exist_ok=True)
    (run / "vocab.json").write_text(json.dumps(vocab))

    # no_grad pre-pass: logp_old and logp_ref (identical weights at round start —
    # computed once, then frozen as tensors; no resident second model needed)
    old_lp, ref_lp, old_mask = [], [], []
    model.eval()
    with torch.no_grad():
        for bi in range(0, len(items), args.batch):
            lp, m = seq_logps(model, collate(items[bi: bi + args.batch], TA))
            old_lp.append(lp.cpu()); old_mask.append(m.cpu()); ref_lp.append(lp.cpu())
    old_lp, ref_lp, old_mask = (torch.cat(x) for x in (old_lp, ref_lp, old_mask))
    print(f"pre-pass logp_old mean {old_lp[old_mask].mean():.3f} over {int(old_mask.sum())} tok")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n = 0
    for ep in range(args.epochs):
        perm = torch.randperm(len(items))
        run_loss = run_kl = run_adv = 0.0
        for bi in range(0, len(items), args.batch):
            idx = perm[bi: bi + args.batch]
            batch = collate([items[int(i)] for i in idx], TA)
            a = advs[idx].to(DEVICE).unsqueeze(1).unsqueeze(2)  # broadcast over tok, group
            lp, m = seq_logps(model, batch)
            o = old_lp[idx].to(DEVICE)
            rho = torch.exp((lp - o).clamp(-10, 10))
            surr = torch.min(rho * a, torch.clamp(rho, 1 - args.clip, 1 + args.clip) * a)
            d = lp - ref_lp[idx].to(DEVICE)
            kl = (torch.exp(-d) + d - 1)  # k3 estimator of KL(pi_theta || pi_ref), >= 0
            loss = -(surr[m].mean()) + args.beta * kl[m].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n += 1
            run_loss += float(loss); run_kl += float(kl[m].mean()); run_adv += float(advs[idx].abs().mean())
            if n % 10 == 0:
                print(f"ep{ep} step{n:4d} loss {run_loss/n:7.3f} kl {run_kl/n:.4f} "
                      f"|adv| {run_adv/n:.2f}")
        state = {"cfg": cfg.to_dict(), "model": model.state_dict(), "step": n,
                 "pool": str(pdir), "n_groups": len(groups)}
        torch.save({**state, "best": None}, run / "last.pt")
    torch.save(state, run / "best.pt")  # no val guard in GRPO rounds: final == "best"
    print("saved", run / "best.pt", "| eval: bash scripts/eval_run.sh", run / "best.pt", f"{args.name}_grpo")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pool", help="sample G candidates per text + whisper reward")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pool-dir", default="", help="default pools/<run name>")
    p.add_argument("--n", type=int, default=4, help="group size G (4-8)")
    p.add_argument("--n-texts", type=int, default=200)
    p.add_argument("--source", default="train", choices=["train", "val"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7)  # exploration: 0.2 collapses groups
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--cap-factor", type=float, default=1.5)
    p.add_argument("--whisper-model", default="base.en")
    p.add_argument("--tokenizer-dir", default="")
    p.set_defaults(fn=cmd_pool)

    t = sub.add_parser("train", help="group-relative advantage-weighted clipped update")
    t.add_argument("--pool-dir", required=True)
    t.add_argument("--ckpt", default="", help="fallback if pool meta.json is missing")
    t.add_argument("--name", required=True, help="run name -> models/runs/<name>_grpo/")
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--beta", type=float, default=0.02, help="KL leash weight vs round-start")
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--epochs", type=int, default=2, help="pass(es) over the pool (keep <=2)")
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--min-std", type=float, default=1e-3)
    t.add_argument("--run-dir", default="models/runs")
    t.set_defaults(fn=cmd_train)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
