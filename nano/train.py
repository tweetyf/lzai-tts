"""Train a nano variant. Usage (see PLAN.md):

  python -m nano.train --variant nano1M --epochs 20
  python -m nano.train --variant nano100k --overfit 16     # P2 gate
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed  # noqa: F401  (keeps some backends happy)
import torch.nn.functional as F  # noqa: F401  (used in evaluate)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_losses(run: Path, tr: list, va: list, groups: int) -> None:
    """run/loss.png: train EMA + val curve, and per-group val CE. Called on every
    checkpoint save; loss_log.tsv / eval_log.tsv hold the raw (crash-safe) history."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if tr:
        ax[0].plot(*zip(*tr), lw=0.8, label="train loss (EMA)", color="tab:blue")
    if va:
        ax[0].plot([r[0] for r in va], [r[1] for r in va], "o-", ms=3,
                   label="val loss", color="tab:red")
        for g in range(groups):
            ax[1].plot([r[0] for r in va], [r[3][g] for r in va], ".-", ms=2, label=f"g{g} CE")
        ax[1].legend(fontsize=8); ax[1].set_ylabel("val CE per group")
    ax[0].set_yscale("log"); ax[0].legend(); ax[1].set_xlabel("step")
    for a in ax[:1]:
        a.set_xlabel("step")
    ax[0].set_ylabel("CE loss")
    fig.suptitle(run.name)
    fig.tight_layout()
    fig.savefig(run / "loss.png", dpi=90)
    plt.close(fig)

from .data import make_loader
from .model import VARIANTS, NanoTTS, build_config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate(model, loader, smoothing: float):
    model.eval()
    tot, ntok, hits, naud = 0.0, 0, 0, 0
    pg_l, pg_n = [0.0] * model.cfg.groups, [0] * model.cfg.groups
    with torch.no_grad():
        for text, ain, atg, ttgt in loader:
            text, ain, atg, ttgt = (t.to(DEVICE) for t in (text, ain, atg, ttgt))
            loss, n = model.loss(text, ain, atg, ttgt, smoothing)
            tot += float(loss) * n
            ntok += n
            lt = text.shape[1]
            outs = model.forward(text, ain)
            for gi, lg in enumerate(outs):
                tgt = atg[..., gi]
                pg_l[gi] += float(F.cross_entropy(lg[:, lt:].flatten(0, 1), tgt.flatten(0, 1),
                                                  ignore_index=-100, reduction="sum"))
                pg_n[gi] += int((tgt != -100).sum())
            naud += int((atg[..., 0] != -100).sum())
            lg0 = outs[0][:, lt:]
            hits += int(((lg0.argmax(-1) == atg[..., 0]) & (atg[..., 0] != -100)).sum())
    model.train()
    return tot / max(ntok, 1), hits / max(naud, 1), [l / max(n_, 1) for l, n_ in zip(pg_l, pg_n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="data")
    ap.add_argument("--variant", default="nano1M", choices=list(VARIANTS))
    ap.add_argument("--groups", type=int, default=None, help="override variant default")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--overfit", type=int, default=0, help="train+eval on first N records only")
    ap.add_argument("--rank", type=int, default=0, help="override variant emb rank (diagnostics)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--name", default="", help="run dir suffix")
    ap.add_argument("--resume", default="", metavar="CKPT",
                    help="continue from checkpoint: path or 'last'/'best' in the run dir "
                         "(model+optimizer+scheduler+step+best and the loss logs are restored)")
    ap.add_argument("--init-from", default="", metavar="CKPT",
                    help="warm-start MODEL weights only (fresh optimizer/scheduler/step) — "
                         "the way to continue training when the corpus changes shape")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    d = Path(args.corpus_dir)
    vocab = json.loads((d / "vocab.json").read_text())
    store = torch.load(d / "frames.pt", weights_only=False)
    split = json.loads((d / "split.json").read_text())
    train_ids, val_ids = set(split["train"]), set(split["val"])
    if args.overfit:
        sel = [s["id"] for s in store][: args.overfit]
        train_ids, val_ids = set(sel), set(sel)
    if not train_ids:
        raise SystemExit("empty corpus — run make_teacher_corpus.py, then: python -m nano.data prepare")

    groups = args.groups or VARIANTS[args.variant].groups
    cfg = build_config(args.variant, vocab["n_text"], vocab["n_codes"])
    cfg.groups = len(cfg.n_codes)
    if args.rank:
        cfg.rank = args.rank
    cfg.dropout = args.dropout
    model = NanoTTS(cfg).to(DEVICE)
    n_par = model.n_params()
    budget = {"nano100k": 1.3e5, "nano300k": 4e5, "nano1M": 1.4e6, "nano3M": 4e6,
              "nano10M": 1.5e7}[args.variant]
    print(f"variant={args.variant} groups={cfg.groups} params={n_par/1e6:.3f}M "
          f"(budget {budget/1e6:.2f}M, {'OK' if n_par <= budget else 'OVER — shrink rank/layers'})")
    if n_par > budget:
        print("  hint: reduce rank in VARIANTS (shared vocab table dominates)")

    train_loader = make_loader(store, train_ids, args.batch, True, cfg.groups)
    val_loader = make_loader(store, val_ids, args.batch, False, cfg.groups)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if (p.ndim <= 1 or "emb" in n) else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    steps = args.epochs * max(1, len(train_loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, (s - args.warmup) / max(steps - args.warmup, 1)))) if s >= args.warmup else s / max(args.warmup, 1))

    run = Path("models/runs") / (args.variant + (f"_g{cfg.groups}") + ("_" + args.name if args.name else ""))
    run.mkdir(parents=True, exist_ok=True)
    tr, va, ema = [], [], None  # loss history for run/loss.png (redrawn on every save)
    if args.resume and (run / "loss_log.tsv").exists():  # keep history when continuing
        tr = [(int(a), float(b)) for a, b in
              (l.split("\t") for l in (run / "loss_log.tsv").read_text().splitlines()[1:] if l)]
        va = [(int(f[0]), float(f[1]), float(f[2]), [float(x) for x in f[3:]])
              for f in (l.split("\t") for l in (run / "eval_log.tsv").read_text().splitlines()[1:] if l)]
    else:
        (run / "loss_log.tsv").write_text("step\ttrain_ema\n")
        (run / "eval_log.tsv").write_text("\t".join(["step", "val", "acc"] + [f"g{g}" for g in range(cfg.groups)]) + "\n")
    best = 1e9
    step = t0 = start = 0
    toks = 0
    if args.resume:
        p = Path(args.resume) if args.resume.endswith(".pt") else run / (args.resume + ".pt")
        if not p.exists():
            p = run / "last.pt"  # bare/unknown names fall back to last.pt
        if not p.exists():
            raise SystemExit(f"--resume {args.resume}: no checkpoint under {run}")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck["cfg"] != cfg.to_dict():
            print("WARNING: checkpoint cfg differs from built cfg — continuing anyway")
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])  # continues on the (possibly new) cosine curve
        step = start = int(ck.get("step", 0))
        best = float(ck.get("best", ck.get("val_loss", 1e9)))
        print(f"resumed {p} at step {step} (best {best:.4f})")
    if args.init_from:  # weights only: fresh opt/sched/step, mismatched tensors re-initialized
        p = Path(args.init_from)
        if not p.exists():
            raise SystemExit(f"--init-from {p} not found")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck["cfg"] != cfg.to_dict():
            print("WARNING: init-from cfg differs from built cfg — loading shape-compatible tensors")
        msd = model.state_dict()
        kept = {k: v for k, v in ck["model"].items() if k in msd and msd[k].shape == v.shape}
        skipped = sorted(k for k in msd if k not in kept)
        model.load_state_dict(kept, strict=False)
        print(f"init-from {p.name}: {len(kept)}/{len(msd)} tensors copied"
              + (f", re-initialized {len(skipped)}: {skipped[:4]}…" if skipped else ""))
    model.train()
    print(f"steps={steps} train={len(train_ids)} val={len(val_ids)} device={DEVICE}")
    for ep in range(args.epochs):
        for text, ain, atg, ttgt in train_loader:
            text, ain, atg, ttgt = (t.to(DEVICE) for t in (text, ain, atg, ttgt))
            loss, n = model.loss(text, ain, atg, ttgt, args.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            toks += n
            ema = float(loss) if ema is None else 0.97 * ema + 0.03 * float(loss)
            if step % 50 == 0:
                tr.append((step, ema))
                with open(run / "loss_log.tsv", "a") as f:
                    f.write(f"{step}\t{ema:.4f}\n")
                dt = time.time() - t0 if t0 else 1
                print(f"ep{ep:02d} step{step:5d} loss {float(loss):.3f} ppl {math.exp(min(float(loss), 20)):7.1f} "
                      f"{toks/ max(time.time()-START,1)/1e3:6.1f}ktok/s", flush=True)
            if not t0:
                t0 = time.time()
            sp = step - start  # local progress (eval/save triggers ignore resumed offset)
            if sp % args.eval_every == 0 or sp == steps:
                vl, acc, pg = evaluate(model, val_loader, args.smoothing)
                va.append((step, vl, acc, pg))
                with open(run / "eval_log.tsv", "a") as f:
                    f.write("\t".join([str(step), f"{vl:.4f}", f"{acc:.3f}"] + [f"{x:.4f}" for x in pg]) + "\n")
                tag = "val" if not args.overfit else "fit"
                grp = " ".join(f"g{i} {x:.2f}" for i, x in enumerate(pg))
                print(f"  {tag}_loss {vl:.4f} ppl {math.exp(min(vl, 20)):7.1f} frame_acc {acc:.3f} | {grp}", flush=True)
                state = {"cfg": cfg.to_dict(), "model": model.state_dict(), "step": step,
                         "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best}
                torch.save({**state, "val_loss": vl}, run / "last.pt")  # resumable every eval
                if vl < best:
                    best = vl
                    torch.save({**state, "best": best, "val_loss": vl}, run / "best.pt")
                    (run / "vocab.json").write_text(json.dumps(vocab))
                    plot_losses(run, tr, va, cfg.groups)
    torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "step": step,
                "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best}, run / "last.pt")
    plot_losses(run, tr, va, cfg.groups)
    print(f"done. best val {best:.4f} -> {run}/best.pt  (resume: --resume last --name {args.name})")


START = time.time()

if __name__ == "__main__":
    main()
