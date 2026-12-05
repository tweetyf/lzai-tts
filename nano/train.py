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

from .data import make_loader
from .model import VARIANTS, NanoTTS, build_config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate(model, loader, smoothing: float):
    model.eval()
    tot, ntok, hits = 0.0, 0, 0
    with torch.no_grad():
        for text, ain, atg in loader:
            text, ain, atg = text.to(DEVICE), ain.to(DEVICE), atg.to(DEVICE)
            loss, n = model.loss(text, ain, atg, smoothing)
            tot += float(loss) * n
            ntok += n
            hits += int(((model.forward(text, ain)[0].argmax(-1) == atg[..., 0]) & (atg[..., 0] != -100)).sum())
    model.train()
    return tot / max(ntok, 1), hits / max(ntok // model.cfg.groups, 1)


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
    ap.add_argument("--name", default="", help="run dir suffix")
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
    model = NanoTTS(cfg).to(DEVICE)
    n_par = model.n_params()
    budget = {"nano100k": 1.3e5, "nano300k": 4e5, "nano1M": 1.4e6, "nano3M": 4e6}[args.variant]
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
    best = 1e9
    step = t0 = 0
    toks = 0
    model.train()
    print(f"steps={steps} train={len(train_ids)} val={len(val_ids)} device={DEVICE}")
    for ep in range(args.epochs):
        for text, ain, atg in train_loader:
            text, ain, atg = text.to(DEVICE), ain.to(DEVICE), atg.to(DEVICE)
            loss, n = model.loss(text, ain, atg, args.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            toks += n
            if step % 50 == 0:
                dt = time.time() - t0 if t0 else 1
                print(f"ep{ep:02d} step{step:5d} loss {float(loss):.3f} ppl {math.exp(min(float(loss), 20)):7.1f} "
                      f"{toks/ max(time.time()-START,1)/1e3:6.1f}ktok/s", flush=True)
            if not t0:
                t0 = time.time()
            if step % args.eval_every == 0 or step == steps:
                vl, acc = evaluate(model, val_loader, args.smoothing)
                tag = "val" if not args.overfit else "fit"
                print(f"  {tag}_loss {vl:.4f} ppl {math.exp(min(vl, 20)):7.1f} frame_acc {acc:.3f}", flush=True)
                if vl < best:
                    best = vl
                    torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "step": step,
                                "val_loss": vl}, run / "best.pt")
                    (run / "vocab.json").write_text(json.dumps(vocab))
    torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "step": step}, run / "last.pt")
    print(f"done. best val {best:.4f} -> {run}/best.pt")


START = time.time()

if __name__ == "__main__":
    main()
