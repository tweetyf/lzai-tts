#!/usr/bin/env python
"""Residual-code predictor (P11 pilot): groups 4-15 conditioned on a GIVEN 0-3
stream — the two-stage trick Libra-TTS itself uses (5-layer predictor emits the
residual codes; ours emits 12 residual groups on top of the 4 nano models).

Why: our samples are intelligible but fuzzy — groups 4-15 are mean-filled. The
oracle probe proved WER is insensitive to those groups (0 % WER with mean-fill!),
but listening quality is not. Success metric: res-decoded samples sound crisper
(eval_res.py: log-spectral distance vs teacher-code decode + ears), NOT WER.

Formulation mirrors nano exactly (nano.data.delay_matrix: D[p,g]=code[p-g]+2,
EOS=0 when p-g>=T, DPAD=1 when p-g<0; rows shifted by one: input row p sees real
D[p], target is row p+1):
  TRAIN    input = real D rows (all 16 cols), CE on target row columns 4-15
           (valid mask 0 <= (p+1)-g < T; EOS/DPAD are structural, forced, unlearned)
  INFER    input row = REAL 0-3 columns (from nano's sampled code stream) + the
           model's OWN previous predicted rows in columns 4-15 (same delay chain).

  smoke (x811 CPU):  ~/torch_env/bin/python scripts/train_res.py --smoke
  full  (z270 GPU0): GPU=0 /home/pi/venv_m6000/bin/python scripts/train_res.py --epochs 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
NROW_MAX = 300  # T <= 150 frames (12 s) + 16 delay rows


class Store(Dataset):
    def __init__(self, data_dir: str, ids: list[str]):
        # frames.pt stores the DELAY-PATTERN rows already (data.py docstring:
        # "codes": LongTensor (T+16, 16) D matrix) — DO NOT shift twice.
        frames = {e["id"]: e["codes"] for e in torch.load(Path(ROOT, data_dir) / "frames.pt",
                                                          weights_only=False, map_location="cpu")}
        self.rows = []
        for i in ids:
            if i not in frames:
                continue
            r = frames[i].to(torch.int64)
            if r.shape[0] > NROW_MAX:
                continue
            self.rows.append(r)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        return self.rows[k]


def collate(batch):
    P = min(max(r.shape[0] for r in batch), NROW_MAX)
    D = torch.full((len(batch), P, 16), 0, dtype=torch.long)  # EOS pad (structural)
    for i, r in enumerate(batch):
        D[i, : r.shape[0]] = r
    return D


class Res(torch.nn.Module):
    """Causal transformer, input = all-16-col delay rows (as nano), 12 residual heads."""

    def __init__(self, n_codes: list[int], dim: int = 512, layers: int = 6, heads: int = 8, ff: int = 1024):
        super().__init__()
        self.emb = torch.nn.ModuleList([torch.nn.Embedding(nc, dim) for nc in n_codes])
        self.pos = torch.nn.Embedding(NROW_MAX, dim)
        layer = torch.nn.TransformerEncoderLayer(dim, heads, ff, dropout=0.0, norm_first=True,
                                                 batch_first=True, activation=F.gelu)  # no norm_shape: absent in torch 2.6
        self.tf = torch.nn.TransformerEncoder(layer, layers)
        self.norm = torch.nn.LayerNorm(dim)
        self.out_proj = torch.nn.ModuleList([torch.nn.Linear(dim, n_codes[g]) for g in range(4, 16)])

    def forward(self, D):  # (B,P,16) shifted ids -> list of 12 (B,P,n_codes[g]) logits
        B, P, _ = D.shape
        x = sum(self.emb[g](D[:, :, g]) for g in range(16))
        x = x + self.pos(torch.arange(P, device=D.device))
        mask = torch.triu(torch.ones(P, P, dtype=torch.bool, device=D.device), 1)  # torch 2.6: is_causal hint unsupported here
        h = self.norm(self.tf(x, mask=mask))
        return [proj(h) for proj in self.out_proj]


def corrupt(D, p):
    """scheduled-sampling-lite: replace ~p of the REAL input codes with uniform
    random ids (structural DPAD/EOS entries, id < 2, stay untouched). Targets in
    loss_of stay clean — the model learns to predict truth from noisy history,
    which is exactly the inference situation (nano's sampled 0-3 + own preds)."""
    flip = (torch.rand(D.shape[:2] + (1,), device=D.device) < p).expand(D.shape)
    rnd = 2 + torch.randint(2048, D.shape, device=D.device)
    return torch.where((D >= 2) & flip, rnd, D)


def loss_of(logits, D):
    """Input rows D[:, :-1], targets D[:, 1:, 4:16]; CE only on real-code spans."""
    T = (D[:, :, 0] != 0).sum(dim=1)  # col-0 row is EOS(0) exactly for rows >= T
    tgt_all, tot, cnt = D[:, 1:], 0.0, 0
    r = torch.arange(tgt_all.shape[1], device=D.device)[None, :]  # target row index p+1, (1,P-1)
    for j, g in enumerate(range(4, 16)):
        tgt = tgt_all[:, :, g]
        valid = (r - g >= 0) & (r - g < T[:, None])
        lg = logits[j][:, :-1]
        tg = torch.where(valid, tgt, torch.full_like(tgt, -1))
        tot = tot + F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(),
                                    tg.reshape(-1), ignore_index=-1, reduction="sum")
        cnt += int(valid.sum())
    return tot / max(cnt, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataall2")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--out", default="models/runs/res415")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="per-code input corruption prob (exposure-bias fix), e.g. 0.1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
    vocab = json.loads((ROOT / args.data / "vocab.json").read_text())
    n_codes = vocab["n_codes"]
    split = json.loads((ROOT / args.data / "split.json").read_text())
    train_ids, val_ids = split["train"], split["val"][:500]
    if args.smoke:
        train_ids, val_ids, args.epochs = train_ids[:200], val_ids[:50], 1
    tr, va = Store(args.data, train_ids), Store(args.data, val_ids)
    print(f"train utts={len(tr)} val utts={len(va)}", flush=True)
    dl = DataLoader(tr, batch_size=args.batch, shuffle=True, collate_fn=collate,
                    num_workers=2 if not args.smoke else 0, drop_last=True)
    model = Res(n_codes, dim=args.dim, layers=args.layers).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M dev={dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.epochs * len(dl), pct_start=0.02)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    step, t0, best = 0, time.time(), 9e9

    def run_val():
        model.eval()
        vdl = DataLoader(va, batch_size=args.batch, collate_fn=collate)
        ls, n = 0.0, 0
        with torch.no_grad():
            for D in vdl:
                Dd = D.to(dev)
                ls += float(loss_of(model(Dd), Dd)) * Dd.shape[0]
                n += Dd.shape[0]
        model.train()
        return ls / max(n, 1)

    for ep in range(args.epochs):
        for D in dl:
            Dd = D.to(dev)
            Din = corrupt(Dd, args.noise) if args.noise else Dd
            loss = loss_of(model(Din), Dd)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"ep{ep:02d} step{step:>6} loss {loss.item():.3f} "
                      f"({step / (time.time() - t0) * args.batch:.0f} rows/s) "
                      f"lr {sched.get_last_lr()[0]:.1e}", flush=True)
        v = run_val()
        print(f"-- ep{ep:02d} val loss {v:.4f} ppl {math.exp(min(v, 12)):.1f} "
              f"t = {(time.time() - t0) / 3600:.2f} h", flush=True)
        ck = {"model": model.state_dict(), "cfg": {"n_codes": n_codes, "dim": args.dim,
              "layers": args.layers, "data": args.data}}
        torch.save(ck, out / "res_last.pt")
        if v < best:
            best = v
            torch.save(ck, out / "res_best.pt")
    print(f"res done. best val {best:.4f} -> {out / 'res_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
