#!/usr/bin/env python
"""P11 eval: res-predictor inference + quality metrics.

For every sampled utterance in a nano samples dir (codes npz = (T,16): real
groups 0-3 + mean-filled 4-15), run the residual predictor conditioned on the
0-3 columns, delay-chain style:
  rows p = 0..T+15; row p column g (4..15) is DPAD while p<g, SAMPLED for
  g<=p<T+g, EOS after. Input row p uses REAL 0-3 (delayed) + own predicted rows.
Writes full (T,16) codes (undelayed) to --out-dir, then x811 side decodes and
judges (see --help epilogue; run decode/judge via scripts/res_quality.py).

  z270 GPU0: /home/pi/venv_m6000/bin/python scripts/eval_res.py \
      --samples samples/all2_ruler --out /run/media/pi/Data2/datasets-tts/res_codes_all2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_res import Res  # noqa: E402

EOS, DPAD = 0, 1


def build_known(code03: np.ndarray) -> torch.Tensor:
    """(T+16, 4) shifted-id rows of the GIVEN 0-3 stream (data.py semantics)."""
    T = code03.shape[0]
    C = np.concatenate([code03.astype(np.int64) + 2, np.zeros((16, 4), np.int64)])
    p = np.arange(T + 16)[:, None]
    g = np.arange(4)[None, :]
    idx = np.clip(p - g, 0, T + 15)
    vals = np.take_along_axis(C, np.broadcast_to(idx, (T + 16, 4)), axis=0)
    return torch.from_numpy(np.where(p - g < 0, DPAD, vals)).to(torch.int64)


@torch.no_grad()
def predict_res(model, code03: np.ndarray, n_codes, dev, temperature=0.7, top_k=50) -> np.ndarray:
    """Returns full (T,16) codes: given 0-3 columns + sampled residual columns."""
    T = code03.shape[0]
    known = build_known(code03).to(dev)          # (T+16,4)
    rows = torch.full((T + 16, 16), DPAD, dtype=torch.int64, device=dev)
    rows[:, :4] = known                          # row 0 residual cols = DPAD (structural)
    for p in range(T + 15):                      # position p predicts input row p, target row p+1
        logits = model(rows[None, : p + 1])
        nxt = torch.empty(12, dtype=torch.long, device=dev)
        r = p + 1
        for j, g in enumerate(range(4, 16)):
            if r < g:
                nxt[j] = DPAD
            elif r >= T + g:
                nxt[j] = EOS
            else:
                lg = logits[j][0, p].float()
                mask = torch.full_like(lg, -1e9)
                mask[2:2 + 2048] = 0.0           # valid code ids 2..2049
                v, idx = torch.topk((lg + mask) / temperature, min(top_k, lg.shape[-1]))
                sel = torch.multinomial(torch.softmax(v, -1), 1).item()
                nxt[j] = int(idx[sel])
        rows[r, 4:] = nxt
    pred_np = rows.cpu().numpy()
    out = np.zeros((T, 16), np.uint16)
    out[:, :4] = code03
    for j, g in enumerate(range(4, 16)):
        col = pred_np[g: g + T, 4 + j] - 2       # row r=f+g carries frame f
        out[:, g] = np.clip(col, 0, 2047)
    return out


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples/all2_ruler")
    ap.add_argument("--ckpt", default="models/runs/res415/res_best.pt")
    ap.add_argument("--out", default="/run/media/pi/Data2/datasets-tts/res_codes_all2")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ROOT / args.ckpt, map_location="cuda" if torch.cuda.is_available() else "cpu")
    cfg = ck["cfg"]
    model = Res(cfg["n_codes"], dim=cfg["dim"], layers=cfg["layers"])
    model.load_state_dict(ck["model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    npzs = sorted(Path(args.samples).glob("*.npz"))
    if args.limit:
        npzs = npzs[: args.limit]
    import time
    t0 = time.time()
    for k, f in enumerate(npzs):
        codes = np.load(f)["codes"]                       # (T,16): 0-3 real, 4-15 mean
        full = codes.copy()
        full[:, 4:] = predict_res(model, codes[:, :4], cfg["n_codes"], dev,
                                  args.temperature, args.top_k)[:, 4:]
        np.savez_compressed(out / f.name, codes=full)
        if k % 20 == 0:
            print(f"{k}/{len(npzs)} {time.time()-t0:.0f}s", flush=True)
    print(f"EVAL-RES-DONE {len(npzs)} utts -> {out}", flush=True)


if __name__ == "__main__":
    main()
