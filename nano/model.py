"""NanoTTS: parameter-budgeted AR transformer over codec frames.

Sequence: [BOS] phoneme-chars [SEP] | frame_0 frame_1 ... (audio part).
Each frame = one code per modeled group; unmodeled groups are filled with mean
codes at decode time (nano/data.py computes them). Frame groups are predicted
with conditionally-independent heads sharing one low-rank vocabulary table --
that shared trick is what keeps a 100k-param model viable.

Audio ids: 0 = EOS; raw codes are shifted by +1 during data prep (nano.data).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# text ids: 0 pad, 1 bos, 2 sep, chars start at 3
PAD, BOS, SEP = 0, 1, 2


@dataclass
class NanoConfig:
    d: int
    layers: int
    heads: int
    kv_heads: int
    ffn: int
    rank: int
    n_text: int
    n_codes: list[int]  # per modeled group (incl. EOS slot)
    groups: int
    rope_theta: float = 1_000_000.0
    dropout: float = 0.1
    max_len: int = 1024

    @property
    def av_total(self) -> int:
        return sum(self.n_codes)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VariantSpec:
    d: int
    layers: int
    heads: int
    kv_heads: int
    ffn: int
    rank: int
    groups: int


# ladder from PLAN.md
VARIANTS: dict[str, VariantSpec] = {
    "nano100k": VariantSpec(64, 2, 4, 1, 128, 16, 1),
    "nano300k": VariantSpec(96, 3, 6, 2, 256, 32, 1),
    "nano1M": VariantSpec(96, 5, 6, 2, 384, 64, 1),
    "nano3M": VariantSpec(192, 6, 8, 4, 512, 128, 4),
}


def build_config(variant: str, n_text: int, group_vocabs: list[int]) -> NanoConfig:
    v = VARIANTS[variant]
    return NanoConfig(
        d=v.d, layers=v.layers, heads=v.heads, kv_heads=v.kv_heads, ffn=v.ffn,
        rank=v.rank, n_text=n_text, n_codes=list(group_vocabs[: v.groups]),
        groups=v.groups,
    )


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope_tables(cfg: NanoConfig, device):
    hd = cfg.d // cfg.heads
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(cfg.max_len, device=device).float()
    ang = torch.outer(t, inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[: x.shape[-2]], sin[: x.shape[-2]]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class GQA(nn.Module):
    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.h, self.kv = cfg.heads, cfg.kv_heads
        self.hd = cfg.d // cfg.heads
        self.q = nn.Linear(cfg.d, self.h * self.hd, bias=False)
        self.k = nn.Linear(cfg.d, self.kv * self.hd, bias=False)
        self.v = nn.Linear(cfg.d, self.kv * self.hd, bias=False)
        self.o = nn.Linear(self.h * self.hd, cfg.d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, mask):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.hd).repeat_interleave(self.h // self.kv, 1).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).repeat_interleave(self.h // self.kv, 1).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg.d), GQA(cfg)
        self.n2 = RMSNorm(cfg.d)
        self.ff = nn.Sequential(nn.Linear(cfg.d, cfg.ffn, bias=False), nn.GELU(), nn.Linear(cfg.ffn, cfg.d, bias=False))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, mask):
        x = x + self.drop(self.attn(self.n1(x), cos, sin, mask))
        return x + self.drop(self.ff(self.n2(x)))


class NanoTTS(nn.Module):
    """Text-conditioned AR model over frames; per-group heads share one low-rank table."""

    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.cfg = cfg
        offs = torch.tensor([0] + list(torch.tensor(cfg.n_codes).cumsum(0)))
        self.register_buffer("group_offs", offs[: -1])  # start index of each group in flat table
        self.emb_text = nn.Embedding(cfg.n_text, cfg.d, padding_idx=PAD)
        self.emb_av = nn.Embedding(cfg.av_total, cfg.rank)  # low-rank shared vocab (in & out)
        self.av_in = nn.Parameter(torch.randn(cfg.groups, cfg.rank, cfg.d) * cfg.rank**-0.5)
        self.av_out = nn.Parameter(torch.randn(cfg.groups, cfg.d, cfg.rank) * cfg.d**-0.5)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.d)
        nn.init.normal_(self.emb_av.weight, std=0.02)
        nn.init.normal_(self.emb_text.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed_audio(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: (B, T, G) ids incl. group offsets already 0-based per group
        flat = codes + self.group_offs.view(1, 1, -1)
        e = self.emb_av(flat)                      # (B,T,G,rank)
        return torch.einsum("btgr,grd->btd", e, self.av_in[: codes.shape[2]])

    def forward(self, text: torch.Tensor, audio: torch.Tensor):
        """text: (B, Lt) ids; audio: (B, Ta, G) frame ids (input side). Returns
        logits list per group, each (B, Ta, n_codes[g])."""
        xt = self.emb_text(text)
        xa = self.embed_audio(audio)
        x = torch.cat([xt, xa], dim=1)
        cos, sin = rope_tables(self.cfg, x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin, None)
        h = self.norm(x)[:, text.shape[1] :]      # audio positions only
        outs = []
        for g in range(self.cfg.groups):
            z = h @ self.av_out[g]                 # (B, Ta, rank)
            lo = int(self.group_offs[g])
            hi = lo + self.cfg.n_codes[g]
            outs.append(z @ self.emb_av.weight[lo:hi].T)
        return outs

    def loss(self, text, audio_in, audio_tgt, smoothing=0.1):
        outs = self.forward(text, audio_in)
        total, ntok = 0.0, 0
        for g, logits in enumerate(outs):
            tgt = audio_tgt[..., g]
            total = total + F.cross_entropy(
                logits.flatten(0, 1), tgt.flatten(0, 1), ignore_index=-100, label_smoothing=smoothing
            )
            ntok += int((tgt != -100).sum())
        return total / max(self.cfg.groups, 1), ntok

    @torch.no_grad()
    def sample(self, text: torch.Tensor, max_frames: int, temperature=0.7, top_k=50,
               eos_id=0, seed: int | None = None):
        """Greedy-ish AR over frames for one sequence (text shape (1, Lt))."""
        g = self.cfg.groups
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed if seed is not None else 0)
        dev = text.device
        audio = torch.zeros(1, 1, g, dtype=torch.long, device=dev)  # first frame input: pad/EOS frame
        outs = []
        for _ in range(max_frames):
            outs_g = [o[0, -1] for o in self.forward(text, audio)]
            frame = []
            for glog in outs_g:
                lg = glog.float() / max(temperature, 1e-5)
                if top_k:
                    lg = torch.where(lg >= lg.topk(min(top_k, lg.numel())).values.min(), lg, lg.new_full((), -1e9))
                p = torch.softmax(lg, -1).cpu()
                frame.append(torch.multinomial(p, 1, generator=gen).item())
            if frame[0] == eos_id:
                break
            outs.append(frame)
            audio = torch.cat([audio, torch.tensor([[frame]], device=dev)], dim=1)
        return torch.tensor(outs, dtype=torch.long).unsqueeze(0) if outs else torch.zeros(1, 0, g, dtype=torch.long)
