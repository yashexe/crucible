"""
model.py  — RFC-001 §4.1 / §4.2 (realigned per the §4 doc review)

One decoder-only transformer instantiating all four arms:
    channel in {'discrete','latent'}   (relieves H1 when 'latent')
    depth   in {'fixed','adaptive'}    (relieves H2 when 'adaptive')

Realignment fixes (see RFC §4 review note):
  * Latent reasoning runs on the PROMPT and is read from the FINAL latent position,
    so it is causally upstream of the answer (Bug 3). Each latent segment also
    exposes logits for an auxiliary per-step decode (keeps the continuous state
    aligned with the running products) — the inter-step HANDOFF stays continuous,
    which is the H1 variable.
  * `n_latent` is a forward() argument, so it scales with d_task per example
    (Finding B) instead of being fixed at construction.
  * Optional key-padding mask (Bug 3); the homogeneous-depth batcher produces
    pad-free batches, so the fast is_causal path is used in practice.
  * `zero_latent` ablation: zero the handoff vector to prove the latent steps are
    not inert (accuracy must collapse toward chance).

Shapes annotated inline as [B, T, d].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


def rotary(q, k):                                   # q,k: [B, H, T, dh]
    B, H, T, dh = q.shape
    pos = torch.arange(T, device=q.device).float()
    freq = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=q.device).float() / dh))
    ang = pos[:, None] * freq[None, :]              # [T, dh/2]
    sin = torch.cat([ang.sin(), ang.sin()], -1)[None, None]   # [1,1,T,dh]
    cos = torch.cat([ang.cos(), ang.cos()], -1)[None, None]

    def rot(x):
        x1, x2 = x[..., : dh // 2], x[..., dh // 2:]
        return torch.cat([-x2, x1], -1)
    return q * cos + rot(q) * sin, k * cos + rot(k) * sin


class MHSelfAttention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, attn_mask=None):           # x: [B, T, d]; attn_mask: [B,1,T,T] bool or None
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)     # [B, H, T, dh]
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        q, k = rotary(q, k)
        if attn_mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # fast path (no pad)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # combined causal+pad
        o = o.transpose(1, 2).reshape(B, T, d)                # [B, T, d]
        return self.proj(o)


class SwiGLU(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d, d_ff, bias=False)
        self.wo = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.wo(F.silu(self.w1(x)) * self.w2(x))


class RecurrentReasoningBlock(nn.Module):
    """One block, reused for adaptive (PonderNet) depth."""
    def __init__(self, d, n_heads, d_ff, max_steps=8):
        super().__init__()
        self.attn = MHSelfAttention(d, n_heads)
        self.mlp = SwiGLU(d, d_ff)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.halt = nn.Linear(d, 1)
        self.max_steps = max_steps

    def block(self, h, attn_mask):                  # h: [B, T, d]
        h = h + self.attn(self.n1(h), attn_mask)
        h = h + self.mlp(self.n2(h))
        return h

    def forward(self, h, depth, attn_mask=None):
        if depth == "fixed":
            return self.block(h, attn_mask), None   # [B, T, d]
        B, T, d = h.shape                           # adaptive: PonderNet expected state
        cum = torch.zeros(B, T, device=h.device)
        probs, states = [], []
        for n in range(self.max_steps):
            h = self.block(h, attn_mask)
            lam = torch.sigmoid(self.halt(h)).squeeze(-1)          # [B, T]
            p_n = lam * (1.0 - cum) if n < self.max_steps - 1 else (1.0 - cum)
            cum = cum + p_n
            probs.append(p_n); states.append(h)
        P = torch.stack(probs, 0)                   # [N, B, T]
        S = torch.stack(states, 0)                  # [N, B, T, d]
        return (P.unsqueeze(-1) * S).sum(0), P       # [B, T, d], P


def build_attn_mask(pad_mask):
    """pad_mask: [B, T] bool (True = real token). Returns [B,1,T,T] bool causal+pad, or None."""
    if pad_mask is None:
        return None
    B, T = pad_mask.shape
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=pad_mask.device))
    return causal[None, None] & pad_mask[:, None, None, :]        # [B,1,T,T]


class CrucibleTransformer(nn.Module):
    def __init__(self, vocab_size, d=256, n_layers=8, n_heads=8, d_ff=1024,
                 channel="discrete", depth="fixed", max_steps=8):
        super().__init__()
        self.channel, self.depth = channel, depth
        self.emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList(
            [RecurrentReasoningBlock(d, n_heads, d_ff, max_steps) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight                       # tied
        self.W_lat = nn.Linear(d, d, bias=False)                 # continuous handoff [d,d]

    def trunk(self, h, attn_mask=None):
        ponder = []
        for blk in self.blocks:
            h, P = blk(h, self.depth, attn_mask)
            if P is not None:
                ponder.append(P)
        return self.norm_f(h), ponder

    # ---- discrete arm: standard LM over the given tokens (teacher-forced train / AR gen)
    def forward_discrete(self, idx, pad_mask=None):              # idx: [B, T]
        h, ponder = self.trunk(self.emb(idx), build_attn_mask(pad_mask))
        return self.head(h), ponder                              # logits [B, T, V]

    # ---- latent arm: run n_latent recurrence segments on the prompt, read at the end
    def forward_latent(self, prompt, n_latent, pad_mask=None, zero_latent=False):
        """prompt: [B, P]. Returns final_logits [B,V], step_logits [B,n_latent,V], ponder."""
        mask = build_attn_mask(pad_mask)
        h, ponder = self.trunk(self.emb(prompt), mask)           # [B, P, d]
        step_hs = []
        for _ in range(n_latent):
            lat = self.W_lat(h[:, -1:, :])                       # [B, 1, d] continuous handoff
            if zero_latent:                                      # ablation: kill the handoff
                lat = torch.zeros_like(lat)
            h = torch.cat([h, lat], dim=1)                       # [B, P+i+1, d]
            if mask is not None:                                 # extend mask for appended (valid) col
                B, _, Tq, Tk = mask.shape
                row = torch.ones(B, 1, 1, Tk + 1, dtype=torch.bool, device=mask.device)
                mask = torch.cat([mask, torch.ones(B, 1, Tq, 1, dtype=torch.bool, device=mask.device)], -1)
                mask = torch.cat([mask, row], -2)
            h, p2 = self.trunk(h, mask)
            ponder += p2
            step_hs.append(h[:, -1, :])                          # [B, d] state after this segment
        S = torch.stack(step_hs, 1)                              # [B, n_latent, d]
        return self.head(S[:, -1]), self.head(S), ponder         # final [B,V], steps [B,n_latent,V]


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def ponder_kl_loss(ponder, lam_p=0.2):
    if not ponder:
        return torch.tensor(0.0)
    total = 0.0
    for P in ponder:                                             # P: [N, B, T]
        N = P.shape[0]
        n = torch.arange(N, device=P.device).float()
        geo = lam_p * (1 - lam_p) ** n
        geo = geo / geo.sum()
        pm = P.mean(dim=(1, 2)) + 1e-8
        pm = pm / pm.sum()
        total = total + (pm * (pm / geo).log()).sum()
    return total


if __name__ == "__main__":
    V = 200
    for ch in ("discrete", "latent"):
        for dp in ("fixed", "adaptive"):
            m = CrucibleTransformer(V, d=64, n_layers=4, n_heads=4, d_ff=256,
                                    channel=ch, depth=dp, max_steps=4)
            if ch == "discrete":
                lg, _ = m.forward_discrete(torch.randint(0, V, (2, 12)))
                shp = tuple(lg.shape)
            else:
                fin, steps, _ = m.forward_latent(torch.randint(0, V, (2, 7)), n_latent=3)
                shp = f"final={tuple(fin.shape)} steps={tuple(steps.shape)}"
            print(f"channel={ch:8s} depth={dp:8s} params={count_params(m):,}  {shp}")
