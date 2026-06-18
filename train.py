"""
train.py  — RFC-001 §3 controls / §4.4 regime (realigned per the §4 doc review)

Trains one arm and reports HONEST per-depth accuracy:
  * discrete arm: teacher-forced during training, but eval is FREE-RUNNING greedy
    generation (Finding A) — the model must produce C_1..C_d through the token
    handoff, so the bandwidth bottleneck (H1) and depth limit (H2) actually bite.
  * latent  arm: n_latent = d_task per example (Finding B); main loss on the answer
    read from the final latent position + auxiliary per-step decode of the running
    products. The inter-step handoff is the continuous vector (the H1 variable).

Batches are depth-homogeneous => pad-free => fair, fixed step-count per batch.
Optimizer/schedule frozen across arms (RFC §3). Requires torch.
"""

import argparse
import math
import random
import torch
import torch.nn.functional as F

from data_generator import make_dataset
from model import CrucibleTransformer, count_params, ponder_kl_loss


# ---------- depth-homogeneous batching -------------------------------------
def group_by_depth(ds):
    g = {}
    for e in ds:
        g.setdefault(e["d_task"], []).append(e)
    return g


def make_batches(ds, batch, shuffle=True, seed=0):
    rng = random.Random(seed)
    batches = []
    for d, items in group_by_depth(ds).items():
        items = list(items)
        if shuffle:
            rng.shuffle(items)
        for i in range(0, len(items) - (batch - 1 if shuffle else 0), batch):
            batches.append((d, items[i:i + batch]))
    if shuffle:
        rng.shuffle(batches)
    return batches


def discrete_tensor(batch, dev):
    """full = prompt + cot + [ans]; returns full [B, 2d+5], gen_pos."""
    d = batch[0]["d_task"]
    full = [e["prompt"] + e["cot"] + [e["ans_tok"]] for e in batch]
    gen_pos = len(batch[0]["prompt"]) - 1                # index of GEN token (= d+3)
    return torch.tensor(full, dtype=torch.long, device=dev), gen_pos


def latent_tensors(batch, dev):
    prompt = torch.tensor([e["prompt"] for e in batch], dtype=torch.long, device=dev)
    cot = torch.tensor([e["cot"] for e in batch], dtype=torch.long, device=dev)
    ans = torch.tensor([e["ans_tok"] for e in batch], dtype=torch.long, device=dev)
    return prompt, cot, ans


# ---------- evaluation ------------------------------------------------------
@torch.no_grad()
def eval_depth(model, vocab, n, H_level, d, dev, n_eval=300, zero_latent=False):
    ds, _ = make_dataset(n=n, depths=[d], H_level=H_level, n_per_depth=n_eval, seed=77_000 + d)
    model.eval()
    correct = total = 0
    for _, batch in make_batches(ds, batch=256, shuffle=False):
        if model.channel == "discrete":
            full, _ = discrete_tensor(batch, dev)
            prompt_len = len(batch[0]["prompt"])
            seq = full[:, :prompt_len]                   # feed prompt only
            for _ in range(d + 1):                       # generate C_1..C_d, then the answer
                logits, _ = model.forward_discrete(seq)
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
            pred = seq[:, -1]                            # last generated token = answer
            ans = full[:, -1]
        else:
            prompt, cot, ans = latent_tensors(batch, dev)
            final, _, _ = model.forward_latent(prompt, n_latent=d, zero_latent=zero_latent)
            pred = final.argmax(-1)
        correct += (pred == ans).sum().item(); total += len(batch)
    model.train()
    return correct / max(1, total)


# ---------- training --------------------------------------------------------
def param_groups(model, wd):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "emb" in name or "norm" in name or "halt" in name
         else decay).append(p)
    return [{"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(step, warmup, total, peak=3e-4, floor=3e-5):
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return (floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))) / peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", choices=["discrete", "latent"], default="discrete")
    ap.add_argument("--depth", choices=["fixed", "adaptive"], default="fixed")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--H_level", type=float, default=1.0)
    ap.add_argument("--k_train", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n_per_depth", type=int, default=20000)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--aux_alpha", type=float, default=0.5)
    ap.add_argument("--lam_p", type=float, default=0.2)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--eval_depths", type=str, default="",
                    help="comma-separated eval depths; default = k,2k,3k")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    train_ds, vocab = make_dataset(n=args.n, depths=range(1, args.k_train + 1),
                                   H_level=args.H_level, n_per_depth=args.n_per_depth, seed=args.seed)
    model = CrucibleTransformer(len(vocab), d=args.d_model, n_layers=args.n_layers,
                                n_heads=8, d_ff=4 * args.d_model, channel=args.channel,
                                depth=args.depth, max_steps=args.max_steps).to(dev)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, 1000, args.steps))
    print(f"arm channel={args.channel} depth={args.depth} params={count_params(model):,} "
          f"dev={dev} chance=1/{args.n}={1/args.n:.3f} handoff_bits={vocab.perm_bits():.2f}")

    step = 0
    while step < args.steps:
        for d, batch in make_batches(train_ds, args.batch, shuffle=True, seed=args.seed + step):
            if args.channel == "discrete":
                full, gen_pos = discrete_tensor(batch, dev)
                logits, ponder = model.forward_discrete(full[:, :-1])
                tgt = full[:, 1:].clone()
                tgt[:, :gen_pos] = -100                  # score only the generated span
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                       ignore_index=-100)
            else:
                prompt, cot, ans = latent_tensors(batch, dev)
                final, steps, ponder = model.forward_latent(prompt, n_latent=d)
                main = F.cross_entropy(final, ans)
                aux = F.cross_entropy(steps.reshape(-1, steps.size(-1)), cot.reshape(-1))
                loss = main + args.aux_alpha * aux
            loss = loss + 0.01 * ponder_kl_loss(ponder, args.lam_p).to(dev)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1

            if step % args.eval_every == 0:
                k = args.k_train
                depths_eval = ([int(x) for x in args.eval_depths.split(",")]
                               if args.eval_depths else [k, 2 * k, 3 * k])
                A = {d_: eval_depth(model, vocab, args.n, args.H_level, d_, dev)
                     for d_ in depths_eval}
                print(f"step {step:6d} loss {loss.item():.4f}  "
                      + " ".join(f"A{d_}={A[d_]:.3f}" for d_ in depths_eval))
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
