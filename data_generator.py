"""
data_generator.py  — RFC-001 §4.3 (realigned per the §4 doc review)

Iterated permutation composition over S_n with INDEPENDENT control of
problem depth (d_task) and per-step entropy (H).

Design points enforced by the doc review:
  * Finding A — the reasoning trace is NOT teacher-forced into the input that the
    eval reads. Each example is split into a `prompt` (perms + query) and the
    `cot` / `ans` TARGETS. The discrete arm generates the trace; the latent arm
    produces it via recurrence. Neither is handed the scratchpad at eval.
  * Finding C — each reasoning step's state (a full permutation in S_n) is ONE
    token from an n!-sized alphabet, so the inter-step handoff carries
    log2(n!) bits — the exact quantity in H1's `I(state;state) <= log|V|`.
    No spreading of state across multiple value tokens.

Token blocks (Vocab):
    specials | value tokens (n) | permutation tokens (n!) | register-id tokens (max_idx)

Sequence (per example), lengths for depth d:
    prompt = [BOS, perm(P1..Pd), QRY, val(q), GEN]          len = d + 4
    cot    = [perm(C1), ..., perm(Cd)]                       len = d   (running products)
    ans    = val((Cd)(q))                                    the target answer value

Entropy control: input permutations are drawn from a restricted support
    support = a representative subset of S_n of size floor(H_level * n!)
  so per-step entropy H = log2(|support|), independent of d_task.
"""

import itertools
import math
import random


class Vocab:
    """specials + n value tokens + n! permutation tokens + max_idx register-id tokens."""
    def __init__(self, n, max_idx=64):
        self.n = n
        self.perms = list(itertools.permutations(range(n)))   # canonical enumeration
        self.pindex = {p: i for i, p in enumerate(self.perms)}
        specials = ["PAD", "BOS", "EOS", "QRY", "GEN", "SEP"]
        self.specials = {s: i for i, s in enumerate(specials)}
        self.val0 = len(specials)                 # value tokens  val0 .. val0+n-1
        self.perm0 = self.val0 + n                # perm tokens   perm0 .. perm0+n!-1
        self.idx0 = self.perm0 + len(self.perms)  # register ids  idx0 .. idx0+max_idx-1
        self.n_idx = max_idx
        self.size = self.idx0 + max_idx

    def val(self, v):
        return self.val0 + v

    def perm(self, p):
        return self.perm0 + self.pindex[tuple(p)]

    def idx(self, r):
        assert 0 <= r < self.n_idx, f"register id {r} exceeds max_idx={self.n_idx}"
        return self.idx0 + r

    def perm_bits(self):
        return math.log2(len(self.perms))         # handoff bandwidth, log2(n!)

    def __len__(self):
        return self.size


def _support(n, H_level, seed=0):
    """Representative subset of S_n of size floor(H_level * n!); controls entropy."""
    full = list(itertools.permutations(range(n)))
    k = max(1, int(round(H_level * len(full))))
    rng = random.Random(seed)
    order = list(range(len(full)))
    rng.shuffle(order)
    return [full[i] for i in sorted(order[:k])]


def running_products(perms, n):
    """C_i = P_i o ... o P_1 (running left-composition); returns [C_1..C_d] as tuples."""
    state = list(range(n))
    out = []
    for p in perms:
        state = [p[state[i]] for i in range(n)]   # new = p o state
        out.append(tuple(state))
    return out


def make_example(n, d_task, H_level, rng, vocab, support=None):
    """Returns a dict: prompt tokens, CoT/answer TARGETS, and metadata."""
    if support is None:
        support = _support(n, H_level)
    perms = [list(support[rng.randrange(len(support))]) for _ in range(d_task)]
    running = running_products(perms, n)
    q = rng.randrange(n)
    ans = running[-1][q]                          # (Cd)(q): image of q under final product

    prompt = ([vocab.specials["BOS"]]
              + [vocab.perm(p) for p in perms]
              + [vocab.specials["QRY"], vocab.val(q), vocab.specials["GEN"]])
    cot = [vocab.perm(c) for c in running]        # d perm tokens (one per step)

    return {
        "prompt": prompt,                         # len d+4
        "cot": cot,                               # len d  (targets / discrete teacher-forcing)
        "ans_tok": vocab.val(ans),                # answer target
        "d_task": d_task,
        "H": math.log2(len(support)),
        "q": q,
        "ans": ans,
    }


def make_dataset(n=5, depths=range(1, 9), H_level=1.0, n_per_depth=10000, seed=0):
    """Flat list of example dicts + vocab. Batchers group by depth (homogeneous batches)."""
    vocab = Vocab(n)
    support = _support(n, H_level, seed=seed)
    rng = random.Random(seed)
    out = []
    for d in depths:
        for _ in range(n_per_depth):
            out.append(make_example(n, d, H_level, rng, vocab, support=support))
    return out, vocab


# ----- Task-3 variant: register/state tracking (M registers, T ops) -----------
def make_state_tracking_example(n, M, T, rng, vocab):
    """M registers (values 0..n-1), T 'set' ops, query one register.
    Register ids use the distinct idx() token block (no collision for M > n)."""
    assert M <= vocab.n_idx, f"M={M} exceeds vocab.max_idx={vocab.n_idx}"
    state = [rng.randrange(n) for _ in range(M)]
    prompt = [vocab.specials["BOS"]]
    for v in state:
        prompt.append(vocab.val(v))
    prompt.append(vocab.specials["SEP"])
    for _ in range(T):
        r = rng.randrange(M); v = rng.randrange(n)
        state[r] = v
        prompt += [vocab.idx(r), vocab.val(v), vocab.specials["SEP"]]
    q = rng.randrange(M); ans = state[q]
    prompt += [vocab.specials["QRY"], vocab.idx(q), vocab.specials["GEN"]]
    return {"prompt": prompt, "cot": [], "ans_tok": vocab.val(ans),
            "d_task": T, "M": M, "T": T, "ans": ans}


if __name__ == "__main__":
    ds, vocab = make_dataset(n=5, depths=range(1, 4), H_level=1.0, n_per_depth=2)
    print(f"vocab={len(vocab)}  handoff bits log2(n!)={vocab.perm_bits():.2f}  examples={len(ds)}")
    e = ds[-1]
    print(f"d_task={e['d_task']}  prompt_len={len(e['prompt'])} (=d+4)  cot_len={len(e['cot'])} (=d)  "
          f"ans={e['ans']}  H={e['H']:.2f}")
