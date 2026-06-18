"""
metrics.py  — RFC-001 §3 dependent-variable formulas.

Pure functions over logged accuracy curves, so they have no torch dependency and
can be unit-tested standalone. Each implements one formula from the RFC:

    C_sample(eps)         : sample complexity to reach val acc 1-eps at train depth
    delta_ood(...)        : OOD generalization gap  A(d<=k) - mean_{k<d<=4k} A(d)
    interference_rate(...): I = -dA/dM  via OLS slope over register counts M
    d_50(...)             : max d with A(d) >= 0.5
    success_inequality    : the axiomatic §4.5 discriminator
"""

from typing import Dict, List, Sequence, Optional


def c_sample(acc_vs_examples: List[tuple], eps: float = 0.05) -> Optional[int]:
    """acc_vs_examples: [(n_examples, val_acc_at_train_depth), ...] sorted by n.
    Returns the smallest n reaching acc >= 1-eps, else None."""
    for n, a in sorted(acc_vs_examples):
        if a >= 1.0 - eps:
            return n
    return None


def delta_ood(acc_by_depth: Dict[int, float], k: int) -> float:
    """A(d<=k) - (1/|D_out|) sum_{d in (k,4k]} A(d).  Smaller is better."""
    in_h = [acc_by_depth[d] for d in acc_by_depth if d <= k]
    out = [acc_by_depth[d] for d in acc_by_depth if k < d <= 4 * k]
    a_in = sum(in_h) / len(in_h) if in_h else float("nan")
    a_out = sum(out) / len(out) if out else float("nan")
    return a_in - a_out


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else float("nan")


def interference_rate(acc_by_M: Dict[int, float]) -> float:
    """I = -dA/dM, OLS slope of accuracy vs register count M (RFC §3)."""
    Ms = sorted(acc_by_M)
    return -_ols_slope(Ms, [acc_by_M[m] for m in Ms])


def d_50(acc_by_depth: Dict[int, float]) -> int:
    """max{ d : A(d) >= 0.5 }; 0 if none."""
    ok = [d for d, a in acc_by_depth.items() if a >= 0.5]
    return max(ok) if ok else 0


def success_inequality(acc_intervention: Dict[int, float],
                       acc_baseline: Dict[int, float],
                       d_eval: int = 24, delta: float = 0.30) -> bool:
    """RFC §4.5 axiomatic metric: gain at out-of-horizon depth exceeds delta."""
    return (acc_intervention.get(d_eval, 0.0)
            - acc_baseline.get(d_eval, 0.0)) > delta


def attribute_hypothesis(gain_vs_H: Dict[str, float],
                         gain_vs_depth: Dict[int, float],
                         tol: float = 0.05) -> str:
    """Apply the §4.5 attribution rider.
    gain_vs_H: {'low':g, 'high':g}; gain_vs_depth: {d: gain}.
    Returns 'H1', 'H2', 'both', or 'null'."""
    dH = gain_vs_H.get("high", 0.0) - gain_vs_H.get("low", 0.0)
    ds = sorted(gain_vs_depth)
    d_slope = _ols_slope(ds, [gain_vs_depth[d] for d in ds]) if len(ds) > 1 else 0.0
    h1 = dH > tol and abs(d_slope) <= tol          # grows with H, flat in depth
    h2 = d_slope > tol and abs(dH) <= tol          # grows with depth, flat in H
    if h1 and not h2:
        return "H1"
    if h2 and not h1:
        return "H2"
    if h1 and h2:
        return "both"
    return "null"


if __name__ == "__main__":
    # self-test on synthetic curves
    base = {d: (0.95 if d <= 8 else 0.2) for d in range(1, 33)}   # baseline collapses
    latent = {d: (0.96 if d <= 8 else 0.62) for d in range(1, 33)}  # latent holds
    print("delta_ood baseline:", round(delta_ood(base, 8), 3))
    print("delta_ood latent  :", round(delta_ood(latent, 8), 3))
    print("d_50 baseline/latent:", d_50(base), d_50(latent))
    print("success @24 (>0.30):", success_inequality(latent, base, 24, 0.30))
    print("C_sample:", c_sample([(1e4, 0.5), (1e5, 0.93), (1e6, 0.97)]))
    print("interference I:", round(interference_rate({4: 0.95, 8: 0.9, 16: 0.7, 32: 0.4}), 4))
    print("attribute:", attribute_hypothesis(
        {"low": 0.05, "high": 0.42}, {8: 0.4, 16: 0.41, 24: 0.42}))
