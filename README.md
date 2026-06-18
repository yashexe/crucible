# Crucible

**A falsifiable experiment for _why_ transformers fail to length-generalize.**

Crucible is a self-contained research harness that pits three mechanistic hypotheses for the *recurrent-state bottleneck* against each other on a task with a hard complexity-theoretic floor: **iterated permutation composition over the symmetric group Sₙ**.

- Full theory & protocol: [`RFC-001-recurrent-state-bottleneck.md`](RFC-001-recurrent-state-bottleneck.md)
- Preliminary findings: [`RESULTS.md`](RESULTS.md)

## The question

A fixed-depth transformer forward pass lives in **TC⁰** — constant-depth, polynomial-size threshold circuits (Merrill & Sabharwal 2023). Composing `d` permutations in **S₅** is **NC¹-complete** (Barrington 1989). So no fixed-depth model can compute it for unbounded `d` unless `TC⁰ = NC¹` (believed false). Empirically, models instead learn a *shortcut* that holds up to the training depth `k` and collapses past it (Liu et al. 2023, *Transformers learn shortcuts to automata*).

**Why does it collapse, and what relieves it?**

## Three hypotheses

- **H1 — Discrete-token recurrence bottleneck.** The only inference-time state handoff is the sampled token, so `I(stateₜ ; stateₜ₊₁) ≤ log|V| ≈ 17 bits`, versus the `~d·b` bits carried by the residual stream. The lossy `ℝᵈ → token → ℝᵈ` projection throttles reasoning whose intermediate state has no compact lexical encoding.
- **H2 — Fixed-depth / no-halting limit.** A forward pass applies `O(L)` serial steps regardless of problem depth; there is no adaptive computation to spend more steps on harder instances.
- **H3 — No inference-time consolidation.** (Steel-manned in the RFC; lowest prior.)

## The 2×2 design

One transformer, two independent binary interventions:

|                                            | `depth = fixed`     | `depth = adaptive` (PonderNet) |
| ------------------------------------------ | ------------------- | ------------------------------ |
| **`channel = discrete`** (token handoff)   | **A00** — baseline  | **A10** — relieves H2          |
| **`channel = latent`** (continuous ℝᵈ handoff) | **A01** — relieves H1 | **A11** — relieves both      |

Train on depths `1..k`, evaluate at `k`, `2k`, `3k`. Discrete eval is **free-running greedy generation** (the model must push state through the token channel); latent eval reads the answer from the **final latent position** and never sees the chain-of-thought. A `zero_latent` ablation must collapse the latent arm to chance — proof the continuous handoff is causally driving the answer, not inert.

**Decision rule** (`metrics.attribute_hypothesis`): latent main effect ≫ adaptive ⇒ **H1**; reversed ⇒ **H2**; interaction dominates ⇒ common cause; neither beats the scale control ⇒ escalate to H3 / the objective-pressure rival (RFC §5).

## Files

| File                                    | Role                                                                                          | RFC §     |
| --------------------------------------- | --------------------------------------------------------------------------------------------- | --------- |
| `RFC-001-recurrent-state-bottleneck.md` | Full theory, formal bedrock (TC⁰/NC¹), and end-to-end protocol                                | all       |
| `data_generator.py`                     | Sₙ composition data with **independent** depth (`d_task`) and entropy (`H`) control; the single-token, `log₂(n!)`-bit handoff | §4.3      |
| `model.py`                              | `CrucibleTransformer` — one decoder (RoPE, RMSNorm, SwiGLU) instantiating both channels × both depth modes; PonderNet halting | §4.1–4.2  |
| `train.py`                              | Trains one arm; honest per-depth eval (discrete = free-running generation, latent = read final position) | §3, §4.4  |
| `metrics.py`                            | Dependent variables (`Δ_ood`, `d_50`, interference rate, success inequality) + hypothesis attribution — pure functions, no torch dep | §3, §4.5  |
| `log_*.txt`                             | Raw training/eval logs from the pilot runs (the results)                                       | —         |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # torch + numpy

# the crucial 2x2 (n=5 -> S_5, NC1-complete)
for ch in discrete latent; do
  for dp in fixed adaptive; do
    python train.py --channel $ch --depth $dp --n 5 --H_level 1.0 --seed 0
  done
done
```

Key flags: `--n` (5 = S₅ / NC¹-complete; 4 = solvable-group control), `--k_train` (train depths `1..k`, eval at `k,2k,3k`), `--H_level` (per-step entropy knob, independent of depth), `--d_model`, `--n_layers`, `--max_steps`, `--aux_alpha`, `--lam_p`.

Smoke-test the wiring without a full training run:

```bash
python model.py            # forward-pass shapes for all four arms
python data_generator.py   # vocab / handoff-bits / example shapes
python metrics.py          # self-test on synthetic accuracy curves
```

## Status

The pilot results in [`RESULTS.md`](RESULTS.md) cover the **`depth=fixed`** arms on `n=4`. They reproduce the shortcut-collapse and show a real-but-partial out-of-horizon extension from the continuous handoff (directional support for H1). The **adaptive-depth (H2)** arms and the full `n=5` protocol are the open next step — `model.py` already implements them.

> Crucible is a research harness, not a finished paper. Findings are preliminary and stated honestly as such.
