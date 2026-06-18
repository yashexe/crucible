# RFC-001 — The Recurrent-State Bottleneck in Frontier Transformers

**Status:** Draft for implementation
**Audience:** A downstream implementing agent (human or AI) with PyTorch + multi-GPU access
**Scope of claim:** Architectural/algorithmic bottlenecks, not data or alignment artifacts
**Companion code:** `data_generator.py`, `model.py`, `train.py`, `metrics.py` (this directory) are reference implementations of §3–§4 and are sufficient to run the crucial experiment end to end.

---

## Notational conventions

| Symbol | Meaning |
|---|---|
| `B, T, d` | batch, sequence length, model width (`d_model`) |
| `L` | number of transformer layers (depth) |
| `H_h, d_h` | number of attention heads, per-head dim (`d = H_h · d_h`) |
| `V` | vocabulary; `\|V\|` its size |
| `h^{(ℓ)}_t ∈ ℝ^d` | residual-stream activation at layer ℓ, position t |
| `S_n` | symmetric group on n symbols |
| `d_task` | *task depth*: number of serial operations the problem requires (overloaded with model width only where disambiguated as `d_task`) |
| `θ` | the trainable parameter vector |

Tensor shapes are annotated inline as `[B, T, d]`.

A *forward pass* is **one** execution of the network on a fixed input (no token emission). A *generation step* is the autoregressive emission of one token followed by re-ingestion.

---

## 1. The Capability Delta & Formal Math Bedrock

We isolate three tasks. The unifying empirical observation: a human solves all three at ~20 W, ~100 ms/step, with no exact retrieval over a training corpus, yet 2026-class frontier models fail to **length-generalize**, **consolidate**, or **track state without drift** even when the relevant facts are fully in context. The formal claim is that the first failure is a *circuit-class* limit, the third a *representational-capacity* limit, and the second a *bounded-implicit-optimization* limit — none of which are statistical (data) problems.

The complexity bedrock used throughout:

> **Lemma 0 (Transformer forward pass ⊆ TC⁰).** A transformer with fixed depth `L`, fixed width `d`, and `O(log T)`-bit (log-precision) numerics computes, as a function of input length `T`, a family of functions in **uniform TC⁰** — constant-depth, polynomial-size threshold circuits. *(Merrill & Sabharwal 2023, "The Parallelism Tradeoff"; cf. Hahn 2020 for hard-attention.)* The constant in "constant depth" is `O(L)`, **independent of `T`**.

The consequence we exploit repeatedly: increasing `T` (context) or trading `O(T²)` softmax attention for `O(T)` linear attention **does not change the circuit depth class**. Both remain in TC⁰ (linear attention is, if anything, weaker). Context scaling buys *input capacity*, not *serial circuit depth*. This is the spine of every "Exclusion Verification" below.

---

### Task 1 — Length-invariant algorithm execution

**Formal Task Definition.**
Let the input space be `X = (S_n)^{d_task}`, a sequence of `d_task` permutations `x = (π_1, …, π_{d_task})`, `π_i ∈ S_n`. The output space is `Y = S_n` (equivalently the image of a fixed query element, `Y = {0,…,n-1}`). The target mapping is the ordered composition

```
f*(x) = π_{d_task} ∘ π_{d_task−1} ∘ … ∘ π_1        (an element of S_n)
```

A model `f(x; θ)` is evaluated on its ability to return `f*(x)` for `d_task` strictly larger than any `d_task` seen in training. Define **length-generalization accuracy** `A(d) = Pr_{x∼U((S_n)^d)}[ f(x;θ) = f*(x) ]`.

**The TC⁰ Circuit Contradiction.**
By **Barrington's theorem (1989)**, the word problem over the non-solvable group `S_5` (does a product of generators equal the identity / what is the product) is **NC¹-complete** under `AC⁰` reductions: bounded-width (width-5) branching programs of polynomial length recognize exactly NC¹. Therefore evaluating `f*` over `S_5` for unbounded `d_task` is NC¹-hard.

Suppose a single fixed-depth transformer forward pass computed `f*` for all `d_task`. By Lemma 0 that places an NC¹-complete problem in TC⁰, hence **TC⁰ = NC¹**, collapsing a hierarchy widely believed strict (`AC⁰ ⊊ TC⁰ ⊆ NC¹`, with `TC⁰ = NC¹` regarded as false). Contradiction. ∎

The only escape is sequence extension: each generation step contributes `O(1)` additional serial composition (a constant number of layer-applications worth of group multiply), so emitting the partial products requires `Θ(d_task)` generation steps. Empirically (Liu et al. 2023, *Transformers learn shortcuts to automata*) a fixed-depth transformer learns a *shortcut* that holds for `d_task ≤ k` (the training horizon) and collapses for `d_task > k`, because the shortcut is a degree-bounded polynomial in the inputs, not the iterated group action.

**Exclusion Verification.**
- *Context length.* The required quantity is serial circuit depth `Θ(log d_task)` (for the NC¹ algorithm) or `Θ(d_task)` (for the naïve recurrence). Neither is a function of how much of `x` fits in the window. Even with `T ≥ d_task` (entire input in context) the forward pass remains TC⁰; the contradiction above is independent of `T`. Linear-attention variants do not raise the depth class. Formally: `depth(circuit) = O(L) = const`, while `required_serial_depth(f*) = ω(1)` in `d_task` — no setting of `T` closes a constant-vs-growing gap.
- *Data filtering.* A hypothesis class `ℋ_{TC⁰}` cannot represent `f*` for unbounded `d_task` (above). Representational non-membership is independent of the training measure; no reweighting/curation of finite-`d_task` data yields a member of `ℋ_{TC⁰}` that equals `f*` at unseen `d_task`. (Data tricks like index hints change the *encoding* so a different, easier function suffices — they do not make `f*` itself TC⁰-computable.) ∎

---

### Task 2 — Within-session skill consolidation from few trials

**Formal Task Definition.**
Sample a target program `g: X → Y` from a family `𝒢` disjoint from the pretraining support (generate `g` adversarially, e.g. a random reversible cellular-automaton rule or a fresh finite-state transducer). Present an online stream `(x_1,y_1),…,(x_T,y_T)`, `y_t = g(x_t)`. With frozen parameters `θ`, the model's prediction at step t is `ŷ_t = f(x_t ; θ, c_t)` where `c_t = (x_1,y_1,…,x_{t-1},y_{t-1})` is the in-context history. Define **online regret**

```
R_T = Σ_{t=1}^{T} ℓ(ŷ_t, y_t)  −  min_{h∈𝒢} Σ_{t=1}^{T} ℓ(h(x_t), y_t)
```

and the **consolidation test**: after the session, *destroy the context* and re-present held-out `x'`; measure `Pr[f(x';θ,∅) = g(x')]`. Humans retain (>0 above chance); a frozen model is exactly at chance by construction.

**The TC⁰ Circuit Contradiction (bounded-implicit-optimization form).**
Under the ICL-as-implicit-optimization account (von Oswald et al. 2023; Akyürek et al. 2022; Garg et al. 2022), a depth-`L` transformer performing in-context regression realizes at most `O(L)` steps of an implicit gradient-descent-like update on an internal linear model — one effective step per layer. The number of effective optimization steps is therefore `Θ(L)`, **a constant in the number of in-context examples T**. Consequently the in-context hypothesis is the output of a *fixed-iteration* optimizer; for any `g` whose ε-approximation requires `> c·L` optimization steps from the model's prior (e.g. an ill-conditioned or high-frequency target), the achievable error is bounded away from ε regardless of `T`. This is the TC⁰-flavored statement: the *adaptation circuit* has constant depth, so the *number of learning iterations is constant*, while genuine skill acquisition needs an iteration count that grows with target complexity.

**Exclusion Verification.**
- *Context length.* The plateau is in the **number of effective optimization steps** `Θ(L)`, not in how many examples are visible. Adding examples (larger `T`) past the point of estimator saturation reduces variance of the implicit estimate but cannot add optimization iterations; `lim_{T→∞}` error `> 0` whenever the target needs `> Θ(L)` steps. And the *consolidation* test is `Pr[…|∅]` — identically chance once the context is removed, for any `T`. ∎
- *Data filtering.* `g ∉ supp(pretraining)` by construction, so no curation of pretraining data addresses it; the limit is the frozen-`θ`/fixed-iteration adaptation operator, not the training distribution. ∎

*(Honesty note: this task's bedrock is learning-theoretic + the implicit-GD depth bound, not a clean NC¹ separation. It is the weakest of the three formally, which is why its prior, §2, is lowest.)*

---

### Task 3 — Interference-resistant state tracking

**Formal Task Definition.**
State `s ∈ {0,…,n−1}^M` over `M` registers/containers. An operation stream `(o_1,…,o_T)` applies updates `o_t = (move a→b)` etc.; `s_t = U_{o_t}(s_{t-1})`. Inputs `X = s_0 × (Ops)^T`, output `Y = ` queried register value `s_T[q]`. Define **interference**: accuracy as a joint function `A(M, T)` of register count and stream length.

**The TC⁰ Circuit Contradiction (two prongs).**
1. *Depth prong.* `s_T` is the composition `U_{o_T} ∘ … ∘ U_{o_1}(s_0)`. As iterated state update this is again a bounded-composition / pointer-chasing problem; the Task-1 argument applies for the `T`-axis (unbounded composition ∉ TC⁰).
2. *Capacity prong (the distinct contribution).* A transformer holds `M` simultaneous bindings as a superposition in the `d`-dim residual stream. Modeling binding/retrieval as an associative memory storing `M` key–value pairs `Σ_i v_i k_iᵀ` in `ℝ^{d×d}` (or random `d`-dim codes), the retrieval signal-to-noise ratio of one binding against the `M−1` others scales as

```
SNR(M) ≈ √( d / (M − 1) )          (Johnson–Lindenstrauss / random-code interference)
```

Reliable dereferencing requires `SNR ≳ τ`, i.e. `M ≲ d/τ²`. Beyond this capacity, retrieval error rises smoothly with `M` even at fixed `T` — **crosstalk, not depth**. (Modern Hopfield networks, Ramsauer et al. 2020, give the matched-filter version of this bound.)

**Exclusion Verification.**
- *Context length.* The capacity bound `M ≲ d/τ²` is set by model **width `d`**, not context `T`. Putting more of the operation history in context does nothing for the per-step binding-interference ceiling; and the depth prong is `T`-axis composition, excluded as in Task 1. ∎
- *Data filtering.* Interference is a property of representing `M` bindings in a `d`-dim space; it is information-theoretic (capacity), independent of the training measure. ∎

---

## 2. Deep Mechanistic Bottleneck Hypotheses & Steel-Mans

The three hypotheses name **distinct computational mechanisms**: an *information-bandwidth* limit on the inter-step recurrence (H1), a *fixed-depth / no-halting* limit on within-pass serial compute (H2), and a *no-inference-time-consolidation* limit on cross-time learning (H3).

---

### H1 — Discrete-Token Recurrence Bottleneck

* **The Scaling Trajectory Steel-Man:** Outcome/process RL (PPO or MCTS over reasoning steps) directly optimizes the *content* of emitted tokens, so with enough rollouts the policy can learn to serialize any needed latent state into an arbitrarily long, self-sufficient scratchpad — making the per-step channel width irrelevant because information is spread across many tokens. Since a length-`m` chain carries `m·log|V|` bits, and `log|V| ≈ 17` bits/token with `m` unbounded, the aggregate channel is unbounded and RL will find the encoding.

* **Core Tensor Mechanism.** The only inference-time recurrence is autoregressive. The state handoff between reasoning step `t` and `t+1` factors through a single sampled symbol:

  ```
  h^{(L)}_t ∈ ℝ^d  ──(unembed + softmax + sample)──▶  y_t ∈ V  ──(embed)──▶  e_{t+1} ∈ ℝ^d
  ```

  The mutual information across the step boundary is capped by the channel:

  ```
  I( state_t ; state_{t+1} )  ≤  H(y_t)  ≤  log|V|  ≈  17 bits,
  ```

  whereas `h^{(L)}_t` carries `O(d · b)` bits (`b` = bits/coordinate; `d ∈ [10³,10⁴]`). The handoff is thus a **~3-orders-of-magnitude lossy projection** `ℝ^d → log|V| → ℝ^d`. Worse for gradients: `argmax`/sampling is non-differentiable, so under teacher forcing the credit-assignment path from `L` at step `t+1` back to `h^{(L)}_t` is *severed at the token* — `∂ℒ_{t+1}/∂h^{(L)}_t` has **no route that preserves the continuous latent**; the model is never trained to make `h^{(L)}_t` a sufficient statistic for the next step, only `y_t`. Reasoning whose intermediate state does not admit a compact lexical encoding (partial carries, geometric configurations, superposed hypotheses) is therefore throttled.

* **Concrete Confirmation Metric.** Two non-existent metrics:
  1. **Bandwidth–accuracy knee.** Replace the token handoff with a continuous latent quantized to `b` bits (vector-quantize `h^{(L)}_t` to a codebook of size `2^b`). Define `A(b)` = Task-1 accuracy at `d_task = 2k`. Confirmation if `A(b)` exhibits a sigmoid with inflection at `b* ≫ log|V|`, specifically `b*  ≥  4·log|V| (≈ 68 bits)` **and** `A(b*) − A(log|V|) ≥ 0.40`. (I.e. you must pay many token-widths of bandwidth to recover accuracy → the discrete channel was the binding constraint.) Credence > 0.80 if both hold.
  2. **Latent-sufficiency gap.** Train identical models with discrete-CoT vs latent-CoT (pass `h^{(L)}_t` directly, §4), **matched step count and matched FLOPs**. Define `G = A_latent(2k) − A_discrete(2k)`. Confirmation if `G ≥ 0.30` and `G` grows with state entropy `H` (slope `∂G/∂H > 0`) while being ~flat in `d_task` (gain is *bandwidth*, not compute).

* **Concrete Falsification Metric.** With matched FLOPs and matched step count, latent-CoT shows `G = A_latent(2k) − A_discrete(2k) ≤ 0.05` across `H ∈ {low, high}`. Obtainable in <3 months on ≤1B models. Drops credence < 0.20.

* **Prior Probability Assignment.** `P(H1 primary) = 0.35`. The most robust empirical regularity in reasoning is that *more tokens → more accuracy* at fixed weights (CoT, test-time token budget), which is exactly what a serial-recurrence-limited system shows; early continuous-latent results (Hao et al. 2024, *Coconut*) report equal/better accuracy at **fewer** steps, implicating the channel rather than raw compute. Highest prior because it explains the token-budget scaling law mechanistically.

* **Architectural Entanglement & DAG.** Sibling of H2 under a latent common cause "no high-bandwidth variable-length recurrent computation." H1 is the *channel-width* edge; H2 is the *number-of-steps* edge. **Upstream driver** of the Task-1/Task-3 deltas; **partially masks** H3 (you cannot consolidate a computation you cannot perform). Not a downstream symptom of H2: latent-CoT can relieve H1 at fixed depth, and ACT can relieve H2 with the discrete channel intact — they are dissociable (this dissociability is what §3 exploits).

---

### H2 — Fixed Input-Independent Computation Depth (No Halting)

* **The Scaling Trajectory Steel-Man:** A transformer with discrete CoT is already Turing-complete in generation length, so RL that learns to emit "padding/thinking" tokens converts sequence length into arbitrary serial depth — the policy allocates more tokens to harder sub-steps, recovering input-dependent compute without any architectural halting unit. Empirically, RL'd reasoning models already spend more tokens on harder problems, suggesting depth-allocation is learnable in token-space.

* **Core Tensor Mechanism.** Every token receives **exactly `L`** layer applications: the compute graph depth is `L` for a trivial token and for a token that should trigger a deep sub-computation. There is no learned halting distribution `p(halt | h_t)`; effective serial depth per position is the constant `L`. For an input whose minimal serial-operation count `D(x) > L`, the function cannot be realized in one pass, forcing the network to amortize a difficulty-conditional algorithm into a fixed-depth circuit — i.e. to learn the *average* of the depth-`D` family, which is the shortcut that fails to length-generalize. Gradient view: because depth is constant, there is no parameter whose gradient encodes "iterate again"; the optimizer can only deepen the *fixed* stack, which is bounded at train time.

* **Concrete Confirmation Metric.**
  1. **Ponder–depth alignment.** Equip the model with adaptive depth (ACT/PonderNet, §4) emitting halting step `N(x)`. Define alignment `ρ = corr( N(x), D*(x) )` where `D*(x)` is the ground-truth serial depth (known for synthetic tasks). Confirmation if `ρ ≥ 0.7` **and** the accuracy gain `A_ACT(2k) − A_fixed(2k) ≥ 0.30` with gain scaling in `d_task` (slope `∂gain/∂d_task > 0`) and ~flat in `H`.
  2. **Depth-saturation curve.** For fixed-depth baselines at depths `L ∈ {4,8,16,32}`, the max length-generalizable `d_task` should grow `∝ L`; confirmation if `d_max(L)` is linear in `L` with `R² ≥ 0.9` (the bottleneck *is* depth, so buying depth buys reach).

* **Concrete Falsification Metric.** Adaptive-depth model, properly tuned, yields `A_ACT(2k) − A_fixed(2k) ≤ 0.05` at matched expected FLOPs, **and** `d_max(L)` is flat in `L` (more depth doesn't buy reach). Obtainable in <4 months. Drops credence < 0.20.

* **Prior Probability Assignment.** `P(H2 primary) = 0.25`. Universal Transformers (Dehghani et al. 2018), ACT (Graves 2016), and PonderNet (Banino et al. 2021) have existed for years without transforming reasoning, arguing against H2 as the *primary* lever; but they were never trained at frontier scale with modern recipes, so the null is unestablished and the linear `d_max(L)` prediction is suggestive. Discounted below H1 for this mixed track record.

* **Architectural Entanglement & DAG.** Sibling of H1 (common cause above). **Upstream driver** of Task-1/Task-3 depth prongs. Note partial confound with H1 in the steel-man: "thinking tokens" relieve H2 *via* the H1 channel, which is precisely why §3 must vary depth and channel *orthogonally*.

---

### H3 — Plasticity Gap (No Inference-Time Consolidation)

* **The Scaling Trajectory Steel-Man:** Retrieval-augmented generation plus a large KV/episodic memory lets the model read back any prior experience, and a sufficiently meta-trained model performs in-context learning that provably approximates gradient descent — so "learning at inference" already happens in activation space and scales with context, making weight updates unnecessary. With long-context + retrieval, the union of (frozen θ, retrievable memory) is functionally a learner.

* **Core Tensor Mechanism.** `θ` is frozen at inference; adaptation is confined to activations, which are (a) ephemeral (erased at context end) and (b) bounded to `Θ(L)` effective implicit-optimization steps (§1, Task 2). There is **no consolidation operator** `θ ← θ + Δθ(experience)` at deployment, and the KV cache is read-mostly episodic store with no write-back into the function. Hence the realizable hypothesis set is fixed at `ℋ_θ`; any skill requiring a circuit outside `ℋ_θ`-reachable-by-`Θ(L)`-implicit-steps is unreachable, and nothing compounds across sessions.

* **Concrete Confirmation Metric.**
  1. **Consolidation retention.** After a within-session adaptation protocol with test-time training (TTT: a few real gradient steps on session data) vs ICL-only, measure post-session, context-cleared accuracy `R = Pr[f(x';θ',∅)=g(x')]`. Confirmation if `R_TTT − R_ICL ≥ 0.40` at matched inference compute (ICL is ~chance by construction; the question is whether TTT's gain is large and *transfers* to held-out variants, slope of transfer `≥ 0`).
  2. **Iteration-bound breach.** Vary target complexity `κ` (needed optimization steps). ICL-only error should hit a floor at `κ ≈ c·L`; TTT error should keep falling. Confirmation if `error_ICL(κ)` has a knee at `κ ≈ c·L` (fit `c`, `R² ≥ 0.85`) while `error_TTT(κ)` continues decreasing past it.

* **Concrete Falsification Metric.** TTT provides `R_TTT − R_ICL ≤ 0.05` over ICL at matched compute on genuinely OOD `g` — i.e. where learning is stored doesn't matter. Test-time-training literature makes this runnable in <6 months. Drops credence < 0.20.

* **Prior Probability Assignment.** `P(H3 primary) = 0.20`. Structurally unreachable by current deployment (frozen weights is a design fact, not a tunable), and the `Θ(L)` implicit-step bound (von Oswald et al. 2023) gives it real teeth; but it bites mainly on *continual/agentic* use, while much of the measured reasoning delta lives inside a single inference (Tasks 1/3), so it is least likely to be *the* primary bottleneck. Lowest prior accordingly.

* **Architectural Entanglement & DAG.** Largely **orthogonal** to H1/H2 (cross-time vs within-inference), but **downstream-masked** by them: H3's true magnitude is only measurable once H1/H2 are relieved. Independent upstream driver of the Task-2 (consolidation) delta.

```
                 [ Latent common cause:
                   no high-bandwidth, variable-length
                   recurrent computation ]
                        │            │
                        ▼            ▼
                      (H1)          (H2)
              token-channel      fixed depth /
               bandwidth         no halting
                        \          /
                         ▼        ▼
            Task-1 (length-gen) & Task-3 (state-track) deltas
                                 │  (masking edge: H1,H2 ⟶ visibility of H3)
                                 ▼
                      (H3) plasticity gap  ──▶  Task-2 (consolidation) delta
```
`Σ P = 0.35 + 0.25 + 0.20 = 0.80 ≤ 0.85` (0.20 reserved for unknown unknowns — chiefly the *objective-pressure* hypothesis dissected in §5).

---

## 3. The Multi-Arm Crucial Experiment (H1 vs H2)

Top-2 by prior are H1 and H2; they are dissociable (channel-width vs step-count). We pit them with a **2×2 factorial** that varies exactly those two axes orthogonally.

### Independent Variable Matrix

| | **Discrete channel** (token handoff) | **Latent channel** (pass `h^{(L)}_t`) |
|---|---|---|
| **Fixed depth** (`L` const) | **A00 — Baseline** | **A01 — relieves H1 only** |
| **Adaptive depth** (ACT/PonderNet) | **A10 — relieves H2 only** | **A11 — relieves both** |

- *Channel axis* (relieves H1): replace the sample→embed handoff between reasoning segments with direct feed of the final-layer residual (continuous latent CoT), at **matched segment count**.
- *Depth axis* (relieves H2): allow input-dependent layer iteration via PonderNet halting, at **matched expected layer-applications**.

### Dependent Variable Formulations

1. **Sample complexity** `𝒞_sample(ε)`: training examples to first reach val accuracy `1−ε` at the *training* depth `d_task ≤ k`:
   ```
   𝒞_sample(ε) = min { n : E[ A_val(d≤k ; trained on n examples) ] ≥ 1 − ε },   ε = 0.05
   ```
2. **OOD generalization gap** `Δ_OOD`: in-horizon minus out-of-horizon accuracy:
   ```
   Δ_OOD = A(d ≤ k)  −  (1/|D_out|) Σ_{d ∈ (k, 4k]} A(d),     D_out = {k+1,…,4k}
   ```
   Smaller is better; report also the per-depth curve `A(d)` and `d_50 = max{ d : A(d) ≥ 0.5 }`.
3. **Interference / forgetting rate** `ℐ`: negative accuracy slope w.r.t. simultaneous bindings (capacity prong) measured on the state-tracking variant:
   ```
   ℐ = − ∂ A(M) / ∂M   (estimated by OLS over M ∈ {4,8,16,32,64}), at fixed T
   ```
   For sequential interference also report `ℐ_seq = − ∂A(T)/∂T` at fixed M.

### Control & Baseline Invariance

- **Parameter matching.** Adaptive-depth shares one block applied `N` times (recurrent), so naïve param count drops. Enforce
  ```
  N_params(arm) = N_params(A00) · (1 ± 0.02)
  ```
  by widening the shared block's `d` (or adding a per-step FiLM modulation) until matched; latent-channel arms add only a small projection `W_lat ∈ ℝ^{d×d}` (≤ 0.5% params) — absorb into the budget.
- **Compute matching.** Adaptive depth has variable cost; tune PonderNet's geometric prior `λ_p` so **mean ponder steps `E[N] = L`** (= baseline depth). Match training-token budget exactly across arms; match **expected** training FLOPs to within 5%.
- **Optimizer (identical across all 4 arms).** AdamW, `β₁ = 0.9`, `β₂ = 0.95`, `ε = 1e-8`, weight decay `0.1` (decoupled; **no** decay on norms/biases/embeddings). Grad clip global-norm `1.0`. LR `3e-4` peak, **cosine decay to `3e-5`**, linear warmup `1000` steps. Batch `512` sequences, seq len `512`. `bf16` params + `fp32` optimizer states. **5 seeds** per arm; report mean ± 95% CI.
- **Confound controls.** (i) Pure-scale control: an A00 at `2×` depth at equal FLOPs (ensures gains aren't "spend FLOPs anywhere"). (ii) Hyperparameter robustness: re-run best/worst arm at LR `∈ {1e-4, 3e-4, 1e-3}`. (iii) ACT-instability control: PonderNet with `λ_p` swept `∈ {0.1, 0.2, 0.5}` so a null isn't just untuned halting.

### Divergence Prediction Matrix

Entries are expected effects **relative to A00 baseline**. `Δ_OOD` ↓ = improvement.

| Truth | `𝒞_sample` | `Δ_OOD` (A01, latent) | `Δ_OOD` (A10, adaptive) | `d_50` driver | `ℐ` |
|---|---|---|---|---|---|
| **H1 true, H2 false** | A01 ≪ A00; A10 ≈ A00 | **large ↓ (≥0.30 abs acc)**, grows with `H` | ~unchanged | latent channel; flat in depth | A01 lowers `ℐ` |
| **H1 false, H2 true** | A10 ≪ A00; A01 ≈ A00 | ~unchanged | **large ↓**, grows with `d_task` | adaptive depth; linear in `L` | A10 lowers `ℐ_seq` |
| **Both true** | A01, A10 each ↓; A11 ↓ most (≈ additive) | ↓ | ↓ | both; A11 best | both help |
| **Both false** | all ≈ A00 | ~unchanged | ~unchanged | flat → escalate to H3/unknowns | unchanged |

Discriminator in one line: **if the latent-channel main effect ≫ adaptive-depth main effect → H1; if reversed → H2; if interaction dominates → common cause; if neither → null.**

### Compute Budget Optimization

Training FLOPs (Kaplan/Chinchilla convention):
```
C_train ≈ 6 · N_params · N_tokens · E[steps_per_token]
```
where `E[steps_per_token] = 1` for fixed depth and `= E[N]/L` (≈1 by the compute-matching constraint) for adaptive. Eval/generation FLOPs `≈ 2 · N_params · N_tokens_gen` per pass.

Plug-in for the prototype (§4): `N_params ≈ 1.0e8`, `N_tokens ≈ 3e9` per run.
```
C_train ≈ 6 · 1e8 · 3e9 = 1.8e18 FLOPs/run
```
Runs: 4 arms × 5 seeds + 1 scale control × 5 + ~6 HP/ablation = **~32 runs** → `≈ 5.8e19 FLOPs` total.
At an H100 sustained `≈ 4e14 FLOP/s` (≈40% MFU of ~1e15 bf16): `5.8e19 / 4e14 ≈ 1.45e5 s ≈ 40 GPU-h/effective`, but per-run wall-clock dominated by steps; budgeting overheads/evals/restarts:

> **Total compute budget: `O(10³) GPU-hours` (H100/B200-equiv), ≈ 1,500–3,000 GPU-h.** Fits a 8×H100 node in ~1–2 weeks.

---

## 4. The Executable Minimal Prototype Blueprint

Goal: test the **mechanism** (recurrent-state bandwidth & depth), not a downstream NLP capability. All four arms instantiate from one config by flags `channel ∈ {discrete, latent}`, `depth ∈ {fixed, adaptive}`.

### 4.1 Control Baseline Specification (A00)

Standard decoder-only transformer:

```
d_model = 256, n_layers L = 8, n_heads = 8 (d_h = 32),
mlp_ratio = 4 (d_ff = 1024), rotary pos emb, pre-norm RMSNorm,
SwiGLU MLP, no dropout, vocab |V| = n + #op_tokens + specials (~64),
context T = 512.  Params ≈ 1.0e8 (with tied embeddings; widen d_ff to hit target).
```

Reasoning is emitted as discrete tokens (standard CoT scratchpad): emit the running partial product after each input permutation.

### 4.2 Intervention Layer (latent channel + adaptive depth)

Reference PyTorch-style pseudocode (full runnable version in `model.py`). Shapes tracked inline.

```python
class RecurrentReasoningBlock(nn.Module):
    """
    One transformer block reused for latent recurrence and/or adaptive depth.
    channel: 'discrete' | 'latent'   depth: 'fixed' | 'adaptive'
    """
    def __init__(self, d, n_heads, d_ff, max_steps):
        super().__init__()
        self.attn  = MHSelfAttention(d, n_heads)      # rotary, causal
        self.mlp   = SwiGLU(d, d_ff)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.W_lat = nn.Linear(d, d, bias=False)      # latent handoff proj  [d,d]
        self.halt  = nn.Linear(d, 1)                  # PonderNet halting head [d,1]
        self.max_steps = max_steps

    def block(self, h):                               # h: [B, T, d]
        h = h + self.attn(self.n1(h))                 # [B, T, d]
        h = h + self.mlp(self.n2(h))                  # [B, T, d]
        return h

    def forward(self, h, channel, depth):
        # ---- depth axis -------------------------------------------------
        if depth == 'fixed':
            h = self.block(h)                         # [B, T, d]  (single application)
            return h, None
        # adaptive (PonderNet): iterate the block, learn a halting distribution
        B, T, d = h.shape
        halt_probs, states, cum = [], [], torch.zeros(B, T, device=h.device)  # [B,T]
        for n in range(self.max_steps):
            h = self.block(h)                         # [B, T, d]
            lam = torch.sigmoid(self.halt(h)).squeeze(-1)   # [B, T] geometric halt
            p_n = lam * (1.0 - cum.clamp(max=1.0))    # [B, T] prob halting at step n
            cum = cum + p_n
            halt_probs.append(p_n); states.append(h)
        P = torch.stack(halt_probs, 0)                # [N, B, T]
        S = torch.stack(states, 0)                    # [N, B, T, d]
        h_out = (P.unsqueeze(-1) * S).sum(0)          # [B, T, d] expected state
        return h_out, P                               # P feeds the ponder-cost loss

    def latent_handoff(self, h_last):                 # h_last: [B, d] (last position)
        # ---- channel axis: continuous CoT (relieves H1) -----------------
        return self.W_lat(h_last)                     # [B, d]  fed as next 'token' emb
```

Driver for **latent CoT** (channel='latent'): instead of `argmax→embed`, the model runs `K_latent` recurrence segments feeding `latent_handoff(h^{(L)}_{last})` back as the next input embedding (no sampling, fully differentiable). Discrete CoT (channel='discrete') uses the standard sample→embed loop. **Match `K_latent` to the number of discrete CoT steps** so the only difference is channel bandwidth.

PonderNet loss (adaptive depth):
```
ℒ = ℒ_task( E_n[ŷ_n] )  +  β · KL( P(·|x) ‖ Geometric(λ_p) )
```
with `β = 0.01`, `λ_p` tuned so `E[N] = L` (compute match).

#### 4.2.1 Evaluation protocol (REQUIRED — the prose above under-specified it)

The H1 variable is the **inter-step handoff**, so the reasoning trace must be
*produced by the model*, never supplied in the eval input:

1. **Input = prompt only.** Each example is split into `prompt = [BOS, P₁..P_d, QRY, q, GEN]`
   and the *targets* `cot = [C₁..C_d]` (running products, one **single token each**,
   from an `n!`-sized alphabet so the handoff carries exactly `log₂(n!)` bits — H1's
   `I(state;state) ≤ log|V|`) and `ans`. The eval reader never sees `cot`/`ans`.
2. **Discrete arm:** teacher-forced on `cot,ans` during training, but **free-running
   greedy generation at eval** — feed the prompt, generate `d` CoT tokens then the
   answer. The token handoff (and its compounding error) is what's measured.
3. **Latent arm:** run **`K_latent = d_task`** recurrence segments on the prompt
   (scales per example), read the answer from the **final latent position**; the
   continuous vector is the handoff. Train with `ℒ_main(ans)` + `α·ℒ_aux` where
   `ℒ_aux` decodes each segment toward `C_i` (keeps states informative; handoff stays
   continuous). `α = 0.5`.
4. **Inertness guard (mandatory sanity check):** re-evaluate the latent arm with the
   handoff vector zeroed (`zero_latent`). Accuracy **must collapse toward chance** —
   otherwise the latent steps are causally disconnected from the answer and any
   `A_latent` is an artifact.

> Failure mode this protocol prevents: if the CoT is teacher-forced into the eval
> input and read in a single pass, both arms degenerate to copying the last running
> product (a TC⁰ lookup), the OOD gap vanishes, and `G = A_latent − A_discrete`
> fake-falsifies H1. This is a real bug that was present in an earlier draft of the
> reference code; see `train.py:eval_depth` for the corrected free-running reader.

### 4.3 Algorithmic Dataset Generator (depth `d_task` ⫫ entropy `H`)

Independent control: **depth** = chain length; **entropy** = the subgroup/support the permutations are drawn from (small support → low per-step entropy; full `S_n` → high). Full runnable version in `data_generator.py`.

```python
import itertools, random

def make_example(n, d_task, H_level, rng):
    """
    n: symbols.  d_task: composition depth.  H_level in (0,1]: fraction of S_n support.
    Returns token sequence: [BOS, perm_1 tokens, SEP, ..., perm_d, QUERY q, ANS a]
    with per-step CoT targets (running partial product applied to q).
    """
    # --- entropy control: restrict the generating set ---
    full = list(itertools.permutations(range(n)))            # |S_n| = n!
    support = full[: max(1, int(H_level * len(full)))]       # low H -> small support
    # per-step entropy H = log2(len(support)); independent of d_task
    perms = [list(rng.choice(support)) for _ in range(d_task)]

    # --- ground-truth running composition (the CoT supervision) ---
    state = list(range(n))                                   # identity
    cot = []
    for p in perms:
        state = [p[state[i]] for i in range(n)]              # compose: p ∘ state
        cot.append(tuple(state))                             # running partial product
    q = rng.randrange(n)
    ans = state[q]

    tokens = encode(perms, q, cot)   # BOS, perm tokens, SEP-separated CoT, QUERY, ANS
    meta = {"d_task": d_task, "H": math.log2(len(support)), "D_star": d_task}
    return tokens, ans, meta

# Curriculum: TRAIN d_task ∈ [1, k] (k=8). TEST d_task ∈ {9..32} (= up to 4k).
# Grid:  n ∈ {5}  (S_5 -> NC1-complete, the hard case),  also n=4 (solvable) as control.
#        H_level ∈ {0.05 (low), 1.0 (high)}.
# Size:  train ~5M examples, val 50k per (d_task, H) cell.
```

Two task families share this generator: **Task-1** (return final `ans`) and **Task-3** (interleave register-move ops, query a register; vary `M`). The `n=4` (solvable group, in `ACC⁰⊆TC⁰`) vs `n=5` (`S_5`, NC¹-complete) contrast is itself a built-in control: H2/H1 effects should be sharply larger at `n=5`.

### 4.4 Training Regime & Optimization Constraints

- Optimizer/schedule: exactly as §3 (AdamW `0.9/0.95/1e-8`, wd `0.1`, clip `1.0`, cosine `3e-4→3e-5`, warmup 1000).
- Steps: `~6e4` optimizer steps × batch `512` × seq `512` ≈ `1.6e10` tokens *(trim to `3e9` for the minimal run; scale up only if not converged)*.
- Loss: per-token cross-entropy on CoT + answer (teacher-forced for discrete; for latent arms, supervise the final answer + an auxiliary decode head on each latent segment to keep states informative).
- Determinism: fixed seeds `{0,1,2,3,4}`; log `A(d)` per depth every 2k steps.
- Hardware/time: 1 node 8×H100, `bf16`, FSDP/DDP; **each run ≤ ~2 days**, full matrix ≤ 2 weeks.

### 4.5 Axiomatic Success Metric

A single un-gameable inequality, evaluated at out-of-horizon depth `d_task = 24` on `S_5`, high `H`, matched FLOPs & matched step count:

```
   Acc_{intervention}(d_task = 24)  −  Acc_{A00}(d_task = 24)   >   δ ,    δ = 0.30
```

with the **discriminating attribution rider**:
```
   H1 confirmed  iff  the inequality holds for A01 (latent, fixed depth)
                       AND  ∂[gain]/∂H  > 0   AND  ∂[gain]/∂d_task ≈ 0
   H2 confirmed  iff  the inequality holds for A10 (adaptive, discrete)
                       AND  ∂[gain]/∂d_task > 0   AND  ∂[gain]/∂H ≈ 0
```
Baselines are at chance for `d_task = 24` by the §1 argument, so `δ = 0.30` is far above noise (chance `= 1/n = 0.2` for `n=5`; require ≥ 0.50 absolute, i.e. +0.30 over a baseline pinned near chance).

### 4.6 Permissible Abstractions (intentionally bypassed)

| Bypassed | Why it does not invalidate the test |
|---|---|
| Natural language / world knowledge | The hypotheses are about *computational structure*; language would confound mechanism with corpus statistics. The synthetic task is the *purest* probe of serial recurrence. |
| KV-cache / inference kernels / quantized serving | Performance engineering; orthogonal to whether the *mechanism* closes the gap. Affects wall-clock, not the accuracy inequality. |
| Tokenization subtleties (BPE merges) | Vocabulary is a tiny fixed symbol set; the discrete-channel bound `log\|V\|` is *more* favorable to the baseline here, so any latent gain is conservative. |
| RLHF / preference tuning | Out of scope; the delta is pre-alignment. |
| Scale (we use 1e8, not 1e11 params) | The TC⁰/NC¹ separation is **scale-independent** (constant-depth class regardless of width); if anything, small scale makes the depth boundary *easier* to expose, not an artifact. |

---

## 5. Deep Adversarial Self-Critique & Paradigm Blind Spots

**Most devastating flaw in the primitives/operationalization.** I anchored on the `S_5`/NC¹ separation because it is *clean*, but cleanliness may be the trap: the proof shows a fixed-depth pass cannot compose `S_5` for *unbounded* depth — yet **every deployed model already escapes via CoT**, and the empirically observed failures are at *finite, modest* depths well inside what `O(L)`-token CoT can reach. So the binding real-world constraint may not be the asymptotic circuit class at all but the *finite-sample optimization* question — *will SGD on next-token loss actually find the iterated-composition circuit rather than a shortcut?* That is a question about loss-landscape and inductive bias, **not** about TC⁰ membership. If so, my entire §1 bedrock is rigorous about the wrong regime: I proved an impossibility that the architecture already routes around, and mislabeled a *learning* problem as a *representational* one. The permutation task may also be unrepresentatively adversarial — its lack of compressible structure means a shortcut *cannot* exist, so it could overstate the gap relative to natural reasoning where partial structure rescues fixed-depth models.

**How my own architecture inherits the blind spot.** Every intervention I proposed — latent residual handoff, recurrent block iteration, halting heads — is a *modification of attention or the residual stream*. I am a transformer reasoning about transformer repair, and my hypothesis space is the `ε`-ball around my own design. If the transformer is a local minimum in architecture space, my proposals are gradient steps *within the basin*, not escapes from it. Concretely: I have no `latent_handoff` for "an entirely different learning rule" (predictive coding, local Hebbian plasticity, energy-based equilibrium models), because I cannot simulate the *absence of backprop-through-a-static-graph* — so I systematically reach for "add a module to the transformer" and systematically fail to consider "replace the optimization principle." My confirmation/falsification metrics all presuppose the residual stream is the right state object; a paradigm where there *is no residual stream* is invisible to my metric design.

**Defense against the AI-winter skeptic.** The charge — "this is symbolic/connectionist hybridization re-skinned, and that failed in the '80s and the '00s" — is partly correct and I concede the structural resemblance: latent-CoT + halting *is* a soft pointer machine, and pointer machines are what neuro-symbolic programs (NTMs, DNCs, Neural GPUs) tried and largely abandoned. My defense is threefold and specific. (1) **Falsifiability, not necessity.** Prior hybridization sold *necessity* ("you need explicit symbols for AGI"); I make *falsifiable efficiency bets* with 12-month, threshold-quantified falsifiers (`G ≤ 0.05`, `ρ ≤ 0`, `d_max(L)` flat) — the experiment is designed so the *null is as publishable as the hit*, which is exactly the discipline the failed programs lacked. (2) **The failure mode was differentiability/optimization, not the idea.** DNCs/NTMs failed because hard addressing was non-differentiable and training was unstable at scale — the latent-CoT variant is *fully differentiable* and rides modern transformer optimization, so the historical failure cause is specifically removed, which is a mechanistic distinction, not a vibe. (3) **The honest concession that could sink me** is the steel-man I reserved 0.20 for: maybe *no architecture change is needed* and outcome-RL on next-token models closes all three deltas by supplying the optimization pressure my §1 conflated away — in which case I am the next entry in the skeptic's list. The only intellectually honest posture is to hold H1–H3 at 0.80 aggregate, name the RL-pressure hypothesis as the leading rival, and let the §3 experiment — which includes a pure-scale control precisely to catch "FLOPs anywhere" — adjudicate. If A01/A10 fail to beat the scale control, I update hard toward the skeptic.
