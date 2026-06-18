# Results (pilot)

Preliminary runs of the **`depth=fixed`** arms. All use `n=4` (S₄, the *solvable-group control*), so chance `= 1/4 = 0.25` and the single-token handoff carries `log₂(4!) ≈ 4.58` bits. Models train on depths `1..6` and are evaluated **in-horizon** (`d=6`) and **out-of-horizon** (`d = 7..18`). Device: Apple MPS.

> `n=4` is the *easier, solvable* control. The headline NC¹ case is `n=5` (`--n 5`) and is **not** yet in this result set — see *Open / next*.

## Length generalization vs. handoff channel

Accuracy at the final logged step, by evaluation depth (trained on `d ≤ 6`):

| Arm                 | L (layers) | params | d=6 (in) |  d=7   |  d=8                |  d ≥ 9    |
| ------------------- | :--------: | :----: | :------: | :----: | :-----------------: | :-------: |
| `discrete / fixed`  |     3      | 1.83M  |   1.00   |  0.24  |  0.30               | ≈ chance  |
| `discrete / fixed`  |     6      | 3.60M  |   1.00   |  0.27  |  0.24               | ≈ chance  |
| `discrete / fixed`  |    12      | 7.14M  |   1.00   |  0.31  |  0.28               | ≈ chance  |
| `latent / fixed`    |     3      | 1.83M  |   1.00   | **0.93** | 0.29              | ≈ chance  |
| `latent / fixed`    |     6      | 3.60M  |   1.00   | **0.93** | 0.28              | ≈ chance  |
| `latent / fixed`    |    12      | 7.14M  |   1.00   | **0.96** | 0.36 (0.50 @4k steps) | ≈ chance |

Sources: `log_depth_L{3,6,12}.txt` (discrete sweep), `log_latent_L{3,6,12}.txt` (latent sweep), `log_A00_discrete.txt` / `log_A01_latent.txt` (the 2k=12 / 3k=18 baselines, both at chance out of horizon).

## What this shows

1. **Shortcut collapse, reproduced.** Every arm fits the training horizon perfectly (`A(d≤6) = 1.00`) then drops to chance out of horizon — even on the *solvable* group S₄, and even at 12 layers / 7M params. Crucially, adding depth to the **discrete** arm does nothing: `A(d=7)` stays at chance for `L = 3, 6, 12`. This is the Liu et al. (2023) shortcut on our setup.

2. **The continuous handoff buys a real, reproducible step.** Replacing the discrete token handoff with a continuous ℝᵈ handoff (the H1 intervention) lifts `A(d=7)` from chance (~0.25) to **0.93–0.96**, and yields partial `d=8` accuracy that **increases with model depth** (L12 reaches 0.50 mid-training). That is directional evidence that the discrete-token bandwidth bottleneck (H1) is a genuine constraint, not a measurement artifact.

3. **But it is not sufficient.** Neither arm length-generalizes far out of horizon: at `2k = 12` and `3k = 18`, both sit at chance. The continuous handoff extends the cliff by ~1 reliable step (plus a partial second), it does not remove it.

## Open / next

- **Adaptive-depth (H2) arms** (`--depth adaptive`, PonderNet halting) — implemented in `model.py` but absent from this result set. Needed to complete the 2×2 and run `metrics.attribute_hypothesis` for a clean H1-vs-H2 attribution.
- **Headline `n=5` (NC¹-complete) protocol**, plus the longer-horizon and higher-`H_level` sweeps specified in the RFC.
- **`zero_latent` inertness ablation** as a logged control (latent arm must collapse to chance when the handoff vector is zeroed).
