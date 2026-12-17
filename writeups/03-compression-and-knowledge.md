# How Compressible Is Chess?

Parameter count is only one way to measure neural compression. A chess network can trade model bits (quantization), weight reuse (looping), and one-ply evaluation (`top_k` lookahead) against playing strength, and those trade-offs also reveal how chess knowledge is organized inside small models. This essay examines five empirical questions across a 270× parameter span (0.54M to DeepMind's 270.7M searchless network): how small models get in bytes, how much one-ply lookahead is worth in parameters, whether 1M networks are capacity-bound or noise-bound, whether recognition precedes foresight structurally, and where small models systematically beat a 270M action-value network.

## The Byte Frontier

Measuring size in bytes rather than parameters tests whether a larger, heavily quantized model beats a smaller, higher-precision model. We evaluate symmetric weight-only Post-Training Quantization (PTQ) from FP16 down to INT3 (keeping 1D norms and biases in FP16 and counting exact scale overhead) across six models on all 10,000 DeepMind puzzles (Figure 1b in the [README](../README.md)).

| Model | Inf Params | FP16 | INT8 | INT6 | INT5 | INT4 (g64) | INT3 (g64) |
|---|---:|---|---|---|---|---|---|
| `ab-8h-muon` | 1.04M | 75.3% (1.97 MB) | 75.4% (1.01 MB) | 75.0% (0.76 MB) | 74.2% (0.64 MB) | 61.6% (−13.7%) | 32.4% |
| `lp1m-4x160x8` | 0.96M | 77.1% (1.84 MB) | 77.3% (0.93 MB) | 76.7% (0.70 MB) | 76.1% (0.59 MB) | 70.5% (−6.7%) | 11.4% |
| `lp-8x4r` | 1.14M | 78.6% (2.17 MB) | 78.6% (1.10 MB) | 78.8% (0.83 MB) | 76.7% (0.70 MB) | 74.7% (−3.8%) | 38.8% |
| `sz-2m` | 1.89M | 78.2% (3.61 MB) | 78.1% (1.83 MB) | 78.3% (1.38 MB) | 78.4% (1.15 MB) | 73.5% (−4.8%) | 35.1% |
| `sz-3.5m` | 3.44M | 81.2% (6.56 MB) | 81.0% (3.32 MB) | 81.2% (2.50 MB) | 80.2% (2.09 MB) | 76.8% (−4.3%) | 51.9% |
| `tx-9m-teacher-c2` | 9.40M | 86.0% (17.9 MB) | 85.7% (9.04 MB) | 85.7% (6.80 MB) | 85.4% (5.68 MB) | 83.4% (−2.6%) | 62.3% |

Every model exhibits a universal lossless floor at **INT6** (~0.75 bytes per parameter), staying within ±0.3% of FP16 at 2.6× smaller footprint. Accuracy dips 0.7% to 1.9% at INT5, degrades sharply at naive PTQ INT4 (−2.6% to −13.7%), and collapses at INT3. Measured in bytes, weight-tied looping widens its advantage: at INT6, the 1.14M looped model (`lp-8x4r`, 0.83 MB, 78.8%) outperforms the 3.44M unlooped model at INT4 (1.75 MB, 76.8%) in less than half the memory and matches the 1.89M unlooped model in FP16 (3.61 MB, 78.2%) at 4.3× fewer bytes. Notably, looped models are 2× to 3.5× more robust than the unlooped 1M baseline at INT4 (−3.8% and −6.7% vs. −13.7%), only amplifying quantization noise faster once precision drops to INT3 (where 8-loop `lp1m-4x160x8` falls to 11.4%).

## Lookahead Exchange Rate

One-ply value reranking (`top_k`) lets the rules of chess supply candidate next boards without tree search. Fitting `logit(puzzles_k1) = −3.252 + 0.3146 · ln(params)` across unlooped models from 1.04M to 9.40M converts any `top_k` score into an equivalent single-pass parameter count (Figure 7a).

<p align="center">
  <img src="../figures/fig07_lookahead_and_capacity.png" width="100%" alt="Lookahead exchange rate, 3-seed ensemble ceiling, and cross-seed Linear CKA">
</p>
<p align="center">
  <sub><strong>Figure 7. Lookahead compounds with looping to 11.7×–20.5× parameter leverage, while 1M unlooped networks are capacity-bound.</strong> <strong>(a)</strong> DeepMind 10k puzzle accuracy across <code>k=1</code>, <code>top_k=3</code>, and <code>all</code> legal moves (dotted). At <code>top_k=3</code>, the 0.96M looped flagship (86.5%) surpasses the 9.4M unlooped model single-pass (86.0%), equivalent to 11.7× parameters (20.5× at <code>all</code>). A 3-seed ensemble of the 1.0M unlooped baseline (3.11M total parameters, amber diamonds: 76.9% / 85.1%) still trails a single 0.96M looped network (77.1% / 86.5%). <strong>(b)</strong> Linear CKA across three independent 150M-position seeds of <code>ab-8h-muon</code>: layers 1 through 5 converge tightly (0.992 to 0.954), diverging only in final-layer capacity triage (0.848 at <code>norm_out</code>).</sub>
</p>

| Model | Inf Params | Looped | `k=1` | `k=3` | `all` | Implied 1-pass param equiv. (`k=3` / `all`) |
|---|---:|:---:|---:|---:|---:|---:|
| `ab-8h-muon` | 1.04M | No | 75.5% | 83.4% | 84.6% | 5.1× / 6.6× |
| `sz-2m` | 1.89M | No | 78.3% | 86.2% | 87.0% | 5.5× / 6.9× |
| `sz-3.5m` | 3.44M | No | 81.2% | 88.6% | 89.4% | 6.0× / 7.9× |
| `tx-9m-teacher-c2` | 9.40M | No | 86.0% | 91.7% | 92.5% | 6.8× / 9.4× |
| `lp750-7x4r` | 0.77M | Yes | 75.2% | 84.7% | 86.5% | 9.2× / 14.9× |
| `lp1m-4x160x8` | 0.96M | Yes | 77.0% | 86.5% | 88.4% | 11.7× / 20.5× |
| `lp-8x4r` | 1.14M | Yes | 78.6% | 86.8% | 88.6% | 10.8× / 18.3× |

Lookahead leverage grows monotonically with scale on unlooped models (`5.1×` to `6.8×` for `top_k=3`, `6.6×` to `9.4×` for `all`, where 9.4M approaches an 89M single-pass equivalent). More importantly, looping and lookahead compound rather than substitute: at `top_k=3`, the 0.96M looped flagship (86.5%) outperforms the 9.4M unlooped model single-pass (86.0%), and evaluating all legal moves reaches 88.4% (~20.5× parameter equivalent). Deep 32-layer looped networks also gain twice as much moving from `k=3` to `all` (+1.8% to +2.0% vs. +0.8% to +1.1% unlooped), because iterative depth sharpens the value head even faster than the policy head.

## Capacity vs. Optimization Noise

To separate genuine capacity limits from single-seed optimization noise, we train three independent 150M-position seeds of the 1.04M unlooped baseline (`ab-8h-muon` seeds 0, 1, and 2). Seed-to-seed variance is tight: across a 2,000-game arena, the three seeds land at 1859 ± 5 Elo (75.2 ± 0.4% single-pass puzzles, 83.4 ± 0.1% `top_k=3`, 0.0202 ± 0.0002 regret). Every seed scores identically 45% against `lp-8x2`, confirming that our +30 to +90 Elo RL and looping gains stand 6× to 18× above seed noise.

Ensembling all three independent seeds (3.11M total parameters) raises single-pass puzzles to 76.9% and `top_k=3` to 85.1% (Figure 7a, amber diamonds), saturating below both a single 0.96M looped model (77.1% / 86.5%) and a single 1.89M unlooped model (78.3% / 86.2%), and far below a single 3.44M model (81.2% / 88.6%). Scaling buys representational capacity that variance reduction cannot replicate.

Comparing hidden activations across seeds via linear Centered Kernel Alignment (CKA, Figure 7b) shows where the seeds agree and diverge. Layers 1 through 5 converge almost identically across random initializations (mean CKA 0.992 at Layer 1 down to 0.954 at Layer 5). Divergence concentrates in the final decision layers (`L6 0.940 → L7 0.922 → L8 0.884 → norm_out 0.848`), where each capacity-constrained seed makes different triage choices that yield 45% to 57% pairwise blunder disjointness.

## Foresight vs. Recognition

Every model solves 8% to 12% of puzzles only when granted one-ply lookahead (`k3-only`) while missing 6% to 13% under both readouts (`neither`). Does recognizing a good move after seeing the next board represent an intermediate stage of chess understanding that larger single-pass models later internalize as foresight, or is `k3-only` simply an easier subset of puzzles?

Raw `k3-only` puzzles do carry roughly 260 Elo lower Lichess ratings than `neither` puzzles (mean 1800 vs. 2062 for `ab-8h-muon`). To eliminate difficulty confounding, we stratify strictly within exact `(100-Elo rating bin × puzzle length × move type × piece-count band)` cells and measure how often a larger model solves each subset in a single pass (Figure 8a).

<p align="center">
  <img src="../figures/fig08_foresight_and_boards.png" width="100%" alt="Difficulty-controlled Foresight vs. Recognition and concrete chess board examples">
</p>
<p align="center">
  <sub><strong>Figure 8. Foresight vs. Recognition is a structural order across 270× scale, with concrete failure cases.</strong> <strong>(a)</strong> Solve rates of larger models on matched <code>k3-only</code> (recognized) vs. <code>neither</code> puzzles within exact <code>(100-Elo × length × move type × piece band)</code> strata. Recognition retains a +25% to +30% (&gt;12σ to 16σ) structural advantage across looping, scaling, and cross-architecture transfer to DeepMind 270M. <strong>(b)</strong> Concrete <code>k3-only</code> sacrifice (<code>2xNzH</code>, 1839 Elo): 0.96M single-pass plays premature <code>Nf7+</code> (coral), whereas <code>top_k=3</code> finds the smothered-mate queen sacrifice <code>Qg8+!</code> (teal, <code>Rxg8 Nf7#</code>). <strong>(c)</strong> Concrete anti-nested failure case (<code>6CGq4</code>, 2082 Elo): 0.96M and 9.4M solve quiet winning push <code>a5!</code> (purple) single-pass, while DeepMind 270M fails on move 1.</sub>
</p>

Difficulty confounding accounts for only ~25% of the raw gap; roughly 75% is genuine structural order (`+24.7% ± 1.7%` for pure looping `1.0M → 1.14M`, `+29.6% ± 1.8%` for scaling `1.0M → 9.4M`, and `+25.0% ± 2.1%` for completely independent architectures `9.4M → DeepMind 270M`, all above 12σ to 16σ). Stratified move-1 geometry shows what separates recognition from foresight: `k3-only` puzzles are enriched by +9.4% for move-1 sacrifices (29.8% vs. 20.4% in difficulty-matched puzzles solved single-pass), +6.3% for checks, and +2.9% for discovered attacks. Figure 8b displays a canonical example (`2xNzH`, 1839 Elo): single-pass `lp1m-4x160x8` hesitates to give up the queen and plays `Nf7+`, whereas `top_k=3` immediately spots the forced smothered mate after `Qg8+!`.

## Nestedness and Failure Cases

Across a 270× parameter span and completely independent training pipelines, chess knowledge is strongly nested. DeepMind's 270M network solves 98.2% to 98.4% of every puzzle solved single-pass by every 1M to 9.4M model in our suite. Running a 1D Rasch residual singular value decomposition over 25 models × 10,000 puzzles (removing 1D model strength and puzzle difficulty) confirms that systematic model differences organize along clean low-rank axes: Factor 1 (12.1% variance) separates `top_k=3` recognition from single-pass foresight, Factor 2 (8.6%) separates looped transformers from CNN value nets and Pawn, and Factor 4 (5.7%) separates looped depth from wide unlooped models.

The exceptions to nestedness expose an instructive architectural failure mode. Exactly 137 puzzles are solved single-pass by 0.96M `lp1m-4x160x8` yet missed by DeepMind 270M. These are not lucky guesses: 65.7% of the same 137 puzzles are also solved single-pass by 9.4M `tx-9m` (and 63.5% by 3.4M `sz-3.5m`), whereas `tx-9m` with `top_k=3` drops to 51.8% on this subset. Inspecting the positions reveals a single shared pattern: long (mean 3.09 student moves), sparse (15.5 pieces), quiet (40.9%, 0% mate-in-1) winning endgames such as `6CGq4` in Figure 8c (`1. a5!`). Both DeepMind 270M and `top_k=3` select moves by comparing scalar win probabilities; when multiple candidate moves sit on a flat winning plateau inside `[0.95, 1.00]`, tiny value noise causes action-value argmax to miss the clean conversion move that a direct policy head selects reliably.

## Discussion and Open Questions

Taken together, these experiments suggest that neural chess compression is governed by three interacting budgets: weight precision (lossless down to 6 bits under PTQ), iterative reuse (looping, worth ~2× parameters at 1M and even more in bytes), and minimal explicit lookahead (`top_k=3`, worth 5× to 7× parameters unlooped and compounding to 12× with looping). They also show that pure action-value evaluation and pure policy prediction carry complementary blind spots: single-pass policies hesitate on sharp sacrifices (Figure 8b), while value-based move selection suffers plateau blindness in already-winning quiet endgames (Figure 8c). Two open questions stand out for future work: whether quantization-aware training can push the lossless floor from INT6 down to INT4 (~0.5 MB for ~1950 Elo), and whether blending policy logits with win-probability reranking eliminates plateau blindness without sacrificing sacrifice detection.
