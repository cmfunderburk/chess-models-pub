# Scaling, Looping, and Outcome RL

How strong can a compact chess neural network become when it chooses moves in a single forward pass without tree search? This essay maps the optimization frontier across a family of 64-square Policy+Value transformers from 0.54M to 9.40M parameters, benchmarked against Leela Chess Zero BT4 (184M) and DeepMind's 270M searchless model in the same harness. Three conclusions emerge. First, standard supervised levers barely move playing strength at 1M parameters once a model hits its capacity ceiling. Second, relaxed weight-tied looping breaks that ceiling, matching an unlooped 1.9M network strictly under 1M total parameters. Third, pure outcome Proximal Policy Optimization (PPO) pushes another 30 to 39 Elo past the supervised limit by steering endgames away from sharp positions.

<p align="center">
  <img src="../figures/fig01_compression_frontier.png" width="100%" alt="Compression frontier of searchless chess transformers across parameters and bytes">
</p>
<p align="center">
  <sub><strong>Figure 1. Compression frontier of searchless chess transformers.</strong> <strong>(a)</strong> Single-pass Arena Elo against inference parameters across 41,800 book-300 games (<code>stockfish:skill=8 = 2200</code>). Unlooped supervised models follow a log-linear slope from 1.0M to 184M Lc0 BT4. Weight-tied looping lifts the 1M frontier by about 90 Elo, and pure outcome PPO (<code>rl-lp1m-sp2</code>, 0.96M) reaches 1971 ± 28 Elo. <strong>(b)</strong> DeepMind 10k single-pass puzzle accuracy against model size under post-training quantization (analyzed in <a href="03-compression-and-knowledge.md">Write-up 3</a>).</sub>
</p>

## Architecture and Measurement

Every model in this suite shares one minimal 64-square Pre-RMSNorm SwiGLU transformer backbone. The board is encoded losslessly from the side to move into 64 square tokens, and each attention layer adds a learned 15×15 2D relative positional bias indexed by rank and file offset. A factored 64×64 bilinear attention head scores all 4,168 legal chess moves, an attention-pooled 64-bin HL-Gauss head predicts win probability, and a training-only bilinear reply head predicts the opponent's best response at zero inference cost. Full encoding and training details are documented in [Write-up 4](04-reproducibility.md).

Evaluating 1M chess models requires more than a small opening suite or uncalibrated Stockfish ratings. We measure every flagship model on three axes: DeepMind's 10,000-puzzle test set (with every puzzle position and full source PGN excluded from training), average win-probability regret on held-out positions scored by Stockfish depth 13, and a calibrated 300-opening Bradley-Terry arena at 50 ms per move anchored at `stockfish:skill=8 = 2200`. Every model is reported under two distinct readouts: single-pass policy selection (what the network foresees) and `top_k=3` one-ply value reranking (what the network recognizes after the rules supply the next board).

## What Moves Elo at 1M?

Before introducing recurrence, we test standard optimization and data levers on an unlooped 8-layer, 1.04M-parameter baseline (`ab-8h-muon`) trained on Stockfish depth-20+ positions from the Lichess Cloud Eval DB. Most levers produce smaller gains than expected at this scale. Replacing AdamW with Muon on 2D block weights adds +0.7% on 10k puzzles at zero inference cost and preserves weight rank across layers (examined in [Write-up 2](02-interpretability.md)). Distilling soft policies and Win-Draw-Loss (WDL) targets from Leela BT4 cuts training compute by more than half (150M vs. 650M positions) but converges to the same ~1849 Elo ceiling.

| Lever tested at ~1M parameters | Single-pass effect | Takeaway |
|---|---|---|
| Muon on 2D block weights vs. AdamW (100M pos) | +0.7% puzzles (`74.0% → 74.7%`) | Free gain that prevents boundary rank collapse. |
| Lc0 BT4 soft distillation vs. Stockfish MultiPV | Same ~1849 Elo, >2× faster convergence | Cuts training cost, does not lift the 1M ceiling. |
| Aspect-ratio tweaks (`16H×8d`, `10L×112d`, thin FFN) | Within ±0.3% puzzles; thin FFN drops −1.1% | Fixed-depth reshuffles stall; FFN width matters. |
| DAgger round 1 (125k games, 3.7M BT4 positions) | +0 Elo (51% head-to-head), −0.6% puzzles | 1M errors stem from capacity, not distribution shift. |
| Parameter scaling (`1.04M → 1.89M → 3.44M → 9.40M`) | ~+60 Elo and +2.8% puzzles per doubling | Clean power-law scaling across a 9× span. |

The DAgger negative result is especially informative. Collecting 3.73M on-policy positions from 125k games against Stockfish, stronger teachers, and self-play leaves playing strength unchanged (+0 Elo against the control). Combined with our three-seed ensemble test in [Write-up 3](03-compression-and-knowledge.md), this confirms that a 1M unlooped network is genuinely capacity-bound rather than data-starved or shift-bound.

| Unlooped model | Inf Params | Shape | 10k Puzzles | `top_k=3` Pz | Single-Pass Elo | CPU ms/move |
|---|---:|---|---:|---:|---:|---:|
| `ab-8h-muon` | 1.04M | `8L × 128, 8H` | 75.5% | 83.4% | 1849 ± 19 | 3.9 |
| `sz-2m` | 1.89M | `8L × 160, 10H` | 78.3% | 86.1% | 1942 ± 17 | 5.8 |
| `sz-3.5m` | 3.44M | `10L × 192, 12H` | 81.2% | 88.5% | 2000 ± 18 | 9.1 |
| `tx-9m-teacher-c2` *(SF, 400M)* | 9.40M | `14L × 256, 16H` | 86.0% | 91.7% | 2126 ± 24 | 19.5 |

## Weight-Tied Looping

Weight-tied looping breaks the 1M ceiling by trading inference compute for parameter efficiency. Running the exact 8 blocks of the 1.04M baseline three times (`lp-8x3`, 24 effective layers, identical parameter count) gains +78 Elo (1849 to 1927 Elo, scoring 64% head-to-head) and +1.9% on 10k puzzles. These looped networks do not converge to a fixed point; evaluating the 2-loop model after loop 1, 2, and 3 yields 40.4%, 52.4%, and 48.1% validation top-1 accuracy, showing that each visit executes a distinct computational phase.

Strict weight tying begins to saturate past three loops because the first visit (reading discrete board embeddings) and the final visit (projecting into policy and value heads) compete for identical block weights. Adding zero-initialized per-visit corrections (RMSNorm scales, 2D relative bias offsets, and low-rank LoRA adapters) removes this interference at modest parameter cost. Figure 2 illustrates the unrolled architecture and its 12-line PyTorch block update.

<p align="center">
  <img src="../figures/fig02_relaxed_looping.png" width="100%" alt="Relaxed weight-tied looping architecture and PyTorch block update">
</p>
<p align="center">
  <sub><strong>Figure 2. Relaxed weight-tied looping architecture and forward pass.</strong> <strong>(a)</strong> Unrolled view of the strict sub-1M flagship (<code>lp1m-4x160x8</code>, 4 shared blocks of width 160 executed 8 times for 32 effective layers). Visit 1 uses shared base weights only; visits 2 through 8 add per-visit step embeddings, RMSNorm deltas, 2D relative bias offsets, and rank-4 FFN LoRA corrections. <strong>(b)</strong> Exact PyTorch block update, with shaded lines highlighting the zero-initialized per-visit terms (+6% parameters).</sub>
</p>

Two relaxed designs stand out under the exact 150M-position BT4 protocol. First, running 8 blocks of width 128 for 4 loops with rank-4 query/key LoRA (`lp-8x4r`, 1.14M parameters, 32 effective layers) reaches 78.6% single-pass puzzles, 86.8% `top_k=3`, and 1947 ± 18 Elo, matching the unlooped 1.89M model at 60% of the parameters. Second, guided directly by our mechanistic findings in [Write-up 2](02-interpretability.md), widening to 4 blocks of width 160 looped 8 times with feed-forward-only rank-4 LoRA (`lp1m-4x160x8`, 0.96M inference / 0.98M total parameters) stays strictly under 1M total parameters while matching both the 1.89M unlooped model and the 1.14M looped model in games (1941 ± 20 Elo, 86.5% `top_k=3`). Even at 0.77M parameters, a 7-block × 4-loop relaxed model (`lp750-7x4r`) reaches 1899 ± 24 Elo, outperforming the 1.04M unlooped baseline by +50 Elo with 26% fewer parameters.

| Model (150M BT4) | Inf Params | Eff. Depth | 10k Puzzles | `top_k=3` Pz | Single-Pass Elo | CPU ms/move |
|---|---:|---:|---:|---:|---:|---:|
| `ab-8h-muon` *(unlooped)* | 1.04M | 8 | 75.5% | 83.4% | 1849 ± 19 | 3.9 |
| `lp-8x2` *(strict ×2)* | 1.04M | 16 | 76.7% | 85.2% | 1888 ± 19 | — |
| `lp-8x3` *(strict ×3)* | 1.04M | 24 | 77.4% | 85.8% | 1927 ± 18 | 10.6 |
| `lp-8x4r` *(Q/K r4)* | 1.14M | 32 | 78.6% | 86.8% | 1947 ± 18 | 15.2 |
| `lp1m-4x160x8` *(FFN r4, `<1M`)* | 0.96M | 32 | 77.1% | 86.5% | 1941 ± 20 | 16.2 |
| `lp750-7x4r` *(Q/K r4)* | 0.77M | 28 | 75.2% | 84.7% | 1899 ± 24 | 13.5 |
| *ref:* `sz-2m` *(unlooped)* | 1.89M | 8 | 78.3% | 86.1% | 1942 ± 17 | 5.8 |

One-ply value reranking (`top_k=3`, evaluating one root pass plus three batched child positions with no tree search) adds roughly +120 Elo across every scale: the 9.40M model climbs from 2126 to 2253 ± 27 Elo (91.7% puzzles), and the sub-1M looped flagship climbs to 86.5% puzzles (~2060 Elo). Margin-gated dynamic reranking (evaluating children only when a runner-up sits within 1.0 logit of the top move) preserves full `top_k=3` accuracy while cutting forward passes by 35% to 43%.

## Outcome RL Beyond Distillation

Once supervised distillation from 2415-Elo BT4 saturates, can reinforcement learning push a sub-1M model further? We test two paradigms in GPU-batched self-play: 1-ply Maximum a Posteriori Policy Optimization (MPO) Expert Iteration (re-distilling the network's own 1-ply `top_k=4` value head back into its policy) and pure outcome PPO trained only on terminal win/draw/loss rewards.

Two architectural and algorithmic choices decide whether RL works at 1M parameters. First, sharing the critic with the 1M policy trunk corrupts the backbone (validation value MAE degrades from 0.060 to 0.077), whereas an isolated separate critic preserves policy stability and unlocks +39 Elo on the 1.04M unlooped baseline (1849 to 1888 ± 23 Elo, verified against Stockfish skill 5 where win rate jumps from 32% to 45%). Second, 1-ply MPO Expert Iteration fails completely on a BT4-distilled 1M model: pure ExIter scores 1846 Elo (−3 Elo) and joint PPO+ExIter scores 1852 Elo (+3 Elo) in a fresh 2,000-game arena (Figure 3a). A 1M student already distilled from a 2415-Elo teacher cannot improve by imitating its own noisier ~1950-Elo 1-ply value head.

<p align="center">
  <img src="../figures/fig03_rl_autopsy.png" width="100%" alt="Outcome PPO ablation and game-phase bounded-rationality autopsy">
</p>
<p align="center">
  <sub><strong>Figure 3. Outcome PPO gains Elo through bounded-rationality endgame steering.</strong> <strong>(a)</strong> Controlled RL ablation on single-pass Arena Elo. Re-distilling a 1-ply value head via MPO Expert Iteration fails (−3 Elo pure, +3 Elo joint), while pure outcome PPO with a separate critic adds +39 Elo on the 1.0M unlooped baseline (1888 Elo) and +30 Elo on the 0.96M looped flagship (<code>rl-lp1m-sp2</code>, 1971 ± 28 Elo). <strong>(b)</strong> Stockfish MultiPV=2 audit of 300 real arena games (26,744 positions against common unseen opponents). Outcome PPO sacrifices slight opening imitation (+18% regret) to cut endgame regret by 24%, cut winning-position blunders by 25%, reduce position sharpness by 6%, and lift win conversion from 69% to 77%.</sub>
</p>

Scaling pure outcome PPO to 164k self-play games on the sub-1M looped flagship (`rl-lp1m-sp2`, 0.96M parameters, with a detached `val_head` co-adaptation loss so the inference value head tracks the moving trunk without pushing gradients into it) reaches **1971 ± 28 Elo** single-pass (+30 Elo over supervised `lp1m-4x160x8`, beating the 1.14M looped model 55% to 56% and the 1.89M unlooped model by +29 Elo). Yet static 10k puzzle accuracy dips slightly from 77.1% to 76.5%, and `top_k=3` arena play drops by 15 Elo relative to the supervised checkpoint.

Auditing 300 real arena games (26,744 Stockfish MultiPV=2 positions, Figure 3b) explains this paradox cleanly. Outcome PPO produces zero improvement in openings (+18% regret) or middlegames (identical 0.028 regret). Nearly 100% of its +30 Elo gain comes from endgames and conversion: endgame regret drops 24% (0.0178 to 0.0136), blunders in winning positions drop 25% to 50%, win conversion rises from 69.4% to 76.7%, defensive survival rises from 20.5% to 26.9%, and mean position sharpness (the win-probability gap between the best and second-best legal move) falls from 0.0460 to 0.0430. Rather than discovering sharper tactics, outcome RL performs **bounded-rationality steering**: it sharpens the policy (entropy 1.59 to 1.38) away from knife-edge positions where a 1M model blunders and into calmer positions it converts reliably. That same entropy pruning trims risky rank-2 and rank-3 candidates, explaining why supervised `lp1m-4x160x8` stays ahead under `top_k=3`.

## Discussion and Open Questions

Across our 1M experiments, pure outcome PPO and relaxed weight-tied looping appear to sit near the practical ceiling for single-pass sub-1M models under current recipes: scaling PPO 5.3× (30k to 164k games) adds +13 Elo beyond the first 30k games, and MPO Expert Iteration yields zero gain. These results sharpen the next question (Track B in our research plan): what is the smallest neural network that matches DeepMind's 270M searchless model (measured in our own harness at 94.2% on 10k puzzles and 2424 ± 41 Elo, level with 184M Lc0 BT4 single-pass at 94.1% and 2415 ± 32 Elo)?

A log-linear fit to our unlooped models predicts that matching 94.2% puzzles requires ~210M parameters single-pass, ~28M parameters with `top_k=3`, and ~14M parameters if weight-tied looping retains its 2× effective parameter multiplier above 1M. Testing whether looping still pays at 3.4M parameters (`lp3.5m-6x256x4` vs. `sz-3.5m`) is currently underway and will determine how closely the 14M looped `top_k=3` path holds at scale.
