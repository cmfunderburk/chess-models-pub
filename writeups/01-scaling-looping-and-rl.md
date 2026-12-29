# Scaling, Looping, and Outcome RL

How strong can a compact chess neural network become when it chooses moves in a single forward pass without tree search? This essay maps the optimization frontier across a family of 64-square Policy+Value transformers from 0.54M to 9.40M parameters, benchmarked against Leela Chess Zero BT4 (184M) and DeepMind's 270M searchless model in the same harness. Four conclusions emerge. First, standard supervised levers barely move playing strength at 1M parameters once an unlooped 8-layer model hits its ceiling. Second, relaxed weight-tied looping breaks that ceiling and scales cleanly above 1M: at 3.39M parameters, a 4-loop model (`lp3.5m-6x256x4`) gains +100 Elo single-pass over a parameter-matched unlooped control (`62.3%` head-to-head over 200 games, `z = 4.6`) and clears `stockfish:skill=8` (`2224` Elo) with `top_k=3`. Third, pure outcome Proximal Policy Optimization (PPO) continues scaling at 3.4M (`rl-lp3.5m-sp`), reaching `2143 ± 30` Elo single-pass in the combined arena fit (roughly matching our 9.40M unlooped teacher while lowering static out-of-distribution regret). Fourth, controlled pre-12M upgrade screens identify high-leverage single-pass improvements—especially 0-ply `Q(s, a)` reranking, `MuonPlus`, and castling-free horizontal mirroring—sharpening the Track B target for matching DeepMind 270M to ~12–13M looped parameters.

<p align="center">
  <img src="../figures/fig01_compression_frontier.png" width="100%" alt="Compression frontier of searchless chess transformers across parameters and bytes">
</p>
<p align="center">
  <sub><strong>Figure 1. Compression frontier of searchless chess transformers.</strong> <strong>(a)</strong> Single-pass Arena Elo against inference parameters across 60,692 book-300 games (<code>stockfish:skill=8 = 2200</code>). Unlooped supervised models follow a log-linear slope from 1.0M to 184M Lc0 BT4. Weight-tied looping lifts the frontier by ~90–100 Elo at 1M, 3.4M, and 11.5M (<code>lp12m-6x448x4-c500m</code> at 2216 ± 33 single-pass and 2378 ± 31 with <code>top_k=3</code>), and pure outcome PPO pushes 0.96M to 1975 ± 22 Elo and 3.39M (<code>rl-lp3.5m-sp</code>) to 2148 ± 30 Elo—roughly level with 9.4M unlooped <code>tx-9m</code> (2127 ± 17 Elo). <strong>(b)</strong> DeepMind 10k single-pass puzzle accuracy against model size under post-training quantization (analyzed in <a href="03-compression-and-knowledge.md">Write-up 3</a>).</sub>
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
| DAgger round 1 (125k games, 3.7M BT4 positions) | +0 Elo (51% head-to-head), −0.6% puzzles | On-policy data does not fix 1M errors. |
| Parameter scaling (`1.04M → 1.89M → 3.44M → 9.40M`) | ~+60 Elo and +2.8% puzzles per doubling | Clean power-law scaling across a 9× span. |

The DAgger negative result is especially informative. Collecting 3.73M on-policy positions from 125k games against Stockfish, stronger teachers, and self-play leaves playing strength unchanged (+0 Elo against the control). Combined with our three-seed ensemble test in [Write-up 3](03-compression-and-knowledge.md), this suggests the unlooped 1M architecture itself is the limit, rather than seed noise, missing data, or distribution shift.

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

## Looping and Outcome RL Scale Above 1M

A critical open question from our 1M studies was whether relaxed weight-tied looping is merely a sub-1M compression trick or retains its ~2× effective-parameter multiplier at larger widths. Training `lp3.5m-6x256x4` (3.395M inference parameters, 6 blocks of width 256 looped 4 times for 24 effective layers, FFN rank-4 LoRA) on the exact same 150M BT4-labeled dataset as unlooped `sz-3.5m` (3.44M, 10L × d=192) settles the question cleanly:

| Model (150M BT4, except `tx-9m`) | Inf Params | Eff. Depth | 10k Pz (1p) | 10k Pz (`k=3`) | Elo (1p) | Elo (`k=3`) |
|---|---:|---:|---:|---:|---:|---:|
| `sz-3.5m` *(unlooped control)* | 3.44M | 10 | 81.2% | 88.6% | 2001 ± 17 | 2161 ± 48 |
| **`lp3.5m-6x256x4`** *(looped SL)* | **3.39M** | **24** | **83.7%** | **91.0%** | **2101 ± 24** | **2224 ± 48** |
| **`rl-lp3.5m-sp`** *(+ 113k PPO)* | **3.39M** | **24** | 82.2% | 89.8% | **2143 ± 30** | — |
| *ref:* `tx-9m-teacher-c2` *(SF, 400M)* | 9.40M | 14 | 86.0% | 91.7% | 2121 ± 19 | 2252 ± 27 |

Looping delivers **+100 Elo single-pass** (`60–62.3%` head-to-head against `sz-3.5m`, `z = 4.6` over 200 games in the 5-way round-robin) and **+63 Elo under `top_k=3`** (`2224 ± 48`, about level with the `stockfish:skill=8 = 2200` anchor at 3.39M parameters). Against the 2.77× larger unlooped `tx-9m-teacher-c2` (9.40M), `lp3.5m-6x256x4` scores 47%–48% head-to-head in both single-pass and `top_k=3` modes, matching roughly 7.4M unlooped parameters (`2.17×` parameter leverage).

Fine-tuning `lp3.5m-6x256x4` with pure outcome PPO (`rl-lp3.5m-sp`, 112.6k self-play games, separate critic and detached `val_head`) behaves noticeably differently from 1M RL across our two tested scales:
- **Reaches parity with `9.4M tx-9m` single-pass:** `rl-lp3.5m-sp` reaches **2143 ± 30 Elo** in the combined fit (+42 over SL, +142 over unlooped `sz-3.5m`). Resampling the openings of the five-net tournament (2,000 games) puts the gain over SL at `+40` Elo, 95% interval `+11` to `+70`; averaging the released and final checkpoints gives `+30` (`+3` to `+57`). Against `9.4M tx-9m`, the selected iter-110 checkpoint scored **54.8%** (`+52 =115 −33`, `z = 2.08`, cutting losses from 61 to 33 while `tx-9m`'s winning-position blunder rate jumped from 2.01% to 4.36% and RL defensive survival rose from 34.6% to 65.1%), whereas the final iter-120 `-last` checkpoint scored **46.8%** (`+41 =105 −54`, `z = −1.34`), pooling to **50.8%** across 400 games—so claiming a win over `tx-9m` would need a longer match with the checkpoint fixed in advance.
- **Lowers static out-of-distribution regret:** Unlike 1M PPO (which only improved endgames while leaving middlegame regret flat), `rl-lp3.5m-sp` lowers static `children-d13` regret (`0.0143 → 0.0135`) across *all* piece bands and improves middlegame play.
- **Lives in shared multi-loop weights, not per-visit LoRAs:** Causal weight swaps between SL and RL show that `relax_ffn_lora` accounts for **~0%** of the RL policy shift despite moving 1.91% in norm, whereas **`shared_weights_only`** carries **82% to 89%** via +34% super-additive multi-loop compounding—ruling out frozen-backbone LoRA RL adapters. Its main trade-off is a −1.56% puzzle drop (`z ≈ 7`) concentrated heavily in move-1 sacrifices (17% of puzzles explain 42% of single-pass and 55% of `top_k=3` losses), whose relationship to 2-ply `t2` refutation sensitivity we examine in [Write-up 5](05-looped-dynamics-binding-and-geometry.md).

## Pre-12M Upgrade Screen and Track B Path

Refitting the looped `top_k=3` scaling curve across `0.96M` (`86.5%`) → `3.39M` (`91.0%`) sharpens the Track B size floor for matching DeepMind's 270M searchless model (`94.22%` 10k puzzles, `2423 ± 41` Elo in our harness, level with 184M Lc0 BT4 single-pass at `94.07%` / `2414 ± 32`) to **~12–13M parameters** (~9–10 MB at INT6).

Before launching our 11.5M looped flagship (`lp12m-6x448x4`), two controlled 50M-position/arm upgrade screens at 3.4M validated `s2+s3` stacked together plus `MuonPlus` and `hflip` individually on top of `s2+s3` (all four are combined for the first time in `lp12m`):
1. **0-ply action-value `Q(s, a)` reranking (`s2-valq`):** Adding a factored `Q(s, a)` head alongside 4-query logit-warped value bins and blending `pol + 0.50 · Q` inside the *same* single forward pass adds **+0.95% on 10k puzzles** (`81.49% → 82.44%`, `p = 2.6×10⁻¹⁰`) at +0.0–0.2 ms cost, closing 13.6% of the `k3-only` gap without evaluating child boards. The blend weight was chosen on the same 10k puzzles, and single-pass `children-d13` regret did not improve (`0.0155 → 0.0158`) (analyzed in [Write-up 5](05-looped-dynamics-binding-and-geometry.md)).
2. **Wider relaxation + learnable `residual_decay` (`s3-relax`):** Expanding FFN LoRA to rank 8 (`d_pol=128`) and adding learnable per-step residual decay scalars (which converge to loop means `[0.986, 0.770, 0.803, 0.871]`, damping mid-loop residual growth) adds +0.43% puzzles and runs 1.3% faster; by contrast, Chessformer avg-pool GAB (`s1-gab`) stayed flat at +39% inference cost and was dropped.
3. **`MuonPlus` (`t1-s1-muon`):** Split QKV/`w12` orthogonalization + 5-step Polar Express + Cautious Weight Decay runs faster while adding +0.60% raw single-pass puzzles (`p = 0.040`, +2.28% on `2200+`).
4. **Exact castling-free horizontal mirroring (`t1-s2-hflip`):** Cut out-of-distribution `children-d13` blunders by **−21%** (`1.4% → 1.1%`, regret `0.0161 → 0.0146`), halved puzzle horizontal-mirror KL (`0.012 → 0.006`), and lifted `2200+` puzzles by +2.38%.

### Track B Milestone: `lp12m-6x448x4` 3-Point WSD Scaling Curve (`c200m → c350m → c500m`, 11.48M)

Stacking all four upgrades into `lp12m-6x448x4` (`11.48M` inference params, `6×448×4`, `28H`, `ff=640`, `d_pol=128`, `ffn-r12`, `residual_decay`, 4-query logit-warped value + WDL + `Q(s, a)`, trained on 40 exact-`fp16` BT4 shards = `123.3M` unique positions), we trained a continuous warm-branched WSD stable trunk across `200M → 350M → 500M` positions (`hflip=0.5`) and branched a `40M` cosine cooldown (`hflip` off) from each trunk state. The resulting checkpoints clear the 10k-puzzle Track B target by over a full percentage point and close nearly the entire Arena Elo gap to DeepMind `270M` and Lc0 `BT4` in pure supervised learning:

| Checkpoint (total pos) | Mode | 10k Puzzles (`2200+`) | `d13` Regret (`blund`) | Global Elo (`60.7k` fit) |
|---|---|---:|---:|---:|
| `lp12m-c200m` (`240M`) | 1-pass (`q=0` / `q=0.50`) | `89.53%` / `89.97%` (`54.9%`) | `0.0110` (`0.7%`) | `2187 ± 35` / `2189 ± 35` |
| `lp12m-c200m` (`240M`) | `top_k=3 + q_blend=0.15` | `94.87%` (`72.7%`) *(94.82% raw)* | `0.0085` (`0.3%`) | `2342 ± 24` |
| `lp12m-c350m` (`390M`) | 1-pass (`q=0` / `q=0.50`) | `90.16%` / `90.60%` (`55.1%`) | `0.0111` (`0.7%`) | `2209 ± 33` / **`2226 ± 32`** |
| `lp12m-c350m` (`390M`) | `top_k=3 + q_blend=0.15` | `95.03%` (**`74.7%`**) *(94.99% raw)* | `0.0080` (`0.3%`) | `2375 ± 24` |
| **`lp12m-c500m`** (`540M`) | **1-pass (`q=0` / `q=0.50`)** | **`90.40%` / `91.08%`** (**`56.7%`**) | **`0.0104`** (`0.0102` `q`, `0.6%`) | **`2216 ± 33`** / `2213 ± 33` |
| **`lp12m-c500m`** (`540M`) | **`top_k=3 + q_blend=0.15`** | **`95.23%`** (`74.5%`) *(95.17% raw)* | **`0.0074`** (`0.2%`) | **`2378 ± 31`** |
| *ref:* DeepMind `searchless-270m` (`270.7M`) | all legal (~30×) | `94.22%` | — | `2395 ± 19` |
| *ref:* Lc0 BT4 (`184M`) | single-pass | `94.07%` | — | `2404 ± 18` |

- **Surpasses DeepMind 270M and BT4 on 10k puzzles at 16–23.6× fewer parameters:** `lp12m-6x448x4-c500m` reaches **95.23% ± 0.42%** under `top_k=3 + q_blend=0.15` (`95.17%` pure `top_k=3`), beating DeepMind `searchless-270m` (`94.22%`, all legal moves) by **+1.01%** and `184M` BT4 single-pass (`94.07%`) by **+1.16%**. Single-pass accuracy breaks `90%` raw (**90.40%**) and `91%` with 0-ply `q_blend=0.50` (**91.08% ± 0.56%**, `2200+` rising to `56.7%`).
- **Move quality and lookahead leverage:** `c500m` cuts single-pass `children-d13` regret to **0.0102** (`q_blend`, `0.6%` blunders — well below `3.5M` `top_k=3`) and `top_k=3` regret to **0.0074** (**0.2% blunders**). Across `60,692` combined `book-300` games, `top_k=3 + q_blend=0.15` adds **+162 Elo** over single-pass (`2216 → 2378 ± 31`), while single-pass play alone now clears `stockfish:skill=8` (`53–54%` head-to-head).
- **SL scaling knee and equal-time search boundary:** Extending `200M → 350M` added **+33 Elo** (`2342 → 2375`, `56%` H2H vs `c200m`, `51%` H2H vs `BT4`), whereas `350M → 500M` kept improving puzzles and `d13` while Arena `k=3` plateaued at `2378 ± 31` (`52%` H2H vs `c350m`) — sitting within 1σ of `DM-270M` (`2395 ± 19`) and `BT4` (`2404 ± 18`). In a companion equal-time GPU PUCT benchmark (~55–60 ms/move with CUDA graphs), `184M BT4 (n=32)` reached `2640 ± 56` Elo vs. `2433 ± 53` for `lp12m (n=64)` and `2432 ± 53` for unlooped `14L tx-9m (n=128)`: weight-tied looping is a decisive **parameter- and byte-compression** win (searchless / `top_k=3`), while closing the final ~17–26 Elo searchless Arena gap to `DM-270M`/`BT4` now shifts from BT4-imitation SL to post-training (tactical-mixed PPO).
