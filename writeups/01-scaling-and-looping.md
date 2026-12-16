# Searchless Chess Transformers: Scaling, Distillation, and Weight-Tied Looping

This write-up distills the main engineering and scaling results from our searchless chess transformer experiments: how far a compact 64-square Policy+Value transformer can go with **one forward pass per move**, which levers actually move playing strength at ~1M parameters, and how weight-tied looping with relaxed sharing breaks the 1M capacity ceiling.

---

## 1. Architecture & Encoding

Every model in this suite shares one minimal, lossless board representation (`nn/moves.py`) and one Pre-RMSNorm transformer backbone (`nn/transformer.py`):

- **Input (33 bytes/board):** The 64 squares are viewed from the side to move (vertically mirrored when Black is to move), nibble-packed into 32 bytes plus 1 byte for cleaned castling rights and legal en-passant file. On device, each square token sums a piece embedding, broadcast castling embedding, spatial en-passant embedding, and learned 64-square positional embedding.
- **Backbone:** Pre-RMSNorm SwiGLU blocks with multi-head self-attention (`head_dim = 16`) and a learned `15×15` **2D relative positional bias** indexed by `(Δrank, Δfile)` between every pair of squares.
- **Policy head (4,168 moves, ~16k params):** Factored bilinear attention `Q @ K^T / sqrt(d_pol)` over `64×64` `(from, to)` pairs plus a 72-entry rank-8 underpromotion bias. Illegal moves are masked at inference.
- **Value head:** Attention pooling over the 64 square tokens into a 64-bin **HL-Gauss** categorical win-probability distribution on `[0, 1]`.
- **Auxiliary reply head (training only, zero inference cost):** A second `64×64` bilinear head predicting the opponent's best reply (`pv[1]`) from the root representation.

---

## 2. Measurement Protocol & Rating Calibration

Strong claims about ~1M chess bots are easy to inflate if you test on 36 repeated openings or uncalibrated Stockfish settings. Our evaluation uses three complementary metrics:

1. **DeepMind 10,000-puzzle benchmark (`chess-puzzles`):** Exact scoring semantics of `google-deepmind/searchless_chess` (including accepting any alternate mate-in-1). All training shards strictly exclude every test puzzle FEN and every position from its source Lichess PGN.
2. **Held-out move regret (`children-d13`):** 5,000–105,000 root positions with every legal move scored by Stockfish depth 13, measuring average win-probability regret (`best - chosen`) and blunder rate (`regret > 0.20`).
3. **Calibrated 300-opening Bradley-Terry arena (`chess-arena`):** Deterministic networks replay identical games on small books. We play on [data/books/lichess-p10-14-300.epd](../data/books/lichess-p10-14-300.epd) (300 balanced Lichess middlegame openings, plies 10–14, both colours) at 50 ms/move for Stockfish, anchored at **`stockfish:skill=8 = 2200`**.

### Why `stockfish:skill=8 = 2200`?

At 50 ms/move, Stockfish's `UCI_Elo` labels hold near the floor (`elo=1320`, `elo=1500 → 1504`, `elo=1700 → 1651`) but compress above ~1800 (`elo=2100 → 1875`). By contrast, `stockfish:skill=8` reaches its internal depth limit inside 50 ms, making it invariant to CPU load. A 6,480-game Stockfish-only bridge ladder (`elo=1320 → 1500 → 1700 → 1900 → 2100 → skill=5..8`) combined with all book-300 arena runs (20,320 games) places `skill=8` at **`2198 ± 46`** relative to `elo=1320 = 1320`, so we pin `skill=8 = 2200`.

---

## 3. What Moved Elo at 1M — and What Didn't

Before looping, we tested the standard levers on a ~1.04M `8L × d=128, 8H` baseline trained on high-depth (`d >= 20`) Lichess Cloud Eval DB positions:

| Lever tested at ~1M params | Result on single-pass play | Takeaway |
|---|---|---|
| **Muon on 2D block weights** vs. AdamW (100M pos, exact pair) | **+0.73% puzzles** (`74.00% → 74.73%`), −0.028 nats | Clean, free win; keeps layer ranks healthy (see [Write-up 2](02-interpretability.md)). |
| **Lc0 BT4 distillation** (`policytune-332`, top-8 soft policy + WDL) vs. Stockfish MultiPV | Same ceiling (~1849 Elo), **>2× faster convergence** (150M vs. 650M pos) | Dramatically cheaper training, but a 1M unlooped net hits a capacity wall rather than a label-quality wall. |
| **Shape tweaks** (`16H × hd=8`, `10L × d=112`, thin-FFN `10L × ff=80`) | Within `±0.3%` puzzles (`±10 Elo`); thin FFN hurts (`−1.10%`, $p=0.001$) | Minor reshuffles at fixed depth don't move the needle; FFN capacity matters. |
| **DAgger round 1** (125k games vs. self, SF5/8, 9M, BT4 → 3.73M BT4-labelled positions) | **+0 Elo** (51% H2H vs. control; `−0.64%` puzzles, $p=0.003$) | Confirms that 1M unlooped errors are predominantly capacity errors, not distribution-shift errors. |
| **Parameter scaling** (`1.04M → 1.89M → 3.44M → 9.40M`) | **~+60 Elo and +2.8% puzzles per doubling** | Clean power-law scaling across a 9× parameter span. |

### The Parameter Scaling Frontier (Single-Pass, Unlooped)

| Model | Inf Params | Shape | 10k Puzzles | `top_k=3` Pz | Single-Pass Elo | CPU ms/move |
|---|---:|---|---:|---:|---:|---:|
| `ab-8h-muon` | 1.04M | `8L × 128, 8H` | 75.46% | 83.38% | 1849 ± 35 | 3.9 |
| `sz-2m` | 1.89M | `8L × 160, 10H` | 78.30% | 86.14% | 1943 ± 22 | 5.8 |
| `sz-3.5m` | 3.44M | `10L × 192, 12H` | 81.21% | 88.54% | 1990 ± 22 | 9.1 |
| `tx-9m-teacher-c2` *(SF, ~400M)* | 9.40M | `14L × 256, 16H` | **85.98%** | **91.69%** | **2122 ± 24** | 19.5 |

---

## 4. Breaking the 1M Ceiling: Weight-Tied Looping & Relaxed Sharing

Weight-tied looping trades **inference FLOPs for parameter efficiency** by executing the same unique blocks multiple times with learned per-step embeddings:

1. **Strict looping (`lp-8x2`, `lp-8x3`):** Reusing `ab-8h-muon`'s exact 8 blocks 3 times (24 effective layers, still `1.036M` params) jumps **+78 Elo** (`1849 → 1927`, scoring 64% head-to-head against `ab-8h-muon`) and **+1.91% on 10k puzzles** ($p < 0.001$).
2. **Relaxed weight sharing (`lp-8x4r`):** Strict looping starts to saturate past 3 loops because the first visit (reading raw board embeddings) and final visit (projecting into policy/value readouts) fight over the same shared block weights. Adding **zero-initialized per-visit corrections** (`--relax` for RMSNorm + 2D relative bias deltas, plus `--relax-rank 4` for per-visit rank-4 Q/K LoRAs; +10% params total → `1.138M`) on 4 loops (`0-7*4` = 32 effective layers) pushes to:
   - **78.57% 10k puzzles** (+1.20% over `lp-8x3`, McNemar $p = 0.0002$)
   - **86.81% `top_k=3` puzzles** (+0.97% over `lp-8x3`, $p = 0.0008$; +0.67% over `1.89M` `sz-2m`, $p = 0.03$)
   - **1951 ± 33 Elo single-pass** (matching `1.89M` `sz-2m`'s `1943 ± 22` at 60% of the parameters, at ~2.6× CPU latency: `15.2` vs. `5.8 ms/move`).

### Looping Progression at 150M Positions (BT4 Labels, Muon)

| Model | Inf Params | Eff. Depth | Val Top-1 | 10k Puzzles | `top_k=3` Pz | Single-Pass Elo | CPU ms/move |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ab-8h-muon` | 1.035M | 8 | 51.98% | 75.46% | 83.38% | 1849 ± 35 | 3.9 |
| `lp-8x2` | 1.035M | 16 | 52.92% | 76.71% | 85.15% | 1878 | — |
| `lp-8x3` | 1.036M | 24 | 53.64% | 77.37% | 85.84% | 1927 ± 26 | 10.6 |
| **`lp-8x4r`** *(relaxed)* | **1.138M** | **32** | **54.31%** | **78.57%** | **86.81%** | **1951 ± 33** | 15.2 |
| *ref:* `sz-2m` *(unlooped)* | 1.893M | 8 | 53.73% | 78.30% | 86.14% | 1943 ± 22 | 5.8 |

**Important dynamic:** These looped nets do **not** converge to a fixed point — evaluating `lp-8x2` at loop 1/2/3 yields `40.4% / 52.4% / 48.1%` val top-1. Each loop plays a distinct algorithmic role (detailed in [Write-up 2](02-interpretability.md)).

---

## 5. `top_k=3` 1-Ply Value Reranking

Without any tree search, scoring only the policy's top 3 legal moves with the model's own value head (`top_k=3`, 1 root pass + 3 batched child passes) adds roughly **+120 Elo** and **+6–8 puzzle points** across every scale:
- `lp-8x4r`: `78.57% → 86.81%` 10k puzzles.
- `tx-9m-teacher-c2`: `85.98% → 91.69%` 10k puzzles, **2122 → 2249 Elo**.

Margin-gated dynamic reranking (only evaluating children within `delta = 1.0` logit of the top move, with a small policy prior `beta = 0.03`) matches or beats fixed `top_k=3` while cutting forward passes by **35%–43%**.

---

## 6. Sub-1M Scaling: `lp750-7x4r` and the Strict `<1M` Flagship (`lp1m-4x160x8`)

Applying weight-tied looping with relaxed sharing below 1M parameters produces two strong sub-1M points under the exact 150M-position BT4 protocol:

| Model (150M BT4) | Inf (Total) Params | Shape & Sharing | Eff. L | Val Top-1 | 10k Pz (1-pass) | **10k Pz (`k=3`)** | 1-Pass Regret | **`k=3` Regret** | Elo (1-pass) | CPU ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lp750-7x4r` | 0.768M (0.783M) | `7×112, 0-6*4`, Q/K r4 | 28 | 52.88% | 75.23% | 84.68% | — | — | **1893 ± 43** | 13.5 |
| **`lp1m-4x160x8`** | **0.964M (0.984M)** | **`4×160, 0-3*8`, FFN r4** | **32** | **53.98%** | **77.06%** | **86.51%** | **0.0185** (bl 1.8%) | **0.0130** (bl 0.9%) | *pending* | 16.2 |
| *ref:* `ab-8h-muon` | 1.035M (1.052M) | `8×128` unlooped | 8 | 51.98% | 75.46% | 83.38% | 0.0196 | 0.0150 | 1849 ± 35 | 3.9 |
| *ref:* `lp-8x3` | 1.036M (1.052M) | `8×128 × 3` strict | 24 | 53.64% | 77.37% | 85.84% | 0.0177 | 0.0135 | 1927 ± 26 | 10.6 |
| *ref:* `lp-8x4r` | 1.138M (1.154M) | `8×128, 0-7*4`, Q/K r4 | 32 | 54.31% | 78.57% | 86.81% | 0.0179 | — | 1951 ± 33 | 15.2 |
| *ref:* `sz-2m` | 1.893M (1.913M) | `8×160` unlooped | 8 | 53.73% | 78.30% | 86.14% | 0.0173 | 0.0134 | 1943 ± 22 | 5.8 |

- **`lp750-7x4r` (`0.77M`) beats the unlooped 1M baseline by +44 Elo** (`1893` vs. `1849`) and +1.30% on `top_k=3` puzzles (`84.68%` vs. `83.38%`) at 74% of its parameters.
- **`lp1m-4x160x8` (`0.964M` inf / `0.984M` total, strictly `< 1.000M` even including the training-only reply head):** Inspired directly by our interpretability diagnosis ([Write-up 2](02-interpretability.md)), it pairs a wider `d=160` residual stream with 8 loops and **FFN-only** rank-4 LoRA relaxation (`--relax-rank 0 --relax-ffn-rank 4`). It surpasses both `1.89M` `sz-2m` and `1.04M` `lp-8x3` on `val top-1` (`53.98%`), `top_k=3` puzzles (**86.51%**, `2200+`: 48.2%), and `top_k=3` regret (**0.0130**, 0.9% blunders), landing within `0.30%` of `1.14M` `lp-8x4r`'s `86.81%` `top_k=3` puzzles.
- **Open question for `v0.2`:** `lp1m-4x160x8` stayed right next to `lp-8x4r` on `val top-1` (`−0.33%`), `val MAE` (`+0.0005`), and `top_k=3` puzzles (`−0.30%`), yet trailed by `−1.51%` on 1-pass puzzles (`77.06%` vs. `78.57%`) after trailing by only `−0.47%` at 50M. Comparing `4×160×8` (FFN LoRA) against `8×128×4` (Q/K LoRA) is a prime target for our next interpretability pass.
