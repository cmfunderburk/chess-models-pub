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

## 6. Next Milestone: Strict `<1M` & Interp-Driven Looped Architectures

Informed directly by our interpretability work ([Write-up 2](02-interpretability.md)), our next milestone targets **strict `< 1.000M` total parameters** (including the training-only reply head) and **wider looped cores**:
- **50M preview (`sub1m-6x128x6`, `0.969M` inf / `0.985M` total, 36 effective layers with Q/K + FFN LoRA relaxation):** Already matches `1.138M` `sc-relax4` on 1-pass regret (`0.0203` vs. `0.0202`) and beats it on `top_k=3` regret (`0.0144` vs. `0.0147`, 1.0% blunders) with 15% fewer parameters.
- **Wide looped core (`5×160` × 5 loops = 25L, `1.124M`):** Clean Pareto win over `8×128` × 4 loops (32L, `1.138M`) at 50M positions — 20% faster, fewer params, `+0.90%` on `top_k=3` puzzles ($p = 0.0025$), `+13 Elo` H2H single-pass.

Once the full 150M-position runs and arena ladders complete, their checkpoints and calibrated ratings will be added to [MODELS.md](../MODELS.md).
