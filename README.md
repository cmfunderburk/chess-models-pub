# Searchless Chess Transformers

> **Authorship & Verification Note:** Coding and write-up drafting were heavily assisted by Claude and Gemini agents under my direction and review. Benchmark numbers and figures come from saved evaluation runs, which are not included in this repository. Much is still open to change as I continue working here.

How compressible is chess in a neural network that evaluates each board in a single forward pass, and what circuits form inside compressed chess models? This repository releases 15 pretrained checkpoints and a 9.1 MB 6-bit copy of the largest, playable engines, evaluation benchmarks, and mechanistic interpretability studies for a family of compact 64-square Policy+Value transformers ranging from 0.77M to 11.48M parameters. Without tree search, a relaxed weight-tied looped transformer strictly under 1M total parameters (`lp1m-4x160x8`) reaches 1943 Elo (1975 Elo after pure outcome PPO, `rl-lp1m-sp2`), matching an unlooped 1.9M network while quantizing near-losslessly to 6 bits (0.74 MB of weights). Scaling the same relaxed looping design to 3.39M parameters (`lp3.5m-6x256x4`) adds +100 Elo over a parameter-matched unlooped model (`62.3%` head-to-head over 200 games, `z = 4.6`; `2105` single-pass, **`2224` `top_k=3`**, about level with `stockfish:skill=8`), and pure outcome PPO (`rl-lp3.5m-sp`) lifts single-pass play to **`2148 ± 30` Elo**. Scaling further to 11.48M parameters (`lp12m-6x448x4-c500m`, stacking `Q(s, a)`, `residual_decay`, `MuonPlus`, and castling-free horizontal mirroring over a 500M + 40M WSD schedule) reaches **`90.4%` single-pass (`91.1%` with 0-ply `q_blend=0.50`) and `95.2%` with `top_k=3 + q_blend=0.15`** on DeepMind's 10,000-puzzle benchmark — surpassing both DeepMind's 270.7M all-moves model (`94.2%`, 23.6× larger) and 184M Lc0 BT4 single-pass (`94.1%`, 16× larger) — and reaches **`2216 ± 33` Elo single-pass (clearing `stockfish:skill=8`) / `2378 ± 31` Elo with `top_k=3`** across 60,692 book-300 games on the combined ladder (within 1σ of DeepMind 270M at `2395 ± 19` and Lc0 BT4 at `2404 ± 18`, though slightly behind both in the 600-game direct matches below). Rounded to 6 bits, the same net is a **9.1 MB file** that still scores `95.2%` and plays level with full precision.

**[Explore the interactive essay](https://cmfunderburk.github.io/chess-models-pub/)** to watch these networks think, one loop at a time.

<p align="center">
  <img src="figures/fig01_compression_frontier.png" width="100%" alt="Compression frontier of searchless chess transformers across parameters and bytes">
</p>
<p align="center">
  <sub><strong>Figure 1. Compression frontier of searchless chess transformers.</strong> <strong>(a)</strong> Single-pass Arena Elo against inference parameters across 60,692 book-300 games (<code>stockfish:skill=8 = 2200</code>). Unlooped supervised models follow a clean log-linear trend from 1.0M to 184M Lc0 BT4. Weight-tied looping shifts the frontier upward by ~90–100 Elo across 1M (<code>0.96M</code> <code>lp1m-4x160x8</code> at 1943 Elo; <code>1.14M</code> <code>lp-8x4r</code> at 1948 Elo), 3.4M (<code>lp3.5m-6x256x4</code> at 2105 Elo), and 11.5M (<code>lp12m-6x448x4-c500m</code> at 2216 ± 33 single-pass and 2378 ± 31 with <code>top_k=3</code>), while pure outcome PPO lifts 0.96M to 1975 Elo and 3.39M to 2148 ± 30 Elo (roughly level with 9.4M unlooped <code>tx-9m</code> at 2127 ± 17). <strong>(b)</strong> DeepMind 10k single-pass puzzle accuracy against weight footprint under post-training quantization (FP16 to INT4). Every model stays near-lossless down to INT6 (about 0.75 bytes per parameter; ≤0.6 pp drop), where 1.14M looped <code>lp-8x4r</code> (0.87 MB, 78.8%) outperforms 3.4M unlooped <code>sz-3.5m</code> at INT4 (1.83 MB, 76.8%) in less than half the bytes.</sub>
</p>

## Relaxed Weight-Tied Looping

At 1M parameters, unlooped transformers hit a plateau that better teacher labels, minor shape changes, and DAgger barely move. Reusing a small stack of blocks multiple times with zero-initialized per-visit corrections (RMSNorm scales, 2D relative bias offsets, and rank-4 feed-forward LoRA adapters) trades inference compute for parameter efficiency without forcing every pass to share identical readout weights.

<p align="center">
  <img src="figures/fig02_relaxed_looping.png" width="100%" alt="Relaxed weight-tied looping architecture and PyTorch block update">
</p>
<p align="center">
  <sub><strong>Figure 2. Relaxed weight-tied looping architecture and forward pass.</strong> <strong>(a)</strong> Unrolled view of the sub-1M flagship (4 shared blocks of width 160 executed 8 times, 0.96M inference parameters, 32 effective layers). Visit 1 uses shared base weights only to compute 1-ply board geometry, whereas visits 2 through 8 apply per-visit corrections. <strong>(b)</strong> Exact 12-line PyTorch block update, with shaded lines marking the zero-initialized per-visit corrections (+6% parameters).</sub>
</p>

## Headline Results

Every flagship model is measured under two readouts: single-pass policy selection (what the network can foresee in one forward pass) and `top_k=3` (scoring the policy's top three legal moves with the value head, testing one-ply recognition without tree search). Arena Elo is a combined Bradley-Terry fit over 60,692 games on the committed 300-opening book ([data/books/lichess-p10-14-300.epd](data/books/lichess-p10-14-300.epd)), anchored at `stockfish:skill=8 = 2200` at 50 ms per move (these Elo estimates are only *internally* consistent). CPU latency is single-threaded (`OMP_NUM_THREADS=1`, Ryzen 7 5800X3D).

| Model | Inf Params | Eff. Depth | 10k Puzzles | `top_k=3` Pz | Single-Pass Elo | `top_k=3` Elo | CPU ms/move |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`lp12m-6x448x4-c500m`** *(11.5M looped, 540M WSD)* | **11.48M** | **24** | **90.4%** *(91.1% `q.5`)* | **95.2%** *(95.2% raw)* | **2216 ± 33** *(2213 `q.5`)* | **2378 ± 31** | 65.9 |
| **`rl-lp3.5m-sp`** *(3.4M looped + PPO)* | **3.39M** | **24** | 82.2% | 89.8% | **2148 ± 30** | — | 43.8 |
| `tx-9m-teacher-c2` *(unlooped)* | 9.40M | 14 | 86.0% | 91.7% | 2127 ± 17 | 2258 ± 22 | 19.5 |
| **`lp3.5m-6x256x4`** *(3.4M looped, FFN r4)* | **3.39M** | **24** | **83.7%** | **91.0%** | **2105 ± 23** | **2224 ± 48** | 43.8 |
| `sz-3.5m` *(unlooped control)* | 3.44M | 10 | 81.2% | 88.5% | 2001 ± 17 | 2161 ± 48 | 9.1 |
| **`rl-lp1m-sp2`** *(`<1M` looped + PPO)* | **0.96M** | **32** | 76.5% | 84.7% | **1975 ± 22** | ~2045 | 16.2 |
| `lp-8x4r` *(looped, Q/K r4)* | 1.14M | 32 | 78.6% | 86.8% | 1948 ± 17 | ~2060 | 15.2 |
| `sz-2m` *(unlooped width pair)* | 1.89M | 8 | 78.3% | 86.1% | 1944 ± 16 | ~2040 | 5.8 |
| `lp1m-4x160x8` *(`<1M`, FFN r4)* | 0.96M | 32 | 77.1% | 86.5% | 1943 ± 19 | ~2060 | 16.2 |
| `lp750-7x4r` *(looped, Q/K r4)* | 0.77M | 28 | 75.2% | 84.7% | 1900 ± 24 | — | 13.5 |
| `ab-8h-muon` *(unlooped baseline)* | 1.04M | 8 | 75.5% | 83.4% | 1850 ± 18 | — | 3.9 |
| *ref:* Pawn (`d3xvn/pawn`) | 0.94M | — | 74.6% | 80.1% | 1838 ± 26 | — | — |
| *ref:* Lc0 BT4 (`policytune-332`) | 184M | 15 | 94.1% | — | 2404 ± 18 | 2535 ± 37 | GPU only |
| *ref:* DeepMind `searchless-270m` | 270.7M | 16 | 94.2% *(all)* | — | 2395 ± 19 *(all)* | — | GPU only |

### The 9.1 MB version

`lp12m-6x448x4-c500m-int6` is the largest net with its weights rounded to 6 bits, with no retraining. It has no tree search. With `top_k=3` it does look one move ahead: it scores the board after each of its top three moves.

| | Size | 10k Puzzles | `top_k=3` Pz |
|---|---:|---:|---:|
| Full precision (32-bit) | 46.4 MB | 90.4% | 95.2% |
| **6-bit** | **9.1 MB** | **90.4%** | **95.2%** |
| *ref:* DeepMind `searchless-270m` | 270.7M parameters | — | 94.2% *(all moves)* |

In direct games (600 per pair, `top_k=3`, `q_blend=0.15`, `avoid_repetition=1`, 95% ranges from resampling openings), the 6-bit net scored:

- **+2 Elo (−20 to +23)** against full precision
- **−20 Elo (−41 to +1)** against DeepMind 270M, so it is close but probably slightly behind in games, even though it solves more puzzles
- **−30 Elo (−52 to −8)** against Lc0 BT4 playing from a single pass

The weights are unpacked to 32 bits when loaded, so the file is a smaller download but does not run faster or use less memory. With `top_k=3` it takes about 0.3 seconds per move on one CPU thread (Ryzen 7 5800X3D).

See [MODELS.md](MODELS.md) for the complete checkpoint catalog, controlled interpretability pairs, SHA-256 checksums, and release hosting details.

## Research Write-Ups

The project findings are organized into four essays and a reproducibility guide:

1. **[Scaling, Looping, and Outcome RL](writeups/01-scaling-looping-and-rl.md)** covers the parameter scaling frontier, negative results at 1M parameters, relaxed weight-tied looping at 1M, 3.4M (`lp3.5m-6x256x4`), and 11.5M (`lp12m-6x448x4-c500m`: `95.2%` `top_k=3` puzzles, `91.1%` 0-ply `q.5`, `2378 ± 31` Elo, `2216 ± 33` single-pass across the `240M → 390M → 540M` WSD curve), outcome PPO scaling to 3.4M (`rl-lp3.5m-sp`, `2148 ± 30` Elo), and the pre-12M upgrade screen (`0-ply Q(s, a)`, `MuonPlus`, `hflip`).
2. **[Inside a 1M Looped Chess Transformer](writeups/02-interpretability.md)** examines single-variable controlled 1M checkpoints: how Muon prevents boundary rank collapse, emergent 2D chess geometry in learned attention biases, algorithmic phases across loops, blunder causal patching, and how those diagnoses predicted feed-forward LoRA relaxation.
3. **[Compression and Representation](writeups/03-compression-and-knowledge.md)** investigates how far chess compresses in bits, lookahead, and generalization: the INT6 near-lossless floor, 11.7× to 23.4× parameter leverage from combining looping with one-ply lookahead, a 3-seed ensemble test at 1M, Foresight vs. Recognition across 270× scale, anti-nested endgames, and **Chess960 OOD generalization** (where 3.4M looped ties 9.4M unlooped).
4. **[Looped Dynamics, Binding, and Platonic Geometry](writeups/05-looped-dynamics-binding-and-geometry.md)** extends mechanistic interpretability to 3.4M looped nets: 4-loop quantization resilience vs. 8-loop INT3 bias collapse, causal 3-ply backward induction, True vs. False Refutation controls in SL vs. RL, Loop 2–3 binding-conflict probing (`0.805`–`0.810` AUROC) and Loop-2 recall for candidate-conditioned branching, and **Plato's Key** cross-architecture counterfactual key swaps (`Pawn-1M → lp3.5m` 74–77% whole-board vs. 4.4% random rotation) plus leave-one-out Chess Xenobrane geometry.
5. **[Reproducibility Guide](writeups/04-reproducibility.md)** documents environment setup, dataset sharding, BT4 teacher labeling, training recipes, quantization, and arena calibration.

The analysis scripts behind the interpretability results and figures are not in this repository yet.

## Quickstart

Install dependencies with `uv` (add `--extra ui` for the optional pygame-ce board):

```sh
uv sync
uv sync --extra ui
```

List and download the `v0.1.0` / `v0.2.0` / `v0.3.0` checkpoints:

```sh
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py --group frontier
```

Run any model as a standard Universal Chess Interface (UCI) engine in CuteChess, En Croissant, BanksiaGUI, or lichess-bot, or play against it in the local GUI:

```sh
uv run chess-uci --model lp1m-4x160x8 --device cpu
uv run chess-uci --model lp1m-4x160x8 --device cpu --top-k 3
# the strongest setting: the 9.1 MB net, top three moves, no repeating positions when winning
uv run chess-uci --model lp12m-6x448x4-c500m-int6 --device cpu --top-k 3 --q-blend 0.15 --avoid-repetition
uv run --extra ui chess-play --black transformer:model=lp1m-4x160x8,device=cpu
```

Reproduce the DeepMind 10,000-puzzle benchmark or run a calibrated arena match against Stockfish:

```sh
uv run python scripts/download_puzzles.py
uv run chess-puzzles transformer:model=lp1m-4x160x8,device=cpu
uv run chess-arena transformer:model=lp1m-4x160x8,device=cpu stockfish:skill=8 \
    --book data/books/lichess-p10-14-300.epd --openings 40 --seed 0 \
    --movetime 0.05 --anchor stockfish:skill=8 --anchor-rating 2200
```

## Repository Layout

```text
├── figures/                      publication figures (PNG, SVG, PDF)
├── models/manifest.json          machine-readable checkpoint catalog and SHA-256 hashes
├── writeups/                     technical essays and reproducibility guide
├── docs/                         interactive essay, served by GitHub Pages
├── data/books/                   two 300-position opening books, balanced and unbalanced (CC0)
├── scripts/                      checkpoint and puzzle download helpers
├── src/chess_platform/
│   ├── nn/                       64-square Policy+Value transformer, move codec, quantization, Lc0 loader
│   ├── engines/                  Engine protocol, TransformerBot, PUCT search, Lc0Bot, UCI client, registry
│   ├── uci_server.py             `chess-uci` standard UCI server
│   ├── eval/                     DeepMind 10k-puzzle benchmark and Stockfish game auditor
│   ├── arena/                    parallel round-robin runner and Bradley-Terry Elo fitter
│   ├── train/                    Eval DB sharder, BT4 labeler, DAgger, Muon trainer, PPO self-play
│   └── ui/                       optional pygame-ce interactive board
└── tests/                        pytest suite (Stockfish tests skip when binary is absent)
```

## License and Provenance

Code is released under GPL-3.0-or-later (see [LICENSE](LICENSE)), matching [python-chess](https://github.com/niklasf/python-chess). Piece SVGs are Colin M. L. Burnett's set as bundled in `python-chess`. Training positions and Stockfish evaluations come from the [Lichess Cloud Eval DB](https://database.lichess.org/#evals) (CC0), with every DeepMind test puzzle position and its full source PGN strictly excluded. BT4-distilled checkpoints use soft policy and Win-Draw-Loss (WDL) targets from Leela Chess Zero's open-weights `BT4-1024x15x32h-swa-6147500-policytune-332` network, while `tx-9m-teacher-c2`, `tx-1m-deep-8h`, and `tx-1m-deep-8h-muon` train purely on Stockfish depth-20+ evaluations.
