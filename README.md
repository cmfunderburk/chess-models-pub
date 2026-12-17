# FROM THE (HUMAN) AUTHOR

I was curious: how strong could a "small" (~1M param), "searchless" chess model be, and what might I learn about transformers from doing some mech interp work on them? So I ("I" -- Neon/Opus did most of the heavy lifting) trained several variations on a ~1M parameter model, using DeepMind's 10,000 puzzles as an explicit test set, and an arena with Stockfish and other models as a more general test/ELO estimate.

It turned out 1M parameter transformers can be very strong quite trivially. So I kept exploring, and here we are. Though, note: ELO estimates are only *internally* consistent.

The repo has only a few headline models -- looped transformers, primarily, and their similarly-sized unlooped counterparts. Others were created along the way -- each an experiment in how various approaches impact final capabilities. Since they exist anyway and may be of interest in their own right, it seems natural to include some them and some discussion of them. Thus, you'll see them mentioned throughout the documents, and can find them in the repo -- for the most part, they're *tiny* models, so they're not wasting much space!

### FROM HERE ON OUT, ASSUME THE WRITING IS LLM GENERATED UNLESS EXPLICITLY NOTED BY A MARKDOWN ALERT

> [!NOTE]
> Like this.
>
> Hi -- it's me, Chris, repo owner and human being.
>
> Despite being LLM generated, the following has information you may find useful here. For example: how the models were trained, various intermediary and final statistics, how to use them with your software, etc. I've reviewed it all, but much is still open to change as I continue working here.
>
> If you'd rather avoid LLM writing, you'll unfortunately have to wait until I find the time to write up my own version. Sorry!

------------

# Searchless Chess Transformers

How compressible is chess in a neural network that evaluates each board in a single forward pass, and what circuits form inside compressed chess models? This repository releases pretrained checkpoints, playable engines, evaluation benchmarks, and mechanistic interpretability studies for a family of compact 64-square Policy+Value transformers ranging from 0.77M to 9.40M parameters. Without tree search, a relaxed weight-tied looped transformer strictly under 1M total parameters reaches 1941 Elo (77.1% single-pass and 86.5% one-ply `top_k=3` on DeepMind's 10,000-puzzle benchmark), matching an unlooped 1.9M network. Fine-tuning the same sub-1M model with pure outcome Proximal Policy Optimization (PPO) raises single-pass play to 1971 Elo, while post-training quantization remains lossless down to 6 bits (0.70 MB to 0.83 MB on disk).

<p align="center">
  <img src="figures/fig01_compression_frontier.png" width="100%" alt="Compression frontier of searchless chess transformers across parameters and bytes">
</p>
<p align="center">
  <sub><strong>Figure 1. Compression frontier of searchless chess transformers.</strong> <strong>(a)</strong> Single-pass Arena Elo against inference parameters across 41,800 book-300 games (<code>stockfish:skill=8 = 2200</code>). Unlooped supervised models follow a clean log-linear trend from 1.0M to 184M Lc0 BT4. Weight-tied looping shifts the frontier upward by about 90 Elo at 1M parameters (<code>0.96M</code> <code>lp1m-4x160x8</code> at 1941 Elo; <code>1.14M</code> <code>lp-8x4r</code> at 1947 Elo), matching a 2× larger unlooped model, and pure outcome PPO (<code>rl-lp1m-sp2</code>, <code>0.96M</code>) reaches 1971 ± 28 Elo. <strong>(b)</strong> DeepMind 10k single-pass puzzle accuracy against weight footprint under post-training quantization (FP16 to INT4). Every model stays lossless down to INT6 (about 0.75 bytes per parameter), where 1.14M looped <code>lp-8x4r</code> (0.83 MB, 78.8%) outperforms 3.4M unlooped <code>sz-3.5m</code> at INT4 (1.75 MB, 76.8%) in less than half the bytes.</sub>
</p>

## Relaxed Weight-Tied Looping

At 1M parameters, unlooped transformers hit a capacity wall that better teacher labels, minor shape changes, and DAgger barely move. Reusing a small stack of blocks multiple times with zero-initialized per-visit corrections (RMSNorm scales, 2D relative bias offsets, and rank-4 feed-forward LoRA adapters) trades inference compute for parameter efficiency without forcing every pass to share identical readout weights.

<p align="center">
  <img src="figures/fig02_relaxed_looping.png" width="100%" alt="Relaxed weight-tied looping architecture and PyTorch block update">
</p>
<p align="center">
  <sub><strong>Figure 2. Relaxed weight-tied looping architecture and forward pass.</strong> <strong>(a)</strong> Unrolled view of the sub-1M flagship (4 shared blocks of width 160 executed 8 times, 0.96M inference parameters, 32 effective layers). Visit 1 uses shared base weights only to compute 1-ply board geometry, whereas visits 2 through 8 apply per-visit corrections. <strong>(b)</strong> Exact 12-line PyTorch block update, with shaded lines marking the zero-initialized per-visit corrections (+6% parameters).</sub>
</p>

## Headline Results

Every flagship model is measured under two readouts: single-pass policy selection (what the network can foresee in one forward pass) and `top_k=3` (scoring the policy's top three legal moves with the value head, testing one-ply recognition without tree search). Arena Elo is a combined Bradley-Terry fit over 41,800 games on the committed 300-opening book ([data/books/lichess-p10-14-300.epd](data/books/lichess-p10-14-300.epd)), anchored at `stockfish:skill=8 = 2200` at 50 ms per move. CPU latency is single-threaded (`OMP_NUM_THREADS=1`, Ryzen 7 5800X3D).

| Model | Inf Params | Eff. Depth | 10k Puzzles | `top_k=3` Pz | Single-Pass Elo | CPU ms/move |
|---|---:|---:|---:|---:|---:|---:|
| `tx-9m-teacher-c2` | 9.40M | 14 | 86.0% | 91.7% | 2126 ± 24 | 19.5 |
| `sz-3.5m` | 3.44M | 10 | 81.2% | 88.5% | 2000 ± 18 | 9.1 |
| `rl-lp1m-sp2` *(PPO, staged v0.2)* | 0.96M | 32 | 76.5% | 84.7% | 1971 ± 28 | 16.2 |
| `lp-8x4r` *(looped, Q/K r4)* | 1.14M | 32 | 78.6% | 86.8% | 1947 ± 18 | 15.2 |
| `sz-2m` *(unlooped width pair)* | 1.89M | 8 | 78.3% | 86.1% | 1942 ± 17 | 5.8 |
| `lp1m-4x160x8` *(`<1M`, FFN r4)* | 0.96M | 32 | 77.1% | 86.5% | 1941 ± 20 | 16.2 |
| `lp750-7x4r` *(looped, Q/K r4)* | 0.77M | 28 | 75.2% | 84.7% | 1899 ± 24 | 13.5 |
| `ab-8h-muon` *(unlooped baseline)* | 1.04M | 8 | 75.5% | 83.4% | 1849 ± 19 | 3.9 |
| *ref:* Pawn (`d3xvn/pawn`) | 0.94M | — | 74.6% | 80.1% | 1838 ± 26 | — |
| *ref:* Lc0 BT4 (`policytune-332`) | 184M | 15 | 94.1% | — | 2415 ± 32 | GPU only |
| *ref:* DeepMind `searchless-270m` | 270.7M | 16 | 94.2% *(all)* | — | 2424 ± 41 *(all)* | GPU only |

See [MODELS.md](MODELS.md) for the complete checkpoint catalog, controlled interpretability pairs, SHA-256 checksums, and release hosting details.

## Research Write-Ups

The project findings are organized into three essays and a reproducibility guide:

1. **[Scaling, Looping, and Outcome RL](writeups/01-scaling-looping-and-rl.md)** covers the parameter scaling frontier, negative results at 1M parameters (DAgger, shape tweaks, and 1-ply Expert Iteration), relaxed weight-tied looping, and why pure outcome PPO gains +30 to +39 Elo through endgame steering.
2. **[Mechanistic Interpretability](writeups/02-interpretability.md)** examines single-variable controlled checkpoints: how Muon prevents boundary rank collapse, emergent 2D chess geometry in learned attention biases, algorithmic phases across loops, blunder causal patching, and how those diagnoses predicted feed-forward LoRA relaxation.
3. **[Compression and Representation](writeups/03-compression-and-knowledge.md)** investigates how far chess compresses in bits and lookahead: the universal INT6 lossless floor, 11.7× to 20.5× parameter leverage from combining looping with one-ply lookahead, a 3-seed ensemble proof that 1M is capacity-bound, difficulty-controlled Foresight vs. Recognition across 270× scale, and anti-nested endgame failure cases.
4. **[Reproducibility Guide](writeups/04-reproducibility.md)** documents environment setup, dataset sharding, BT4 teacher labeling, training recipes, arena calibration, and figure regeneration.

## Quickstart

Install dependencies with `uv` (add `--extra ui` for the optional pygame-ce board):

```sh
uv sync
uv sync --extra ui
```

List and download the `v0.1.0` checkpoints:

```sh
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py --group frontier
```

Run any model as a standard Universal Chess Interface (UCI) engine in CuteChess, En Croissant, BanksiaGUI, or lichess-bot, or play against it in the local GUI:

```sh
uv run chess-uci --model lp1m-4x160x8 --device cpu
uv run chess-uci --model lp1m-4x160x8 --device cpu --top-k 3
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
├── data/books/                   committed CC0 300-position balanced opening book
├── scripts/                      checkpoint and puzzle download helpers
├── src/chess_platform/
│   ├── nn/                       64-square Policy+Value transformer, move codec, Lc0 loader
│   ├── engines/                  Engine protocol, TransformerBot, Lc0Bot, UCI client, registry
│   ├── uci_server.py             `chess-uci` standard UCI server
│   ├── eval/                     DeepMind 10k-puzzle benchmark and Stockfish game auditor
│   ├── arena/                    parallel round-robin runner and Bradley-Terry Elo fitter
│   ├── train/                    Eval DB sharder, BT4 labeler, DAgger, Muon trainer
│   └── ui/                       optional pygame-ce interactive board
└── tests/                        pytest suite (Stockfish tests skip when binary is absent)
```

## License and Provenance

Code is released under GPL-3.0-or-later (see [LICENSE](LICENSE)), matching [python-chess](https://github.com/niklasf/python-chess). Piece SVGs are Colin M. L. Burnett's set as bundled in `python-chess`. Training positions and Stockfish evaluations come from the [Lichess Cloud Eval DB](https://database.lichess.org/#evals) (CC0), with every DeepMind test puzzle position and its full source PGN strictly excluded. BT4-distilled checkpoints use soft policy and Win-Draw-Loss (WDL) targets from Leela Chess Zero's open-weights `BT4-1024x15x32h-swa-6147500-policytune-332` network, while `tx-9m-teacher-c2`, `tx-1m-deep-8h`, and `tx-1m-deep-8h-muon` train purely on Stockfish depth-20+ evaluations.
