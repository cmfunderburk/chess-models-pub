# FROM THE (HUMAN) AUTHOR

I was curious: how strong could a "small" (~1M param), "searchless" chess model be, and what might I be able to learn about transformers from doing some mech interp work on such small models? So I ("I" -- Neon/Opus did most of the heavy lifting) trained several variations on a ~1M parameter model, using DeepMind's 10,000 puzzles as an explicit test set, and an arena with Stockfish and other models as a more general test/ELO estimate. Note that these ELO estimates are only *internally* consistent.

It turned out 1M parameter transformers can be very strong quite trivially. So I kept exploring, and here we are. The repo has only a few headline models -- looped transformers, primarily, and their similarly-sized unlooped counterparts for comparison. Others were created along the way -- each an experiment in how various approaches impact final capabilities. Since they exist anyway and may be of interest in their own right, it seems natural to include some them and some discussion of them. Thus, you'll see them mentioned throughout the documents, and can find them in the repo -- for the most part, they're *tiny* models, so they're not wasting much space!

### FROM HERE ON OUT, ASSUME THE WRITING IS LLM GENERATED UNLESS EXPLICITLY NOTED BY A MARKDOWN ALERT

> [!NOTE]
> Like this.
>
> Hi -- it's me, Chris, repo owner and human being.
>
> Despite being LLM generated, the following has information you may find useful here. For example: how the models were trained, various intermediary and final statistics, how to use them with your software, etc.
>
> If you'd rather avoid LLM writing, you'll unfortunately have to wait until I find the time to write up my own version. Sorry!

------------

# Searchless Chess Transformers

**How strong can a ~1M-parameter single-pass neural network play chess — and what circuits actually form inside it?**

This repository publishes the **`v0.1.0`** checkpoints, mechanistic interpretability studies, playable engines (UCI + GUI), and reproducible training/evaluation code from our searchless chess transformer research. Every model plays chess in a **single forward pass** over 64 square tokens — no tree search, no MCTS, no alpha-beta — yet reaches **1951 Elo** (78.57% on DeepMind's 10,000-puzzle benchmark) at **1.14M parameters** (~15 ms/move on one CPU thread), **77.06% single-pass / 86.51% `top_k=3` puzzles** strictly **under 1M total parameters** (`0.964M` inference / `0.984M` total), and **2122 Elo** (85.98% puzzles) at **9.40M parameters**.

---

## Headline Results (`v0.1.0`)

All numbers below are **single-pass** (one forward pass per move, no search) unless marked `top_k=3` (1-ply value reranking of the policy's top 3 moves). Elo is a combined Bradley-Terry fit over 24,800+ games on the committed 300-position opening book ([data/books/lichess-p10-14-300.epd](data/books/lichess-p10-14-300.epd)) anchored at `stockfish:skill=8 = 2200` (50 ms/move). CPU latency is single-threaded (`OMP_NUM_THREADS=1`, Ryzen 7 5800X3D).

| Model | Inf Params | Eff. Depth | 10k Puzzles | `top_k=3` Pz | Single-Pass Elo | CPU ms/move |
|---|---:|---:|---:|---:|---:|---:|
| `tx-9m-teacher-c2` *(SF d20+, ~400M pos)* | 9.40M | 14 | **85.98%** | **91.69%** | **2122 ± 24** | 19.5 |
| `sz-3.5m` *(BT4, 150M pos)* | 3.44M | 10 | 81.21% | 88.54% | 1990 ± 22 | 9.1 |
| **`lp-8x4r`** *(BT4, 150M; 8×128 × 4 loops, Q/K r4)* | **1.14M** | **32** | **78.57%** | **86.81%** | **1951 ± 33** | 15.2 |
| `sz-2m` *(BT4, 150M; matched-Elo width pair)* | 1.89M | 8 | 78.30% | 86.14% | 1943 ± 22 | 5.8 |
| `lp-8x3` *(BT4, 150M; 8×128 × 3 loops, strict)* | 1.04M | 24 | 77.37% | 85.84% | 1927 ± 26 | 10.6 |
| **`lp1m-4x160x8`** *(BT4, 150M; `<1M` total, 4×160 × 8 loops, FFN r4)* | **0.96M** | **32** | **77.06%** | **86.51%** | *arena pending* | 16.2 |
| `lp750-7x4r` *(BT4, 150M; 7×112 × 4 loops, Q/K r4)* | **0.77M** | **28** | 75.23% | 84.68% | **1893 ± 43** | 13.5 |
| `ab-8h-muon` *(BT4, 150M; 8×128 unlooped baseline)* | 1.04M | 8 | 75.46% | 83.38% | 1849 ± 35 | 3.9 |
| *ref:* Lc0 BT4 `policytune-332` *(teacher)* | 184M | 15 | 94.07% | — | 2386 ± 43 | GPU only |

---

## Key Findings

### 1. Scaling & Weight-Tied Looping ([Write-up 1 →](writeups/01-scaling-and-looping.md))
- **Parameters dominate standard levers.** Each doubling of parameters adds ~60 Elo and ~2.8 puzzle points. At 1M parameters, teacher choice (Lc0 BT4 vs. Stockfish), minor architecture reshuffles, and 125k-game DAgger each moved single-pass Elo by ≤ 10 points.
- **Weight-tied looping breaks the 1M ceiling.** Running the same 8 blocks 3 times (`lp-8x3`) gains **+78 Elo** over a single pass (`ab-8h-muon`). Running 4 loops with zero-initialized per-visit corrections (`--relax --relax-rank 4`, +10% params) yields `lp-8x4r` (**1951 Elo**, +1.20 puzzle points over `lp-8x3`, $p = 0.0002$), matching an unlooped `1.89M` network (`sz-2m`) at 60% of the parameters. Even at **0.77M** parameters, looped `lp750-7x4r` reaches **1893 Elo** (+44 Elo over the 1.04M unlooped baseline).
- **Strict `<1M` flagship (`lp1m-4x160x8`, `0.964M` inf / `0.984M` total):** Driven directly by our interpretability diagnosis (wider `d=160` residual stream + FFN-only LoRA relaxation to avoid deep-loop Q/K instability), `4×160` looped `8×` beats both `1.89M` `sz-2m` and `1.04M` `lp-8x3` on `val top-1` (`53.98%`), `top_k=3` puzzles (**86.51%**, `2200+`: 48.2%), and `top_k=3` regret (**0.0130**, 0.9% blunders).
- **Minimal 1-ply value reranking (`top_k=3`) adds ~120 Elo** without tree search: `tx-9m-teacher-c2` reaches **91.69% puzzles / 2249 Elo** and `lp-8x4r` reaches **86.81% puzzles**.

### 2. Mechanistic Interpretability ([Write-up 2 →](writeups/02-interpretability.md))
Because chess has exact symbolic ground truth over 64 square tokens and our suite includes single-variable controlled checkpoints (AdamW vs. Muon, unlooped vs. 2×/3×/4× looped, width vs. depth at matched Elo), we can inspect what these networks actually compute:
- **Muon prevents boundary rank collapse.** On an exact controlled pair (`tx-1m-deep-8h` vs. `tx-1m-deep-8h-muon`), Muon nearly **doubles** Layer 0 `Wq`/`Wv` effective rank (`0.255 → 0.466`), cuts inter-head QK redundancy ~3×, and outperforms AdamW across every matrix.
- **2D relative bias learns chess geometry from scratch.** 65%–72% of `15×15` relative-bias energy concentrates on chess rays and knight jumps (vs. 28.9% uniform), with +0.92–0.97 left–right symmetry and directional pawn-capture asymmetry.
- **Loop 1 solves 1-ply board state; Loops 2–4 compute multi-ply lookahead.** Linear probes hit `>0.997` ROC-AUC on attacks, hanging pieces, and pins by Loop 1, while best-move and 2-ply opponent-reply probes climb monotonically through Loop 4 (`step 32`).
- **Causal patching of blunder avoidance reveals a distributed FFN backbone circuit — and predicts better architectures.** Patching Expected-Regret fine-tuned checkpoints back into `lp-8x4r` shows `pol_head` explains only 1%–6% of blunder fixes while the shared backbone explains 75%–79%, led by **FFNs** and **blocks 4–7**. Adding per-visit FFN LoRA relaxation (`--relax-ffn-rank 4`) eliminates the final-block readout bottleneck and lifts effective rank (`37.0 → 45.3`), while dropping Q/K LoRAs fixes deep-loop (`8×`) explosion and unlocks stable `<1M` `4×160×8` training.

---

## Quickstart

### Install

```sh
uv sync                  # core: inference, UCI engine, puzzles, arena, training
uv sync --extra ui       # optional: pygame-ce interactive GUI
```

### Download `v0.1.0` checkpoints

```sh
# List all 11 curated models, metrics, and sizes
uv run python scripts/download_models.py --list

# Fetch the flagship frontier suite (or pick individual IDs like `lp-8x4r` or `lp1m-4x160x8`)
uv run python scripts/download_models.py --group frontier
```

*(See [MODELS.md](MODELS.md) for the complete model catalog, controlled interpretability pairs, SHA-256 checksums, and GitHub Releases / Hugging Face Hub mirrors.)*

### Play as a UCI engine (CuteChess, En Croissant, BanksiaGUI, lichess-bot)

```sh
uv run chess-uci --model lp-8x4r --device cpu
uv run chess-uci --model lp1m-4x160x8 --device cpu --top-k 3   # strict <1M with 1-ply value rerank
```

### Play in the interactive GUI

```sh
uv run --extra ui chess-play --black transformer:model=lp-8x4r,device=cpu
```

### Reproduce the DeepMind 10,000-puzzle benchmark

```sh
uv run python scripts/download_puzzles.py
uv run chess-puzzles transformer:model=lp-8x4r,device=cpu
uv run chess-puzzles transformer:model=lp1m-4x160x8,top_k=3,device=cpu
```

### Run an arena match against Stockfish

```sh
uv run chess-arena transformer:model=lp-8x4r,device=cpu stockfish:skill=8 \
    --book data/books/lichess-p10-14-300.epd --openings 40 --seed 0 \
    --movetime 0.05 --anchor stockfish:skill=8 --anchor-rating 2200
```

---

## Documentation & Layout

- **[MODELS.md](MODELS.md)** — `v0.1.0` model zoo, exact architectures, controlled interpretability pairs, checksums, and hosting details.
- **[writeups/01-scaling-and-looping.md](writeups/01-scaling-and-looping.md)** — Parameter frontier, BT4 teacher distillation, weight-tied looping + relaxed sharing, sub-1M scaling, DAgger, and Elo calibration.
- **[writeups/02-interpretability.md](writeups/02-interpretability.md)** — Weight anatomy (AdamW vs. Muon, 2D chess geometry, relaxed deltas), looping dynamics, concept probes, blunder autopsy, causal patching, and sub-1M stability diagnosis.
- **[writeups/03-reproducibility.md](writeups/03-reproducibility.md)** — End-to-end training & evaluation guide (Lichess Eval DB sharding, BT4 labeling, Muon training, arena calibration).

```text
├── models/manifest.json          machine-readable v0.1.0 checkpoint catalog + SHA-256 hashes
├── writeups/                     public technical essays & reproducibility guide
├── data/books/                   committed CC0 300-position balanced opening book
├── scripts/                      model & puzzle download helpers
├── src/chess_platform/
│   ├── nn/                       64-square Policy+Value transformer, move codec, Lc0/BT4 loader
│   ├── engines/                  Engine protocol, TransformerBot, Lc0Bot, UCI client, registry
│   ├── uci_server.py             `chess-uci` standard UCI server
│   ├── eval/                     DeepMind 10k-puzzle benchmark & Stockfish game auditor
│   ├── arena/                    parallel round-robin runner & Bradley-Terry Elo fitter
│   ├── train/                    Eval DB sharder, BT4 labeler, DAgger, Muon trainer
│   └── ui/                       optional pygame-ce interactive board
└── tests/                        pytest suite (Stockfish tests skip cleanly if absent)
```

---

## License & Provenance

- **Code:** GPL-3.0-or-later (see [LICENSE](LICENSE)), matching [python-chess](https://github.com/niklasf/python-chess). Piece SVGs are Colin M. L. Burnett's set as bundled in `python-chess`.
- **Training data:** Positions and Stockfish evaluations come from the [Lichess Cloud Eval DB](https://database.lichess.org/#evals) (CC0). Every training shard strictly excludes all 10,000 DeepMind test puzzle positions and their full source PGNs.
- **Distillation teacher:** BT4-distilled checkpoints (`ab-*`, `lp*`, `sz-*`) use policy/WDL targets from Leela Chess Zero's open-weights `BT4-1024x15x32h-swa-6147500-policytune-332` network (`tx-9m-teacher-c2`, `tx-1m-deep-8h`, and `tx-1m-deep-8h-muon` are trained purely on Stockfish d20+ Lichess Eval DB labels).
