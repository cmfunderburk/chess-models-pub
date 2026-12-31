# Reproducibility Guide

Everything required to verify published checkpoints, reproduce benchmark numbers, calibrate arena ratings, or train models from scratch is included in this repository. The raw arena results and the analysis scripts behind the interpretability write-ups and figures are not.

## Environment Setup

Install the core package with `uv` (add `--extra ui` for the optional pygame-ce interactive board) and run the unit test suite:

```sh
uv sync
uv sync --extra ui
uv run pytest
```

For Stockfish arena runs or game audits, place a Stockfish binary on `PATH` or set `CHESS_STOCKFISH=/path/to/stockfish`. Stockfish tests skip cleanly when no binary is present.

## Board Encoding and Heads

All models share the lossless 33-byte board encoding in `src/chess_platform/nn/moves.py` and the Pre-RMSNorm SwiGLU transformer in `src/chess_platform/nn/transformer.py`. Each board is vertically mirrored to the side to move, packed into 32 nibble bytes for the 64 squares plus 1 byte for cleaned castling rights and legal en-passant file. On device, each square token sums piece, broadcast castling, spatial en-passant, and learned 64-square positional embeddings. Attention uses `head_dim = 16` with a learned 15×15 2D relative positional bias. The policy head computes a factored `64×64` bilinear score (`Q @ K^T / sqrt(d_pol)`) plus 72 rank-8 underpromotion biases (4,168 moves total, illegal moves masked at inference). The value head attention-pools the 64 squares into a 64-bin HL-Gauss win-probability distribution on `[0, 1]`, paired during training with a zero-inference-cost bilinear opponent-reply head predicting `pv[1]`.

## Evaluating Published Checkpoints

Download DeepMind's 10,000-puzzle test set and curated checkpoints, then evaluate single-pass and one-ply `top_k=3` accuracy:

```sh
uv run python scripts/download_puzzles.py
uv run python scripts/download_models.py lp3.5m-6x256x4 rl-lp3.5m-sp lp1m-4x160x8

uv run chess-puzzles transformer:model=lp3.5m-6x256x4,device=cpu
uv run chess-puzzles transformer:model=lp3.5m-6x256x4,top_k=3,device=cpu
```

Serve any checkpoint over the Universal Chess Interface (UCI) for CuteChess, En Croissant, BanksiaGUI, or lichess-bot (`TopK`, `Loops`, `AvoidRepetition`, and, for nets with a Q head, `QBlend` are exposed via `setoption`):

```sh
uv run chess-uci --model lp3.5m-6x256x4 --device cpu --top-k 3
```

Post-training quantization (`INT6` near-lossless ~0.75 B/param, `INT8`, `INT4`) is implemented in `src/chess_platform/nn/quant.py` and loaded transparently by `load_checkpoint()`. The 6-bit release file was made with:

```sh
uv run python -m chess_platform.nn.quant data/models/lp12m-6x448x4-c500m.pt --bits 6
```

## Arena Calibration

Deterministic neural engines replay identical games on small opening suites. All arena ratings use the committed 300-position balanced Lichess opening book ([data/books/lichess-p10-14-300.epd](../data/books/lichess-p10-14-300.epd), plies 10 to 14, both colours) at 50 ms per move, anchored at `stockfish:skill=8 = 2200`:

```sh
uv run chess-arena \
    transformer:model=lp1m-4x160x8,device=cpu \
    transformer:model=ab-8h-muon,device=cpu \
    stockfish:skill=5 stockfish:skill=8 \
    --book data/books/lichess-p10-14-300.epd --openings 40 --seed 0 \
    --movetime 0.05 --anchor stockfish:skill=8 --anchor-rating 2200

uv run chess-ratings runs/arena/*/results.jsonl \
    --anchor stockfish:skill=8 --anchor-rating 2200
```

At 50 ms per move, Stockfish's `UCI_Elo` labels track the floor (`elo=1320`, `elo=1500 → 1505`) but compress above 1800 (`elo=2100 → 1853`). By contrast, `stockfish:skill=8` reaches its internal depth limit inside 50 ms, making it invariant to CPU load. A 6,480-game Stockfish-only bridge ladder (`elo=1320` through `elo=2100` to `skill=5..8`) combined with our book-300 runs places `skill=8` at 2198 ± 46 relative to `elo=1320 = 1320`, motivating the fixed `skill=8 = 2200` anchor. Anchored numbers form a consistent internal scale and are not human or CCRL Elo.

## Training from Scratch

Download `lichess_db_eval.jsonl.zst` from [database.lichess.org/#evals](https://database.lichess.org/#evals) (`zstd` required on `PATH`), download `puzzles.csv` first so every test puzzle position and source PGN is excluded, and build 128 i.i.d. binary shards plus `valid.bin` (~100k positions):

```sh
uv run python scripts/download_puzzles.py
uv run python -m chess_platform.train.eval_db \
    data/datasets/lichess_db_eval.jsonl.zst \
    --out data/datasets/eval-d20-full \
    --min-depth 20 --shards 128 --workers 12
```

For faster convergence via BT4 distillation, export Leela Chess Zero's `BT4-1024x15x32h-swa-6147500-policytune-332` weights to `.npz` (see `src/chess_platform/nn/lc0_net.py`) and generate sidecar labels on shards 0 through 9 (~30.8M positions) plus `valid.bin`:

```sh
uv run python -m chess_platform.train.bt4_labels \
    --data data/datasets/eval-d20-full \
    --out data/datasets/eval-d20-full-bt4 \
    --weights data/models/BT4-1024x15x32h-swa-6147500-policytune-332.weights.npz \
    --shards 0-9 --valid
```

Train the unlooped baseline (`ab-8h-muon`), the 4-loop Q/K-relaxed model (`lp-8x4r`), the strict sub-1M 8-loop FFN-relaxed flagship (`lp1m-4x160x8`), or the Stockfish-only Muon comparison arm (`tx-1m-deep-8h-muon`):

```sh
# 1. Unlooped 1.04M baseline (150M positions, BT4 labels)
uv run python -m chess_platform.train.train_transformer ab-8h-muon \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --preset 1m-deep --heads 8 --opt muon \
    --steps 73242 --bs 2048 --lr 2e-3 --ema-decay 0.9995 \
    --teacher-policy 1.0 --teacher-value 0.5

# 2. 1.14M looped relaxed model (8x128 x 4 loops, Q/K rank-4 LoRA)
uv run python -m chess_platform.train.train_transformer lp-8x4r \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --preset 1m-deep --heads 8 --schedule '0-7*4' --relax --relax-rank 4 --accum 2 \
    --opt muon --steps 73242 --bs 2048 --lr 2e-3 --ema-decay 0.9995 \
    --teacher-policy 1.0 --teacher-value 0.5

# 3. Strict <1M flagship (0.96M inf / 0.98M total, 4x160 x 8 loops, FFN rank-4 LoRA)
uv run python -m chess_platform.train.train_transformer lp1m-4x160x8 \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --d-model 160 --layers 4 --heads 10 --d-ff 160 \
    --schedule '0-3*8' --relax --relax-rank 0 --relax-ffn-rank 4 --accum 2 \
    --opt muon --steps 73242 --bs 2048 --lr 2e-3 --ema-decay 0.9995 \
    --teacher-policy 1.0 --teacher-value 0.5

# 4. 3.39M looped flagship (6x256 x 4 loops, FFN rank-4 LoRA, 150M BT4)
uv run python -m chess_platform.train.train_transformer lp3.5m-6x256x4 \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --d-model 256 --layers 6 --heads 16 --d-ff 320 \
    --schedule '0-5*4' --relax --relax-rank 0 --relax-ffn-rank 4 --accum 4 \
    --opt muon --steps 73242 --bs 2048 --lr 2e-3 --ema-decay 0.9995 \
    --teacher-policy 1.0 --teacher-value 0.5

# 5. 11.48M Track B flagship (6x448 x 4 loops, 500M WSD stable trunk + 40M warm-branched cooldown)
uv run python -m chess_platform.train.train_transformer lp12m-6x448x4-stable \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --d-model 448 --layers 6 --heads 28 --d-ff 640 --d-pol 128 \
    --schedule '0-5*4' --relax --relax-rank 0 --relax-ffn-rank 12 --residual-decay \
    --val-queries 4 --value-bin-mode logit --wdl-head --q-head \
    --opt muon --muon-split --muon-polar --cautious-wd \
    --lr 1.5e-3 --bs 2048 --accum 8 --ema-decay 0.9995 \
    --lr-schedule wsd --decay-frac 0.0 --warmup-frac 0.05 --steps 97656 \
    --hflip-prob 0.5 --hflip-off-frac 0.0 --save-state \
    --teacher-policy 1.0 --teacher-value 0.5 \
    --teacher-disagree-sf 0.5 --teacher-disagree-margin 0.04

# Optional warm-branched trunk extensions (+150M -> 350M, then +150M -> 500M)
uv run python -m chess_platform.train.train_transformer lp12m-6x448x4-stable350m \
    --branch-from data/models/lp12m-6x448x4-stable-state.pt \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --opt muon --muon-split --muon-polar --cautious-wd \
    --lr 1.5e-3 --bs 2048 --accum 8 --ema-decay 0.9995 \
    --lr-schedule wsd --decay-frac 0.0 --warmup-frac 0.0 --steps 73242 \
    --hflip-prob 0.5 --hflip-off-frac 0.0 --save-state --seed 1 \
    --teacher-policy 1.0 --teacher-value 0.5 \
    --teacher-disagree-sf 0.5 --teacher-disagree-margin 0.04

uv run python -m chess_platform.train.train_transformer lp12m-6x448x4-stable500m \
    --branch-from data/models/lp12m-6x448x4-stable350m-state.pt \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --opt muon --muon-split --muon-polar --cautious-wd \
    --lr 1.5e-3 --bs 2048 --accum 8 --ema-decay 0.9995 \
    --lr-schedule wsd --decay-frac 0.0 --warmup-frac 0.0 --steps 73242 \
    --hflip-prob 0.5 --hflip-off-frac 0.0 --save-state --seed 2 \
    --teacher-policy 1.0 --teacher-value 0.5 \
    --teacher-disagree-sf 0.5 --teacher-disagree-margin 0.04

# 40M warm-branched cosine cooldown (hflip off) -> lp12m-6x448x4-c500m.pt
uv run python -m chess_platform.train.train_transformer lp12m-6x448x4-c500m \
    --branch-from data/models/lp12m-6x448x4-stable500m-state.pt \
    --data data/datasets/eval-d20-full --labels data/datasets/eval-d20-full-bt4 \
    --opt muon --muon-split --muon-polar --cautious-wd \
    --lr 1.5e-3 --bs 2048 --accum 8 --ema-decay 0.9995 \
    --lr-schedule decay --steps 19531 --save-state --seed 12 \
    --teacher-policy 1.0 --teacher-value 0.5 \
    --teacher-disagree-sf 0.5 --teacher-disagree-margin 0.04

# 6. Outcome PPO self-play fine-tune (separate critic + detached val_head)
uv run python -m chess_platform.train.rl_selfplay rl-lp3.5m-sp \
    --init data/models/lp3.5m-6x256x4.pt --critic separate \
    --val-head-ref-mix 1.0 --games-per-iter 1024

# 7. Stockfish-only training (exact AdamW vs. Muon comparison arm)
uv run python -m chess_platform.train.train_transformer tx-1m-deep-8h-muon \
    --data data/datasets/eval-d20-full --preset 1m-deep --heads 8 \
    --opt muon --steps 48828 --bs 2048 --lr 2e-3 --ema-decay 0.9995
```

Training supports `bf16`, `torch.compile`, EMA weight tracking, `MuonPlus` (`--muon-split --muon-polar --cautious-wd`), castling-free horizontal mirroring (`--hflip-prob 0.5`), 0-ply `Q(s, a)` heads (`--q-head`), learnable `--residual-decay`, warm-optimizer WSD branching (`--save-state` / `--branch-from`), graceful `SIGTERM` checkpointing, and `--resume`. Cross-loop sparse FFN transcoders (M1) are scaffolded in `src/chess_platform/eval/transcoder.py`, and balanced UHO opening evaluation uses [data/books/eval-uho-90-160-300.epd](../data/books/eval-uho-90-160-300.epd). Checkpoints are written to `data/models/<name>.pt` (best validation loss) and `data/models/<name>-last.pt`.
