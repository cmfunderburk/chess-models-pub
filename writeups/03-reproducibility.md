# Reproducibility Guide: Data, Training, and Evaluation

Everything needed to evaluate published checkpoints or train models from scratch is included in this repository.

---

## 1. Environment Setup

```sh
uv sync                # inference, UCI server, puzzles, arena, training
uv sync --extra ui     # optional: pygame-ce interactive GUI
uv run pytest          # runs unit tests (Stockfish tests skip if binary absent)
```

For Stockfish-based arena runs or game audits, put `stockfish` on `PATH` or set `CHESS_STOCKFISH=/path/to/stockfish`.

---

## 2. Reproducing Evaluations on Published Checkpoints

### DeepMind 10,000-Puzzle Benchmark

```sh
uv run python scripts/download_puzzles.py
uv run python scripts/download_models.py lp-8x4r tx-9m-teacher-c2

# Single-pass
uv run chess-puzzles transformer:model=lp-8x4r,device=cpu

# With 1-ply value reranking (top_k=3)
uv run chess-puzzles transformer:model=lp-8x4r,top_k=3,device=cpu
```

### Calibrated Arena & Bradley-Terry Ratings

Our standard arena protocol uses the committed 300-position balanced Lichess book (`data/books/lichess-p10-14-300.epd`) at 50 ms/move, anchored at `stockfish:skill=8 = 2200`:

```sh
uv run chess-arena \
    transformer:model=lp-8x4r,device=cpu \
    transformer:model=ab-8h-muon,device=cpu \
    stockfish:skill=5 stockfish:skill=8 \
    --book data/books/lichess-p10-14-300.epd --openings 40 --seed 0 \
    --movetime 0.05 --anchor stockfish:skill=8 --anchor-rating 2200

# Combine multiple arena runs into one Bradley-Terry fit:
uv run chess-ratings runs/arena/*/results.jsonl \
    --anchor stockfish:skill=8 --anchor-rating 2200
```

### Running as a UCI Engine

```sh
uv run chess-uci --model lp-8x4r --device cpu
# Optional UCI options supported via `setoption`: TopK (0..32), Loops (0..16)
```

---

## 3. Training from Scratch

### Step A: Download & Shard the Lichess Cloud Eval DB (CC0)

Download `lichess_db_eval.jsonl.zst` from <https://database.lichess.org/#evals> (requires `zstd` CLI on `PATH` for streaming `.zst`), and make sure DeepMind's `puzzles.csv` is downloaded first so every puzzle position and full source PGN is strictly excluded:

```sh
uv run python scripts/download_puzzles.py

uv run python -m chess_platform.train.eval_db \
    data/datasets/lichess_db_eval.jsonl.zst \
    --out data/datasets/eval-d20-full \
    --min-depth 20 --shards 128 --workers 12
```

Each position is packed into a 48-byte binary record (`RECORD_DTYPE` in `train/eval_db.py`) and hash-routed into 128 i.i.d. training shards plus `valid.bin` (~100k held-out positions).

### Step B (Optional): Generate BT4 Teacher Labels

If you want BT4 distillation (faster convergence than Stockfish-only targets), export Leela Chess Zero's `BT4-1024x15x32h-swa-6147500-policytune-332` weights to `.npz` via `lc0 leela2onnx` (see `src/chess_platform/nn/lc0_net.py`) and label shards 0–9 + `valid.bin` (~30.8M positions, 38 bytes/row sidecar):

```sh
uv run python -m chess_platform.train.bt4_labels \
    --data data/datasets/eval-d20-full \
    --out data/datasets/eval-d20-full-bt4 \
    --weights data/models/BT4-1024x15x32h-swa-6147500-policytune-332.weights.npz \
    --shards 0-9 --valid
```

### Step C: Train a Model

**1. Unlooped ~1M baseline (`ab-8h-muon`):**

```sh
uv run python -m chess_platform.train.train_transformer ab-8h-muon \
    --data data/datasets/eval-d20-full \
    --labels data/datasets/eval-d20-full-bt4 \
    --preset 1m-deep --heads 8 --opt muon \
    --steps 73242 --bs 2048 --lr 2e-3 --ema-decay 0.9995 \
    --teacher-policy 1.0 --teacher-value 0.5
```

**2. Flagship ~1M looped relaxed model (`lp-8x4r`, 1.138M inf params, 32 effective layers):**

```sh
uv run python -m chess_platform.train.train_transformer lp-8x4r \
    --data data/datasets/eval-d20-full \
    --labels data/datasets/eval-d20-full-bt4 \
    --preset 1m-deep --heads 8 --schedule '0-7*4' --relax --relax-rank 4 --accum 2 \
    --opt muon --steps 73242 --bs 2048 --lr 2e-3 --ema-decay 0.9995 \
    --teacher-policy 1.0 --teacher-value 0.5
```

**3. Strict `<1M` flagship (`lp1m-4x160x8`, 0.964M inf / 0.984M total, 4×160 × 8 loops, FFN LoRA):**

```sh
uv run python -m chess_platform.train.train_transformer lp1m-4x160x8 \
    --data data/datasets/eval-d20-full \
    --labels data/datasets/eval-d20-full-bt4 \
    --d-model 160 --layers 4 --heads 10 --d-ff 160 \
    --schedule '0-3*8' --relax --relax-rank 0 --relax-ffn-rank 4 --accum 2 \
    --opt muon --steps 73242 --bs 2048 --lr 2e-3 --ema-decay 0.9995 \
    --teacher-policy 1.0 --teacher-value 0.5
```

**4. Stockfish-only training (omit `--labels`, exact optimizer comparison arm):**

```sh
uv run python -m chess_platform.train.train_transformer tx-1m-deep-8h-muon \
    --data data/datasets/eval-d20-full --preset 1m-deep --heads 8 \
    --opt muon --steps 48828 --bs 2048 --lr 2e-3 --ema-decay 0.9995
```

Training supports `bf16` + `torch.compile`, EMA tracking, graceful `SIGTERM`/`SIGINT` checkpointing, and `--resume`. Checkpoints are written to `data/models/<name>.pt` (best validation selection loss) and `data/models/<name>-last.pt`.
