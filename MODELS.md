# Model Zoo and Checkpoint Catalog

All 15 published checkpoints (`v0.1.0`, `v0.2.0`, and `v0.3.0`) are plain PyTorch state dicts (`format: "chess-platform/transformer/1"`) loaded with `weights_only=True`. `lp12m-6x448x4-c500m-int6` is a 16th file: the same network as `lp12m-6x448x4-c500m` with its weights packed into 6 bits (`format: "quant_v1"`), loaded the same way. Sizes are in decimal megabytes (1 MB = 1,000,000 bytes). Exact architectures, byte sizes, per-checkpoint release URLs, and SHA-256 digests live in [models/manifest.json](models/manifest.json).

Download checkpoints and verify checksums with:

```sh
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py lp12m-6x448x4-c500m lp3.5m-6x256x4 rl-lp3.5m-sp lp1m-4x160x8
uv run python scripts/download_models.py --group frontier
```

## Frontier Models

All Elo ratings below come from one combined Bradley-Terry fit across 60,692 games on the committed 300-opening book (`stockfish:skill=8 = 2200`, 50 ms per move).

| Model ID | Release | Inf (Total) Params | Shape and Sharing | Eff. Depth | Teacher / Pos | 10k Pz | `top_k=3` Pz | Elo (1-pass) | Size |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| **`lp12m-6x448x4-c500m`** | `v0.3.0` | 11.48M (11.60M) | `6L × d=448, 28H`, `0-5*4`, FFN r12 + `Q` + `decay` | 24 | BT4 + SF (40 sh, 540M WSD) | **90.4%** *(91.1% `q.5`)* | **95.2%** *(95.2% raw)* | **2216 ± 33** *(**2378** `k=3`)* | 46.4 MB |
| **`lp12m-6x448x4-c500m-int6`** | `v0.3.0` | 11.48M | The net above, rounded to 6 bits | 24 | — | **90.4%** *(91.1% `q.5`)* | **95.2%** | level with the net above *(+2, −20 to +23, `k=3`, 600 games)* | **9.1 MB** |
| **`rl-lp3.5m-sp`** | `v0.2.0` | 3.39M (3.44M) | `6L × d=256, 16H`, `0-5*4`, FFN r4 + PPO | 24 | Outcome PPO (113k games) | 82.2% | 89.8% | **2148 ± 30** | 13.8 MB |
| `tx-9m-teacher-c2` | `v0.1.0` | 9.40M (9.47M) | `14L × d=256, 16H` | 14 | SF d20+ (400M) | 86.0% | 91.7% | 2127 ± 17 *(2258 `k=3`)* | 37.9 MB |
| **`lp3.5m-6x256x4`** | `v0.2.0` | 3.39M (3.44M) | `6L × d=256, 16H`, `0-5*4`, FFN r4 | 24 | BT4 + SF (150M) | **83.7%** | **91.0%** | **2105 ± 23** *(**2224** `k=3`)* | 13.8 MB |
| `sz-3.5m` | `v0.1.0` | 3.44M (3.46M) | `10L × d=192, 12H` | 10 | BT4 + SF (150M) | 81.2% | 88.5% | 2001 ± 17 *(2161 `k=3`)* | 13.9 MB |
| **`rl-lp1m-sp2`** | `v0.2.0` | 0.96M (0.98M) | `4L × d=160, 10H`, `0-3*8`, FFN r4 + PPO | 32 | Outcome PPO (164k games) | 76.5% | 84.7% | **1975 ± 22** | 4.0 MB |
| `lp-8x4r` | `v0.1.0` | 1.14M (1.15M) | `8L × d=128, 8H`, `0-7*4`, Q/K r4 | 32 | BT4 + SF (150M) | 78.6% | 86.8% | 1948 ± 17 | 4.7 MB |
| `sz-2m` | `v0.1.0` | 1.89M (1.91M) | `8L × d=160, 10H` | 8 | BT4 + SF (150M) | 78.3% | 86.1% | 1944 ± 16 | 7.7 MB |
| `lp1m-4x160x8` | `v0.1.0` | 0.96M (0.98M) | `4L × d=160, 10H`, `0-3*8`, FFN r4 | 32 | BT4 + SF (150M) | 77.1% | 86.5% | 1943 ± 19 | 4.0 MB |
| `lp-8x3` | `v0.1.0` | 1.04M (1.05M) | `8L × d=128, 8H`, strict `×3` | 24 | BT4 + SF (150M) | 77.4% | 85.8% | 1928 ± 18 | 4.2 MB |
| `lp750-7x4r` | `v0.1.0` | 0.77M (0.78M) | `7L × d=112, 7H`, `0-6*4`, Q/K r4 | 28 | BT4 + SF (150M) | 75.2% | 84.7% | 1900 ± 24 | 3.2 MB |
| `ab-8h-muon` | `v0.1.0` | 1.04M (1.05M) | `8L × d=128, 8H`, unlooped | 8 | BT4 + SF (150M) | 75.5% | 83.4% | 1850 ± 18 | 4.2 MB |

## Controlled Interpretability Axes

The published suite isolates single variables across matched architectures and datasets (analyzed in [Write-up 2](writeups/02-interpretability.md), [Write-up 3](writeups/03-compression-and-knowledge.md), and [Write-up 5](writeups/05-looped-dynamics-binding-and-geometry.md)):

| Axis | Checkpoints | Controlled Variation |
|---|---|---|
| Optimizer | `tx-1m-deep-8h` vs. `tx-1m-deep-8h-muon` | AdamW vs. Muon on 2D block weights (identical `8L × d=128, 8H`, 100M Stockfish positions, seed 0; 74.0% vs. 74.7% puzzles). |
| Loop depth (1M) | `ab-8h-muon` → `lp-8x2` → `lp-8x3` → `lp-8x4r` | 8, 16, 24, and 32 effective layers over the same `8 × d=128` base blocks. |
| Looping at 3.4M | `sz-3.5m` vs. `lp3.5m-6x256x4` | Matched ~3.4M unlooped (`10L × d=192`) vs. looped (`6L × d=256 × 4`, FFN r4) on identical 150M BT4 data (+100 Elo 1p, +63 Elo `k=3`, ties `9.4M tx-9m` on Chess960). |
| Pre- vs. Post-RL | `lp3.5m-6x256x4` vs. `rl-lp3.5m-sp` | Exact SL → outcome PPO pair (+42 Elo combined, 82–89% causal recovery in shared multi-loop weights, Platonic frame preserved `tr(R)/d = 0.998`, elevated false-refutation `t2` margin lift). |
| Width vs. depth | `lp-8x4r` vs. `sz-2m` | Narrow deep looped (`d=128`, 32L, 1.14M) vs. wider shallow (`d=160`, 8L, 1.89M) at matched ~1945 Elo; 11.6% puzzle disagreement. |
| Looped relaxation | `lp1m-4x160x8` vs. `lp-8x4r` | Wide `4×160` × 8 loops with FFN LoRA (0.96M) vs. `8×128` × 4 loops with Q/K LoRA (1.14M) at 32 effective layers (the 4-loop net loses less at INT4; the 8-loop net collapses at INT3). |
| Parameter scale | `lp750-7x4r` through `lp12m-6x448x4-c500m` | 0.77M to 11.48M inference parameters under the same tokenizer and head design. |

## Hosting and Inspection

Primary checkpoint hosting is on GitHub Releases (`v0.1.0` for the initial 11 checkpoints, `v0.2.0` for `rl-lp1m-sp2`, `lp3.5m-6x256x4`, and `rl-lp3.5m-sp`, and `v0.3.0` for `lp12m-6x448x4-c500m` and its 6-bit copy under `https://github.com/cmfunderburk/chess-models-pub/releases`). Each model's exact URL is recorded in `models/manifest.json`. A companion Hugging Face Hub mirror is planned, and `scripts/download_models.py` supports `--source auto|github|huggingface`.

To inspect a downloaded checkpoint in Python:

```python
from pathlib import Path
from chess_platform.nn.transformer import count_params, load_checkpoint

model, meta = load_checkpoint(Path("data/models/lp3.5m-6x256x4.pt"), device="cpu")
print(model.cfg)
print("Inference params:", f"{count_params(model, inference_only=True):,}")
```
