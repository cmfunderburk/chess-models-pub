# Model Zoo and Checkpoint Catalog

All 11 published `v0.1.0` checkpoints are plain PyTorch state dicts (`format: "chess-platform/transformer/1"`) loaded with `weights_only=True`. Exact architectures, byte sizes, download URLs, and SHA-256 digests live in [models/manifest.json](models/manifest.json). Total size across the entire 11-model suite is 89 MB.

Download checkpoints and verify checksums with:

```sh
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py lp1m-4x160x8 lp-8x4r tx-9m-teacher-c2
uv run python scripts/download_models.py --group frontier
```

## Frontier Models

All Elo ratings below come from one combined Bradley-Terry fit across 41,800 games on the committed 300-opening book (`stockfish:skill=8 = 2200`, 50 ms per move).

| Model ID | Inf (Total) Params | Shape and Sharing | Eff. Depth | Teacher / Pos | 10k Pz | `top_k=3` Pz | Elo (1-pass) | Size |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `tx-9m-teacher-c2` | 9.40M (9.47M) | `14L × d=256, 16H` | 14 | SF d20+ (400M) | 86.0% | 91.7% | 2126 ± 24 *(2253 `k=3`)* | 37.9 MB |
| `sz-3.5m` | 3.44M (3.46M) | `10L × d=192, 12H` | 10 | BT4 + SF (150M) | 81.2% | 88.5% | 2000 ± 18 | 13.9 MB |
| `lp-8x4r` | 1.14M (1.15M) | `8L × d=128, 8H`, `0-7*4`, Q/K r4 | 32 | BT4 + SF (150M) | 78.6% | 86.8% | 1947 ± 18 | 4.7 MB |
| `sz-2m` | 1.89M (1.91M) | `8L × d=160, 10H` | 8 | BT4 + SF (150M) | 78.3% | 86.1% | 1942 ± 17 | 7.7 MB |
| `lp1m-4x160x8` | 0.96M (0.98M) | `4L × d=160, 10H`, `0-3*8`, FFN r4 | 32 | BT4 + SF (150M) | 77.1% | 86.5% | 1941 ± 20 | 4.0 MB |
| `lp-8x3` | 1.04M (1.05M) | `8L × d=128, 8H`, strict `×3` | 24 | BT4 + SF (150M) | 77.4% | 85.8% | 1927 ± 18 | 4.2 MB |
| `lp750-7x4r` | 0.77M (0.78M) | `7L × d=112, 7H`, `0-6*4`, Q/K r4 | 28 | BT4 + SF (150M) | 75.2% | 84.7% | 1899 ± 24 | 3.2 MB |
| `ab-8h-muon` | 1.04M (1.05M) | `8L × d=128, 8H`, unlooped | 8 | BT4 + SF (150M) | 75.5% | 83.4% | 1849 ± 19 | 4.2 MB |

Staged for the upcoming `v0.2.0` checkpoint release (evaluated in our write-ups, weights pending upload alongside the in-progress 3.4M looped model):
- `rl-lp1m-sp2`: `0.96M` (`4L × d=160, 10H`, `0-3*8`, FFN r4) fine-tuned from `lp1m-4x160x8` with 164k self-play games of pure outcome PPO (1971 ± 28 single-pass Elo, 76.5% 1-pass / 84.7% `top_k=3` puzzles).

## Controlled Interpretability Axes

The `--group interpretability` suite isolates single variables across matched architectures and datasets (analyzed in [writeups/02-interpretability.md](writeups/02-interpretability.md) and [writeups/03-compression-and-knowledge.md](writeups/03-compression-and-knowledge.md)):

| Axis | Checkpoints | Controlled Variation |
|---|---|---|
| Optimizer | `tx-1m-deep-8h` vs. `tx-1m-deep-8h-muon` | AdamW vs. Muon on 2D block weights (identical `8L × d=128, 8H`, 100M Stockfish positions, seed 0; 74.0% vs. 74.7% puzzles). |
| Loop depth | `ab-8h-muon` → `lp-8x2` → `lp-8x3` → `lp-8x4r` | 8, 16, 24, and 32 effective layers over the same `8 × d=128` base blocks. |
| Width vs. depth | `lp-8x4r` vs. `sz-2m` | Narrow deep looped (`d=128`, 32L, 1.14M) vs. wider shallow (`d=160`, 8L, 1.89M) at matched ~1945 Elo; 11.6% puzzle disagreement. |
| Looped relaxation | `lp1m-4x160x8` vs. `lp-8x4r` | Wide `4×160` × 8 loops with FFN LoRA (0.96M) vs. `8×128` × 4 loops with Q/K LoRA (1.14M) at 32 effective layers. |
| Parameter scale | `lp750-7x4r` through `tx-9m-teacher-c2` | 0.77M to 9.40M inference parameters under the same tokenizer and head design. |

## Hosting and Inspection

Primary checkpoint hosting is on GitHub Releases (`v0.1.0` at `https://github.com/cmfunderburk/chess-models-pub/releases/tag/v0.1.0`). A companion Hugging Face Hub mirror is planned, and `scripts/download_models.py` supports `--source auto|github|huggingface`.

To inspect a downloaded checkpoint in Python:

```python
from pathlib import Path
from chess_platform.nn.transformer import count_params, load_checkpoint

model, meta = load_checkpoint(Path("data/models/lp1m-4x160x8.pt"), device="cpu")
print(model.cfg)
print("Inference params:", f"{count_params(model, inference_only=True):,}")
```
