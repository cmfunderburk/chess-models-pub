# Model Zoo & Checkpoint Catalog (`v0.1.0`)

All 11 published checkpoints are plain PyTorch state dicts (`format: "chess-platform/transformer/1"`) loaded strictly with `weights_only=True`. Exact architectures, byte sizes, download URLs, and SHA-256 digests are tracked in [models/manifest.json](models/manifest.json). Total size across the entire 11-model suite is ~89 MB.

Download any model (or verify local copies) with:

```sh
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py lp-8x4r lp1m-4x160x8 tx-9m-teacher-c2
uv run python scripts/download_models.py --group frontier
```

---

## 1. Frontier & Playable Models (`--group frontier`)

| Model ID | Inf (Total) Params | Shape & Sharing | Eff. Depth | Teacher / Pos | 10k Puzzles | `top_k=3` Pz | Elo (1-pass) | Size |
|---|---:|---|---:|---|---:|---:|---:|---:|
| **`tx-9m-teacher-c2`** | 9.40M (9.47M) | `14L × d=256, 16H` | 14 | SF d20+ (~400M) | **85.98%** | **91.69%** | **2122 ± 24** *(2249 `k=3`)* | 37.9 MB |
| **`sz-3.5m`** | 3.44M (3.46M) | `10L × d=192, 12H` | 10 | BT4 + SF (150M) | 81.21% | 88.54% | 1990 ± 22 | 13.9 MB |
| **`lp-8x4r`** | 1.14M (1.15M) | `8L × d=128, 8H`, `0-7*4`, relax + Q/K r4 | 32 | BT4 + SF (150M) | **78.57%** | **86.81%** | **1951 ± 33** | 4.7 MB |
| **`sz-2m`** | 1.89M (1.91M) | `8L × d=160, 10H` | 8 | BT4 + SF (150M) | 78.30% | 86.14% | 1943 ± 22 | 7.7 MB |
| **`lp-8x3`** | 1.04M (1.05M) | `8L × d=128, 8H`, strict `×3` loop | 24 | BT4 + SF (150M) | 77.37% | 85.84% | 1927 ± 26 | 4.2 MB |
| **`lp1m-4x160x8`** | **0.964M** (0.984M) | `4L × d=160, 10H`, `0-3*8`, relax + FFN r4 | 32 | BT4 + SF (150M) | **77.06%** | **86.51%** | *arena pending* | 4.0 MB |
| **`lp750-7x4r`** | **0.768M** (0.783M) | `7L × d=112, 7H`, `0-6*4`, relax + Q/K r4 | 28 | BT4 + SF (150M) | 75.23% | 84.68% | **1893 ± 43** | 3.2 MB |
| **`ab-8h-muon`** | 1.04M (1.05M) | `8L × d=128, 8H`, unlooped | 8 | BT4 + SF (150M) | 75.46% | 83.38% | 1849 ± 35 | 4.2 MB |

---

## 2. Controlled Interpretability Axes (`--group interpretability`)

These checkpoints isolate single variables for mechanistic interpretability (see [writeups/02-interpretability.md](writeups/02-interpretability.md)):

| Axis | Checkpoints | What varies |
|---|---|---|
| **Optimizer (exact pair)** | `tx-1m-deep-8h` vs. `tx-1m-deep-8h-muon` | AdamW vs. Muon on 2D block matrices (identical `8L × d=128, 8H`, data, and seed; 74.00% vs. 74.73% puzzles). |
| **Weight-tied loop depth** | `ab-8h-muon` → `lp-8x2` → `lp-8x3` → `lp-8x4r` | 8 → 16 → 24 → 32 effective layers on the same `8 × d=128` base blocks. |
| **Width vs. depth at matched Elo (~1950)** | `lp-8x4r` vs. `sz-2m` | Narrow deep looped (`d=128`, 32L, 1.14M) vs. wider shallow (`d=160`, 8L, 1.89M); 11.6% puzzle disagreement, complementary tactics. |
| **Looped width & relaxation type (32L)** | `lp1m-4x160x8` vs. `lp-8x4r` | Wide `4×160` × 8 loops with FFN-only LoRA (`0.964M`) vs. `8×128` × 4 loops with Q/K LoRA (`1.138M`) at identical 32 effective depth. |
| **Parameter scale** | `lp750-7x4r` → `lp1m-4x160x8` → `ab-8h-muon` → `sz-2m` → `sz-3.5m` → `tx-9m-teacher-c2` | 0.77M → 0.96M → 1.04M → 1.89M → 3.44M → 9.40M. |

---

## 3. Hosting & Checksums

- **GitHub Releases (`v0.1.0`):** Primary host at `https://github.com/cmfunderburk/chess-models-pub/releases/tag/v0.1.0` (`models/manifest.json` tracks exact URLs and SHA-256 hashes).
- **Hugging Face Hub:** Planned companion mirror; `scripts/download_models.py` already supports `--source auto|github|huggingface`.

To inspect a downloaded checkpoint in Python:

```python
from pathlib import Path
from chess_platform.nn.transformer import count_params, load_checkpoint

model, meta = load_checkpoint(Path("data/models/lp1m-4x160x8.pt"), device="cpu")
print(model.cfg)
print("Inference params:", f"{count_params(model, inference_only=True):,}")
```
