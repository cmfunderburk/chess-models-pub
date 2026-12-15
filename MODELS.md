# Model Zoo & Checkpoint Catalog

All checkpoints are plain PyTorch state dicts (`format: "chess-platform/transformer/1"`) loaded strictly with `weights_only=True`. Exact architectures, byte sizes, and SHA-256 digests are tracked in [models/manifest.json](models/manifest.json).

Download any model (or verify local copies) with:

```sh
uv run python scripts/download_models.py --list
uv run python scripts/download_models.py lp-8x4r tx-9m-teacher-c2
uv run python scripts/download_models.py --group frontier
```

---

## 1. Frontier & Playable Models (`--group frontier`)

| Model ID | Inf Params | Shape & Sharing | Eff. Depth | Teacher / Pos | 10k Puzzles | `top_k=3` Pz | Elo (1-pass) | Size |
|---|---:|---|---:|---|---:|---:|---:|---:|
| **`tx-9m-teacher-c2`** | 9,402,275 | `14L × d=256, 16H` | 14 | SF d20+ (~400M) | **85.98%** | **91.69%** | **2122 ± 24** *(2249 `k=3`)* | 37.9 MB |
| **`sz-3.5m`** | 3,438,907 | `10L × d=192, 12H` | 10 | BT4 + SF (150M) | 81.21% | 88.54% | 1990 ± 22 | 13.9 MB |
| **`lp-8x4r`** | 1,137,795 | `8L × d=128, 8H`, `0-7*4`, relax + r4 Q/K | 32 | BT4 + SF (150M) | **78.57%** | **86.81%** | **1951 ± 33** | 4.7 MB |
| **`sz-2m`** | 1,892,979 | `8L × d=160, 10H` | 8 | BT4 + SF (150M) | 78.30% | 86.14% | 1943 ± 22 | 7.7 MB |
| **`lp-8x3`** | 1,035,587 | `8L × d=128, 8H`, strict `×3` loop | 24 | BT4 + SF (150M) | 77.37% | 85.84% | 1927 ± 26 | 4.2 MB |
| **`ab-8h-muon`** | 1,035,203 | `8L × d=128, 8H`, unlooped | 8 | BT4 + SF (150M) | 75.46% | 83.38% | 1849 ± 35 | 4.2 MB |

---

## 2. Controlled Interpretability Axes (`--group interpretability`)

These checkpoints exist specifically to isolate single variables for mechanistic interpretability (see [writeups/02-interpretability.md](writeups/02-interpretability.md)):

| Axis | Checkpoints | What varies |
|---|---|---|
| **Optimizer (exact pair)** | `tx-1m-deep-8h` vs. `tx-1m-deep-8h-muon` | AdamW vs. Muon on 2D block matrices (identical `8L × d=128, 8H`, data, and seed; 74.00% vs. 74.73% puzzles). |
| **Weight-tied loop depth** | `ab-8h-muon` → `lp-8x2` → `lp-8x3` → `lp-8x4r` | 8 → 16 → 24 → 32 effective layers on the same `8 × d=128` base blocks. |
| **Width vs. depth at matched Elo (~1950)** | `lp-8x4r` vs. `sz-2m` | Narrow deep looped (`d=128`, 32L, 1.14M) vs. wider shallow (`d=160`, 8L, 1.89M); 11.6% puzzle disagreement, complementary tactics. |
| **Parameter scale** | `ab-8h-muon` → `sz-2m` → `sz-3.5m` → `tx-9m-teacher-c2` | 1.04M → 1.89M → 3.44M → 9.40M (`d=128 → 160 → 192 → 256`). |

---

## 3. Strict Sub-1M Preview (`--group sub1m-preview`)

| Model ID | Inf (Total) Params | Shape & Sharing | Eff. Depth | Budget | 10k Puzzles | `top_k=3` Pz | Status |
|---|---:|---|---:|---|---:|---:|---|
| `sub1m-6x128x6` | 968,995 (985,379) | `6L × d=128, 8H`, `0-5*6`, Q/K r2 + FFN r4 | 36 | 50M screen | 74.95% | 83.83% | Preview (50M screen; 150M runs in progress) |

Planned additions once current training & arena evaluations land:
- Full 150M-position strict `< 1.00M` flagship checkpoint(s) (incorporating FFN LoRA relaxation and stabilized deep-loop optimizer settings).
- Full 150M-position `5×160` wide looped checkpoint (`5` blocks × `5–6` loops, `d=160`).

---

## 4. Hosting & Checksums

- **GitHub Releases (`v0.1.0`):** Primary initial host for the `.pt` release assets (`models/manifest.json` stores exact URLs and SHA-256 hashes).
- **Hugging Face Hub:** Planned companion mirror once the `v0.1.0` + sub-1M suite is finalized; `scripts/download_models.py` already supports both mirrors (`--source auto|github|huggingface`).

To inspect a downloaded checkpoint in Python:

```python
from pathlib import Path
from chess_platform.nn.transformer import count_params, load_checkpoint

model, meta = load_checkpoint(Path("data/models/lp-8x4r.pt"), device="cpu")
print(model.cfg)
print("Inference params:", f"{count_params(model, inference_only=True):,}")
```
