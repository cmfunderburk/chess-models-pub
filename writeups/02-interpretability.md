# Inside a 1M Looped Chess Transformer: Mechanistic Interpretability & Optimization

Searchless chess transformers are an unusually clean testbed for mechanistic interpretability: every position has **exact symbolic ground truth** (legal attacks, pins, hanging pieces, mate threats, exact Stockfish/BT4 action values) over **64 fixed spatial tokens**, explicit `15×15` 2D relative biases, and bilinear `(from, to)` policy/reply heads.

Even better, our model suite ([MODELS.md](../MODELS.md)) contains **single-variable controlled checkpoints**:
- **Optimizer:** `tx-1m-deep-8h` (AdamW) vs. `tx-1m-deep-8h-muon` (Muon) — identical arch, data, and seed.
- **Loop depth:** `ab-8h-muon` (8L) → `lp-8x2` (16L) → `lp-8x3` (24L) → `lp-8x4r` (32L relaxed).
- **Width vs. depth at matched Elo (~1950):** `lp-8x4r` (`d=128`, 32L, `1.14M`) vs. `sz-2m` (`d=160`, 8L, `1.89M`).

Below are our six main findings — ending with how mechanistic diagnosis directly predicted two validated architecture improvements.

---

## 1. Muon vs. AdamW: Preventing Boundary Rank Collapse

Comparing `tx-1m-deep-8h` (AdamW, 74.00% puzzles) against `tx-1m-deep-8h-muon` (Muon on 2D block weights, 74.73% puzzles, −0.028 nats) reveals a striking spectral difference across **every** weight matrix:

| Weight Matrix | AdamW `eff_rank` | Muon `eff_rank` | Δ `eff_rank` | AdamW `stable_rank` | Muon `stable_rank` |
|---|---:|---:|---:|---:|---:|
| `Wq` | 62.7 (0.489) | **71.2 (0.556)** | +8.5 | 20.7 | **28.4** |
| `Wk` | 61.8 (0.483) | **71.0 (0.555)** | +9.2 | 18.1 | **26.2** |
| `Wv` | 58.2 (0.455) | **67.9 (0.531)** | +9.7 | 17.7 | **22.4** |
| `proj` | 67.0 (0.523) | **74.4 (0.581)** | +7.4 | 22.6 | **28.0** |
| `W_gate` / `W_up` / `w3` | 69.2 / 72.5 / 72.8 | **77.9 / 79.6 / 79.4** | +6.6 to +8.7 | 21.1–24.7 | **26.7–31.7** |

- **Biggest effect at low-rank boundaries:** At **Layer 0** (reading discrete 13-piece + 64-square embeddings), AdamW collapses `Wq`/`Wv` normalized effective rank to **`0.255` / `0.235`**; Muon nearly **doubles** them to **`0.466` / `0.439`**. At **Layer 7** (the head funnel), AdamW collapses `w3` to `0.484` vs. Muon's `0.615`.
- **Cleaner per-head circuits:** Muon lifts mean per-head `QK` effective rank (`11.33 → 12.92`) and `OV` (`10.71 → 13.23`) while cutting inter-head QK cosine redundancy nearly **3×** (`0.047 → 0.017`).

---

## 2. Emergent 2D Chess Geometry in `rel_bias`

A uniform `15×15` grid places `65 / 225 = 28.9%` of variance on chess movement offsets (orthogonal rays, diagonal rays, knight jumps, self). Without any geometric prior, every trained `ChessTransformer` concentrates **65%–72%** of its centered `rel_bias` energy onto chess offsets:

- **Typical breakdown (`ab-8h-muon` / `sz-2m`):** ~27–29% orthogonal rays, ~23–27% diagonal rays, ~9–12% knight jumps, ~5–9% self.
- **Symmetry from data:** Left–right mirror correlation reaches **+0.92 to +0.97**, while forward–backward correlation stays at **+0.63 to +0.73** because pawns are directional (e.g. `lp-8x4r` Block 0 Head 1 peaks on `(1, ±1)` forward pawn captures while Head 3 peaks on `(-1, ±1, 0)` opponent pawn attacks).
- **Anti-self global heads:** Late layers consistently form heads with `self_z = -9` to `-14` (attend everywhere *except* the query square).

---

## 3. Weight-Tied Looping: Implicit Prelude/Coda & Algorithmic Phases

In `lp-8x4r`, per-visit relaxed deltas start at zero and only grow where strict weight sharing hurts. Measuring `||delta|| / ||base||` exposes exactly where strict looping breaks down:

- **Boundary pressure:** `blk 0` demands 2× larger `relax_norm1` (`0.22 / 0.23 / 0.38` across visits 2/3/4) because visit 1 reads raw board embeddings while visits 2–4 read a deep residual stream. Conversely, `blk 7` visit 4 blows up `relax_norm2` to **65%** of base norm because the final visit must execute a huge FFN readout projection using *only* a 128-dim RMSNorm vector.
- **Universal final-block "coda explosion":** In every model, the final block fires a sharp FFN update that compresses activation effective rank `eRank` into the readout heads (`lp-8x4r` `blk 7` FFN update norm is `1.6 / 2.2 / 3.3` on visits 1–3, then jumps **4.3× to `14.0`** on visit 4, compressing `eRank` from `34.0 → 26.0`).
- **Orthogonal per-visit routing:** Rank-4 Q/K LoRAs completely saturate all 4 singular values (`1.00 / 0.85 / 0.73 / 0.61`) and stay mutually orthogonal across visits (`cos(v2, v4) = -0.035`).
- **Why looping saturates after ~4 loops:** `lp-8x4r`'s residual `eRank` plateaus by Loop 2–3 (`25.7 → 32.1 → 34.0 → 32.6`, vs. `44.7` in `d=160` `sz-2m` and `71.8` in `d=256` `tx-9m`), with `CKA(L2, L3) = 0.988`. Easy puzzles (`<1100`) are already **89.4%** solved at Loop 2, whereas hard puzzles (`>=1900`) climb through every single loop: **`39.2%` (L1) → `51.2%` (L2) → `60.7%` (L3) → `70.1%` (L4)**.

### Symbolic Concept Probes Across Loops (ROC-AUC on 1,200 Held-Out Boards)

Closed-form ridge probes over the 64 square activations show a clean division of labour:

| `lp-8x4r` step | `our_att` | `opp_att` | `our_hang` | `opp_hang` | `pinned` | `best_fr` | `best_to` | `rep_fr` | `rep_to` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 0 (stem) | 0.805 | 0.796 | 0.956 | 0.965 | 0.917 | 0.955 | 0.745 | 0.956 | 0.708 |
| **Step 8 (end L1)** | **0.9974** | **0.9965** | **0.9970** | **0.9987** | **0.9970** | 0.977 | 0.946 | 0.965 | 0.916 |
| Step 16 (end L2) | 0.9953 | 0.9949 | 0.9932 | 0.9985 | 0.9937 | 0.981 | 0.968 | 0.967 | 0.935 |
| Step 24 (end L3) | 0.9943 | 0.9947 | 0.9922 | 0.9982 | 0.9941 | 0.986 | 0.976 | 0.974 | 0.946 |
| **Step 32 (end L4)** | 0.9906 | 0.9929 | 0.9920 | 0.9969 | 0.9907 | **0.990** | **0.975** | **0.980** | **0.953** |

**Loop 1 solves 1-ply board geometry (`>0.997` AUC).** Loops 2–4 compute 1-ply move selection and **2-ply opponent-reply lookahead** (`rep_fr`, `rep_to` climb monotonically through step 32), while slightly overwriting raw 1-ply attack sharpness inside `d=128`.

---

## 4. Width vs. Depth at Matched Elo (`lp-8x4r` vs. `sz-2m`)

Despite tying overall (~1950 Elo; 78.57% vs. 78.30% 10k puzzles; `0.0172` vs. `0.0173` regret), narrow deep (`lp-8x4r`, `d=128, 32L`) and wider shallow (`sz-2m`, `d=160, 8L`) play remarkably complementary chess:
- **11.59% disagreement on 10k puzzles** (oracle union = **84.23%**, close to 9.4M `tx-9m`'s 85.98%).
- **Depth wins deep, quiet tactics & endgames:** `2200+` puzzles (**+2.83%**), `4+ move` puzzles (**+3.69%**), quiet first moves (**+1.80%**), endgames ≤10 pieces (**+1.12%**).
- **Width edges shallow pattern recognition:** `<1000` (`+0.40%`), mate puzzles (`+0.37%`), first-move checks (`+0.33%`).
- **>50% disjoint blunders:** On 20k roots, a simple 50/50 logit ensemble cuts regret from `0.0172 / 0.0173 → 0.0162` (more than halfway to `3.44M` `sz-3.5m`).

---

## 5. Blunder Autopsy & Causal Patching

Why do ~1M single-pass nets still blunder ~1.7% of moves — and why does `top_k=3` catch 64% of them?

1. **The model already knows the opponent's refutation at the root:** On `lp-8x4r`'s saved blunders, the auxiliary root `reply_head` predicts the exact opponent refutation to the blunder **42.4% top-1 / 68.7% top-3** — *more often* than it predicts the reply to the good move (`32.7%`). In 86% of cases, the blunder simply fails to stop a pre-existing opponent threat.
2. **Frozen-`h` probing proves move-conditional safety isn't linearly readable:** Training bilinear or MLP `Q(s, a)` heads on frozen final `h` fails to match `top_k=3` (`0.0188–0.0288` vs. `0.0128` regret). Frozen `h` encodes *unconditional* threats, not *move-conditional* threat neutralization.
3. **Value blind spot on blunder children:** Value MAE on blunder children is **~4.4× worse** than on ordinary chosen moves (`0.193` vs. `0.044`), though on-policy top-5 Child-Value training cuts that error by 10–15%.
4. **Causal patching of Expected-Regret fixes:** Fine-tuning `lp-8x4r` with a BT4-valued Expected-Regret loss (`E_p[regret]`) fixes 47–73 OOD blunders (net −20 to −31 on 20k roots). Transplanting individual components from the fine-tuned model back into `lp-8x4r` isolates *where* blunder avoidance lives:

| Causal component transplanted into `lp-8x4r` | Margin-flip recovery (`k6_er5_cv15`, $n=47$) | Blunders flipped |
|---|---:|---:|
| `ONLY pol_head + norm_out` | 6.2% | 25.5% |
| `ONLY relax_* + step_emb` | 3.1% | 12.8% |
| `ONLY Loop 3` | 25.0% | 40.4% |
| `Prefix L1..L3` | 61.2% | 63.8% |
| **`Full ft backbone + BASE pol_head`** | **85.6%** | **89.4%** |
| `swap attn_only` vs. **`swap ffn_only`** | 35.0% vs. **39.8%** | 46.8% vs. **57.4%** |
| `swap blk0_3` vs. **`swap blk4_7`** | 26.4% vs. **49.1%** | 40.4% vs. **74.5%** |
| **`swap shared_weights_only`** | **79.1%** | **85.1%** |

**Mechanistic takeaway:** Blunder avoidance is a distributed multi-loop **shared backbone circuit** — dominated by **FFNs** and **blocks 4–7**, with super-additive Loop 1–3 → Loop 4 interaction — NOT a policy-head or Q/K-LoRA patch.

---

## 6. Closing the Loop: Interp-Predicted Architecture Wins

Sections 3–5 produced two falsifiable architectural predictions:
1. **Widen the looped core (`d=128 → 160`)** to relieve the `eRank` ceiling (~34D) while keeping ~1.1M params via fewer unique blocks looped more times (`5×160` × 5 loops = 25L, `1.124M`).
2. **Relax the FFN (`--relax-ffn-rank 4`)** so `blk 7` visit 4 no longer explodes `relax_norm2` / `dFFN` and FFNs can specialize across loops.

Tested head-to-head in a controlled 50M-position screen against `sc-relax4` (`8×128, 0-7*4, r4`, `1.138M`):

| Arm | Inf Params | Eff. L | Final `eRank` | Final `dFFN` | 10k Pz (1-pass) | 10k Pz (`k=3`) | 1-Pass Regret | Single-Pass H2H Elo | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sc-relax4` *(baseline)* | 1.138M | 32 | 37.0 | 10.29 | 75.61% | 84.22% | 0.0202 | 0 *(anchor)* | 15.7 |
| **`sc-w160-5x5r`** | **1.124M** | **25** | **39.9** | 16.18 | 75.60% | **85.12%** (+0.90%, $p=.0025$) | **0.0195** | **+13 ± 32** | **12.7** |
| **`sc-relax4-ffn`** | 1.204M | 32 | **45.3** | **6.13** | **75.72%** | **84.85%** (+0.63%, $p=.034$) | **0.0194** | **+15 ± 32** | 19.5 |
| `sc-pc6x5r` *(explicit P+C)* | 1.138M | 32 | 32.3 | 25.60 | 75.05% | 84.52% | 0.0196 | — | 15.9 |

Both mechanistic predictions held:
- **FFN LoRA relaxation** eliminated the final-block `dFFN` spike (`10.29 → 6.13`), lifted `final_eRank` from `37.0 → 45.3` (higher than `d=160`!), and delivered the best 1-pass puzzles, regret, and H2H Elo.
- **`5×160` × 5 loops** achieved a clean Pareto win over `8×128` × 4 loops with **fewer params** and **20% faster inference** (`25L` vs. `32L`).

### Stability Finding & Scaling to the Strict `<1M` Flagship (`lp1m-4x160x8`)

Pushing relaxation to `4×160` looped `8×` (`< 1M` total params) uncovered a sharp failure mode: un-normalized bilinear Q/K LoRAs trained at Muon's `2e-3` AdamW LR exploded at `blk 1` visit 2 (`||dQ||` → `362–445` vs. `~1.5`), collapsing accuracy (`69.54%`), while `relax_ffn` remained completely calm (`1.1–4.1`).

Dropping Q/K LoRA (`--relax-rank 0`) and reallocating to **FFN-only rank-4 LoRA** (`--relax-ffn-rank 4`):
1. **Eliminated the instability completely** (`max_n1 = 11.3`, `max_rf = 4.58`), cut training VRAM by 2.5 GB, and boosted throughput +21%.
2. **Won the strict `<1M` 50M bake-off** (`sub1m-4x160x8-ffn`, `0.964M` inf / `0.984M` total): `75.14%` 1-pass / `84.36%` `k=3` puzzles (beating `1.138M` `sc-relax4`'s `84.22%` with 15.3% fewer params) and the lowest `k=3` regret (`0.0141`) of any 50M model.
3. **Scaled cleanly to 150M (`lp1m-4x160x8`, included in `v0.1.0`):** Reached **`53.98%` val top-1**, **`77.06%` 1-pass / `86.51%` `k=3` puzzles** (`2200+`: 48.2%), and **`0.0130` `k=3` regret** (0.9% blunders) — beating both `1.89M` `sz-2m` and `1.04M` `lp-8x3` on `val top-1`, `k=3` puzzles, and `k=3` regret while staying strictly under 1M total parameters.
