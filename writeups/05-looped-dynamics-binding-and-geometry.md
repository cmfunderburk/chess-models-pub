# Looped Dynamics, Binding, and Platonic Geometry

Scaling relaxed weight-tied looping from 1M to 3.4M parameters (`lp3.5m-6x256x4`, 2101 Elo single-pass / 2224 `top_k=3`, and its outcome-PPO fine-tune `rl-lp3.5m-sp`, 2143 Elo) opens up three deeper mechanistic questions that extend beyond chess to looped transformers and latent reasoning models generally:

1. **Quantization and perturbation dynamics of weight-tied loops:** Why do 4-loop networks lose *less* than parameter-matched unlooped models at INT4, while our 8-loop checkpoint collapses at INT3, and how does widening from `d=128` to `d=256` change iterative working memory?
2. **Is the single-pass vs. `top_k=3` gap a neural binding failure?** Do looped transformers actually execute multi-ply backward induction across loops, how do they separate true refutations from false ones, and why does outcome PPO prune move-1 sacrifices?
3. **Platonic geometry of iterative reasoning:** Can a single closed-form orthogonal rotation (*Plato's Key*) transfer *mid-calculation* tactical reasoning states across completely independent architectures, external authors, and RL fine-tuning—down to a single board square?

---

## Looped Scaling Anatomy and Quantization Perturbation Dynamics

Comparing `1.14M lp-8x4r` (`d=128`, 8×4) against `3.39M lp3.5m-6x256x4` (`d=256`, 6×4) on 512 held-out `valid.bin` boards shows that width breaks the 1M looped dimensionality ceiling. Whereas `d=128` saturated at activation effective rank `34.0` by Loop 2 (final `26.0`), `d=256` climbs monotonically through Loop 3 (`L1: 70.2 → L2: 82.6 → L3: 86.1`) before projecting into a final `norm_out` effective rank of `59.8`—matching `9.4M tx-9m`'s final rank (`59.6`) with 2.77× fewer parameters. Direct logit-lens accuracy splits cleanly by difficulty: easy puzzles (`<1100`) already reach `97.4%` by Loop 2 (`L1 84.6% → L2 97.4% → L4 98.0%`), whereas hard puzzles (`≥1900`) climb across all four loops (`44.0% → 60.6% → 65.2% → 71.8%`).

<p align="center">
  <img src="../figures/fig09_looped_mechanics.png" width="100%" alt="3-ply backward induction, 4-loop quantization resilience, and 0-ply Q(s, a) reranking">
</p>
<p align="center">
  <sub><strong>Figure 9. Looped-transformer mechanics at 3.4M parameters.</strong> <strong>(a)</strong> Causal single-square mean ablation across Loops 1–3 on <code>lp3.5m-6x256x4</code>: ablating the disjoint 3-ply target <code>t3</code> breaks 16.8% of solved <code>BOTH</code> tactics in Loops 1–2 before consolidating onto <code>t1</code> (91.2%), while ablating the 2-ply reply <code>t2</code> rescues 47.8% of <code>k3-only</code> failures after Loop 3 (8× control; 2.6× L1, 3.8× L2). <strong>(b)</strong> Quantized policy KL (INT4/INT3 vs. FP32) annotated with clean perturbation attenuation: 4-loop nets achieve stronger total end-to-end attenuation (0.40–0.44× vs. 0.49–0.70× unlooped) and beat matched unlooped controls at both INT4 and INT3, whereas our 8-loop <code>lp1m</code> checkpoint (0.56× total) suffers a large correlated-bias collapse at INT3. <strong>(c)</strong> 0-ply <code>Q(s, a)</code> reranking (<code>q_blend=0.50</code>, <code>sc35-s2-valq</code>) adds +0.95% single-pass puzzles (<code>p = 2.6×10⁻¹⁰</code>, 87.3% from <code>k3-only</code>) across &lt;1000–2199 before hitting a 2200+ SNR floor.</sub>
</p>

Perturbation audits clarify the INT4/INT3 quantization pattern noted in [Write-up 3](03-compression-and-knowledge.md) (Figure 9b). Weight flatness is falsified: every model shares identical group-64 weight outlier ratios (`2.63–2.65`) and quantization error (`10.9–11.1%` at INT4, `25.4–25.7%` at INT3). Injecting 1% clean-weight state noise after Loop 1 / Layer 2 reveals a subtler dynamical picture (being careful not to equate per-loop and per-block rates):

- **4-loop transformers achieve stronger end-to-end attenuation (`0.40–0.44×` total) and flatter INT4 drift:** Normalized per individual block, unlooped stacks actually attenuate slightly faster (`0.915` on `sz-3.5m` and `0.942` on `ab-8h` vs. `0.955` on `lp3.5m` and `0.963` on `lp-8x4r`), yet over the full depth 4-loop models attenuate more total noise (`0.40–0.44×` vs. `0.49–0.70×`) and plateau in INT4 residual drift (`lp3.5m`: `0.127 → 0.169 → 0.178 → 0.193` vs. `sz-3.5m`: `0.078 → 0.218`), beating parameter-matched unlooped models on policy KL at both INT4 (`0.058` vs. `0.068`) and INT3 (`0.424` vs. `0.571`). On puzzles the advantage holds only at INT4 (`lp3.5m` loses 2.9 points, `sz-3.5m` 4.3); at INT3 both lose about 29 points ([Write-up 3](03-compression-and-knowledge.md)).
- **Correlated INT3 bias collapse in our single 8-loop checkpoint (`lp1m`):** `lp1m-4x160x8` is still contractive under clean weights (`0.56×` total, `0.920×/loop`, `0.979×/block`), not literally divergent—yet across eight correlated passes through 25.5% INT3 weight bias, deterministic quantization drift spikes to `0.843` by Loop 3 (`2.46` policy KL). Testing a second 8-loop architecture is needed before generalizing to all 8-loop nets.
- **Architectural parallel:** Adding learnable per-step `residual_decay` scalars initialized at `1.0` (`sc35-s3-relax`) converged autonomously to loop means `[0.986, 0.770, 0.803, 0.871]`, damping mid-loop residual growth while improving every benchmark metric.

---

## Multi-Ply Backward Induction, True vs. False Refutations, and Binding Failure

Single-square mean ablation on multi-move puzzles with strictly disjoint `s1` (move-1 origin), `t1` (move-1 destination), `t2` (2-ply opponent reply destination), and `t3` (3-ply follow-up destination) gives causal evidence for **3-ply backward induction across loops** (Figure 9a). On `BOTH` puzzles (`n=250`), ablating the disjoint 3-ply target `t3` after Loops 1–2 breaks `16.8%` of solved tactics (`Δm = −0.90`, >5× control `3.2%`), then drops to `6.8%` after Loop 3 as causal weight consolidates onto `t1` (`33.6% → 70.0% → 91.2%`). Conversely, on `k3-only` failures (`n=134`), ablating the single 2-ply reply square `t2` after Loop 3 rescues `47.8%` (`Δm = +1.38` vs. `6.0%` control, 8× after Loop 3; 2.6× after L1, 3.8× after L2).

Two controls are essential before interpreting that `t2` rescue as a bug:
1. **Unbiased Loop-2 → Loop-4 turnover (`children-d13` `valid`, `n=5,000`):** Across ordinary game positions (removing `k3-only` selection bias), Loop 4 overturns Loop 2's top move on `37.6%` (`1,879`) of boards (`L2=0.0288 → L4=0.0140`). Of those flips, **`65.9%` are true saves** vs. `30.3%` false rejections, saving **`126` blunders while creating only `6`** (`21:1`; `rl-lp3.5m`: `110/5`, `22:1`).
2. **True vs. False Refutation `t2` ablation (SL vs. RL, Figure 10a):** Removing an opponent reply could trivially boost *any* move—including genuine blunders. Testing disjoint `t2` mean-ablation on **both** False Refutations (`k3-only`, `n=218` SL / `183` RL) and **True Refutations** (`children-d13` tempting blunders `reg ≥ 0.15` ranked top-3 at L1/L2 and correctly rejected by L4, `n=1,198` SL / `1,192` RL) against strictly occupancy-matched controls exposes the exact mechanism:

| Model | Stage | False Ref (`t2` Δm / `%flip`) | False `ctrl` | True Ref (`t2` Δm / `%flip`) | True `ctrl` | True `L2#1` `%flip` |
|---|---|---:|---:|---:|---:|---:|
| `lp3.5m` (SL) | after L1 | `+0.27` (`30.7%`) | `+0.04` (`6.4%`) | **`+1.59`** (`13.4%`) | `+0.05` (`0.8%`) | `17.5%` |
| `lp3.5m` (SL) | after L2 | `+0.57` (`41.7%`) | `+0.05` (`6.4%`) | **`+1.77`** (`14.1%`) | `+0.07` (`0.7%`) | `27.8%` |
| `lp3.5m` (SL) | after L3 | `+0.61` (`45.0%`) | `+0.04` (`4.1%`) | **`+1.55`** (`11.8%`) | `+0.09` (`0.6%`) | `20.6%` |
| **`rl-lp3.5m` (RL)** | after L1 | **`+0.57`** (`23.5%`) | `+0.04` (`5.5%`) | **`+1.86`** (`13.5%`) | `+0.09` (`0.8%`) | `18.7%` |
| **`rl-lp3.5m` (RL)** | after L2 | **`+1.07`** (`37.2%`) | `+0.07` (`4.9%`) | **`+2.06`** (`13.2%`) | `+0.10` (`0.8%`) | `25.2%` |
| **`rl-lp3.5m` (RL)** | after L3 | **`+0.95`** (`32.2%`) | `+0.06` (`2.2%`) | **`+1.72`** (`10.6%`) | `+0.10` (`0.6%`) | `18.7%` |

<p align="center">
  <img src="../figures/fig10_binding_and_platonic.png" width="100%" alt="True vs. false refutation sensitivity, Plato's Key counterfactual swaps, and Chess960 OOD generalization">
</p>
<p align="center">
  <sub><strong>Figure 10. Refutation sensitivity, cross-architecture Plato's Key swaps, and Chess960 OOD reasoning.</strong> <strong>(a)</strong> Disjoint <code>t2</code> mean-ablation margin lift in SL (<code>lp3.5m</code>) vs. outcome PPO (<code>rl-lp3.5m</code>). SL discounts true refutations ~3× harder than false ones (+1.77 vs. +0.57 at L2), while PPO nearly doubles the residual false-refutation penalty (+0.57 → +1.07). <strong>(b)</strong> Plato's Key counterfactual key swaps on minimal 1-piece board pairs (<code>n=248–400</code>): a single closed-form orthogonal rotation transfers mid-calculation tactics across unlooped → looped and external <code>Pawn-1M</code> → <code>lp3.5m</code> (61%–98% whole-board vs. 4%–7% random; 92%–105% of the recipient's own 1-square self-swap ceiling). <strong>(c)</strong> Standard chess (<code>children-d13</code>) vs. castling-free Chess960 (d=12, <code>n=600</code>): 1M looping's lead widens 2.5×, and 3.4M looped <code>lp3.5m</code> ties 9.4M unlooped <code>tx-9m</code> (0.0126 vs. 0.0127).</sub>
</p>

Two sharp conclusions follow:
- **Partial discrimination plus residual binding leakage:** `lp3.5m` (SL) does *not* apply a blind blanket discount—it penalizes True Refutations **`~3×` harder** in logit margin (`+1.77` vs. `+0.57` at L2). False Refutations flip more often (`45.0%` vs. `14.1%`) because they sit right on the Rank-1/Rank-2 boundary, so even an uncancelled `+0.6` residual `t2` penalty tips them below Rank 1.
- **Connection to RL sacrifice pruning:** We tested the 218 disjoint `k3-only` puzzles that supervised `lp3.5m` fails on move 1. RL already ranks the winning move first in 35 of them; on the 183 it still misses, the `t2` margin lift on False Refutations is nearly double SL's on the full 218 (`+0.57 → +1.07` at L2, `+0.27 → +0.57` at L1), while True Refutations rise by `+16%` (`+1.77 → +2.06`). Two caveats apply. The raw rescue rate fell (`41.7% → 37.2%` at L2), possibly because the 35 puzzles RL had already solved were the easiest to rescue. And the two models have not yet been compared on the same puzzles with error bars, so this is a candidate mechanism rather than an established cause. Move-1 sacrifices account for `42%` of RL's 1-pass puzzle drop.

Three additional measurements reinforce that the `1p → top_k=3` gap reflects a **move-conditional binding bottleneck** inside the shared 64-square residual stream:
1. **0-ply `Q(s, a)` reranking (Figure 9c):** Training a factored `Q(s, a)` head *jointly* with the backbone (`sc35-s2-valq`)—forcing move-conditional value separation inside the residual stream—adds `+0.95%` single-pass puzzles (`p = 2.6×10⁻¹⁰`, zero extra passes), with **87.3% (`138 / 158`)** of gained puzzles coming directly from `k3-only` (5.7× enriched over `neither`, led by move-1 sacrifices `+1.40%` and quiet moves `+1.21%`). This is a separate 50M-position test net, the blend weight was chosen on the same 10k puzzles, and single-pass `children-d13` regret did not improve (`0.0155 → 0.0158`).
2. **Loop 2–3 internal conflict signal (`children-d13` `n=2,000`, 5-fold CV):** A trained 1,536-dim linear probe over Loop 2–3 residual states at `(s1, t1)` + board mean predicts single-pass inaccuracies at **`0.805` AUROC** (`0.810` combined with loop dynamics) vs. **`0.658`** for raw untrained final-layer logit margin. At a **60% rerank budget** (saving 40% of `top_k=3` passes), the combined Loop 2–3 gate reaches **`0.01035` regret** (comparable to full `100%` `top_k=3` at `0.01050`, without paired CIs yet; simple `margin_L4` still edges it out at 20–30% budget: `0.01124` vs. `0.01173`). A matching trained Loop-4 residual probe has not been run yet, so we do not know how much of that signal Loop 4 discards.
3. **Loop-2 recall green-lights candidate-conditioned branching:** Across all 10,000 puzzles, `lp3.5m`'s **Loop-2 top-3 recall is already `96.36%`** (vs. `97.95%` at Loop 4; `90.10%` on `k3-only`), and **Loop-2 top-5 recall is `98.88%`** (`95.99%` on `2200+`, exceeding Loop-4 top-3's `94.53%`). Running Loops 1–2 once and forking candidate-marked Loops 3–4 over the top 3–5 moves (`8–12` loop-equivalents vs. `16` for `top_k=3`) is a direct next pilot once the GPU frees up.

---

## Plato's Key and Cross-Architecture Chess Geometry

In language models, Hazy Research's *Plato's Key* demonstrated that a closed-form orthogonal rotation + global scalar (Orthogonal Procrustes via SVD, zero gradient descent) maps hidden states across independent base LLMs on 1-hop factual recall, leaving open whether functional alignment extends to **multi-step reasoning states** or survives **post-RL fine-tuning**.

Because every 64-square chess transformer shares exact square-to-square alignment (zero tokenizer mismatch), we fit a single shared orthogonal Procrustes map $R \in \mathbb{R}^{d_A \times d_B}$ + global scalar $s$ across all 64 squares on 2,048 held-out `valid.bin` boards (`131,072` aligned vector pairs, strictly disjoint from all tests) across our unlooped (`ab-8h`, `sz-3.5m`, `tx-9m`), looped (`lp3.5m`), RL (`rl-lp3.5m-sp`), and external (`Pawn-1M`, independent MLX/GAB architecture and author) models:

1. **Counterfactual key swaps transfer mid-calculation tactics across architectures—down to a single square (Figure 10b):**
   On `248–400` minimal 1-piece-removal board pairs $(B_1, B_2)$ where Donor and Recipient agree on $m_1$ for $B_1$ and $m_2 \neq m_1$ for $B_2$ (with $m_2$ still legal on $B_1$), injecting rotated Donor$(B_2)$ mid-layer into Recipient$(B_1)$ causally flips Recipient's downstream move to $m_2$:

   | Donor → Recipient | Map | `n` | Whole-board `Proc_c → m2` | `Proc_u → m2` | `Rand → m2` | `1-sq Proc → m2` | `1-sq Self Ceiling` |
   |---|---|---:|---:|---:|---:|---:|---:|
   | `lp3.5m` (SL) → `rl-lp3.5m` (RL) | `L2 → L2` | 400 | **97.5%** | 97.8% | 6.0% | **25.5%** | 25.5% *(100%)* |
   | `tx-9m` (14L unl) → `lp3.5m` (6×4 loop) | `L7 → L2` | 319 | **85.3%** | 83.7% | 6.3% | **27.9%** | 28.2% *(98.9%)* |
   | **`Pawn-1M` *(ext MLX/GAB)* → `lp3.5m`** | `L4 → L2` | 248 | **74.2%** | **76.6%** | 4.4% | **30.2%** | 30.6% *(98.7%)* |
   | **`Pawn-1M` *(ext MLX/GAB)* → `ab-8h`** | `L4 → L4` | 260 | **60.8%** | 50.0% | 6.9% | **40.4%** | 38.5% *(105%)* |
   | `ab-8h s0` → `ab-8h s1` *(cross-seed)* | `L5 → L5` | 296 | **73.0%** | 72.6% | 5.7% | **20.3%** | 22.0% *(92.3%)* |

   On whole-board counterfactual swaps, rotating an external author's 0.94M MLX/GAB model (`Pawn-1M`, `d=96`) into Loop 2 of our 3.4M looped PyTorch transformer (`lp3.5m`, `d=256`) flips the move to $m_2$ **74.2%–76.6%** of the time vs. **4.4%** for a random orthogonal rotation (`n=248`); even swapping *only the single perturbed square* (leaving 63 squares untouched) flips `30.2%` against `lp3.5m`'s own `30.6%` single-square self-swap ceiling (`98.7%` ratio, ~1 board difference).

2. **Outcome RL does *not* break or rotate the Platonic key:**
   Between `lp3.5m` (SL) and `rl-lp3.5m-sp` (RL), `CKA = 0.9974 → 0.9905`, `tr(R)/d = 0.9975 → 0.9984`, and `R²(Identity) = 0.970–0.982` across all four loops. Independent donor transfer `tx-9m → SL` vs. `tx-9m → RL` achieves virtually identical puzzle accuracy at every loop (`L1: 86.2% vs. 85.0%`, `L2: 83.1% vs. 83.0%`, `L3: 82.2% vs. 81.6%`, `L4: 87.6% vs. 87.8%`). Pure outcome PPO preserves the Platonic coordinate system and tilts risk/refutation weights inside it.

3. **Matched-norm controls separate real donor transfer from near-tie jitter:**
   On `lp3.5m`'s `k3-only` failures (`n=379`), injecting `tx L7 → lp L2` rescues `29.3%` (`37.2%` of `tx`-solves, `20.6%` of `tx`-misses). However, matched-norm Gaussian noise (`19.8%` `valid.bin` flip) and shuffled-board donor deltas (`21.5%` flip) *already* bump `15.6%–16.1%` of `tx`-misses (`28.7%–29.4%` of `tx`-solves) because `k3-only` answers sit at Rank 2–3. The genuinely donor-specific cross-architecture signal lives strictly on moves the donor actually knows (`+7.8%` whole-board above shuffled-delta; **`+9.5%` on `{t2, t3}`-only above matched-norm Gaussian, `25.1%` vs. `15.6%`, and `3.9×` above strict occupancy-matched random 2-square swaps**).

4. **Causal intrinsic dimensionality & Leave-One-Out Chess Xenobrane:**
   - **SVD rank truncation ($R_k = U_{:,:k} V_{:,:k}^\top$):** Final readout (`tx L14 → lp L4`) already reaches `85.8%` at **`k=48`** (`88.1%` at `k=96`, matching `lp3.5m` baseline), whereas mid-calculation (`tx L7 → lp L2`) needs a wider **`96–128D`** working space—mirroring M5's passive `eRank` (`59.8` readout vs. `83–86` mid-loop). Truncating noisy tail singular vectors *improves* transfer everywhere (`tx→lp L2`: `84.1%` at `k=192` > `83.1%` full; `Pawn-1M → ab-8h`: `61.1%` at `k=64` > `59.2%` full `k=96`).
   - **Pooling sensitivity & signed motif gaps (following *Autobranes and Xenobranes*):** Building a frozen 64D leave-one-out Chess Xenobrane across six models over 1,000 motif-tagged puzzles confirms that pooling choice matters sharply: switching between 64-square `board_mean` and `active_squares` (`{s1, t1, t2}`) flips top-1 motif labels **49.7%** of the time, while `active_squares` raises LOO Xenobrane `R²` across every model (`tx-9m: 0.799 → 0.865`, `lp_sl: 0.703 → 0.860`, `Pawn-1M: 0.632 → 0.735`) and cuts mean motif-pair gaps 2×–4×. Under `active_squares`, both `lp_sl` and `lp_rl` share an identical looped signature—over-merging `move1_check` with `k3_only_trap` (`+0.321`), `quiet_tactic` (`+0.307`), and `move1_sacrifice` (`+0.292`)—while per-visit dedicated keys track `lp3.5m`'s LOO Xenobrane `R²` peaking at Loop 2 (`0.848`) before peeling into its final coda (`L3: 0.812 → L4: 0.697`).

---

## Outlook

Together, these results close several open loops and point cleanly to the next phase of interpretability work:
- **Developmental snapshots of larger looped nets:** Inspecting intermediate checkpoints saved during training can show when Loops 1–4 specialize, when 3-ply `t3` induction turns on, and whether residual false-refutation penalties shrink with width (`d=448` and beyond).
- **Targeted Cross-Loop Transcoders (M1):** With True vs. False Refutation sets now isolated, sparse FFN transcoders across Visits 1–4 can look directly for the features that separate sound sacrifices from true blunders.
- **Candidate-conditioned Loops 3–4:** Given `96.4%` Loop-2 top-3 (`98.9%` top-5) recall, fine-tuning `lp3.5m` to branch marked candidate trajectories inside Loops 3–4 will directly test whether resolving residual-stream binding recovers the bulk of `top_k=3` at half the compute without external move generation.
