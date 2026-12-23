# Inside a 1M Looped Chess Transformer

Searchless chess transformers provide an unusually crisp laboratory for mechanistic interpretability. Every board position has exact symbolic ground truth (legal attacks, hanging pieces, pins, mate threats, and Stockfish action values) over 64 fixed spatial tokens, explicit 15×15 relative attention biases, and bilinear move heads. Even more usefully, our model suite contains single-variable controlled checkpoints isolating optimizer choice, loop depth, width versus depth at matched Elo, and relaxation mechanism.

This essay presents five mechanistic findings from those controlled pairs and closes the loop by showing how mechanistic diagnosis directly predicted two validated architecture improvements, including our strict sub-1M flagship.

## Emergent Chess Geometry

Every transformer block adds a learned 15×15 relative positional bias indexed by `(Δrank, Δfile)` between every pair of squares, initialized to zero with no chess-movement prior. A uniform 15×15 grid places 65 of 225 cells (28.9%) on legal chess offsets (orthogonal rays, diagonal rays, knight jumps, and self). After training, every model concentrates 65% to 72% of centered relative-bias energy onto chess offsets: roughly 27% to 29% orthogonal rays, 23% to 27% diagonal rays, 9% to 12% knight jumps, and 5% to 9% self.

<p align="center">
  <img src="../figures/fig04_chess_geometry.png" width="100%" alt="Emergent 2D chess geometry learned in 15x15 relative attention bias">
</p>
<p align="center">
  <sub><strong>Figure 4. Emergent 2D chess geometry learned from scratch in <code>rel_bias</code>.</strong> Centered 15×15 relative attention bias grids (<code>Δrank, Δfile</code>, z-scored and clipped at ±4σ) from six heads of the 1.14M looped model (<code>lp-8x4r</code>). Warm coral indicates positive attention bias, blue indicates suppression, and the black center square marks <code>(0, 0)</code>. Heads spontaneously specialize into rook rays (B4 H2, 77% energy), bishop rays (B5 H3, 72%), knight jumps (B4 H3, 55%), forward pawn captures (B0 H1, +6.0σ), backward opponent pawn threats (B0 H3, +4.5σ), and an anti-self global head (B7 H3, self −13.3σ).</sub>
</p>

Because the input board is vertically mirrored to the mover's perspective, symmetry emerges strictly from the rules of the game. Left-right mirror correlation across heads reaches +0.88 to +0.97 (`+0.880` on looped `lp-8x4r` and `+0.888` on unlooped `ab-16h-hd8`, `+0.92` to `+0.97` on the others), whereas forward-backward correlation stays at +0.63 to +0.73 because pawns move directionally. As shown in Figure 4, early heads split into forward pawn-capture detectors (`+1, ±1`) and backward opponent pawn-threat detectors (`−1, ±1`), while late layers consistently form anti-self global broadcast heads (`self_z` from −9σ to −14σ) that pool context from every square except the query itself.

## Muon Prevents Rank Collapse

Comparing two identical 8-layer models trained on the same 100M Stockfish positions with the same random seed (`tx-1m-deep-8h` with AdamW at 74.0% puzzles vs. `tx-1m-deep-8h-muon` with Muon on 2D block weights at 74.7% puzzles) exposes a consistent spectral difference across every matrix. Muon raises effective rank by +6.6 to +9.7 dimensions across query, key, value, output, and feed-forward projections while cutting inter-head query-key cosine redundancy nearly threefold (0.047 to 0.017).

<p align="center">
  <img src="../figures/fig05_muon_and_loops.png" width="100%" alt="Muon layer-wise effective rank and loop-by-loop computational phases">
</p>
<p align="center">
  <sub><strong>Figure 5. Spectral preservation under Muon and iterative computation across loops.</strong> <strong>(a)</strong> Normalized effective rank (<code>eRank / d</code>) per block for the exact controlled AdamW vs. Muon pair (<code>tx-1m-deep-8h</code> vs. <code>tx-1m-deep-8h-muon</code>). AdamW collapses <code>Wq</code> rank at Layer 0 (0.25) and FFN <code>w3</code> at Layer 7 (0.48), whereas Muon preserves rank at both boundaries (0.47 and 0.62). <strong>(b)</strong> Symbolic ridge-probe ROC-AUC and hard-puzzle (≥1900 Elo) solve rates across depth in <code>lp-8x4r</code>. Loop 1 solves 1-ply board geometry (>99.7% AUC), while 2-ply opponent-reply probes and hard puzzles (39% to 70%) climb through Loop 4.</sub>
</p>

The largest gap occurs at the two low-rank boundaries of the network (Figure 5a). At Layer 0, where attention reads discrete 13-piece and 64-square embeddings, AdamW collapses normalized `Wq` and `Wv` effective rank to 0.255 and 0.235; Muon's orthogonalized updates nearly double both to 0.466 and 0.439. At Layer 7, immediately before the policy and value heads, AdamW compresses FFN output `w3` to 0.484 against Muon's 0.615.

## What Do Loops Compute?

Inside the 4-loop relaxed model (`lp-8x4r`), zero-initialized per-visit deltas grow only where strict weight tying hurts, acting as an automatic pressure gauge. Block 0 demands twice as much RMSNorm correction across later visits (`||Δ||/||W||` = 0.22, 0.23, 0.38) because Visit 1 reads raw embeddings while Visits 2 through 4 read a deep residual stream. Conversely, Block 7 on Visit 4 inflates its second RMSNorm delta to 65% of base weight norm and fires a 4.3× larger FFN update (norm 14.0 vs. 1.6 to 3.3 on Visits 1 through 3), compressing activation effective rank from 34.0 to 26.0 into the readout heads. Meanwhile, rank-4 Q/K LoRAs saturate all four singular values and stay mutually orthogonal across visits (`cos(v2, v4) = −0.035`).

Closed-form linear ridge probes over the 64 square activations (1,200 held-out boards, Figure 5b) reveal a clean algorithmic division of labor across loops. By the end of Loop 1 (step 8), linear probes already decode 1-ply board geometry almost perfectly: our attacks (99.7% ROC-AUC), opponent attacks (99.7%), our hanging pieces (99.7%), opponent hanging pieces (99.9%), and pins (99.7%). Loops 2 through 4 do not refine static board state; instead, they drive multi-ply lookahead. Probes for the best move's target square climb from 94.6% to 97.5%, probes for the 2-ply opponent reply climb monotonically through step 32 (91.6% to 95.3%), and solve accuracy on hard puzzles (≥1900 Elo) climbs from 39.2% at Loop 1 to 51.2%, 60.7%, and 70.1% at Loop 4.

Comparing matched-Elo narrow-deep looped (`lp-8x4r`, width 128, 32 layers, 1947 Elo) against wider-shallow unlooped (`sz-2m`, width 160, 8 layers, 1942 Elo) confirms that depth and width specialize differently. Despite tying overall, the two models disagree on 11.6% of the 10k puzzles (oracle union 84.2%) and over half of their blunders are disjoint. Depth wins hard tactics (`2200+`: +2.8%), 4+ move lines (+3.7%), quiet first moves (+1.8%), and sparse endgames (+1.1%), whereas width edges shallow pattern recognition (`<1000`: +0.4%, mate-in-1: +0.4%, checks: +0.3%).

## Where Do Blunders Live?

Why do 1M single-pass models still blunder 1.7% of moves, and why does one-ply `top_k=3` catch 64% of those blunders? Three diagnostic probes rule out simple explanations. First, on `lp-8x4r`'s blunders, the auxiliary root reply head already predicts the opponent's exact refutation 42.4% top-1 and 68.7% top-3, more often than it predicts the reply to the good move (32.7%). In 86% of cases, the blunder fails to stop a pre-existing threat. Second, training action-value `Q(s, a)` probes on frozen final activations fails to match `top_k=3` (0.0188 to 0.0288 vs. 0.0128 regret): the root residual stream encodes unconditional threats rather than move-conditional safety. Third, a working-memory eviction test falsifies naive feature forgetting: on the exact subset where `lp-8x4r` blunders at Loop 4 while `sz-2m` succeeds, the `our_hang` probe remains at 0.9977 ROC-AUC at Loop 4 (down only 0.0003 from Loop 1).

To locate where blunder avoidance actually lives, we fine-tune `lp-8x4r` with a BT4-valued Expected-Regret objective that fixes 47 out-of-distribution blunders, then transplant individual components from the fine-tuned checkpoint back into the base model (Figure 6a). Transplanting only the policy head and final norm recovers just 6.2% of the margin flip, and transplanting only the relaxed deltas recovers 3.1%. By contrast, transplanting the shared backbone weights recovers 79.1% (and the full backbone with the frozen base policy head recovers 85.6%), led by feed-forward layers (39.8% vs. 35.0% for attention) and late blocks 4 through 7 (49.1% vs. 26.4% for blocks 0 through 3). Blunder avoidance is a distributed multi-loop FFN circuit rather than a head-level reweighting.

<p align="center">
  <img src="../figures/fig06_causal_patching.png" width="100%" alt="Causal patching of blunder fixes and controlled 50M architecture validation">
</p>
<p align="center">
  <sub><strong>Figure 6. Causal patching locates blunder avoidance in late-block FFNs and predicts architecture wins.</strong> <strong>(a)</strong> Margin-flip recovery when transplanting individual components from an Expected-Regret fine-tuned model back into <code>lp-8x4r</code> (47 out-of-distribution blunder fixes). The policy head (6.2%) and relaxed deltas (3.1%) explain little; shared backbone FFNs and late blocks dominate. <strong>(b)</strong> Controlled 50M-position screen validating both mechanistic predictions against baseline <code>sc-relax4</code>: FFN rank-4 LoRA cuts the final-block FFN spike (10.3 to 6.1) and lifts final activation effective rank (37.0 to 45.3), while both wider <code>5×160</code> and FFN-relaxed arms improve <code>top_k=3</code> puzzles.</sub>
</p>

## Interp-Predicted Architecture Wins

The diagnostics above produce two falsifiable predictions: widening the looped residual stream from 128 to 160 should relieve the 34-dimensional effective-rank bottleneck, and relaxing the FFN (`--relax-ffn-rank 4`) should eliminate Block 7's final-visit readout spike while letting late FFNs specialize across loops. Testing both predictions head-to-head in a controlled 50M-position screen against `8×128 × 4` Q/K-relaxed baseline (`sc-relax4`, Figure 6b) confirms both hypotheses. FFN relaxation eliminates the final-block FFN spike (10.29 to 6.13), raises final effective rank from 37.0 to 45.3, and improves `top_k=3` puzzles (+0.6%, `p = 0.034`), regret (0.0202 to 0.0194), and head-to-head Elo (+15). Widening to `5×160 × 5` delivers +0.9% on `top_k=3` puzzles (`p = 0.003`) with fewer parameters and 20% faster CPU inference.

Pushing to 8 loops strictly under 1M total parameters (`4×160 × 8`) reveals a sharp failure mode in Q/K LoRA relaxation. Unnormalized bilinear Q/K LoRAs trained at Muon's `2e-3` AdamW learning rate explode at Block 1 Visit 2 (`||ΔQ||` reaching 362 to 445 vs. ~1.5 normally), collapsing 10k puzzles to 69.5%, while FFN LoRA deltas stay calm (1.1 to 4.1). Dropping Q/K LoRA entirely and reallocating to FFN-only rank-4 LoRA eliminates the instability, reduces training VRAM by 2.5 GB, increases throughput 21%, and scales cleanly to 150M positions as our strict sub-1M flagship `lp1m-4x160x8` (0.96M inference / 0.98M total parameters, 1941 Elo, 86.5% `top_k=3` puzzles).

## Discussion and Open Questions

This sequence demonstrates a complete interpretability loop: spectral and activation audits identified a specific final-block FFN bottleneck, causal patching confirmed that blunder avoidance lives primarily in late-block FFNs, and moving LoRA relaxation from Q/K to FFN both cured an 8-loop instability and unlocked sub-1M parity with a 1.9M unlooped model. One open puzzle remains for our next mechanistic pass: at 150M positions, `lp1m-4x160x8` matches `lp-8x4r` in arena games (1941 vs. 1947 Elo) and `top_k=3` puzzles (86.5% vs. 86.8%), yet trails by 1.5% on single-pass puzzles (77.1% vs. 78.6%). Comparing how 8-loop FFN relaxation versus 4-loop Q/K relaxation allocates attention routing on single-pass tactics should clarify whether hybrid attention-plus-FFN relaxation (with normalized Q/K adapters) closes that gap.
