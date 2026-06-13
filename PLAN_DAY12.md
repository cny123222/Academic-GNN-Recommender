# Day 12+ Plan — closing the gap to the leader (now 0.96438)

## Where we stand (end of Day 11)
- **Champion: v28 = board 0.96217** (v25 pool + tuned cv_ep + cv_big).
- **Leader: 0.96438 and still climbing (was 0.96390). Gap = 0.0022.** The leader actively improving
  strongly implies a structurally stronger model, NOT just a tuned CNS-GNN.
- Day 11 used all 5 submissions (learntemp, v25, v26, v27, v28).

## THE decisive diagnostic (tools/diag_transfer.py) — the core insight
Held-out gains do NOT transfer to the board (held-out +0.0009 -> board +0.00001). Proven cause:
- NOT distribution mismatch (held-out vs board score/connectivity distributions are near-identical).
- It is **SCALE x CORRELATION**: board is 15x larger (2.05M), and every variant we build is **corr
  0.9999** with the champion -> they disagree on only ~1500-3000 ~break-even board pairs.
- **To close +0.0022 we must NET-CORRECTLY flip ~4500 currently-wrong board pairs.** Boundary
  reshuffling within the CNS family cannot. Need DECORRELATED-yet-ACCURATE predictions on a large
  population, ideally the thin-evidence connected region (conn 1-3 = 77% of held-out errors).

## CRITICAL historical caveat (do not forget)
On this balanced-random-negative, GLOBAL-THRESHOLD macro-F1 board, learned GNNs repeatedly lifted
**AUC (ranking) but NOT F1**: SEAL-feature-fusion, Katz, MAGNN-residual all hit this wall. So a new GNN
risks the same "AUC up, F1 flat" trap. New architectures are NOT a guaranteed win.

## What's already been tried (so we don't repeat)
- MAGNN (src/models/magnn.py): BUILT, decorrelated (corr 0.977 vs champion), board deficit (~0.959 solo).
- GAT-style attention: folded into hgnn.py / the CNS connector attention.
- LightGCN propagation (--prop): inert.
- SEAL: only the FEATURE-FUSION form (--feat-fusion) tried -> negative. True SEAL (enclosing-subgraph
  labeling + DGCNN) NOT built. diag_subgraph_size.py scoped it.
- Residual feature-MLP: tried (matches, doesn't beat). Standalone content-MLP member NOT built.
- NOT built at all: GraphSAGE link-pred, true SEAL, standalone feature-MLP.
- Tuning EXHAUSTED near 0.9527: hidden(128/192/256), heads(1/4/8), epochs(40/80/120), lr(2e-3/1e-3/7e-4),
  prop, cv_combo stacking — adjacent points all <= cv_ep/cv_big. Cold-start (semknn) extracted.

## KEY ASSET: MAGNN decorrelation
- outputs/scores/v22magnn.npy: corr 0.9769 with v28, disagree on 81,770 board labels (4%).
- This is the large-population decorrelation the diagnostic demands. The bet: a SMALL injection surfaces
  MAGNN's decorrelated-CORRECT flips where the champion is uncertain.

## TOMORROW — ordered plan (5 submissions/day, each needs my-then-user approval)

### P0 (FIRST submit) = THE DECISION GATE: v29 MAGNN injection — ALREADY BUILT
- File ready: `outputs/submissions/v29_magnn_inject10.csv` (0.90*v28 + 0.10*MAGNN; 11,672 flips vs v28,
  sharp 0.020, pos_rate 0.4952). Was quota-blocked Day 11.
- **Interpretation is the whole point:**
  - board > 0.96217 -> decorrelation injection MOVES F1 -> proceed to P3 (build new decorrelated models).
  - board <= 0.96217 -> even the readiest decorrelated asset can't move F1 -> new GNNs likely hit the
    AUC-not-F1 wall too; do NOT sink days into P3. Pivot to calibration / data-usage investigation.

### P1 = all-tuned UNDILUTED pool (uses P16 overnight output)
- P16 produces pool_base_t / meta_t / cvbag_t / dropbag_t (.npz). Build a pool of ONLY tuned members:
  base_t + meta_t + cvbag_t + dropbag_t + cv_ep + cv_big + cv_combo + cv_big8 + cv_ep_lo + semknn.
- Tight tuned pool held-out already 0.9532 (+0.0010 vs champion). This is the definitive test of the
  user's "re-tune everything, no dilution" idea. Expected board +0.0001~0.0003. Submit if sharp.

### P2 = selective MAGNN injection (only if P0 helps)
- Inject MAGNN ONLY where champion uncertain (|score-0.5| small) AND MAGNN confident. Protects easy
  pairs from MAGNN's weakness; targets the high-value decorrelated flips. Higher EV than global 10%.

### P3 = NEW decorrelated architectures (multi-day, ONLY if P0/P2 show decorrelation moves F1)
- Build/train 2-3 genuinely different model classes: GraphSAGE/GAT link-pred, true SEAL subgraph
  labeling, standalone feature-MLP. Each weaker but decorrelated; ensemble at modest weight.
- Target thin-evidence connected region (conn 1-3). Watch F1 not just AUC (the historical trap).

### Background (low priority) = finish the hparam sweep
- Optional: sweep the UNtested knobs (dropout, wd, neg-ratio, ssl-weight/temp/drop, hidden 384) to fully
  close the "did we tune enough" question. Low EV (corr 0.9999), only run when GPU idle.

## P16 status (overnight, running now, pid was 412342)
- Re-deploying base/meta/cvbag/dropbag with --max-epochs 80 --lr 1e-3 (winning recipe), sequential.
- ~35-40 min each, ~2.5-3 h total. Started 00:58, **ETA ~03:30-04:00**. Outputs: logs/pool_*_t.npz.
- Check tomorrow: `grep -E "DONE|saved" logs/p16_retune_all.log` and `ls logs/pool_*_t.npz`.

## Honest expectation
P1/P2 may add +0.0001~0.0005. The leader at 0.96438-and-climbing is doing something we haven't
cracked; closing 0.0022 likely needs P3 to land a decorrelated model that genuinely wins on the
thin-evidence region AND moves F1 (not just AUC). Uncertain, but P0 tells us whether it's worth trying.
