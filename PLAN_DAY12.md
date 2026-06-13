# Day 12 Plan — Closing the gap to 0.96390

## Where we stand (end of Day 11)

- **Champion: v28 = board 0.96217** (v25 pool + tuned winners cv_ep + cv_big). New best.
- **Leader: 0.96390. Gap = 0.00173.**
- Today's 5 submissions used: learntemp(0.95473), v25(0.96216), v26(0.96215), v27(0.96215), v28(0.96217).

## The decisive diagnostic (tools/diag_transfer.py) — read this first

Held-out gains are NOT transferring to the board (held-out +0.0009 -> board +0.00001). We proved WHY:

- **It is NOT a distribution mismatch.** Held-out vs board have near-identical score distributions
  (sharp[0.4,0.6] 0.0199 vs 0.0191; frac>0.5 0.425 vs 0.426) and similar connectivity (0.621 vs 0.581).
- **It is SCALE x CORRELATION.** The board is 15x larger (2.05M vs 136k). Every variant we build is
  **corr 0.9999** with the champion — they disagree on only ~1500-3000 board pairs, and those are
  ~break-even. On held-out, flipping 1584 boundary pairs correctly = +0.0116; the SAME 1584 is only
  0.077% of the board.
- **To close +0.0017 we must NET-CORRECTLY flip ~3500 currently-wrong board pairs (0.17% of 2.05M).**
  Boundary reshuffling within the CNS family cannot do this. We need predictions DECORRELATED-yet-accurate
  vs the champion, on a LARGE population — ideally the thin-evidence connected region (conn 1-3, 77% of
  held-out errors).

## KEY ASSET discovered: MAGNN is genuinely decorrelated

- `outputs/scores/v22magnn.npy` (MAGNN board scores, GNN model, already deployed).
- **corr(v28, MAGNN) = 0.9769** (vs 0.9999 for all CNS variants). They disagree on **81,770 board
  labels** (4%). This is the large-population decorrelation the diagnostic says we need.
- MAGNN is individually weaker (pure-MAGNN pool = 0.95915), so heavy weight drags. The bet is that a
  SMALL injection surfaces MAGNN's decorrelated-CORRECT flips where the champion is uncertain.

## Tomorrow's priorities (5 submissions, each needs approval before submit)

### P0 — FIRST submission: v29 MAGNN decorrelation injection (already built, ready)
- File: `outputs/submissions/v29_magnn_inject10.csv` (= 0.90*v28 + 0.10*MAGNN; 11,672 flips vs v28,
  sharp 0.020, pos_rate 0.4952). Built today but blocked by the daily quota.
- **This is the judgment test.** If board > 0.96217 -> decorrelation injection works -> invest in P3.
  If board drops -> MAGNN too weak, decorrelation-injection dead end -> skip P3, focus elsewhere.

### P1 — all-tuned undiluted pool (uses P16 overnight retune)
- P16 (running overnight) re-deploys base/meta/cvbag/dropbag with the winning recipe
  (--max-epochs 80 --lr 1e-3) -> pool_base_t/meta_t/cvbag_t/dropbag_t.npz.
- Build a pool of ONLY tuned members: base_t + meta_t + cvbag_t + dropbag_t + cv_ep + cv_big +
  cv_combo + cv_big8 + cv_ep_lo + semknn. No default/weak members to dilute.
- Held-out tight pool of tuned configs already = 0.9532 (vs champion 0.9522). Expected board:
  +0.0001~0.0003 (the "bank a bit more from tuning, undiluted" play). Submit if sharp + sensible flips.

### P2 — selective MAGNN injection (refinement of P0, if P0 helps)
- Instead of global 10%, inject MAGNN ONLY where the champion is uncertain (|score-0.5| small) AND
  MAGNN is confident. Protects the easy pairs from MAGNN's weakness; targets the high-value
  decorrelated flips. Higher EV than the global blend.

### P3 — NEW decorrelated architectures (the real shot at 0.0017; multi-hour, conditional on P0)
- If P0/P2 confirm decorrelation helps, train 2-3 genuinely different model classes for an ensemble:
  GraphSAGE/GCN link predictor, SEAL-style subgraph labeling, and/or a feature-MLP. Each is weaker but
  decorrelated; blended at modest weight they can net-flip more board pairs correctly.
- Target the thin-evidence connected region (conn 1-3) specifically.

## What is EXHAUSTED (do not revisit)
- Same-family tuning/ensembling: hidden/heads/wd/dropout/neg-ratio/epochs, bagging diversity,
  cold-start weight, content scalars, fusion variants (HINormer/R-HGNN/HetTree), cv_combo stacking.
  All corr 0.9999 with champion -> cannot close the gap.
- Cold-start: semknn was the win (+0.00007), extracted/saturated. NodeDup + self-train failed.

## Honest expectation
We may squeeze +0.0001~0.0005 more (P1/P2). Closing the full 0.0017 requires P3 landing a decorrelated
model that is genuinely better on the thin-evidence region — uncertain, but it is the only lever left.
