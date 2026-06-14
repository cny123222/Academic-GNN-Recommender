# Day 12+ Plan — closing the gap to the leader (~0.9650 and climbing)

## ============ DECISIVE VERDICT (end of Day 12) ============
Three well-motivated, well-validated attempts to beat v28 ALL FAILED on the board, regardless of the
held-out signal. The held-out metric is NOT predictive of board movement at this resolution.

| attempt                     | held-out | BOARD            |
|-----------------------------|----------|------------------|
| v28 champion                | base     | 0.96217 (BEST)   |
| v31 undiluted re-tune        | +0.0010  | 0.96191 (-0.0003)|
| v22 global MAGNN fusion avg | -        | 0.95915 (-0.003) |
| v33 GATED fusion (2.7% band)| +0.0014  | 0.96158 (-0.0006)|

Even the gated fusion (touches only 2.7% of pairs, +0.0014 held-out, faithful deploy corr 0.9686)
LOST on the board: its band-flips are net-WRONG on the 2.05M board (the 136k held-out test under-
represents the board's harder cold/disconnected region). => held-out gains do not transfer.

CONCLUSION: 0.96217 (v28) is our genuine ceiling. NEITHER tuning-combos NOR decorrelation (global or
gated) move the board. Spending more submissions guided by held-out is gambling. LOCK v28 as final.
The leader's ~0.9650 is beyond our current toolbox (more data / a stronger model class / different
framing). Only a fundamentally new INFORMATION source (not a re-mix of our existing signals) could help.
## ==========================================================


## Where we stand (Day 12 midday, after v31)
- **Champion / LOCKED BEST: v28 = board 0.96217** (v25 pool + tuned cv_ep + cv_big). Make sure this is
  one of the 2 final-selected submissions at the end.
- **Leader: ~0.9650 and STILL climbing (was 0.96390 -> 0.96438 -> ~0.9650). Gap now ~0.0028.** The fast,
  steady climb increasingly implies a structurally different / stronger approach (bigger model, external
  data, or a model class we have not used), NOT a tuned CNS-GNN. CNS cannot close this by tuning.
- Day 12 used 1 submission so far: v31 (0.96191, REGRESSION).

## v29 DECISION (resolved): DO NOT submit the naive global v29
- Old v29 = 0.90*v28 + 0.10*MAGNN (global soft-average). v22 (CNS + MAGNN fusion) ALREADY crashed to
  0.95915 (-0.003) doing essentially this. A global MAGNN blend is proven to HURT. Submitting v29 would
  spend a scarce submission to re-confirm a known-bad operation. Skip it.
- The only decorrelation test with real information value is GATED injection (section A), and it must
  pass a held-out check BEFORE we spend a submission.

## NEW, DECISIVE RESULT (Day 12): the "undiluted re-tune everything" idea FAILED
- **v31 = pure-6 all-tuned pool (base_t/meta_t/cvbag_t/dropbag_t ep80/lr1e-3 + cv_ep + cv_big), NO default
  members. Board = 0.96191 — WORSE than v28 (0.96217) by -0.00026.**
- This simultaneously falsifies TWO hypotheses:
  1. "Undiluted tuning transfers": held-out tight tuned pool was +0.0010, board went DOWN. Confirms the
     diag_transfer attenuation is real and can even go negative.
  2. "Too many models dilute the useful ones": v31 has the FEWEST members (6) and did the WORST. Member
     count is NOT the lever. All CNS pools cluster at 0.9621-0.9622 regardless of count
     (v23~9=.96209, v25=8=.96216, v26~9=.96215, v27=13=.96215, v28=9=.96217).
- **Root cause of the v31 regression (CORRECTED after reading the code + logs)**:
  - Early-stopping mechanism: Phase A trains to --max-epochs but each epoch evaluates val mF1 on ONE
    10% per-author holdout (--select-splits=1) and keeps the BEST-val epoch = Estar; Phase B refits on
    ALL data for Estar epochs. So Estar is a single noisy holdout pick.
  - It is NOT "aggressive early stopping": tuned members selected MORE epochs (10/19/15/12) than the
    default members (6-15). So underfitting is not the cause.
  - REAL cause: the lr1e-3/max80 recipe was a winner ONLY for cv_ep (crossview). Applied BLANKET to
    base/meta/cvbag/dropbag it did NOT improve them (val mF1 0.9532-0.9536, ~equal-or-worse than their
    default-recipe versions). v31 = a pool of these slightly-weaker re-tuned members, MINUS the original
    strong default-recipe members that anchor v28. => "tuning is config-specific, not universal."
  - select_splits=1 also makes Estar/pos_rate noisy (affects all members equally).

## CONFIRMED CEILING
- **CNS family board ceiling = 0.96217.** No tuning / re-pooling / member-count change has beaten it.
  Further CNS pool engineering is a dead end.
- The ONLY time we mixed in a genuinely different model by global averaging (v22 = CNS + MAGNN fusion)
  it CRASHED to 0.95915 (-0.003). => global soft-average of a weaker-but-decorrelated model HURTS.

## What this rules OUT
- More CNS pools / re-tunes / re-weightings. (ceiling)
- Naive global MAGNN injection (old v29 = 0.90*v28 + 0.10*MAGNN). v22 already proves global MAGNN
  averaging hurts; do NOT spend a submission re-confirming this.

## Revised path forward (ordered) — STEP 0 is mandatory before any submission

### STEP 0 (no submission) — HELD-OUT gating validation = the gate for everything
- Build tools/eval_gate.py: on a labeled per-author held-out split, generate (a) CNS-champion val preds
  and (b) MAGNN val preds on the SAME pairs, then measure macro-F1 of:
    base = CNS-only ; gated = CNS everywhere EXCEPT, inside the v28 uncertain band (|p-thr|<w), take
    MAGNN's decision (or a blend). Sweep w in {0.01,0.02,0.05} and override-vs-blend.
- Decision: if NO setting beats CNS-only on held-out by a clear margin -> decorrelation does not help
  even where it should -> STOP, lock v28, go to STEP 3. If some setting wins on held-out -> STEP 1.
- This needs ~one CNS eval-run + one MAGNN eval-run on the val split (no full-data deploy). ~30-40 min.

### STEP 1 (1 submission, only if STEP 0 wins) — submit the best gated candidate on full board
- board > 0.96217 -> decorrelation CAN move board F1 -> STEP 2.
- board <= 0.96217 -> attenuation kills it -> lock v28, STEP 3.

### STEP 2 (multi-day, only if STEP 1 confirms) — stronger decorrelated models, used via GATING
- GraphSAGE/GAT link-pred, true SEAL (subgraph labeling + DGCNN), standalone content/feature-MLP.
- Each weaker-but-decorrelated; inject via the validated gate, NOT global averaging.
- WATCH macro-F1, not AUC — SEAL-fusion / Katz / MAGNN-residual all lifted AUC but NOT this
  global-threshold macro-F1. New GNNs are NOT a guaranteed win.

### STEP 3 (fallback) — lock v28 and stop spending submissions
- v28 = 0.96217 is the deliverable. Calibration already near-optimal (pos 0.4952 best; .49->.96201,
  .50->.96144). One config-specific re-tune of cv-family is the only low-EV CNS lever left.

## Honest expectation (read this before sinking time)
- CNS family is at its board ceiling 0.96217. Tuning / re-pooling cannot beat it (v31 proved it regresses).
- The leader at ~0.9650-and-climbing is doing something structurally different; +0.0028 is very unlikely
  to be closed by anything in our current toolbox in the remaining days.
- The single highest-EV move is STEP 0: cheaply find out if ANY decorrelated signal moves held-out F1.
  If it does not, the rational call is to LOCK v28 and stop burning submissions/compute.

## Assets on disk
- outputs/scores/v28_cnsgnn_tuned_pool.npy  (champion board scores)
- outputs/scores/v22magnn.npy               (MAGNN board scores, corr 0.9769, 81,770 disagreements)
- tools/kaggle_submit.py                     (REQUIRED submit path: CLI 2.2.0 chunked-upload bug hangs at
  0%; this script does Content-Length PUT + www.googleapis.com->storage.googleapis.com rewrite)
- logs/pool_*_t.npz                          (P16 tuned member board scores, 3 seeds each)
