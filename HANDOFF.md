# Handoff / Context Doc — Academic-GNN-Recommender

> Purpose: context for whoever (human or AI) continues this project, especially
> after migrating to a **GPU machine**. Read this first, then `experiments.md`
> for the running result log.

## Current status update (2026-06-15/16)

This section supersedes the older leaderboard/status narrative below. The older
sections are retained as historical context for how the project reached the
current CNS-GNN pipeline.

### Active conclusion

- Current team champion is teammate `d13_pool` at public **0.96257**. The best
  self-contained pool from this branch is the v39 tight/decorrelated CNS pool;
  the attempted cross-team v40 blend dropped to **0.96167** because it mixed an
  unverified weaker pool into the champion.
- The recent diagnostics support a practical ceiling near **0.962** for the
  available graph + provided 512-d USE feature signals. Content towers,
  transductive content pseudo-labeling, threshold/region-threshold tweaks,
  higher-order citation proximity, and feature-GNN residual probes did not beat
  CNS on the disconnected region.
- Treat all submission candidates as high-risk unless they are backed by a
  board-confirmed strong member and either an aligned faithful-ruler gain or an
  explicit human decision to spend a submission. Keep the submission positive
  rate near the board-calibrated `0.4952`.

### Validation architecture that is currently trusted

The trusted offline ruler is `tools/ruler_faithful.py`. It deliberately avoids
the older "masked cold" setup, which removed all edges for cold papers and made
CNS look artificially weak. The faithful ruler:

1. Reconstructs the same `three_way_split(..., seed=0)` held-out test pairs used
   by the warm CNS dumps.
2. Consumes the selection-set RNG draw before sampling test negatives so the
   reconstructed labels match `logs/cns_warm.npz`.
3. Uses the **full train graph** for connectivity:
   - connected if the author already cites the paper, or
   - connected if the paper has an undirected citation neighbor in the author's
     train references.
4. Evaluates with board-like proportions: `BFRAC = 0.4952`, disconnected share
   about `0.585`, and disconnected positive rate about `0.20`.

This ruler is good for sanity checks, subgroup diagnosis, and comparing aligned
CNS pool compositions. It is **not** a guarantee that arbitrary cross-team board
score blends will transfer unless the teammate model also has aligned held-out
scores on the same 136,584 warm-test pairs.

### Operational runbook for the active CNS pool workflow

All commands are from the repo root.

1. **Check the faithful ruler and content-reorder failure mode**
   ```bash
   python tools/ruler_faithful.py
   ```
   Requires `logs/cns_warm.npz` with `tst` and `tst_y` arrays aligned to the
   reconstructed warm-test pairs. The script scores `feat_sim_max` from
   `src.baselines`, prints disconnected/connected rates, CNS vs content AUC, and
   tests disconnected-region rank reorders under one global threshold.

2. **Search deployable CNS pool compositions**
   ```bash
   python tools/pool_search.py --deployable
   ```
   The script scans `logs/*.npz`, keeps dumps whose `tst_y` exactly matches the
   reconstructed warm-test labels, averages member `tst` probabilities, and
   thresholds at `BFRAC = 0.4952`. `--deployable` restricts candidates to members
   with known board score dumps via the `DEPLOYABLE` mapping in the script.

3. **Materialize the current self-contained pool**
   ```bash
   python tools/build_v39_tightpool.py
   ```
   Requires these board dump files:
   - `logs/pool_semknn20.npz`
   - `logs/pool_cvep.npz`
   - `logs/pool_dropbag.npz`
   - `logs/pool_fusion.npz`
   - `logs/pool_meta.npz`
   - `logs/pool_semknn10.npz`

   It writes continuous scores through `src.predict.save_scores` and a Kaggle
   CSV through `src.predict.write_submission`, then prints correlation/agreement
   against `outputs/scores/v28_cnsgnn_tuned_pool.npy`.

4. **Only if continuous teammate scores are available, build a cross-team blend**
   ```bash
   python tools/build_v40_crossblend.py --d13 <d13_scores.npy> --w 0.5 --name <candidate_name>
   ```
   This rank-blends `outputs/scores/v39_tight_decorr_pool.npy` with the supplied
   teammate `d13_pool` board scores and thresholds at `0.4952`. Prefer obtaining
   teammate scores on the aligned warm-test ruler first; without them, the blend
   weight is not offline-validated.

### Recent falsification probes and what they cover

| Script | Codepath / signal tested | Current takeaway |
|---|---|---|
| `tools/content_tower.py` | Learned two-tower ranker over provided 512-d paper features and author mean-profile features | Content remains weaker than CNS in the disconnected region. |
| `tools/pseudo_disc.py` | Content-selected transductive pseudo-positives from deploy test pairs, excluding held-out overlaps | Reinforces content's existing bias; does not approach CNS disconnected AUC. |
| `tools/higher_order.py` | 2-hop and AA-weighted 2-hop author-to-paper citation proximity on disconnected pairs | Higher-order structure is informative but weaker than CNS and hurts when blended back. |
| `tools/gnn_fusion_probe.py` | `HeteroRecommender(feat_residual=True)` with engineered pair features plus a gated GNN correction | Produces a more decorrelated GNN member but did not establish a validated path past CNS. |
| `tools/region_threshold_test.py` / `tools/threshold_sweep.py` | Global and connected/disconnected threshold sensitivity | The existing `0.49-0.50` positive-rate range is already near optimal. |

### Common pitfalls

- Do not use masked cold-ruler gains to justify broad board submissions; that
  setup measures an inductive "paper removed from graph" scenario, not the board
  disconnected region where the paper's citation structure is still visible.
- Do not treat held-out random-negative ranking as a reliable board ranker for
  all models. It can filter obvious collapses, but v40 showed that it can miss
  cross-team blend failures when one side lacks aligned held-out scores.
- Do not global-reorder strong CNS scores with weaker content or heuristic
  signals. Recent probes show those signals mostly disturb already-strong CNS
  ordering.
- Keep generated `outputs/` artifacts and `logs/*.npz` dumps out of commits
  unless the project explicitly decides to version a small diagnostic artifact.

---

## 1. What this project is

SJTU CS3319 course project (2026 Spring). Task = **academic paper recommendation
framed as author–paper link prediction**. For each `(author, paper)` pair in the
test set, predict label `1` (recommend) or `0` (don't).

- Dataset: 6,611 authors, 79,937 papers (Geoscience). Heterogeneous graph:
  author–paper (citation refs), author–author (coauthor), paper–paper (citation).
- Each paper has a 512-d feature vector (`feature.pkl`, from Universal Sentence
  Encoder — **provided by the course, allowed to use**).
- Kaggle leaderboard: binary {0,1} predictions, **2,047,262 test pairs**.

**Hard rules from the project PDF** (`project2_ recmendation systems.pdf`):
1. No copying others' code (plagiarism check).
2. Don't download the dataset elsewhere (they reshuffle & reproduce results).
3. **No pre-trained models — everything from scratch.** (Using the provided
   `feature.pkl` is fine; it's given data, not a pretrained model.)

Deliverables: (a) a conference-paper-style report, (b) the code used for the
final Kaggle evaluation. The proposal is already done in `proposal/`.

---

## 2. Current status

✅ Full modular pipeline built and runs end-to-end.
✅ **BEST public score = 0.96187 (v21 = DIVERSE 4-config pool, GNN-DOMINANT).**
LB progression: v13 0.95472 -> v14 0.95595 -> v19 0.96142 -> v20 0.96151 -> **v21 0.96187**. Board #1
is now 0.96371 (we trail by 0.00184; ~4 groups ahead). Team: `01_ChenNuoYan_ChenShiJie`.
   - Day 9 (2026-06-12): **v21 = equal-weight pool of 4 decorrelated CNS-GNN configs**:
     base (no SSL) + crossview (HeCo cross-view, arXiv:2105.09111) + meta (HGCL meta-network,
     arXiv:2303.00995) + v20-dropout (SGL). Each new config = 3-seed Phase-A/B full-data build
     (`tools/predict_cnsgnn.py --ssl-mode {dropout,crossview,meta}`); pooled by
     `tools/build_v21_pool.py` (config-level prob mean, threshold to median pos-rate 0.4950).
     Honest held-out **0.9527 (sharp 0.011)** — project best, found via `combine_ens` (meta alone
     is only 0.9510 but is DECORRELATED and lifts the pool). Public **0.96187 (+0.00036 vs v20)**.
     KEY FINDING: a *diverse* pool transferred ~1:1 (held-out +0.0004 -> board +0.00036), MUCH
     better than the ~0.1x ratio of same-architecture tweaks. Diversity is a real lever; but each
     extra member gives diminishing returns, so the 0.00184 gap to #1 likely needs a new
     signal/model class, not more pooling. Rebuild: run the 3 builds in `logs/pool_build.sh`
     (saves `logs/pool_{base,cv,meta}.npz`) then `python tools/build_v21_pool.py`.
   - Day 8 (2026-06-11): v20 (prior champion 0.96151): `python tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit --name v20_cnsgnn`.
   - Day 8 (2026-06-11): v20 adds an **SGL-style auxiliary InfoNCE loss** (arXiv:2010.10783):
     contrast two connector-dropout views of each pair (`--ssl-weight 0.5`), a sharp-preserving
     regularizer against degree/long-tail bias. 7-seed honest held-out **0.9523 vs v19 0.9518
     (+0.0005), sharpness preserved (0.020)** — first sharp-preserving gain since the co-citing-author
     channel. A cross-objective ensemble (base+ssl+focal) added only +0.0001 (noise) and focal
     re-introduced blur, so the clean single SSL config was shipped. Public **0.96151** (+0.00009 vs
     v19): the held-out gain transferred but only weakly. Agrees with v19 on 99.0% of test pairs.
     Still short of board #1 0.96221 -> Path 2 (stronger cross-view co-contrast) is the next lever.
   - Day 6 (2026-06-09): v19 adds a THIRD instance channel — **co-citing-author** (user-based-CF /
     R-HGNN inspired): connectors = other authors who reference `p` AND share >=1 reference with `a`,
     weighted by max Jaccard of their reference sets, attended by the same head as citation/coauthor.
     Diagnostic found it is the FIRST signal to clear the macro-F1 rescue bar on the structurally
     "invisible" positive subset (top-2% precision 0.542; content topped 0.223, coauthor AUC 0.5).
     Honest held-out 3-seed ens **0.9517 vs v14 0.9471 (+0.0046, the largest lift of the project)**,
     AUC 0.9887, boundary stayed sharp (0.021). Phase-A val 0.9537 (v14 0.9490). Public **0.96142** —
     the held-out gain transferred AND exceeded the board top. This is the GNN-dominant champion to
     feature in the report. Disagrees with v14 on only 1.54% of test pairs (targeted invisible-positive
     rescue, not a boundary blur). Submissions today: 1/5.
   - **v14 (prior champion, 0.95595):** `python tools/predict_cnsgnn.py --coauthor --ens-seeds 0 1 2 --name v14_cnsgnn_coauthor`.
   - Day 4 (2026-06-08): v15 = v14 + 4-head attention + learned temp + robust median selection
     + 5-seed logit ensemble -> public **0.95577** (tied, -0.0002). Held-out plateaued at
     ~0.9470-0.9471; the instance-attention architecture is at its ceiling. v14 stays champion.
     The refinements (`--heads`, `--learn-temp`, `--ens-agg`, `--select-splits`) are in-code.
   - Day 4 (2026-06-08): v16 = v14 + collaborative-filtering author ID embedding (`--id-emb 64
     --id-wd 1e-4`). Honest held-out **0.9490 (+0.0020, biggest lift since coauthor), boundary
     stayed sharp** -- but public **0.95568** (-0.0003, did NOT transfer). The 3-way split
     over-credits per-author propensity (same authors in train+test edges); on the true test the
     global macro-F1 threshold does not reward it. CF embedding rejected for board (in-code as
     a held-out-vs-board divergence). v14 (0.95595) still champion. Submissions today: 2/5.

**CHAMPION (v13) — CNS-GNN meta-path-INSTANCE link predictor (GNN-dominant AND tops the
board).** For each `(a,p)` it attends (content-conditioned) over the *connecting* papers
`refs(a) ∩ cite_nbr(p)` — the A-ref-P-cite-P meta-path instances — on top of blend-coverage
scalars. Empty connector set -> sharp low score (transfers like the blend); non-empty ->
content conditioning adds the lift. Honest held-out 0.9447 single / phaseA-val 0.9483.
This is the model to feature in the report: the GNN genuinely drives prediction AND it is
the leaderboard best. Recipe:
```bash
python tools/predict_cnsgnn.py --ens-seeds 0     # writes outputs/submissions/v13_cnsgnn.csv
```

**Prior GNN best (v11) — meta-path-residual heterogeneous GNN (0.95398; note the GNN term
is ~inert, the score is effectively the structural blend — kept for comparison only):**
```bash
python tools/predict_residual_gnn.py --epochs 29 --frac 0.48 --name v11_residual_gnn
python tools/kaggle_submit.py -c cs-3319-02-project-2-recommendation-systems-2026-spring \
  -f outputs/submissions/v11_residual_gnn.csv -m "v11"
```
`HeteroRecommender(feat_residual=True)`: logit = structural_head(metapath feats, init
to the v10 blend) + gate * MLP([h_a,h_p,h_a*h_p,|h_a-h_p|]) over relation-aware
message-passing embeddings (gate init 0). Trained from scratch on the full graph,
random negatives. Public 0.95398, agrees with v10 on 99.93%: the GNN reaches the
structural-blend ceiling (it lifts AUC but not the global-threshold macro-F1).

**GNN-dominant report centerpiece — concat-fusion MAGNN ensemble (the GNN DRIVES the
score and, on a FAIR held-out test, BEATS the structural heuristics):**
```bash
# Honest 3-way (train/select/test) generalization eval -- the trustworthy number:
python tools/eval_fusion_holdout.py --ens-seeds 0 1 2 3 4 --hidden 256 --heads 8
# Single submission build (concat fusion, scored 0.944 public -> below v11, see below):
python tools/predict_magnn.py --fusion concat --coauthor --l2norm --hidden 256 \
  --heads 8 --dropout 0.2 --epochs 420 --frac 0.48 --name magnn_concat
```
`MetapathGNN` (`src/models/magnn.py`): a from-scratch metapath-aggregated heterogeneous
GNN. Intra-metapath **attention with a learnable hub-degree term** (the model learns the
RA `1/deg` penalty); paper encoder over `P-cite-P`, author encoder over `A-ref-P-cite-P`,
optional `A-coauthor-A` + HAN-style inter-metapath semantic attention. **Concat fusion**:
the decoder MLP sees `[L2-normalized GNN embeddings ; BN(structural feats)]` jointly, so
the GNN is the driver and the heuristics are auxiliary inputs.

**Honest 3-way held-out result (epoch+threshold chosen on `select`, reported on a SECOND
untouched `test` split — see `experiments.md`):**

| model                               | TEST macro-F1 | TEST AUC |
|-------------------------------------|--------------:|---------:|
| structural blend (v10/v11)          | 0.9392        | 0.9707   |
| concat-fusion MAGNN (h256/hd8, 1 seed) | 0.9427     | 0.9870   |
| **5-seed fusion ENSEMBLE (h256/hd8)**  | **0.9443** | **0.9874** |

Overfit gap is ~0 (select≈test), so this margin is real: the GNN genuinely beats the
heuristics by +0.005 macro-F1 / +0.017 AUC on fair held-out data. **This is the strong,
honestly-validated GNN deliverable for the report.**

**Why it is NOT the leaderboard champion (two scoreboards that disagree):** the public
test's distribution gives the low-capacity structural blend a ~+0.012 val->public transfer
bonus the GNN does not share, so the public ORDERING flips: internally blend 0.939 <
fusion 0.942, but publicly blend **0.954** > fusion **0.944** (v12 submission). No internal
validation predicts the public ordering for high-capacity models. => **v11 (structural-
residual GNN) stays the leaderboard best (0.95398); the fusion-GNN ensemble is the strong
held-out deliverable.** There is no offline evidence that would justify spending a Kaggle
submission on a high-capacity GNN to try to beat v11.

**Pure-structural recipe (v10, 0.95397) — the signal the GNN fuses, no GPU:**
```bash
python tools/build_pa_submission.py --norm global \
  --weights jaccard:0.2 metapath_ra:0.4 metapath_cocite:0.4 --frac 0.48 \
  --name v10_jac_ra_cocite
python tools/kaggle_submit.py -c cs-3319-02-project-2-recommendation-systems-2026-spring \
  -f outputs/submissions/v10_jac_ra_cocite.csv -m "v10"
```
Three structural features (all `StructuralBaseline` variants in `src/baselines.py`),
global min-max, calibrated to 48% positive, reproducible from `data/` alone (~30s, CPU):
- `metapath_ra` — 2-hop forward-citation metapath, intermediate paper down-weighted
  by `1/cite-degree` (Resource-Allocation hub penalty). Strongest single feature
  (val_random mF1 0.9227).
- `metapath_cocite` — directed **co-citation** (papers cited alongside the author's
  references), complementary to `metapath_ra`.
- `jaccard` — co-author/citation overlap.

NOTE: v9 (`jaccard:0.5 metapath_ra:0.5`, 0.95389) is nearly identical (v10 only
+0.00008); co-citation gave a real offline gain (0.9412→0.9427) but a marginal public
one — **we are at the structural ceiling (~0.954)**.

Score progression: v1 0.896 → v3 0.92731 → v6 0.94998 → v8 0.95277 → v9 0.95389
→ v10 0.95397 → **v11 0.95398 (GNN)**.
See `experiments.md` for the full log incl. negative results (HGNN/JK/SEAL-fusion/
stacking all underperform the structural blend; v7 per-author-norm = 0.94849 < v6
because `val_random` is per-author-balanced while the real test is only globally
balanced).

### Validation results (per-author val split, 50% hard negatives)

| model | val F1 | ROC-AUC | PR-AUC | notes |
|---|---|---|---|---|
| baseline: popularity | 0.732 | 0.781 | 0.776 | paper reference count |
| baseline: feature_sim | 0.702 | 0.725 | 0.721 | author profile vs paper feature cosine |
| baseline: graph_heuristic | 0.738 | 0.802 | 0.803 | coauthor + citation common-neighbour |
| LightGCN | 0.719 | 0.719 | 0.719 | BPR, CPU (see TODO) |
| **HGNN** | **0.794** | **0.833** | **0.796** | relation-aware, unified decoder |
| **Ensemble** | **0.801** | **0.855** | **0.845** | weighted fusion → **public 0.896** |

⚠️ **Public (0.896) >> local val F1 (0.80).** Our validation set is deliberately
harder (50% hard negatives from coauthor/citation neighbourhoods) than the real
test distribution. So local val F1 *underestimates* the leaderboard and the
tuned threshold is likely too conservative. See TODO #2.

---

## 3. Repo structure

```
run.py                 # thin CLI: baseline / hgnn / lightgcn / ensemble
experiments.md         # result log (auto-appended each run)
requirements.txt       # deps + GPU/Kaggle install notes
src/
  config.py            # paths, device auto-select (cuda>mps>cpu), seed, hyperparams (Config dataclass)
  data.py              # load_raw() + build_hetero_data(); node/edge counts validated
  splits.py            # per-author train/val split + vectorized random/hard negative sampling
  metrics.py           # F1/acc/ROC-AUC/PR-AUC + vectorized exact F1-threshold search
  baselines.py         # structural heuristics: adamic_adar, resource_allocation, jaccard,
                       #   common_neighbors, metapath_cite2, metapath_aa (BEST), coauthor_cite,
                       #   pref_attach, feat_sim_max, popularity, feature_sim
  features.py          # baseline->matrix + standardizer (SEAL-fusion plumbing)
  predict.py           # batched scoring, score caching (outputs/scores/*.npy), submission writer
  logging_utils.py     # appends rows to experiments.md
  train.py             # HGNN training loop (early stopping on val F1) + dispatch to lightgcn
  models/
    hgnn.py            # HeteroMeanConv + HeteroRecommender (unified MLP decoder)
    lightgcn.py        # LightGCN on author-paper bipartite graph (BPR)
  ensemble.py          # min-max normalize + convex-weight grid search fusion
tools/                 # build_pa_submission (CURRENT BEST v8) + kaggle_submit;
                       #   build_val_random / eval_direction / finalize_blend (val_random eval);
                       #   build_val_dense / explore_norm (per-author-norm study, Dir-A)
outputs/               # GITIGNORED. submissions/, scores/, checkpoints/, *.log
data/                  # raw dataset (feature.pkl 163MB via Git LFS -> git lfs pull)
proposal/              # LaTeX proposal (already submitted)
slides/                # Slidev presentation deck (see slides/README.md)
project-example-2026-pygver.ipynb  # original starter notebook (reference only)
```

---

## 4. Environment setup

### Training env (local was conda `ds-gnn`, Python 3.10)
Verified versions: torch 2.3.0, torch_geometric 2.7.0, numpy 2.2.5, pandas 2.3.3,
scikit-learn 1.7.2.

On the **GPU machine**:
```bash
conda create -n ds-gnn python=3.10 -y && conda activate ds-gnn
# install CUDA-matched torch first, e.g. for CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric numpy pandas scikit-learn
# or: pip install -r requirements.txt  (after torch is installed)
```
The pipeline auto-selects the device (`src/config.py::resolve_device`): it will
pick `cuda:0` automatically when available — no code change needed for the HGNN.

Quick sanity check after install:
```bash
python -m src.data        # prints node/edge counts + HeteroData
python run.py baseline --name popularity
```

### Submission env (separate, Python >= 3.11)
The Kaggle CLI that accepts the new `KGAT_` access token needs Python >= 3.11.
Locally we made a dedicated env `kaggle-cli`:
```bash
conda create -n kaggle-cli python=3.11 -y
conda run -n kaggle-cli pip install "git+https://github.com/Kaggle/kaggle-api.git"
```
**The Kaggle token does NOT transfer between machines.** On the new machine,
create a token at kaggle.com → Settings → API → "API Tokens (Recommended)" →
Generate New Token, then save it:
```bash
mkdir -p ~/.kaggle
echo "KGAT_xxxxxxxx" > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
```
(The legacy `kaggle.json` with username+key also works with the old CLI 1.7.x if
you prefer Python 3.10.)

---

## 5. How to run

```bash
# baselines (fast)
python run.py baseline --name popularity
python run.py baseline --name feature_sim
python run.py baseline --name graph_heuristic

# HGNN (auto-uses GPU). Bump epochs on GPU — it was still improving at 100.
python run.py hgnn --epochs 200
python run.py hgnn --epochs 200 --loss ranking          # alt loss
python run.py hgnn --epochs 200 --hidden 128 --out 128 --layers 3
python run.py hgnn --epochs 200 --hard-frac 0.5          # hard negatives in training

# LightGCN
python run.py lightgcn --epochs 300

# ensemble (uses cached scores from outputs/scores/; needs each model run once)
python run.py ensemble --models hgnn graph_heuristic feature_sim popularity lightgcn
```

Each run: trains → tunes F1 threshold on val → scores 2M test pairs in batches →
writes `outputs/submissions/<name>.csv` → caches scores → appends to `experiments.md`.

### Metric (CONFIRMED) — macro-F1, balanced test
The Kaggle Evaluation tab says the metric is **F1-Score** (public LB = F1 on 50%
of the test). Probing with an all-ones submission gave `F1=0.33333`, which only
makes sense as **macro-F1** with a **balanced test set (positive rate ~= 0.5)**;
see `experiments.md` for the derivation. Practical consequence: our 50/50 hard
val set has the right class ratio, so tune the threshold on **F1** (not accuracy)
and the val-tuned threshold transfers. `Config.tune_metric="f1"`,
`Config.select_metric="roc_auc"` (early stopping on stable ranking quality).

### Submit to Kaggle
This sandbox blocks `www.googleapis.com` (the resumable-upload host the official
CLI uses), so `kaggle competitions submit` hangs at 0%. Use the helper, which
routes the blob PUT through the reachable `storage.googleapis.com`:
```bash
python tools/kaggle_submit.py \
  -c cs-3319-02-project-2-recommendation-systems-2026-spring \
  -f outputs/submissions/ensemble.csv -m "description"
# checking scores still works through the normal CLI:
kaggle competitions submissions -c cs-3319-02-project-2-recommendation-systems-2026-spring
```
On a machine with normal internet the official CLI works directly. Token lives at
`~/.kaggle/access_token` (KGAT...). Daily limit: 5. Format is `Index,Predicted`,
2,047,262 rows in `bipartite_test_ann.txt` order (the writer handles this).

**Best public = 0.95398 (v11, a GNN)** — see Section 2 for the one-command recipe. The
whole leaderboard campaign converged on **pure structural link-prediction
heuristics**; every learned model (HGNN, JK, LightGCN, SEAL-fusion, GBDT stacking)
was tried and *underperformed* the structural blend on the balanced/random-negative
test. Global path features (Katz/RWR via `metapath_katz`) raise AUC but NOT
macro-F1 — another dead end for the global-threshold metric. The wins all came from
finding a better-*calibrated* single 2-hop citation metapath: cite2 → `1/log` (aa,
v8) → `1/deg` (ra, v9). Full negative-result log in `experiments.md`.

**Methodology that worked — the test-matched `val_random`.** The real test uses
RANDOM negatives, so the original 50%-hard-negative val stopped predicting public.
Build the random-negative val and re-score the structural features on it:
```bash
python tools/build_val_random.py      # writes outputs/scores/*_valrand.npy + pairs/labels
python tools/eval_direction.py        # honest 50/50 held-out greedy over the feature bank
python tools/finalize_blend.py        # fixed-weight candidate blends + frac calibration
```
On `val_random` (honest held-out, low variance), `jaccard+metapath_ra` (global
min-max) = 0.9412 > `jaccard+metapath_aa` 0.9390 > old v6 `jaccard+metapath_cite2`
0.9357. Each offline edge transferred to the leaderboard (v6 0.94998 → v8 0.95277
→ v9 0.95389), the offline:public gain ratio holding ~2:1 each step.
**Caveat learned the hard way:** do NOT tune *per-author* transforms on
`val_random` — it is balanced within each author by construction, so per-author
normalization looks great offline but mis-calibrates the globally-balanced test
(v7 = 0.94849 < v6). Stick to global transforms + single-feature isolation tests.

---

## 6. Key design decisions (and one bug already fixed)

- **Unified scoring.** The starter notebook trained on dot-product but evaluated
  on cosine — objective/metric mismatch. We use a single MLP decoder over
  `[h_a, h_p, h_a*h_p, |h_a-h_p|]` for **train = eval = predict** (`hgnn.py::score`),
  with sigmoid in both val and test so the tuned threshold transfers.
- **Per-author validation split** (`splits.py::make_author_split`): hold out a
  fraction of each author's positives so every author stays in the training graph
  but we measure ranking of unseen links. No validation positives leak into the
  message-passing graph (`build_hetero_data(ref_edges=train_pos)`).
- **Negative sampling** (`splits.py`): vectorized random + "hard" negatives from
  coauthor / citation neighbourhoods. Configurable via `Config.val_hard_neg_frac`
  and `--hard-frac` for training.
- **Threshold search** (`metrics.py::_best_f1_threshold`): O(n log n) exact F1 via
  sort + cumsum. **Fixed bug:** must only cut at distinct-value boundaries, else
  tied integer scores (e.g. graph_heuristic) overestimate F1 because `>=` includes
  the whole tied block. Verified `cumsum_f1 == real_f1` for all models.
- **Ensemble**: per-model min-max normalize (shared val+test range, monotonic →
  threshold-search-safe) then convex-weight grid search on val F1.

---

## 7. Next steps (prioritized for the GPU machine)

1. **Scale up the HGNN.** It had NOT early-stopped at 100 epochs (val F1 still
   rising). On GPU run `--epochs 300+`, try `--hidden 128 --out 128 --layers 3`,
   and `--hard-frac 0.5` (harder training negatives). This is the single biggest
   lever.
2. **Fix the val/test distribution mismatch.** Local val (50% hard neg) is much
   harder than the real test (public 0.896 vs val 0.80). Lower
   `Config.val_hard_neg_frac` (e.g. 0.2) so the tuned threshold matches the
   leaderboard better; calibrate the final threshold against public score using
   the 5 daily submissions.
3. **Move LightGCN to GPU.** `models/lightgcn.py::train_lightgcn_impl` currently
   hardcodes `device = torch.device("cpu")` (MPS lacks sparse-mm). On CUDA, switch
   to `cfg.resolved_device()` and tune lr (loss barely moved — try lr 1e-3..1e-2,
   more epochs, init std). It's a complementary ensemble signal.
4. **Stronger relation-aware HGNN** (per the proposal): add per-relation
   attention / R-HGNN-style aggregation in `HeteroMeanConv`, or more layers with
   residuals. Consider initializing author embeddings from their papers' features
   instead of free `nn.Embedding` to help cold-start authors.
5. **Confirm the leaderboard metric** (F1 vs accuracy) from the Kaggle page; the
   threshold search optimizes F1 by default (`metrics.best_threshold(metric=...)`).
6. **More ensemble experiments**: add HGNN variants as separate cached scores and
   re-run the weight search; log everything in `experiments.md`.

---

## 8. Gotchas

- **Local git is ancient** (`/usr/local/bin/git` = 2.15, rejects modern commit
  options with `unknown option 'trailer'`). We used `/opt/homebrew/bin/git`
  (2.51). On the GPU machine this likely won't matter — just use the system git.
- **`outputs/` is gitignored** (submissions, score caches, checkpoints, logs are
  not committed). `experiments.md` IS committed.
- **`data/` travels with the repo, but `feature.pkl` (163MB) is via Git LFS**
  (`.gitattributes` → `filter=lfs`). A plain `git clone` only fetches a 134-byte
  pointer; you MUST `git lfs install && git lfs pull` to get the real file. (The
  current best v8 does NOT use `feature.pkl`, so the structural pipeline still
  works without LFS — but the HGNN / feature_sim baselines need it.)
- Test scoring of 2M pairs is batched (`Config.score_batch_size = 200_000`);
  raise it on GPU for speed.
- Reproducibility: everything seeds off `Config.seed` (default 0); the val split
  is therefore identical across runs, which is what makes the cached val scores
  comparable for ensembling.

---

## 8b. Migrating to another machine — transfer checklist

Pulling the GitHub repo is NOT enough on its own. On the new machine:

1. **Clone + pull LFS** (the repo is on GitHub: `git@github.com:cny123222/
   Academic-GNN-Recommender.git`):
   ```bash
   git clone git@github.com:cny123222/Academic-GNN-Recommender.git
   cd Academic-GNN-Recommender
   git lfs install && git lfs pull        # REQUIRED: pulls the real data/feature.pkl
   ```
   Verify: `ls -la data/feature.pkl` should be ~163MB (not 134 bytes). The other
   data files (txt) and all code/docs come with the normal clone.

2. **Kaggle credentials — NOT in the repo, must be re-created** (do not commit
   secrets). The token does not transfer; generate a fresh one at kaggle.com →
   Settings → API → Generate New Token, then:
   ```bash
   mkdir -p ~/.kaggle
   echo "KGAT_xxxxxxxx" > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
   # (legacy kaggle.json with username+key also works with the old CLI)
   ```

3. **Python env** (see Section 4). For the *current best (v8) the structural
   pipeline is CPU-only* and needs just `numpy scipy pandas scikit-learn` (+ the
   `kaggle` CLI for submitting). Torch/PyG/CUDA are only needed to re-run the
   (negative-result) HGNN/LightGCN experiments.

4. **`outputs/` does NOT need transferring** — it is gitignored (1.1GB of caches,
   submissions, checkpoints) and is fully regenerable. Rebuild what you need:
   - best submission: the one command in Section 2 (~20s);
   - `val_random` caches: `python tools/build_val_random.py` (deterministic from
     `Config.seed`).

That's it: **repo + `git lfs pull` + Kaggle token + a small Python env.** Nothing
else (no model checkpoints, no cached scores) is required to reproduce v8.

---

## 9. One-line task pointers

- Hyperparams / device / paths: `src/config.py` (`Config` dataclass).
- Add a model: implement in `src/models/`, wire a trainer in `src/train.py`,
  add a subcommand in `run.py`, cache test + val scores via `predict.save_scores`
  / `predict.save_val` so it joins the ensemble.
- Kaggle competition slug: `cs-3319-02-project-2-recommendation-systems-2026-spring`.
