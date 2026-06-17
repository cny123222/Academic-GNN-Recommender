---
theme: seriph
title: Academic Paper Recommendation with Heterogeneous GNNs
info: |
  SJTU CS3319 Final Project — Group 01
  Academic-GNN-Recommender — Slides v2 (FINAL_SUMMARY)
transition: slide-left
duration: 7min
drawings:
  persist: false
layout: cover
class: academic-cover
---

<div class="cover-subtitle mb-4">SJTU CS3319 · Spring 2026 · Group 01</div>

# Academic Paper Recommendation<br/>with Heterogeneous GNNs

<div class="mt-2 cover-tagline opacity-80 font-light">
CNS-GNN + Node2Vec + GBDT Meta-Fusion · Public LB <b>0.96452</b>
</div>

<div class="flex justify-center gap-14 mt-8">
  <div class="text-center">
    <img src="./public/nuoyan_chen.jpg" class="w-32 h-32 rounded-full member-ring object-cover"/>
    <div class="member-name mt-4">Nuoyan Chen</div>
  </div>
  <div class="text-center">
    <div class="member-avatar member-ring">
      <img src="./public/shijie_chen.jpg" class="member-photo-shijie"/>
    </div>
    <div class="member-name mt-4">Shijie Chen</div>
  </div>
</div>

<div class="abs-br m-8 text-base opacity-60 tracking-wide">
  github.com/cny123222/Academic-GNN-Recommender
</div>

<!--
v2 deck: final system v51_gbdt_bw50 at Public LB 0.96452. We walk through CNS-GNN, decorrelated Node2Vec signal, and GBDT connectivity gating.
-->

---
layout: default
---

<div class="section-tag">01 · Research Question</div>

# How to Recommend Papers<br/>to Researchers?

<div class="accent-bar mt-4 text-xl leading-relaxed opacity-90">

We formulate **academic paper recommendation** as **author–paper link prediction** on a heterogeneous citation graph — scored by **global macro-F1**.

</div>

<div class="grid grid-cols-2 gap-6 mt-6">

<div class="info-card">
<div class="card-label">Input</div>
<div class="card-body">Authors, papers, coauthor &amp; citation edges + 512-d USE semantic features per paper</div>
</div>

<div class="info-card">
<div class="card-label">Output</div>
<div class="card-body">For each pair <span class="math-em">(a, p)</span>: predict <b>recommend (1)</b> or <b>not (0)</b> via a calibrated threshold</div>
</div>

</div>

<div class="mt-5 text-base italic slide-motivation text-center">
Goal: a reproducible end-to-end system — not a single-script prototype.
</div>

---
layout: default
class: slide-challenges
---

<div class="section-tag">02 · Challenges</div>

# Why Is This Task Hard?

<div class="grid grid-cols-3 gap-4 mt-3">

<div class="challenge-card">
<b>Cold-start &amp; sparsity</b>
<p class="mt-2 opacity-80">Many authors have few links; the model must infer relevance from structure and 512-d paper features.</p>
</div>

<div class="challenge-card">
<b>Anonymous identifiers</b>
<p class="mt-2 opacity-80">No external profiles — only graph topology, coauthorship, and provided semantics.</p>
</div>

<div class="challenge-card">
<b>Scale &amp; metric</b>
<p class="mt-2 opacity-80">~2M test pairs; <b>macro-F1</b> on a balanced test set demands calibrated ranking <i>and</i> thresholding.</p>
</div>

</div>

<div class="challenge-footer">
  <div class="challenge-metric">
    <div class="challenge-metric-num">6.6K</div>
    <div class="challenge-metric-label">Authors</div>
  </div>
  <div class="challenge-metric">
    <div class="challenge-metric-num">2.0M</div>
    <div class="challenge-metric-label">Test pairs</div>
  </div>
  <div class="challenge-metric">
    <div class="challenge-metric-num">0.96452</div>
    <div class="challenge-metric-label">Final public LB</div>
  </div>
</div>

<div class="eval-note mt-3">
<b>Anti-leakage:</b> Message passing uses <b>train positives only</b> — val/test edges never enter the graph.
</div>

---
layout: two-cols
layoutClass: gap-6
class: slide-dataset
---

<div class="section-tag">03 · Dataset</div>

# Geoscience Citation Network

::left::

<div class="grid grid-cols-2 gap-3 mt-1">
  <div class="stat-card">
    <div class="stat-num">6,611</div>
    <div class="stat-label">Authors</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">79,937</div>
    <div class="stat-label">Papers</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">2.0M</div>
    <div class="stat-label">Test Pairs</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">512-d</div>
    <div class="stat-label">Paper Features</div>
  </div>
</div>

<div class="badge-row mt-3">
  <span class="eval-badge">train_refs</span>
  <span class="eval-badge">citation</span>
  <span class="eval-badge">coauthor</span>
  <span class="eval-badge">paper_feature</span>
  <span class="eval-badge">macro-F1</span>
</div>

<div class="eval-note dataset-task mt-2">
<b>Graph:</b> <span class="math-em">author↔paper</span> references, <span class="math-em">paper→paper</span> citations, <span class="math-em">author↔author</span> coauthorship — built as <code>HeteroData</code> in <code>src/data.py</code>.
</div>

::right::

<div class="het-graph-panel">
  <div class="het-graph-title">Heterogeneous Graph Schema</div>
  <div class="het-graph-triangle">
    <svg class="het-triangle-svg" viewBox="0 0 300 210" aria-hidden="true">
      <line x1="150" y1="36" x2="48" y2="168" class="het-line het-line-main"/>
      <line x1="48" y1="168" x2="252" y2="168" class="het-line het-line-main"/>
      <line x1="252" y1="168" x2="150" y2="36" class="het-line het-line-main"/>
      <text x="82" y="98" class="het-svg-label">reference</text>
      <text x="82" y="112" class="het-svg-label">coauthor</text>
      <text x="150" y="186" class="het-svg-label het-svg-mid">features</text>
    </svg>
    <div class="het-vertex het-vertex-top het-node het-node-author">
      Authors
      <span class="het-node-sub">embedding + content prior</span>
    </div>
    <div class="het-vertex het-vertex-bl het-node het-node-paper">
      Papers
      <span class="het-node-sub">512-d → 256-d</span>
    </div>
    <div class="het-vertex het-vertex-br het-node het-node-feature">
      USE
      <span class="het-node-sub">semantics</span>
    </div>
  </div>
  <div class="het-loop">↻ cite (paper→paper) &nbsp;·&nbsp; ↻ coauthor (author→author)</div>
</div>

---
layout: default
class: slide-repo
---

<div class="section-tag">04 · Repository</div>

# Project Structure

<div class="repo-map mt-5">
  <div class="repo-map-step">
    <div class="repo-map-num">1</div>
    <div class="repo-map-name">data/</div>
    <div class="repo-map-desc">Raw graph &amp; features</div>
  </div>
  <div class="repo-map-arrow">→</div>
  <div class="repo-map-step repo-map-step-core">
    <div class="repo-map-num">2</div>
    <div class="repo-map-name">src/</div>
    <div class="repo-map-desc">HeteroRecommender</div>
  </div>
  <div class="repo-map-arrow">→</div>
  <div class="repo-map-step repo-map-step-core">
    <div class="repo-map-num">3</div>
    <div class="repo-map-name">tools/</div>
    <div class="repo-map-desc">150+ experiment scripts</div>
  </div>
  <div class="repo-map-arrow">→</div>
  <div class="repo-map-step">
    <div class="repo-map-num">4</div>
    <div class="repo-map-name">outputs/</div>
    <div class="repo-map-desc">Submissions &amp; scores</div>
  </div>
</div>

<div class="repo-tree mt-6">
  <div class="repo-tree-root">Academic-GNN-Recommender/</div>
  <div class="repo-tree-line"><span class="repo-tree-branch">├──</span> <span class="repo-tree-file">FINAL_SUMMARY.md</span> <span class="repo-tree-comment"># end-to-end method writeup</span></div>
  <div class="repo-tree-line"><span class="repo-tree-branch">├──</span> <span class="repo-tree-file">experiments.md</span> <span class="repo-tree-comment"># full experiment log</span></div>
  <div class="repo-tree-line"><span class="repo-tree-branch">├──</span> <span class="repo-tree-dir">src/models/hgnn.py</span> <span class="repo-tree-comment"># HeteroRecommender (CNS-GNN)</span></div>
  <div class="repo-tree-line"><span class="repo-tree-branch">├──</span> <span class="repo-tree-dir">tools/</span> <span class="repo-tree-comment"># build_v* · gbdt_cv · node2vec_embed · eval_*</span></div>
  <div class="repo-tree-line"><span class="repo-tree-branch">├──</span> <span class="repo-tree-dir">slides/</span> <span class="repo-tree-comment"># Slidev deck (this presentation)</span></div>
  <div class="repo-tree-line"><span class="repo-tree-branch">└──</span> <span class="repo-tree-dir">proposal/</span> <span class="repo-tree-comment"># LaTeX report + figures</span></div>
</div>

<div class="repo-footer mt-5">
<b>Validation:</b> Faithful <span class="math-em">ruler</span> on hold-out (~0.9555 base) for cheap A/B before each Kaggle submission.
</div>

---
layout: default
class: slide-fit
---

<div class="section-tag">05 · Journey</div>

# From Baselines to v51

<div class="grid grid-cols-5 gap-5 mt-3">

<div class="col-span-3">

<table class="evolution-table evolution-compact">
<thead>
<tr>
  <th>Phase</th>
  <th>System</th>
  <th>Public LB</th>
  <th>Key idea</th>
</tr>
</thead>
<tbody>
<tr>
  <td>Baselines</td>
  <td>HGNN + heuristics ensemble</td>
  <td class="f1-cell">0.896 → 0.953</td>
  <td>Macro-F1 tuning; struct features strong</td>
</tr>
<tr>
  <td>Instance GNN</td>
  <td>CNS-GNN + channels</td>
  <td class="f1-cell">0.961</td>
  <td>Instance scoring beats global embeddings</td>
</tr>
<tr>
  <td>Pool</td>
  <td>Multi-config CNS-GNN pool</td>
  <td class="f1-cell">0.962</td>
  <td>Diverse seeds + decorrelated configs</td>
</tr>
<tr>
  <td>Linear fusion</td>
  <td>base + n2v MAX-axis + pool</td>
  <td class="f1-cell">0.96416</td>
  <td>v50 — decorrelated Node2Vec signal</td>
</tr>
<tr class="row-champion">
  <td><b>Final</b></td>
  <td><b>v51_gbdt_bw50</b></td>
  <td class="f1-cell"><b>0.96452</b></td>
  <td>GBDT connectivity gating on top of linear anchor</td>
</tr>
</tbody>
</table>

</div>

<div class="col-span-2 slide-right-stack">

<div class="idea-card idea-card-tight" style="height: auto">
<div class="idea-num">Insight</div>
<h3>Two late-stage levers</h3>
<p>After CNS-GNN saturates, gains come from <b>decorrelated structural embeddings</b> (Node2Vec MAX-only axis) and <b>non-linear fusion</b> (GBDT meta-learner).</p>
</div>

<div class="protocol-box protocol-compact mt-3">
<b>Local → board transfer</b><br/>
Ruler +0.0008 ≈ board +0.00036 (v50→v51); 50% linear anchor protects downside.
</div>

<div class="eval-note eval-note-tight mt-2">
<b>Source:</b> <code>FINAL_SUMMARY.md</code> · logged in <code>experiments.md</code>
</div>

</div>

</div>

---
layout: default
class: slide-fit
---

<div class="section-tag">06 · Without GNN</div>

# How Far Do Heuristics Alone Go?

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">
Before any GNN, we built a <b>pure graph-heuristic ensemble</b> — hand-crafted similarity scores, linearly blended and macro-F1 thresholded. <b>No learning, no embeddings.</b>
</div>

<div class="mt-4 idea-card" style="height: auto">
<h3>Heuristics used</h3>
<p><b>Common Neighbors / Jaccard</b> — citation-neighborhood overlap.<br/>
<b>Adamic–Adar &amp; Resource Allocation</b> — degree-weighted common neighbors (hub penalty).<br/>
<b>Meta-path counts</b> — author→ref→paper→cite→paper paths (AA / RA / co-citation variants).<br/>
<b>Normalization</b> — per-author &amp; global min-max + macro-F1 threshold.</p>
</div>

</div>

<div class="slide-right-stack">

<div class="gain-waterfall mt-2" style="height: 200px; gap: 2.5rem">
  <div class="waterfall-bar">
    <div class="waterfall-delta">heuristics</div>
    <div class="waterfall-fill" style="height: 120px"></div>
    <div class="waterfall-value">~0.954</div>
    <div class="waterfall-label">No GNN (v10)</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.007</div>
    <div class="waterfall-fill waterfall-fill-gold" style="height: 165px"></div>
    <div class="waterfall-value">0.961</div>
    <div class="waterfall-label">CNS-GNN</div>
  </div>
</div>

<div class="eval-note mt-3">
Heuristics alone already reach <b>~0.954</b> on the board — a strong, fast baseline. CNS-GNN's <b>learned instance-level relations</b> add <b>+0.007</b> that hand-crafted scores cannot capture. The heuristics live on as <b>GBDT gating features</b>, not as the final ranker.
</div>

</div>

</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">07 · Core Model</div>

# HeteroRecommender (CNS-GNN)

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">

<b>Encoder:</b> L-layer <code>HeteroMeanConv</code> with <b>relation-level attention</b> — mean-aggregate per edge type, then softmax-weight relations (down-weight noisy coauthor, up-weight citations).

</div>

<div class="mt-4 idea-card" style="height: auto">
<h3>Node init</h3>
<p><b>Paper:</b> 512-d → Linear(256). <b>Author:</b> Embedding(256) + <b>content prior</b> (mean of cited paper features) — warm-starts cold authors.</p>
</div>

</div>

<div>

<div class="text-base uppercase tracking-widest opacity-60 mb-2">Decoder (train = val = test)</div>

<div class="protocol-box protocol-compact">
<code>[h_a, h_p, h_a⊙h_p, |h_a−h_p|] → MLP → logit</code>
</div>

<div class="compare-row mt-3"><span>Loss</span><span class="compare-score">BCE + hard negs</span></div>
<div class="compare-row"><span>Optimizer</span><span class="compare-score">Adam + cosine LR</span></div>
<div class="compare-row"><span>Optional</span><span class="compare-score">SEAL residual blend</span></div>
<div class="compare-row"><span>JK</span><span class="compare-score">shallow + deep</span></div>

<div class="eval-note mt-3">
<b>Design choice:</b> Same scoring function at train/val/test — aligns optimization with leaderboard metric.
</div>

</div>

</div>

---
layout: default
class: slide-architecture
---

<div class="arch-slide-wrap">

<div class="section-tag">08 · Architecture</div>

# CNS-GNN Model Overview

<img src="./public/model_overview.png" class="method-figure arch-figure mx-auto"/>

<div class="arch-caption max-w-3xl mx-auto">
Heterogeneous graph → relation-aware encoder (mean-agg · relation transform · relation attention) → MLP pair decoder — <code>src/models/hgnn.py</code>
</div>

</div>

---
layout: default
class: slide-architecture
---

<div class="arch-slide-wrap">

<div class="section-tag">09 · System Overview</div>

# Four Complementary Signals → One Decision

<img src="./public/system_overview.png" class="method-figure arch-figure mx-auto"/>

<div class="arch-caption max-w-4xl mx-auto">
<b>①</b> CNS-GNN base · <b>②</b> Node2Vec MAX-axis · <b>③</b> n2v feature-fusion pool · <b>④</b> pair-level similarity &amp; connectivity — fused by a <b>connectivity-aware GBDT</b> meta-stacker → Public LB <b>0.96452</b>
</div>

</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">10 · Signal ② · Node2Vec</div>

# Decorrelated Structural Axis

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">
<b>Unsupervised</b> Node2Vec / DeepWalk on the <b>citation graph</b> — random-walk embeddings that capture topology the supervised GNN never optimizes for directly.
</div>

<div class="mt-4 idea-card" style="height: auto">
<h3>MAX-only author–paper axis</h3>
<p>Author profile = embeddings of cited papers. Score a candidate by its <b>MAX cosine</b> to any of the author's papers — <b>not the mean</b>.</p>
<p class="mt-2"><b>Why MAX:</b> the mean dilutes a single strong match; MAX keeps the "closest neighbor" signal — cleaner and a larger transferable lift (v49).</p>
</div>

</div>

<div>

<div class="text-base uppercase tracking-widest opacity-60 mb-2">Why it helps</div>

<div class="compare-row mt-3"><span>Correlation w/ GNN</span><span class="compare-score">~0.90 (decorrelated)</span></div>
<div class="compare-row"><span>Axis</span><span class="compare-score">MAX-only cosine</span></div>
<div class="compare-row"><span>Board lift (v48→v50)</span><span class="compare-score">+0.0006</span></div>
<div class="compare-row"><span>Transfer</span><span class="compare-score">~1:1 ruler → board</span></div>

<div class="eval-note mt-3">
<b>Key idea:</b> a signal <b>orthogonal</b> to the GNN adds more than any extra GNN variant — the single largest late-stage transferable gain.
</div>

</div>

</div>

---
layout: default
class: slide-fit
---

<div class="section-tag">11 · Three-Part Base</div>

# base · n2v · pool

<div class="grid grid-cols-3 gap-4 mt-4 text-base">

<div class="idea-card">
<div class="idea-num">①</div>
<h3>base</h3>
<p><code>d13_aggressive_pool</code> — ensemble of CNS-GNN variants (depth, dropout, loss, SEAL fusion). Primary ranking signal.</p>
</div>

<div class="idea-card">
<div class="idea-num">②</div>
<h3>n2v MAX-axis</h3>
<p>Node2Vec on citation graph → author profile vs. candidate paper <b>max cosine</b>. <b>Decorrelated</b> from GNN — largest transferable lift (v49→v50).</p>
</div>

<div class="idea-card">
<div class="idea-num">③</div>
<h3>pool</h3>
<p>3 members with Node2Vec <b>injected into GNN</b> (crossview / meta / dropout-view). Rank-mean complements base.</p>
</div>

</div>

<div class="eval-note mt-4">
<b>Linear anchor (v50, LB 0.96416):</b>
<code>0.55·(0.8·base + 0.2·n2v_max) + 0.45·pool</code> — tuned weights via faithful ruler on hold-out.
</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">12 · Final Fusion</div>

# v51_gbdt_bw50

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">

<b>Final score</b> = <code>0.5·rank(linear) + 0.5·rank(GBDT)</code> — blend anchor stability with learned non-linearity.
</div>

<div class="mt-4 idea-card" style="height: auto">
<h3>GBDT meta-learner</h3>
<p><code>HistGradientBoostingClassifier</code> on: base, pool, n2v (mean/max), content sim (mean/max), connectors (overlap, coauthor, cociteauthor, total links, <b>is_cold</b>).</p>
<p class="mt-2"><b>Gating:</b> zero connectors → trust content/structure sim; connected → trust base.</p>
</div>

</div>

<div>

<div class="text-base uppercase tracking-widest opacity-60 mb-2">Board progression</div>

<table class="ablation-table ablation-compact">
<thead>
<tr><th>Submit</th><th>Method</th><th>Public LB</th></tr>
</thead>
<tbody>
<tr>
  <td>v49</td>
  <td>MAX-only n2v axis</td>
  <td class="metric-mono">0.96411</td>
</tr>
<tr>
  <td>v50</td>
  <td>Retuned linear fusion</td>
  <td class="metric-mono">0.96416</td>
</tr>
<tr class="best-row">
  <td><b>v51</b></td>
  <td><b>+ GBDT meta-stack</b></td>
  <td class="metric-mono"><b>0.96452</b></td>
</tr>
</tbody>
</table>

<div class="result-highlight result-compact mt-4">
  <div class="big-score">0.96452</div>
  <div class="score-label">Best public macro-F1</div>
  <div class="score-sub">calibrated threshold · Kaggle keep-best</div>
</div>

</div>

</div>

---
layout: default
class: slide-fit
---

<div class="section-tag">13 · Key Innovations</div>

# What Makes This Work

<div class="grid grid-cols-3 gap-4 mt-4">

<div class="idea-card">
<div class="idea-num">①</div>
<h3>Relation-aware CNS-GNN</h3>
<p>Heterogeneous encoder with <b>relation-level attention</b> + an <b>author content prior</b>; a <b>metric-aligned decoder</b> (train = val = test) ties optimization directly to macro-F1.</p>
</div>

<div class="idea-card">
<div class="idea-num">②</div>
<h3>Decorrelated Node2Vec MAX-axis</h3>
<p>Unsupervised citation embedding adds a signal <b>orthogonal to the GNN</b>; the <b>MAX-only</b> author–paper similarity is the single largest transferable lift.</p>
</div>

<div class="idea-card">
<div class="idea-num">③</div>
<h3>Connectivity-aware GBDT gating</h3>
<p>Non-linear meta-fusion <b>beyond the linear ceiling</b> — trust structure when connected, content/semantics when cold-start.</p>
</div>

</div>

---
layout: default
class: slide-fit
---

<div class="section-tag">14 · Ablation</div>

# Where the Gains Come From

<div class="gain-waterfall mt-5" style="height: 240px; gap: 2.2rem">
  <div class="waterfall-bar">
    <div class="waterfall-delta">base</div>
    <div class="waterfall-fill" style="height: 66px"></div>
    <div class="waterfall-value">0.9614</div>
    <div class="waterfall-label">CNS-GNN (single)</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.0006</div>
    <div class="waterfall-fill" style="height: 83px"></div>
    <div class="waterfall-value">0.962</div>
    <div class="waterfall-label">+ Multi-config pool</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.002</div>
    <div class="waterfall-fill waterfall-fill-gold" style="height: 142px"></div>
    <div class="waterfall-value">0.96416</div>
    <div class="waterfall-label">+ Node2Vec MAX-axis</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.0004</div>
    <div class="waterfall-fill waterfall-fill-gold" style="height: 152px"></div>
    <div class="waterfall-value">0.96452</div>
    <div class="waterfall-label">+ GBDT gating</div>
  </div>
</div>

<div class="eval-note mt-4">
Public-LB macro-F1 within the <b>GNN era</b> (zoomed axis). On top of CNS-GNN, the <b>decorrelated</b> Node2Vec MAX-axis is the single largest transferable lift, and GBDT connectivity gating adds the final increment — each is a real signal, not threshold tuning.
</div>

---
layout: center
class: closing-slide text-center
---

<div class="section-tag" style="color: #c9a227">15 · Conclusion</div>

# Takeaways

<div class="mt-6 max-w-2xl mx-auto">

<div class="takeaway-item">
<b>Relation-aware CNS-GNN</b> — instance-level scoring with content prior and relation attention
</div>

<div class="takeaway-item">
<b>Decorrelated Node2Vec</b> — MAX-only axis adds signal GNN alone cannot capture
</div>

<div class="takeaway-item">
<b>GBDT meta-fusion</b> — connectivity-aware gating → <b>Public LB 0.96452</b>
</div>

<div class="takeaway-item opacity-70 text-lg">
<b>One sentence:</b> GNN ranks, Node2Vec decorrelates, GBDT gates — reproducible in <code>FINAL_SUMMARY.md</code>
</div>

</div>

<div class="mt-10 text-2xl tracking-wide opacity-80">

Thank you · Questions welcome

</div>

<div class="mt-3 text-base opacity-50">

Nuoyan Chen &amp; Shijie Chen · Group 01

</div>
