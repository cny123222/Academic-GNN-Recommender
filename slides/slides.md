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
layout: default
class: slide-fit
---

<div class="section-tag">03 · Without GNN</div>

# How Far Do Heuristics Alone Go?

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">
A <b>pure graph-heuristic ensemble</b> — <b>no learning, no embeddings</b>. For each pair <span class="math-em">(a, p)</span> we score paper <i>p</i> against the papers author <i>a</i> already cites, then blend and threshold.
</div>

<div class="mt-4 idea-card" style="height: auto">
<h3>Scoring pipeline</h3>
<p><b>1.</b> Take author <i>a</i>'s cited-paper set <code>C(a)</code>.<br/>
<b>2.</b> Score candidate <i>p</i> by graph similarity to <code>C(a)</code> (heuristics →).<br/>
<b>3.</b> Linearly blend, then <b>per-author &amp; global min-max</b> normalize.<br/>
<b>4.</b> Cut at the <b>macro-F1-optimal threshold</b>.</p>
</div>

</div>

<div>

<div class="idea-card" style="height: auto">
<h3>Heuristics used</h3>
<p><b>Common Neighbors / Jaccard</b> — <code>|Γ(p) ∩ C(a)|</code> (÷ union): shared citation neighborhood.<br/>
<b>Adamic–Adar</b> — <code>Σ 1 / log deg(c)</code>: rare shared neighbors weigh more.<br/>
<b>Resource Allocation</b> — <code>Σ 1 / deg(c)</code>: stronger hub penalty.<br/>
<b>Meta-path counts</b> — <code>a→ref→p′→cite→p</code> path counts (AA / RA / co-citation variants).</p>
</div>

<div class="eval-note mt-3">
Board <b>~0.954</b> with zero learning — a strong, fast baseline. CNS-GNN's learned instance relations then add <b>+0.007 → 0.961</b>; these heuristics survive as <b>GBDT gating features</b>, not the final ranker.
</div>

</div>

</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">04 · Core Model</div>

# HeteroRecommender (CNS-GNN)

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">

<b>Encoder:</b> L-layer <code>HeteroMeanConv</code> — mean-aggregate per edge type, a <b>per-relation transform</b><sup>[4]</sup> on each, then <b>relation-level attention</b><sup>[3]</sup> (down-weight noisy coauthor, up-weight citations). Pair scoring follows <b>meta-path instance</b> aggregation<sup>[1][2]</sup>.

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
<div class="compare-row"><span>Optional</span><span class="compare-score">SEAL<sup>[9]</sup> residual blend</span></div>
<div class="compare-row"><span>JK</span><span class="compare-score">shallow + deep</span></div>

<div class="eval-note mt-3">
<b>Design choice:</b> Same scoring function at train/val/test — aligns optimization with leaderboard metric.
</div>

</div>

</div>

<div class="text-xs opacity-50 mt-3">[1] MAGNN · [2] Paths2Pair · [3] HGT · [4] R-HGNN · [9] SEAL</div>

---
layout: default
class: slide-architecture
---

<div class="arch-slide-wrap">

<div class="section-tag">05 · Architecture</div>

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

<div class="section-tag">06 · System Overview</div>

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

<div class="section-tag">07 · Signals ② &amp; ③ · Node2Vec</div>

# Two Decorrelated Node2Vec Signals

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">
<b>Unsupervised</b> Node2Vec / DeepWalk<sup>[8]</sup> on the <b>citation graph</b> — random-walk embeddings capture topology the supervised GNN never optimizes for directly. We use them <b>two ways</b>.
</div>

<div class="mt-4 idea-card" style="height: auto">
<div class="idea-num">②</div>
<h3>Output axis — n2v MAX</h3>
<p>Author profile = embeddings of cited papers. Score a candidate by its <b>MAX cosine</b> to the author's papers — <b>not the mean</b> (mean dilutes a single strong match). A score axis <b>blended directly</b> into the final ranking.</p>
</div>

</div>

<div>

<div class="idea-card" style="height: auto">
<div class="idea-num">③</div>
<h3>Feature-fusion pool</h3>
<p>The same embeddings <b>injected into the GNN as node features</b>, retrained as 3 self-supervised members — <b>crossview</b><sup>[6]</sup> / <b>meta</b><sup>[7]</sup> / <b>dropout-view</b><sup>[5]</sup>. Their rank-mean is a second, <b>model-level</b> Node2Vec signal that complements the base.</p>
</div>

<div class="eval-note mt-3">
<b>Why it works:</b> both stay <b>~0.90 correlated</b> with the GNN — decorrelated enough to add real signal. The MAX axis is the single largest late-stage transferable lift (~1:1 ruler → board).
</div>

</div>

</div>

<div class="text-xs opacity-50 mt-3">[5] SGL · [6] HeCo · [7] HGCL · [8] node2vec / DeepWalk</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">08 · Final Fusion</div>

# v51_gbdt_bw50

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">
<b>Final score</b> = <code>0.5·rank(linear anchor) + 0.5·rank(GBDT)</code> — a stable linear blend + learned non-linearity.
</div>

<div class="mt-3 protocol-box protocol-compact">
<b>Linear anchor</b> (signals ①②③, v50 = 0.96416):<br/>
<code>0.55·(0.8·base + 0.2·n2v_max) + 0.45·pool</code>
</div>

<div class="mt-3 idea-card" style="height: auto">
<h3>GBDT meta-learner — signal ④</h3>
<p><code>HistGradientBoostingClassifier</code> adds <b>pair-level features</b> on top of base / pool / n2v: content sim (mean/max) + connectors (overlap, coauthor, cociteauthor, total links, <b>is_cold</b>).</p>
<p class="mt-2"><b>Connectivity gating:</b> connected pair → trust GNN base; cold-start (zero connectors) → trust content / structure similarity.</p>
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

<div class="section-tag">09 · Key Innovations</div>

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

<div class="section-tag">10 · Ablation</div>

# Where the Gains Come From

<div class="gain-waterfall mt-5" style="height: 240px; gap: 1.6rem">
  <div class="waterfall-bar">
    <div class="waterfall-delta">no GNN</div>
    <div class="waterfall-fill" style="height: 26px"></div>
    <div class="waterfall-value">~0.954</div>
    <div class="waterfall-label">Heuristics only</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.007</div>
    <div class="waterfall-fill" style="height: 123px"></div>
    <div class="waterfall-value">0.9614</div>
    <div class="waterfall-label">+ CNS-GNN</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.0006</div>
    <div class="waterfall-fill" style="height: 131px"></div>
    <div class="waterfall-value">0.962</div>
    <div class="waterfall-label">+ Multi-config pool</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.002</div>
    <div class="waterfall-fill waterfall-fill-gold" style="height: 159px"></div>
    <div class="waterfall-value">0.96416</div>
    <div class="waterfall-label">+ Node2Vec MAX-axis</div>
  </div>
  <div class="waterfall-bar">
    <div class="waterfall-delta">+0.0004</div>
    <div class="waterfall-fill waterfall-fill-gold" style="height: 164px"></div>
    <div class="waterfall-value">0.96452</div>
    <div class="waterfall-label">+ GBDT gating</div>
  </div>
</div>

<div class="eval-note mt-4">
Public-LB macro-F1 (zoomed axis). The biggest single lift is <b>heuristics → CNS-GNN (+0.007)</b>; on top, the <b>decorrelated</b> Node2Vec MAX-axis is the largest late-stage transferable gain and GBDT connectivity gating adds the final increment — each a real signal, not threshold tuning.
</div>

---
layout: default
class: slide-fit
---

<div class="section-tag">11 · References</div>

# Models We Build On

<div class="grid grid-cols-2 gap-x-8 gap-y-1 mt-3 text-sm leading-snug">

<div>
<p><b>[1]</b> Fu et al. <i>MAGNN: Metapath Aggregated GNN.</i> WWW 2020.</p>
<p><b>[2]</b> <i>Paths2Pair</i> — pair-level path-instance prediction.</p>
<p><b>[3]</b> Hu et al. <i>Heterogeneous Graph Transformer (HGT).</i> WWW 2020.</p>
<p><b>[4]</b> <i>R-HGNN</i> — HG representation learning with relation awareness.</p>
<p><b>[5]</b> Wu et al. <i>Self-supervised Graph Learning (SGL).</i> arXiv:2010.10783.</p>
</div>

<div>
<p><b>[6]</b> Wang et al. <i>HeCo: Self-supervised HGNN with co-contrastive learning.</i> KDD 2021.</p>
<p><b>[7]</b> <i>HGCL</i> — Heterogeneous Graph Contrastive Learning.</p>
<p><b>[8]</b> Grover &amp; Leskovec. <i>node2vec.</i> KDD 2016 · Perozzi et al. <i>DeepWalk.</i> KDD 2014.</p>
<p><b>[9]</b> Zhang &amp; Chen. <i>Link Prediction with GNNs (SEAL).</i> NeurIPS 2018.</p>
</div>

</div>

<div class="eval-note mt-4">
Our final system stands on <b>MAGNN / Paths2Pair</b> (instance aggregation) + <b>HGT / R-HGNN</b> (relation attention &amp; transform), a <b>SGL / HeCo / HGCL</b> self-supervised fusion pool, a <b>node2vec</b> decorrelated signal, <b>SEAL</b>-style feature-fusion decoding, and <b>GBDT</b> connectivity gating.
</div>

---
layout: center
class: closing-slide text-center
---

<div class="section-tag" style="color: #c9a227">12 · Conclusion</div>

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
