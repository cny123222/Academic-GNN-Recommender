---
theme: seriph
title: Academic Paper Recommendation with Heterogeneous GNNs
info: |
  SJTU CS3319 Final Project — Group 01
  Academic Paper Recommendation — Final Slides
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
CNS-GNN + Node2Vec + GBDT Meta-Fusion · Public LB <b>0.96460</b>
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

<!--
Final deck: CNS-GNN, decorrelated Node2Vec signal, and GBDT connectivity gating.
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
    <div class="challenge-metric-num">0.96460</div>
    <div class="challenge-metric-label">Final public LB</div>
  </div>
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
A <b>pure graph-heuristic ensemble</b> — <b>no learning, no embeddings</b>. For a candidate pair <span class="math-em">(author, paper)</span>, we ask: <i>how strongly is this paper connected to the author's reading history?</i>
</div>

<div class="mt-4 idea-card" style="height: auto">

<h3>Scoring pipeline</h3>

**1.** Collect papers the author has already cited.<br/>
**2.** Compute several hand-crafted graph scores for the candidate paper.<br/>
**3.** Blend and normalize the scores.<br/>
**4.** Apply a calibrated macro-F1 threshold.

</div>

</div>

<div>

<div class="idea-card" style="height: auto">

<h3>Heuristics used</h3>

**Citation overlap** — candidate paper shares citation neighbors with papers the author already cites.<br/>
**Jaccard normalization** — turns raw overlap into a fair similarity score, not just a degree count.<br/>
**Hub down-weighting** — Adamic–Adar / Resource Allocation give less credit to very popular shared papers.<br/>
**Meta-path evidence** — short paths such as author → cited paper → citation neighbor → candidate paper.

</div>

<div class="eval-note mt-3">
Result: without any GNN, these heuristics reach <b>~0.954</b> public macro-F1. CNS-GNN then adds learned instance relations, improving to <b>~0.961</b> (<b>+0.007</b>).
</div>

</div>

</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">04 · Core Model</div>

# Relation-aware CNS-GNN

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">

<b>Core idea:</b> CNS-GNN is <b>pair-centric</b>, not full-graph smoothing. For each candidate author-paper pair, it gathers only the connector instances that link this pair, then learns how much each evidence channel should contribute<sup>[1][2]</sup>.

</div>

<div class="mt-4 idea-card" style="height: auto">
<h3>Initial pair representation</h3>
<div class="compare-row mt-2"><span>Paper</span><span class="compare-score">text features → dense vector</span></div>
<div class="compare-row"><span>Author</span><span class="compare-score">profile from cited papers</span></div>
<div class="compare-row"><span>Candidate pair</span><span class="compare-score">author query + paper target</span></div>
</div>

</div>

<div>

<div class="text-base uppercase tracking-widest opacity-60 mb-2">Connector Evidence → Aggregation</div>

<div class="idea-card" style="height: auto">
<h3>Local evidence channels</h3>
<p><b>Citation connectors:</b> papers cited by the author and related to the candidate paper.<br/>
<b>Coauthor connectors:</b> collaborators who cited the candidate paper.<br/>
<b>Co-citing-author connectors:</b> similar authors who also cited the candidate paper.</p>
</div>

<div class="eval-note mt-3">
Connector instances are attended within each channel, then fused across channels<sup>[3][4]</sup>. The pair decoder combines endpoint representations, fused connector evidence, and SEAL-style pair features<sup>[9]</sup>.
</div>

<div class="eval-note mt-3">
<b>Why this matters:</b> empty connector sets naturally give weak evidence, while informative connectors let the model condition on content and relation type instead of relying on a fixed heuristic score.
</div>

</div>

</div>

<div class="paper-footer">
[1] Fu et al., “MAGNN: Metapath Aggregated Graph Neural Network for Heterogeneous Graph Embedding,” WWW 2020. [2] Hang et al., “Paths2Pair: Meta-path Based Link Prediction in Billion-Scale Commercial Heterogeneous Graphs,” KDD 2024. [3] Hu et al., “Heterogeneous Graph Transformer,” WWW 2020. [4] Zhu et al., “Relation Structure-Aware Heterogeneous Graph Neural Network,” ICDM 2019. [9] Zhang & Chen, “Link Prediction Based on Graph Neural Networks,” NeurIPS 2018.
</div>

---
layout: default
class: slide-architecture
---

<div class="arch-slide-wrap">

<div class="section-tag">05 · Standard GNN</div>

# Common GNN Link Prediction

<img src="./public/model_overview.png" class="method-figure arch-figure model-arch-figure mx-auto"/>

<div class="arch-caption max-w-4xl mx-auto">
Standard approach: first propagate messages over the whole author-paper graph, then use the final author and paper embeddings for link prediction<sup>[9]</sup>.
</div>

<div class="paper-footer">
[9] Zhang &amp; Chen, “Link Prediction Based on Graph Neural Networks,” NeurIPS 2018.
</div>

</div>

---
layout: default
class: slide-architecture
---

<div class="arch-slide-wrap">

<div class="section-tag">06 · CNS-GNN Architecture</div>

# CNS-GNN Model Overview

<img src="./public/cns_gnn_paircentric.png" class="method-figure arch-figure model-arch-figure mx-auto"/>

<div class="arch-caption max-w-4xl mx-auto">
Candidate pair → local connector instances → instance attention → relation/channel fusion → pair decoder
</div>

</div>

---
layout: default
class: slide-architecture
---

<div class="arch-slide-wrap">

<div class="section-tag">07 · System Overview</div>

# Four Complementary Signals → One Decision

<img src="./public/system_overview.png" class="method-figure arch-figure system-overview-figure mx-auto"/>

<div class="arch-caption max-w-4xl mx-auto">
<b>①</b> CNS-GNN ensemble<sup>[1][2][3][4]</sup> · <b>②</b> Node2Vec MAX similarity<sup>[8]</sup> · <b>③</b> Node2Vec-enhanced self-supervised GNN pool<sup>[5][6][7]</sup> · <b>④</b> pair-level similarity &amp; connectivity — fused by a <b>connectivity-aware GBDT</b> meta-stacker → Public LB <b>0.96460</b>
</div>

<div class="paper-footer">
[1] Fu et al., “MAGNN,” WWW 2020. [2] Hang et al., “Paths2Pair,” KDD 2024. [3] Hu et al., “Heterogeneous Graph Transformer,” WWW 2020. [4] Zhu et al., “Relation Structure-Aware Heterogeneous Graph Neural Network,” ICDM 2019. [5] Wu et al., “Self-supervised Graph Learning for Recommendation,” SIGIR 2021. [6] Wang et al., “HeCo,” KDD 2021. [7] Chen et al., “HGCL,” WSDM 2023. [8] Grover &amp; Leskovec, “node2vec,” KDD 2016; Perozzi et al., “DeepWalk,” KDD 2014.
</div>

</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">08 · Signals ② &amp; ③ · Node2Vec</div>

# Two Decorrelated Node2Vec Signals

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">
<b>Unsupervised</b> Node2Vec / DeepWalk<sup>[8]</sup> on the <b>citation graph</b> — random-walk embeddings capture topology the supervised GNN never optimizes for directly. We use them <b>two ways</b>.
</div>

<div class="mt-4 idea-card" style="height: auto">
<div class="idea-num">②</div>
<h3>Output axis — Node2Vec MAX</h3>
<p>Author profile = embeddings of cited papers. Score a candidate by its <b>MAX cosine</b> to the author's papers — <b>not the mean</b> (mean dilutes a single strong match). A score axis <b>blended directly</b> into the final ranking.</p>
</div>

</div>

<div>

<div class="idea-card" style="height: auto">
<div class="idea-num">③</div>
<h3>Feature-fusion pool</h3>
<p>The same embeddings are <b>injected into the GNN as node features</b>, then retrained as three self-supervised members: schema-contrast<sup>[6]</sup>, meta-network contrast<sup>[7]</sup>, and dropout-view contrast<sup>[5]</sup>. Their rank-mean forms a second, <b>model-level</b> Node2Vec signal that complements the supervised GNN ensemble.</p>
</div>

<div class="eval-note mt-3">
<b>Why it works:</b> both stay <b>~0.90 correlated</b> with the GNN — decorrelated enough to add real signal. The MAX axis is the single largest late-stage transferable lift (~1:1 ruler → board).
</div>

</div>

</div>

<div class="paper-footer">
[5] Wu et al., “Self-supervised Graph Learning for Recommendation,” SIGIR 2021; arXiv:2010.10783. [6] Wang et al., “Self-supervised Heterogeneous Graph Neural Network with Co-contrastive Learning,” KDD 2021. [7] Chen et al., “Heterogeneous Graph Contrastive Learning for Recommendation,” WSDM 2023. [8] Grover & Leskovec, “node2vec: Scalable Feature Learning for Networks,” KDD 2016; Perozzi et al., “DeepWalk: Online Learning of Social Representations,” KDD 2014.
</div>

---
layout: default
class: slide-innovation
---

<div class="section-tag">09 · Final Fusion</div>

# Final Meta-Fusion

<div class="grid grid-cols-2 gap-6 mt-3">

<div>

<div class="accent-bar text-base">

**Goal:** combine a stable linear ranking with a non-linear correction that adapts to each pair's connectivity.

</div>

<div class="mt-3 idea-card" style="height: auto">
<h3>Linear anchor: signals ①②③</h3>
<p>First average the strong supervised GNN ensemble, the Node2Vec MAX signal, and the Node2Vec-enhanced GNN pool into a stable ranking.</p>
<p class="mt-2"><b>Formula:</b> 55% × (80% GNN + 20% Node2Vec) + 45% feature-fusion pool.</p>
</div>

</div>

<div>

<div class="text-base uppercase tracking-widest opacity-60 mb-2">GBDT Correction</div>

<div class="idea-card" style="height: auto">
<h3>Signal ④: pair-level GBDT gating</h3>
<p>GBDT sees content similarity plus connector features: citation overlap, coauthor links, co-citing-author links, total connectivity, and a cold-start flag.</p>
<p class="mt-2">It learns when to trust GNN rankings and when to shift toward content / structural similarity.</p>
</div>

<div class="eval-note mt-3">
Final decision: rank-average the linear anchor and GBDT correction, then apply one calibrated threshold.
</div>

<div class="result-highlight result-compact mt-3 final-score-compact">
  <div class="big-score">0.96460</div>
  <div class="score-label">Final public macro-F1</div>
</div>

</div>

</div>

---
layout: default
class: slide-fit
---

<div class="section-tag">10 · Key Innovations</div>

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

<div class="section-tag">11 · Ablation</div>

# Where the Gains Come From

<img src="./public/ablation_gains.png" class="ablation-figure mx-auto mt-3"/>

<div class="eval-note mt-4">
Public-LB macro-F1 (zoomed axis). The biggest single lift is <b>heuristics → CNS-GNN (+0.007)</b>; on top, the <b>decorrelated</b> Node2Vec MAX-axis is the largest late-stage transferable gain, while GBDT gating plus final threshold calibration provides the last increment.
</div>

---
layout: default
class: slide-fit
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
<b>GBDT meta-fusion</b> — connectivity-aware gating → <b>Public LB 0.96460</b>
</div>

<div class="takeaway-item opacity-70 text-lg">
<b>One sentence:</b> GNN ranks, Node2Vec decorrelates, and GBDT gates the final decision.
</div>

</div>

<div class="mt-10 text-2xl tracking-wide opacity-80">

Thank you · Questions welcome

</div>

<div class="mt-3 text-base opacity-50">

Nuoyan Chen &amp; Shijie Chen · Group 01

</div>
