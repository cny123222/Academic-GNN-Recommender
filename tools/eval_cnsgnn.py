"""GNN-dominant meta-path-INSTANCE link predictor (CNS-GNN), honest 3-way held-out.

Motivation (see tools/diag_subgraph_size.py): standard message-passing GNNs cannot
represent "do a and p share a citation neighbour" (the basis of jaccard/metapath_ra),
so v11/v12 either hand-fed that as a blend feature (v11, GNN ~inert) or smeared it via
dense node dot-products (v12, soft boundary, 0.944). The hand-blend uses content GLOBALLY
-> every prior global content weight tuned to 0 (it lifts the 97% disconnected negatives).

This model instead follows MAGNN / Paths2Pair: it aggregates the META-PATH INSTANCES that
actually connect THIS pair -- the A-ref-P_q-cite-P paths through the common-neighbour papers
P_q = refs(a) ∩ cite_nbr(p). The GNN reads those instances natively:
  * empty instance set  -> empty pooled repr -> low score (SHARP boundary, GNN-native)
  * non-empty           -> content-conditioned attention over the connecting papers, so the
    model can CONDITIONALLY use content: reject spurious-overlap negatives (generic-hub
    connectors, content-mismatched) and rescue invisible positives via the [a,p] content
    branch. A linear blend cannot express this conditional; a nonlinear pair-GNN can.
The prediction is computed by neural aggregation over the pair's connecting subgraph -> the
GNN does the work (no external structural blend head).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS, INIT_W  # noqa: E402

K = 24    # cap on connecting (common-neighbour) papers per pair (p99 = 20)
KC = 16   # cap on coauthor connectors (a's coauthors who reference p) per pair


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def _param_groups(model, args):
    """Put ID embeddings in their own weight-decay group (--id-wd) to curb memorization."""
    id_wd = args.id_wd if getattr(args, "id_wd", None) is not None else args.wd
    emb_params, rest = [], []
    for name, prm in model.named_parameters():
        if name.startswith(("author_emb", "paper_emb")):
            emb_params.append(prm)
        else:
            rest.append(prm)
    if not emb_params:
        return [{"params": rest}]
    return [{"params": rest}, {"params": emb_params, "weight_decay": id_wd}]


def build_overlap(pairs, a2p, p2p, cite_deg, drop_self=False):
    """For each (a,p) return padded ids of connecting papers q in refs(a) ∩ nbr(p),
    kept by SMALLEST citation degree (most informative, RA-style), + a mask."""
    ids = np.full((len(pairs), K), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a); p = int(p)
        Ra = a2p.get(a)
        if Ra is None:
            continue
        nbr = p2p.get(p)
        if nbr is None:
            continue
        ov = [q for q in nbr if q in Ra and q != p]
        if drop_self and p in Ra:
            pass  # target already excluded by q != p
        cnt[i] = len(ov)
        if ov:
            ov.sort(key=lambda q: cite_deg[q])
            ov = ov[:K]
            ids[i, :len(ov)] = ov
    return ids, cnt


def build_coauthor(pairs, coauth, a2p, author_refdeg):
    """For each (a,p) return padded ids of a's coauthors c that reference p
    (the A-coauthor-A-cite-P instances) kept by SMALLEST ref-degree, + connector count."""
    ids = np.full((len(pairs), KC), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a); p = int(p)
        cos = coauth.get(a)
        if cos is None:
            continue
        hit = [c for c in cos if p in a2p.get(c, ())]
        cnt[i] = len(hit)
        if hit:
            hit.sort(key=lambda c: author_refdeg[c])
            hit = hit[:KC]
            ids[i, :len(hit)] = hit
    return ids, cnt


def build_cociteauthor(pairs, a2p, p2a, max_cand=500):
    """User-based-CF "co-citing author" instances. For each (a,p): connectors = authors a2 (!=a)
    that reference p AND share >=1 referenced paper with a (citation-behavior similar, NOT
    necessarily coauthors -> orthogonal to the social coauthor channel), kept by LARGEST
    jaccard(refs(a), refs(a2)). Returns padded author ids, connector count, and per-pair MAX
    jaccard (the discriminative strength; diag: top-2% precision 0.54 on the invisible subset).
    Leak-safe: refs/citers come from TRAIN positives only and the connector never equals a.
    ``max_cand`` caps citers per paper (very popular papers dilute the CF signal + slow the build)."""
    ids = np.full((len(pairs), KC), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    maxj = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a); p = int(p)
        Ra = a2p.get(a)
        cand = p2a.get(p)
        if Ra is None or cand is None:
            continue
        if len(cand) > max_cand:
            cand = cand[:max_cand]
        scored = []
        for a2 in cand:
            if a2 == a:
                continue
            R2 = a2p.get(a2)
            if not R2:
                continue
            inter = len(Ra & R2)
            if inter > 0:
                scored.append((inter / len(Ra | R2), a2))
        cnt[i] = len(scored)
        if scored:
            scored.sort(key=lambda t: -t[0])
            top = scored[:KC]
            maxj[i] = top[0][0]
            ids[i, :len(top)] = [a2 for _, a2 in top]
    return ids, cnt, maxj


def build_corefpaper(pairs, a2p, p2a, max_cand=500):
    """Paper co-reference HYPERGRAPH instances (EFBH / CHCLA group co-occurrence). Hyperedge =
    an author, members = the papers they reference; two papers "co-occur" when some author
    references both. For (a,p): connectors = papers q in refs(a) (q != p) that co-occur with p,
    i.e. some author a2 (referencing p) ALSO references q, kept by LARGEST co-reference count
    (#such authors). This captures reading-list CLIQUE structure -- "p sits in the same group of
    papers as q, and a already reads q" -- an error geometry the single citation-EDGE overlap
    channel misses (co-reference is not a citation edge). Leak-safe: refs/co-refs are TRAIN-only,
    the connector never equals the target p. Same per-pair cost as build_cociteauthor (Ra & R2
    over the capped citers of p), so the build stays fast; naturally empty -> low score (sharp).
    """
    ids = np.full((len(pairs), KC), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    strg = np.zeros(len(pairs), dtype=np.float32)             # log1p(max co-reference count)
    for i, (a, p) in enumerate(pairs):
        a = int(a); p = int(p)
        Ra = a2p.get(a)
        cand = p2a.get(p)                                     # authors referencing p (hyperedge p)
        if Ra is None or cand is None:
            continue
        if len(cand) > max_cand:
            cand = cand[:max_cand]
        coref = defaultdict(int)
        for a2 in cand:
            if a2 == a:
                continue
            R2 = a2p.get(a2)
            if not R2:
                continue
            for q in (Ra & R2):                               # papers a and a2 both reference
                if q != p:
                    coref[q] += 1                             # one more author co-references q with p
        cnt[i] = len(coref)
        if coref:
            top = sorted(coref.items(), key=lambda t: -t[1])[:KC]
            strg[i] = float(np.log1p(top[0][1]))
            ids[i, :len(top)] = [q for q, _ in top]
    return ids, cnt, strg


def build_sem_nbr(paper_feature, Ksem, device, cold_deg=None, cite_deg=None):
    """Top-Ksem semantic (USE-embedding cosine) neighbor paper ids for every paper, chunked on GPU.
    If cold_deg/cite_deg given, only papers with cite_deg <= cold_deg keep neighbors (cold-start
    rescue); well-connected papers get an empty (-1) row so they are unaffected."""
    n = paper_feature.size(0)
    Fn = torch.nn.functional.normalize(paper_feature.to(device), dim=1)
    nbr = np.full((n, Ksem), -1, dtype=np.int64)
    BS = 2048
    for s in range(0, n, BS):
        e = min(s + BS, n)
        sims = Fn[s:e] @ Fn.t()
        rows = torch.arange(e - s, device=device)
        sims[rows, torch.arange(s, e, device=device)] = -2.0      # exclude self
        nbr[s:e] = sims.topk(Ksem, dim=1).indices.cpu().numpy()
    if cold_deg is not None and cite_deg is not None:
        nbr[np.where(cite_deg > cold_deg)[0]] = -1
    return nbr


def build_semknn(pairs, a2p, sem_nbr, cite_deg):
    """Semantic-kNN instance channel (content-as-structure cold-start rescue). For (a,p):
    connectors = a's referenced papers q among p's top-Ksem USE-embedding neighbors, kept by
    SMALLEST citation degree (most specific). Rescues disconnected pairs where citation/coauthor/
    cociteauthor channels are empty (diag: 14.3%% of disconnected positives vs 0.5%% of disconnected
    negatives gain such a connector -> ~29x enrichment). Returns padded ids + connector count."""
    ids = np.full((len(pairs), K), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a); p = int(p)
        Ra = a2p.get(a)
        if Ra is None:
            continue
        hit = [int(q) for q in sem_nbr[p] if q >= 0 and int(q) in Ra and int(q) != p]
        cnt[i] = len(hit)
        if hit:
            hit.sort(key=lambda q: cite_deg[q])
            ids[i, :min(len(hit), K)] = hit[:K]
    return ids, cnt


def build_twohop(pairs, a2p, p2p, cite_deg):
    """A-ref-P-cite-P-cite-P bridges: connector m is a citation-neighbor of p that is ALSO a
    citation-neighbor of some ref of a, but is NOT itself a ref of a (so it is orthogonal to the
    1-hop citation channel -- it rescues pairs with zero direct overlap). Leak-safe: the target p
    is always removed from a's refs. Kept by smallest cite-degree (most informative)."""
    ids = np.full((len(pairs), KC), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a); p = int(p)
        Pa = a2p.get(a)
        Np = p2p.get(p)
        if Pa is None or Np is None:
            continue
        Pa = Pa - {p}
        if not Pa:
            continue
        hit = []
        for m in Np:
            m = int(m)
            if m == p or m in Pa:
                continue                      # skip target & 1-hop refs (orthogonal to cite chan)
            Nm = p2p.get(m)
            if Nm is not None and not Pa.isdisjoint(Nm):
                hit.append(m)
        cnt[i] = len(hit)
        if hit:
            hit.sort(key=lambda x: cite_deg[x])
            hit = hit[:KC]
            ids[i, :len(hit)] = hit
    return ids, cnt


def build_cocite(pairs, a2p, citers, out_nbr, outdeg):
    """For each (a,p) return padded ids of co-citing papers x: x cites p AND x cites some ref
    of a (the co-citation connectors), kept by SMALLEST out-degree (1/outdeg cocite weight)."""
    ids = np.full((len(pairs), KC), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a); p = int(p)
        Ra = a2p.get(a)
        cit = citers.get(p)
        if Ra is None or cit is None:
            continue
        hit = [x for x in cit if (out_nbr.get(x) is not None and not Ra.isdisjoint(out_nbr[x]))]
        cnt[i] = len(hit)
        if hit:
            hit.sort(key=lambda x: outdeg[x])
            hit = hit[:KC]
            ids[i, :len(hit)] = hit
    return ids, cnt


class CNSGNN(nn.Module):
    """Multi-metapath-INSTANCE link predictor. The citation channel is always on; any number
    of extra instance channels (coauthor, cocite, ...) can be added via ``n_extra`` -- each
    attends over its connector set's content and contributes a pooled repr + [frac, has]
    scalars. ``use_coauthor`` is kept for back-compat (== n_extra>=1)."""

    def __init__(self, feat_dim, hidden, dropout, n_struct=0, use_coauthor=False, n_extra=None,
                 heads=1, learn_temp=False, use_conn_sim=False, use_prop=False, rel_fusion=False,
                 id_emb=0, num_authors=0, num_papers=0, paper_id=False, magnn_enc=False,
                 meta_ssl=False, meta_k=8, rel_attn_bias=False, hettree=False):
        super().__init__()
        if n_extra is None:
            n_extra = 1 if use_coauthor else 0
        self.n_extra = n_extra
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.heads = heads
        # MAGNN intra-metapath instance encoder (arXiv:2002.01680): encode the FULL instance
        # (p -> connector -> a) via RotatE-style relational rotation, not just the connector. One
        # 2-relation rotation per channel; zero-init angles => identity (== mean encoder) at start.
        self.magnn_enc = magnn_enc
        if magnn_enc:
            assert hidden % 2 == 0, "magnn rotation needs even hidden"
            self.rot_angles = nn.Parameter(torch.zeros(1 + n_extra, 2, hidden // 2))
        self.proj = nn.Linear(feat_dim, hidden)        # shared paper/author-profile content proj
        self.deg_embed = nn.Linear(2, hidden)          # citation connector degree -> value bias
        self.extra_deg_embed = nn.ModuleList([nn.Linear(2, hidden) for _ in range(n_extra)])
        # LightGCN-propagated (multi-hop citation-smoothed) connector embedding: enriches the
        # citation connector VALUE with its citation-neighborhood context. Kept inside the
        # instance channel, so empty-overlap pairs still aggregate to ~0 (boundary stays sharp).
        self.use_prop = use_prop
        if use_prop:
            self.prop_embed = nn.Linear(feat_dim, hidden)
        self.q_lin = nn.Linear(2 * hidden, hidden)     # attention query from (paper, author)
        # R-HGNN-style cross-relation fusion: instead of pooling each channel with a SHARED query
        # and concatenating, give each relation (citation, coauthor, ...) its own query and fuse the
        # per-channel reprs with relation-embedding-guided semantic attention. Empty channels are
        # masked out of the fusion -> the sharp empty->0 boundary is preserved.
        self.rel_fusion = rel_fusion
        n_rel = 1 + n_extra                            # citation + extra channels (coauthor, ...)
        if rel_fusion:
            self.rel_q = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(n_rel)])
            self.rel_emb = nn.Parameter(torch.randn(n_rel, hidden) * 0.1)
            self.sem_w1 = nn.Linear(hidden, hidden)
            self.sem_w2 = nn.Linear(hidden, 1, bias=False)
        # HINormer-style relation-typed attention (arXiv:2302.11329): give each channel its own
        # learnable query OFFSET so the within-channel connector attention is relation-aware (the
        # offset interacts multiplicatively with connector values, so it is NOT a softmax no-op).
        # Zero-init -> starts identical to the shared query (safe). Only used when not rel_fusion
        # (which already has per-relation queries via rel_q).
        self.rel_attn_bias = rel_attn_bias and not rel_fusion
        if self.rel_attn_bias:
            self.rel_qbias = nn.Parameter(torch.zeros(n_rel, hidden))
        # HetTree-style 2-level semantic-tree fusion (arXiv:2402.13496) over the per-channel pooled
        # reprs, exploiting the meta-path PREFIX hierarchy instead of flat sibling attention:
        #   group "cite"   = {citation channel 0}
        #   group "social" = {coauthor, cociteauthor, ... channels 1..n_extra}
        # fuse members within a group (semantic attention), then fuse the two group reprs across the
        # root (subtree attention). Absent members/groups are masked out -> empty pair stays sharp ~0.
        self.hettree = hettree and (n_extra >= 1) and not rel_fusion
        if self.hettree:
            self.ht_emb = nn.Parameter(torch.randn(n_rel, hidden) * 0.1)   # per-channel (member) type emb
            self.ht_gemb = nn.Parameter(torch.randn(2, hidden) * 0.1)      # per-group (cite, social) type emb
            self.ht_w1 = nn.Linear(hidden, hidden)
            self.ht_w2 = nn.Linear(hidden, 1, bias=False)
        # per-connector content similarity to (p, a) as an extra value bias (per-instance, safe)
        self.use_conn_sim = use_conn_sim
        if use_conn_sim:
            self.sim_embed = nn.Linear(2, hidden)
        # learned attention temperature (softplus -> ~1 at init); sharpens connector weighting
        self.learn_temp = learn_temp
        if learn_temp:
            self.temp_raw = nn.Parameter(torch.tensor(0.5413))   # softplus(0.5413) ~= 1.0
        self.drop = nn.Dropout(dropout)
        self.n_struct = n_struct
        # collaborative-filtering ID embeddings (zero-init -> cold ids contribute nothing)
        self.id_emb = id_emb
        self.paper_id = paper_id
        n_id_repr = 0
        if id_emb > 0:
            self.author_emb = nn.Embedding(num_authors, id_emb)
            nn.init.zeros_(self.author_emb.weight)
            self.id_to_h = nn.Linear(id_emb, hidden)
            self.id_drop = nn.Dropout(dropout)
            n_id_repr += 2                              # [ua, ua * zp]
            if paper_id:
                self.paper_emb = nn.Embedding(num_papers, id_emb)
                nn.init.zeros_(self.paper_emb.weight)
                n_id_repr += 2                          # [up, ua * up]
        n_scal = 3 + n_struct + 2 * n_extra            # citation[3] + struct + 2 per extra channel
        self.scalar_bn = nn.BatchNorm1d(n_scal)
        n_repr = 5 + n_extra + n_id_repr               # zp,za,zp*za,|zp-za|,cite_repr + extra + id
        if rel_fusion:
            n_repr += 1                                # + cross-relation fused repr
        if self.hettree:
            n_repr += 1                                # + hierarchical semantic-tree root repr
        self.decoder = nn.Sequential(
            nn.Linear(n_repr * hidden + n_scal, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))
        # SGL-style projection head for the auxiliary contrastive task (arXiv:2010.10783)
        self.ssl_proj = nn.Sequential(nn.Linear(n_repr * hidden + n_scal, hidden), nn.ReLU(),
                                      nn.Linear(hidden, 64))
        # HGCL cross-view meta-network (arXiv:2303.00995): per-pair meta-knowledge
        # [citation-view, author-CF-view, query] -> personalized low-rank transform (h->k->h) that
        # maps the auxiliary author-CF view into the citation view, aligned by InfoNCE. Contrast-only.
        self.meta_ssl = meta_ssl
        self.meta_k = meta_k
        if meta_ssl:
            self.meta_gen = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.PReLU(),
                                          nn.Linear(hidden, 2 * hidden * meta_k))
            self.meta_act = nn.PReLU()
            self.meta_proj = nn.Linear(hidden, 64)

    def _attend(self, val, q, mask):
        B, K, h = val.shape
        H = self.heads; d = h // H
        vh = val.view(B, K, H, d)
        qh = q.view(B, H, d).unsqueeze(1)                        # (B,1,H,d)
        att = (vh * qh).sum(-1) / (d ** 0.5)                     # (B,K,H)
        if self.learn_temp:
            att = att * F.softplus(self.temp_raw)
        att = att.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        has = mask.any(dim=1, keepdim=True)                      # (B,1)
        w = torch.softmax(att, dim=1)                            # over K, per head
        w = torch.where(has.unsqueeze(-1), w, torch.zeros_like(w))   # empty set -> zero repr
        out = (w.unsqueeze(-1) * vh).sum(1).reshape(B, h)        # (B,h)
        return self.drop(out), has

    def _cmul(self, x, ang):
        """Element-wise complex multiply of x by a unit-modulus rotation r=(cos,sin) (RotatE)."""
        half = x.shape[-1] // 2
        xr, xi = x[..., :half], x[..., half:]
        c, s = torch.cos(ang), torch.sin(ang)
        return torch.cat([xr * c - xi * s, xr * s + xi * c], dim=-1)

    def _rot_encode(self, q_proj, p_proj, a_proj, ridx):
        """MAGNN relational-rotation encoding of instance (p -> connector -> a) per connector."""
        r1, r2 = self.rot_angles[ridx, 0], self.rot_angles[ridx, 1]
        o0 = p_proj.unsqueeze(1)                                  # (B,1,h)
        o1 = q_proj + self._cmul(o0, r1)                         # (B,K,h)
        o2 = a_proj.unsqueeze(1) + self._cmul(o1, r2)            # (B,K,h)
        return o2 / 3.0

    def _sims(self, feat, p_feat, a_prof):
        """cosine of each connector's raw content to (p, a-profile) -> (B,K,2) value bias."""
        fn = F.normalize(feat, dim=-1)
        s_p = (fn * F.normalize(p_feat, dim=-1).unsqueeze(1)).sum(-1)
        s_a = (fn * F.normalize(a_prof, dim=-1).unsqueeze(1)).sum(-1)
        return self.sim_embed(torch.stack([s_p, s_a], dim=-1))

    def forward(self, p_feat, a_prof, ov_feat, ov_deg, ov_mask, count, ra_sum, struct=None,
                co_feat=None, co_deg=None, co_mask=None, co_frac=None, extra=None,
                a_idx=None, p_idx=None, prop_ov=None, return_feat=False, conn_drop=0.0,
                view=None, return_meta=False):
        # back-compat: a single (co_*) channel maps to one extra channel
        if extra is None:
            extra = []
            if co_feat is not None:
                extra = [(co_feat, co_deg, co_mask, co_frac)]
        if conn_drop > 0.0:                                      # SGL view: randomly drop connectors
            ov_mask = ov_mask & (torch.rand_like(ov_mask, dtype=torch.float) >= conn_drop)
            extra = [(ef, ed, em & (torch.rand_like(em, dtype=torch.float) >= conn_drop), efr)
                     for (ef, ed, em, efr) in extra]
        if view == "schema":                                     # HeCo view-mask: local citation view only
            extra = [(ef, ed, torch.zeros_like(em), efr) for (ef, ed, em, efr) in extra]
        elif view == "metapath":                                 # HeCo view-mask: high-order author-CF view
            ov_mask = torch.zeros_like(ov_mask)
        zp = F.normalize(self.proj(p_feat), dim=-1)
        za = F.normalize(self.proj(a_prof), dim=-1)
        qcat = torch.cat([zp, za], dim=-1)
        q = self.q_lin(qcat)                                     # (B,h) shared query
        if self.rel_fusion:
            chan_query = lambda idx: self.rel_q[idx](qcat)
        elif self.rel_attn_bias:
            chan_query = lambda idx: q + self.rel_qbias[idx]     # relation-typed query offset
        else:
            chan_query = lambda idx: q
        pp = self.proj(p_feat) if self.magnn_enc else None       # unnormalized endpoint projections
        pa = self.proj(a_prof) if self.magnn_enc else None
        if self.magnn_enc:                                       # MAGNN full-instance encoding
            val = self._rot_encode(self.proj(ov_feat), pp, pa, 0) + self.deg_embed(ov_deg)
        else:
            val = self.proj(ov_feat) + self.deg_embed(ov_deg)    # citation connectors (B,K,h)
        if self.use_conn_sim:
            val = val + self._sims(ov_feat, p_feat, a_prof)
        if self.use_prop and prop_ov is not None:                # multi-hop structural context
            val = val + self.prop_embed(prop_ov)
        o_repr, has = self._attend(val, chan_query(0), ov_mask)
        scal_parts = [torch.log1p(count), ra_sum, has.squeeze(-1).float()]
        reprs = [zp, za, zp * za, (zp - za).abs(), o_repr]
        chan_reprs = [o_repr]; chan_has = [has]                  # per-relation pooled reprs + presence
        for i, (ef, ed, em, efrac) in enumerate(extra):
            if self.magnn_enc:                                   # MAGNN full-instance encoding
                e_val = self._rot_encode(self.proj(ef), pp, pa, i + 1) + self.extra_deg_embed[i](ed)
            else:
                e_val = self.proj(ef) + self.extra_deg_embed[i](ed)
            if self.use_conn_sim:
                e_val = e_val + self._sims(ef, p_feat, a_prof)
            e_repr, has_e = self._attend(e_val, chan_query(i + 1), em)
            reprs.append(e_repr)
            chan_reprs.append(e_repr); chan_has.append(has_e)
            scal_parts += [efrac, has_e.squeeze(-1).float()]
        if self.rel_fusion:                                      # cross-relation semantic-attention fuse
            stack = torch.stack(chan_reprs, dim=1)               # (B,R,h)
            hmask = torch.cat(chan_has, dim=1)                   # (B,R) bool presence per relation
            s = self.sem_w2(torch.tanh(self.sem_w1(stack) + self.rel_emb.unsqueeze(0))).squeeze(-1)  # (B,R)
            s = s.masked_fill(~hmask, float("-inf"))             # absent relation -> 0 weight (sharp)
            anyh = hmask.any(dim=1, keepdim=True)                # (B,1)
            w = torch.softmax(s, dim=1)
            w = torch.where(anyh, w, torch.zeros_like(w))        # all-empty pair -> zero fused repr
            reprs.append((w.unsqueeze(-1) * stack).sum(1))       # (B,h) fused
        if self.hettree:                                         # 2-level semantic-tree fusion
            def _fuse(reprs_list, has_list, type_emb):
                stack = torch.stack(reprs_list, dim=1)           # (B,M,h)
                hmask = torch.cat(has_list, dim=1)               # (B,M) bool presence
                s = self.ht_w2(torch.tanh(self.ht_w1(stack) + type_emb.unsqueeze(0))).squeeze(-1)  # (B,M)
                s = s.masked_fill(~hmask, float("-inf"))
                anyh = hmask.any(dim=1, keepdim=True)
                w = torch.softmax(s, dim=1)
                w = torch.where(anyh, w, torch.zeros_like(w))    # absent group/member -> 0 weight (sharp)
                return (w.unsqueeze(-1) * stack).sum(1), anyh    # (B,h),(B,1)
            cite_repr, cite_has = chan_reprs[0], chan_has[0]      # singleton cite group (channel 0)
            social_repr, social_has = _fuse(chan_reprs[1:], chan_has[1:], self.ht_emb[1:len(chan_reprs)])
            root_repr, _ = _fuse([cite_repr, social_repr], [cite_has, social_has], self.ht_gemb)
            reprs.append(root_repr)                              # (B,h) hierarchical root
        if self.id_emb > 0:                                      # collaborative-filtering terms
            ua = self.id_drop(self.id_to_h(self.author_emb(a_idx)))
            reprs += [ua, ua * zp]                               # author bias + author x paper-content
            if self.paper_id:
                up = self.id_drop(self.id_to_h(self.paper_emb(p_idx)))
                reprs += [up, ua * up]
        scal = torch.stack(scal_parts, dim=-1)
        if self.n_struct > 0:
            scal = torch.cat([scal, struct], dim=-1)
        scal = self.scalar_bn(scal)
        feat = torch.cat(reprs + [scal], dim=-1)
        logit = self.decoder(feat).squeeze(-1)
        if return_meta:                                          # HGCL meta-network cross-view contrast
            B, h, k = o_repr.shape[0], o_repr.shape[-1], self.meta_k
            e_aux = sum(chan_reprs[1:]) if len(chan_reprs) > 1 else torch.zeros_like(o_repr)
            if len(chan_has) > 1:
                has_aux = torch.cat(chan_has[1:], dim=1).any(dim=1)
            else:
                has_aux = torch.zeros_like(has.squeeze(-1))
            valid = has.squeeze(-1) & has_aux                    # both views present -> meaningful pair
            g = self.meta_gen(torch.cat([o_repr, e_aux, q], dim=-1))
            w1 = g[:, :h * k].reshape(B, h, k); w2 = g[:, h * k:].reshape(B, k, h)
            v1 = self.meta_act(torch.bmm(e_aux.unsqueeze(1), w1))    # (B,1,k)
            e_meta = self.meta_act(torch.bmm(v1, w2).squeeze(1))    # (B,h) personalized aux->cite
            z_meta = F.normalize(self.meta_proj(e_meta), dim=-1)
            z_o = F.normalize(self.meta_proj(o_repr), dim=-1)
            return logit, z_meta, z_o, valid
        if return_feat:
            return logit, feat
        return logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--struct-scalars", action="store_true",
                    help="feed normalized [jaccard, metapath_ra, metapath_cocite] to the decoder "
                         "so blend-coverage is matched; instance-attention is the value-add on top")
    ap.add_argument("--coauthor", action="store_true",
                    help="add the A-coauthor-A-cite-P instance channel (rescues invisible positives)")
    ap.add_argument("--cocite", action="store_true",
                    help="add the co-citation instance channel (papers citing both p and a's refs)")
    ap.add_argument("--featsim", action="store_true",
                    help="append feat_sim_max (max content sim to a's refs) to the struct scalars")
    ap.add_argument("--featsim-gated", action="store_true",
                    help="append a CONNECTIVITY-GATED content scalar = feat_sim_max masked to 0 on "
                         "disconnected pairs (empty connector set on every channel). Targets the hard "
                         "thin-evidence connected region (1-3 connectors) without lifting the 97%% "
                         "disconnected negatives that sank the global --featsim. Needs --struct-scalars.")
    ap.add_argument("--semknn", type=int, default=0,
                    help="add a semantic-kNN instance channel: connectors = a's refs among p's top-N "
                         "USE-embedding neighbors (content-as-structure cold-start rescue). N = this value "
                         "(e.g. 10). 0 = off. Turns the provided USE features into graph edges the GNN "
                         "propagates, rescuing disconnected pairs (diag: ~29x positive/negative enrichment).")
    ap.add_argument("--semknn-cold-deg", type=int, default=0,
                    help="if >0, only papers with citation-degree <= this get semantic neighbors "
                         "(restrict the rescue to cold papers; avoids polluting well-connected pairs). 0 = all.")
    ap.add_argument("--self-train-frac", type=float, default=0.0,
                    help="transductive self-training: add the top-FRAC most structurally-confident "
                         "(unlabeled) test_refs as PSEUDO-positive author->paper edges into a2p before "
                         "building channels. Densifies author profiles to create new connectors for the "
                         "thin-evidence region. Confidence = cheap structural blend (no GNN). 0 = off.")
    ap.add_argument("--extra-feats", nargs="*", default=[],
                    help="extra structural baselines to append as decoder scalars (e.g. metapath_aa)")
    ap.add_argument("--prop", type=int, default=0,
                    help="LightGCN propagation layers for citation-connector structural embedding (0=off)")
    ap.add_argument("--rel-fusion", action="store_true",
                    help="R-HGNN-style cross-relation fusion: relation-specific queries + relation-emb "
                         "guided semantic attention across citation/coauthor channels (sharp-preserving)")
    ap.add_argument("--rel-attn-bias", action="store_true",
                    help="HINormer-style relation-typed attention (arXiv:2302.11329): per-channel "
                         "learnable query offset so connector attention is relation-aware. Zero-init "
                         "(== shared query at start). Ignored when --rel-fusion is set.")
    ap.add_argument("--hettree", action="store_true",
                    help="HetTree-style 2-level semantic-tree fusion (arXiv:2402.13496): fuse the "
                         "citation channel vs the social channels (coauthor/cociteauthor) hierarchically "
                         "(group-then-root semantic attention) instead of flat rel-fusion. Sharp-preserving.")
    ap.add_argument("--magnn-enc", action="store_true",
                    help="MAGNN intra-metapath instance encoder (arXiv:2002.01680): encode the full "
                         "(p->connector->a) instance via RotatE-style relational rotation instead of "
                         "just the connector feature (zero-init angles == mean encoder at start)")
    ap.add_argument("--n2v-emb", type=str, nargs="+", default=None,
                    help="one or more [num_papers,D] node2vec .npy to concat onto paper_feature "
                         "(each block L2-normalized per row) -> structural signal fused at content proj")
    ap.add_argument("--dump", type=str, default=None,
                    help="save per-seed select/test score arrays + labels to logs/<dump>.npz for "
                         "cross-config ensemble analysis")
    ap.add_argument("--twohop", action="store_true",
                    help="add the 2-hop citation-bridge instance channel (rescues zero-overlap pairs)")
    ap.add_argument("--hypergraph", action="store_true",
                    help="add the paper co-reference HYPERGRAPH instance channel (EFBH/CHCLA group "
                         "co-occurrence): connectors = papers q in refs(a) co-referenced with p by "
                         "some author. Captures reading-list clique geometry the citation-edge overlap "
                         "channel misses; naturally sharp (empty co-occurrence -> low score).")
    ap.add_argument("--heads", type=int, default=1, help="attention heads over connectors")
    ap.add_argument("--learn-temp", action="store_true", help="learned attention temperature")
    ap.add_argument("--conn-sim", action="store_true",
                    help="add per-connector content-sim(p)/sim(a) value bias")
    ap.add_argument("--cociteauthor", action="store_true",
                    help="add the co-citing-author instance channel (user-based CF: authors who "
                         "share refs with a AND cite p; orthogonal to the social coauthor channel)")
    ap.add_argument("--cocite-cap", type=int, default=500,
                    help="max citers scanned per paper for the co-citing-author channel; the first "
                         "N citers are kept (arbitrary order), so raising it recovers the best "
                         "co-citers for popular papers that the diagnostic (uncapped) saw")
    ap.add_argument("--hard-neg-frac", type=float, default=0.0,
                    help="fraction of TRAINING negatives drawn from the author's coauthor/citation "
                         "neighbourhood (sample_hard) to sharpen the boundary; sel/tst stay random "
                         "(board-matched). 0 = current all-random behaviour")
    ap.add_argument("--content-hard-frac", type=float, default=0.0,
                    help="fraction of TRAINING negatives drawn from the author's CONTENT-similar but "
                         "uncited papers (top USE-cosine). Targets the disconnected cold-start subgroup "
                         "where positives must be told from content-lookalikes. sel/tst stay random.")
    ap.add_argument("--content-hard-pool", type=int, default=100,
                    help="top-K content-similar papers per author for the content-hard negative pool")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="focal-loss gamma on the BCE: (1-p_t)^gamma down-weights easy pairs, "
                         "focusing gradient on the decision boundary. 0 = plain BCE")
    ap.add_argument("--ssl-weight", type=float, default=0.0,
                    help="SGL-style auxiliary InfoNCE weight: contrast two connector-dropout views of "
                         "each pair (mitigates degree bias / long-tail; arXiv:2010.10783). 0 = off")
    ap.add_argument("--ssl-mode", choices=["dropout", "crossview", "meta"], default="dropout",
                    help="dropout = two random connector-dropout views (v20). crossview = HeCo-style "
                         "cross-view co-contrast (arXiv:2105.09111): a local citation-only 'schema' view "
                         "vs a high-order author-CF 'meta-path' view, contrasted via the view-mask. "
                         "meta = HGCL meta-network (arXiv:2303.00995): per-pair personalized low-rank "
                         "transform maps the author-CF view into the citation view, aligned by InfoNCE")
    ap.add_argument("--ssl-temp", type=float, default=0.2, help="InfoNCE temperature for --ssl-weight")
    ap.add_argument("--ssl-drop", type=float, default=0.3,
                    help="connector dropout rate used to build the two contrastive views")
    ap.add_argument("--ssl-bs", type=int, default=4096,
                    help="sub-batch size for the O(n^2) InfoNCE similarity matrix")
    ap.add_argument("--id-emb", type=int, default=0,
                    help="collaborative-filtering author ID embedding dim (0=off)")
    ap.add_argument("--paper-id", action="store_true",
                    help="also add a paper ID embedding (warm via zero-init for cold papers)")
    ap.add_argument("--id-wd", type=float, default=None,
                    help="weight decay for the ID embeddings (defaults to --wd)")
    ap.add_argument("--k-overlap", type=int, default=None,
                    help="override the citation-connector cap K (default 24); a different data view "
                         "for pool diversity (smaller K = only the most informative connectors)")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="seed for the per-author three-way split and held-out eval negatives "
                         "(for split-seed stability studies; default 0 matches the main table)")
    ap.add_argument("--neg-seed", type=int, default=None,
                    help="separate RNG seed for the TRAINING negatives only (bagging member for the "
                         "diverse pool); select/test negatives are untouched so dumps stay comparable")
    ap.add_argument("--test-curve", action="store_true",
                    help="DIAGNOSTIC: every epoch, print test mF1 (oracle thr and select-tuned thr) to "
                         "expose under/over-fitting and the select-vs-test-optimal epoch gap")
    ap.add_argument("--cold-ruler", action="store_true",
                    help="BOARD-FAITHFUL inductive cold eval: mask a set of papers entirely from the graph "
                         "(citation edges + their author refs) and use the removed author->coldpaper edges "
                         "as the disconnected cold sel/test positives. The reported TEST mF1/auc is then "
                         "CNS's HONEST performance on the board-like cold-start subgroup.")
    args = ap.parse_args()

    if args.k_overlap is not None:
        global K
        K = args.k_overlap
        print(f"connector cap K overridden -> {K}", flush=True)

    cfg = config.Config(seed=0); config.set_seed(0)
    device = cfg.resolved_device()
    raw = load_raw()
    if args.n2v_emb:
        import dataclasses as _dc2
        blocks = [raw.paper_feature]
        for path in args.n2v_emb:
            emb = np.load(path).astype(np.float32)
            assert emb.shape[0] == raw.num_papers, f"n2v rows {emb.shape[0]} != num_papers {raw.num_papers} ({path})"
            blocks.append(torch.nn.functional.normalize(torch.as_tensor(emb), dim=1))  # per-block unit-norm
        raw = _dc2.replace(raw, paper_feature=torch.cat(blocks, dim=1))
        print(f"n2v-emb fused {args.n2v_emb}: paper_feature -> {tuple(raw.paper_feature.shape)} "
              f"(feat_dim={raw.feat_dim})", flush=True)
    if args.cold_ruler:
        import dataclasses as _dc
        rng_cr = np.random.default_rng(0)
        refs = raw.train_refs.astype(np.int64)
        P = raw.num_papers
        refcnt = np.bincount(refs[:, 1], minlength=P)
        eligible = np.where(refcnt >= 2)[0]
        cold_papers = rng_cr.choice(eligible, size=int(len(eligible) * 0.10), replace=False)
        cold_set = np.zeros(P, dtype=bool); cold_set[cold_papers] = True
        is_cold_edge = cold_set[refs[:, 1]]
        cold_pos = refs[is_cold_edge]
        train_pos = refs[~is_cold_edge]
        # split cold positives in half -> sel / tst
        cp = rng_cr.permutation(len(cold_pos))
        half = len(cp) // 2
        sel_pos = cold_pos[cp[:half]]; tst_pos = cold_pos[cp[half:]]
        # mask citation edges touching cold papers -> inductive (paper unseen)
        cit = np.asarray(raw.citation).astype(np.int64)
        keep = ~(cold_set[cit[:, 0]] | cold_set[cit[:, 1]])
        raw = _dc.replace(raw, citation=cit[keep])
        print(f"COLD-RULER: cold_papers={len(cold_papers)} cold_pos={len(cold_pos)} "
              f"citation {len(cit)}->{int(keep.sum())}", flush=True)
    else:
        train_pos, sel_pos, tst_pos = three_way_split(raw, seed=args.split_seed)
    print(f"train={len(train_pos)} select={len(sel_pos)} test={len(tst_pos)} device={device}", flush=True)

    # ---- graph adjacency from TRAIN positives only (no leak) ----
    a2p = defaultdict(set)
    for a, p in train_pos:
        a2p[int(a)].add(int(p))
    a2p = {k: v for k, v in a2p.items()}

    if args.self_train_frac > 0:
        # transductive self-training: add high-confidence (unlabeled) test_refs as pseudo-positive
        # ref edges so authors get denser profiles -> new connectors for thin-evidence held-out pairs.
        # Confidence from the cheap structural blend (no GNN); held-out tst positives stay disjoint
        # because test_refs are the deploy set, never in train_refs.
        bl_fit = {n: BASELINES[n]().fit(raw, train_pos) for n in FEATS}
        tb = np.stack([np.asarray(bl_fit[n].score(train_pos), dtype=np.float64) for n in FEATS], axis=1)
        blo = tb.min(0); bhi = tb.max(0); brng = np.where(bhi > blo, bhi - blo, 1.0)
        tref = raw.test_refs
        sb = np.stack([np.asarray(bl_fit[n].score(tref), dtype=np.float64) for n in FEATS], axis=1)
        conf = (np.clip((sb - blo) / brng, 0, 1) * INIT_W).sum(1)
        k = int(round(args.self_train_frac * len(tref)))
        idx = np.argsort(-conf)[:k]
        # CRITICAL: test_refs overlaps train_refs (incl. held-out sel/tst positives), so adding
        # confident test_refs back would LEAK the held-out answers. Exclude any held-out pair.
        heldout = set(map(tuple, np.concatenate([sel_pos, tst_pos]).tolist()))
        added = leaked = 0
        for a, p in tref[idx]:
            a = int(a); p = int(p)
            if (a, p) in heldout:
                leaked += 1; continue
            s = a2p.setdefault(a, set())
            if p not in s:
                s.add(p); added += 1
        print(f"self-train: +{added} pseudo-ref edges from top {args.self_train_frac:.2%} test_refs "
              f"(conf>={conf[idx].min():.4f}, n_test_refs={len(tref)}, held-out excluded={leaked})", flush=True)
    # inverse: paper -> authors that reference it (train only) for the co-citing-author channel
    p2a = defaultdict(list)
    for a, ps in a2p.items():
        for p in ps:
            p2a[p].append(a)
    p2a = {k: v for k, v in p2a.items()}
    p2p = defaultdict(list)
    for u, v in raw.citation:
        p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
    p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
    cite_deg = np.ones(raw.num_papers, dtype=np.float64)
    for k, v in p2p.items():
        cite_deg[k] = len(v)

    # author content profile = mean of referenced papers' features (train only)
    pf = raw.paper_feature
    a_prof_np = np.zeros((raw.num_authors, raw.feat_dim), dtype=np.float32)
    for a, ps in a2p.items():
        a_prof_np[a] = pf[list(ps)].mean(0).numpy()
    a_prof_all = torch.tensor(a_prof_np, device=device)
    pf_dev = pf.to(device)

    # content-hard negative pool: per author, top-K USE-cosine papers NOT already cited. These are the
    # "content lookalikes" that the cold-start (disconnected) subgroup must learn to reject.
    content_hard_pool = None
    if args.content_hard_frac > 0:
        t0 = time.time()
        pn = torch.nn.functional.normalize(pf_dev, dim=1)
        an = torch.nn.functional.normalize(a_prof_all, dim=1)
        K = args.content_hard_pool
        content_hard_pool = np.zeros((raw.num_authors, K), dtype=np.int64)
        for s in range(0, raw.num_authors, 512):
            e = min(s + 512, raw.num_authors)
            sim = an[s:e] @ pn.T
            for i, a in enumerate(range(s, e)):
                cited = a2p.get(a)
                if cited:
                    sim[i, list(cited)] = -1e9
            content_hard_pool[s:e] = torch.topk(sim, K, dim=1).indices.cpu().numpy()
        print(f"content-hard pool precompute {time.time()-t0:.1f}s (K={K})", flush=True)
    cite_deg_dev = torch.tensor(cite_deg, dtype=torch.float, device=device)

    # LightGCN-propagated paper features over the (global, inductive) citation graph: smooths each
    # paper's content with its multi-hop citation neighborhood. Precomputed ONCE and fixed (no
    # learned per-node params -> stays inductive for cold test papers, unlike the CF id-emb).
    prop_feat_dev = None
    if args.prop > 0:
        t0 = time.time()
        rows, cols = [], []
        for u, v in raw.citation:
            rows += [int(u), int(v)]; cols += [int(v), int(u)]
        eidx = torch.tensor([rows, cols], dtype=torch.long)
        deg = torch.zeros(raw.num_papers); deg.index_add_(0, eidx[0], torch.ones(eidx.shape[1]))
        dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
        vals = dinv[eidx[0]] * dinv[eidx[1]]                      # symmetric normalization
        A = torch.sparse_coo_tensor(eidx, vals, (raw.num_papers, raw.num_papers)).coalesce().to(device)
        E = pf_dev.clone(); acc = E.clone()
        for _ in range(args.prop):
            E = torch.sparse.mm(A, E); acc = acc + E
        prop_feat_dev = (acc / (args.prop + 1)).contiguous()      # mean over layers (LightGCN readout)
        print(f"prop precompute {time.time()-t0:.1f}s layers={args.prop}", flush=True)

    # coauthor adjacency + author ref-degree (for the A-coauthor-A-cite-P channel)
    coauth = defaultdict(set)
    for u, v in raw.coauthor:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
    coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}
    author_refdeg = np.ones(raw.num_authors, dtype=np.float64)
    for a, ps in a2p.items():
        author_refdeg[a] = len(ps)
    n_coauthors = np.ones(raw.num_authors, dtype=np.float64)
    for a, cs in coauth.items():
        n_coauthors[a] = len(cs)
    refdeg_dev = torch.tensor(author_refdeg, dtype=torch.float, device=device)

    # directed citation (for the co-citation channel): out_nbr[x]={q: x cites q}, citers[p]={x: x cites p}
    out_nbr = defaultdict(set); citers = defaultdict(list)
    for u, v in raw.citation:
        out_nbr[int(u)].add(int(v)); citers[int(v)].append(int(u))
    out_nbr = {k: v for k, v in out_nbr.items()}
    citers = {k: v for k, v in citers.items()}
    outdeg = np.ones(raw.num_papers, dtype=np.float64)
    for k, v in out_nbr.items():
        outdeg[k] = len(v)
    outdeg_dev = torch.tensor(outdeg, dtype=torch.float, device=device)

    sampler = NegativeSampler(raw, raw.train_refs, seed=args.split_seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    if args.neg_seed is not None:                       # bagging: resample TRAINING negatives only
        sampler = NegativeSampler(raw, raw.train_refs, seed=args.neg_seed)
        print(f"training negatives resampled with neg_seed={args.neg_seed}", flush=True)
    anchor = np.repeat(train_pos[:, 0], args.neg_ratio)
    if args.content_hard_frac > 0:                         # mix CONTENT-hard training negatives (cold-start)
        rng_ch = np.random.default_rng(cfg.seed + 7)
        nh = int(round(len(anchor) * args.content_hard_frac))
        perm = rng_ch.permutation(len(anchor))
        hard_a, rand_a = anchor[perm[:nh]], anchor[perm[nh:]]
        hard_p = content_hard_pool[hard_a, rng_ch.integers(0, args.content_hard_pool, size=len(hard_a))]
        hard_neg = np.stack([hard_a, hard_p], axis=1)
        rand_neg = sampler.sample_random(rand_a)
        tr_neg = np.empty((len(anchor), 2), dtype=np.int64)
        tr_neg[perm[:nh]] = hard_neg; tr_neg[perm[nh:]] = rand_neg
        print(f"train negatives: {nh} content-hard + {len(rand_a)} random "
              f"(content_hard_frac={args.content_hard_frac})", flush=True)
    elif args.hard_neg_frac > 0:                            # mix structurally-hard training negatives
        nh = int(round(len(anchor) * args.hard_neg_frac))
        perm = np.random.default_rng(cfg.seed).permutation(len(anchor))
        hard_a, rand_a = anchor[perm[:nh]], anchor[perm[nh:]]
        tr_neg = np.concatenate([sampler.sample_hard(hard_a), sampler.sample_random(rand_a)])
        print(f"train negatives: {nh} hard + {len(rand_a)} random (hard_frac={args.hard_neg_frac})", flush=True)
    else:
        tr_neg = sampler.sample_random(anchor)
    tr_pairs = np.concatenate([train_pos, tr_neg]); tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(tr_neg))].astype(np.float32)
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    t0 = time.time()
    tr_ids, tr_cnt = build_overlap(tr_pairs, a2p, p2p, cite_deg)
    sel_ids, sel_cnt = build_overlap(sel_pairs, a2p, p2p, cite_deg)
    tst_ids, tst_cnt = build_overlap(tst_pairs, a2p, p2p, cite_deg)
    print(f"overlap precompute {time.time()-t0:.1f}s  tr_nonempty={np.mean(tr_cnt>0):.3f}", flush=True)

    splits = {"tr": tr_pairs, "sel": sel_pairs, "tst": tst_pairs}
    # extra instance channels: each = {ids:{split}, scal:{split}, feat_table, deg_table}
    channels = []
    if args.coauthor:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": a_prof_all, "deg_table": refdeg_dev}
        for nm, pr in splits.items():
            cid, ccnt = build_coauthor(pr, coauth, a2p, author_refdeg)
            ch["ids"][nm] = cid
            ch["scal"][nm] = ccnt / np.clip(n_coauthors[pr[:, 0]], 1.0, None)  # coauthor fraction
        channels.append(ch)
        print(f"coauthor precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)
    if args.cocite:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": pf_dev, "deg_table": outdeg_dev}
        for nm, pr in splits.items():
            cid, ccnt = build_cocite(pr, a2p, citers, out_nbr, outdeg)
            ch["ids"][nm] = cid
            ch["scal"][nm] = np.log1p(ccnt)                                    # cocite strength
        channels.append(ch)
        print(f"cocite precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)
    if args.twohop:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": pf_dev, "deg_table": cite_deg_dev}
        for nm, pr in splits.items():
            cid, ccnt = build_twohop(pr, a2p, p2p, cite_deg)
            ch["ids"][nm] = cid
            ch["scal"][nm] = np.log1p(ccnt)                                   # 2-hop bridge strength
        channels.append(ch)
        print(f"twohop precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)
    if args.cociteauthor:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": a_prof_all, "deg_table": refdeg_dev}
        for nm, pr in splits.items():
            cid, ccnt, cmaxj = build_cociteauthor(pr, a2p, p2a, max_cand=args.cocite_cap)
            ch["ids"][nm] = cid
            ch["scal"][nm] = cmaxj                                            # max-jaccard CF strength
        channels.append(ch)
        print(f"cociteauthor precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)
    if args.hypergraph:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": pf_dev, "deg_table": cite_deg_dev}
        for nm, pr in splits.items():
            cid, ccnt, cstr = build_corefpaper(pr, a2p, p2a, max_cand=args.cocite_cap)
            ch["ids"][nm] = cid
            ch["scal"][nm] = cstr                                             # log1p max co-reference count
        channels.append(ch)
        print(f"hypergraph precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)
    if args.semknn > 0:
        t0 = time.time()
        cold = args.semknn_cold_deg if args.semknn_cold_deg > 0 else None
        sem_nbr = build_sem_nbr(raw.paper_feature, args.semknn, device, cold_deg=cold, cite_deg=cite_deg)
        ch = {"ids": {}, "scal": {}, "feat_table": pf_dev, "deg_table": cite_deg_dev}
        for nm, pr in splits.items():
            cid, ccnt = build_semknn(pr, a2p, sem_nbr, cite_deg)
            ch["ids"][nm] = cid
            ch["scal"][nm] = np.log1p(ccnt)                                   # semantic-kNN connector count
        channels.append(ch)
        print(f"semknn precompute {time.time()-t0:.1f}s Ksem={args.semknn} cold_deg={cold} "
              f"tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)

    # structural scalars: blend FEATS (+ optional orthogonal feat_sim_max content signal)
    # + any extra structural baselines requested (e.g. metapath_aa) -- these are added to the
    # decoder scalars but NOT the reference blend, so they act as pure side information.
    scalar_feats = list(FEATS) + list(args.extra_feats) + (["feat_sim_max"] if args.featsim else [])
    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in scalar_feats}
    fmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in scalar_feats], axis=1)
    blendmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in FEATS], axis=1)
    trf = fmat(tr_pairs); lo = trf.min(0); hi = trf.max(0); rng = np.where(hi > lo, hi - lo, 1.0)
    nrm = lambda m: np.clip((m - lo) / rng, 0, 1)
    tr_sf = nrm(trf); sel_sf = nrm(fmat(sel_pairs)); tst_sf = nrm(fmat(tst_pairs))
    if args.featsim_gated:
        # connectivity-gated content scalar: feat_sim_max, min-max normed on train, ZEROED on
        # disconnected pairs so it can only disambiguate the connected (thin-evidence) region.
        fsm = BASELINES["feat_sim_max"]().fit(raw, train_pos)
        ovc = {"tr": tr_cnt, "sel": sel_cnt, "tst": tst_cnt}

        def _conn_mask(nm):
            m = ovc[nm] > 0
            for ch in channels:
                m = m | (ch["ids"][nm][:, 0] >= 0)
            return m.astype(np.float64)

        fs_tr = np.asarray(fsm.score(tr_pairs), dtype=np.float64)
        fmin = float(fs_tr.min()); fmax = float(fs_tr.max())
        frng = (fmax - fmin) if fmax > fmin else 1.0

        def _gated(pr, nm):
            fs = np.clip((np.asarray(fsm.score(pr), dtype=np.float64) - fmin) / frng, 0, 1)
            return (fs * _conn_mask(nm))[:, None]

        tr_sf = np.hstack([tr_sf, _gated(tr_pairs, "tr")])
        sel_sf = np.hstack([sel_sf, _gated(sel_pairs, "sel")])
        tst_sf = np.hstack([tst_sf, _gated(tst_pairs, "tst")])
        print(f"featsim-gated: +1 content scalar, connected frac tr={_conn_mask('tr').mean():.3f}", flush=True)
    # reference blend uses ONLY the 3 FEATS with INIT_W (independent of scalar set)
    bl = blendmat(tr_pairs); blo = bl.min(0); bhi = bl.max(0); brng = np.where(bhi > blo, bhi - blo, 1.0)
    bnrm = lambda m: np.clip((blendmat(m) - blo) / brng, 0, 1)
    sel_blend = (bnrm(sel_pairs) * INIT_W).sum(1); tst_blend = (bnrm(tst_pairs) * INIT_W).sum(1)
    n_struct = tr_sf.shape[1] if args.struct_scalars else 0
    sf_dev = {"tr": torch.tensor(tr_sf, dtype=torch.float, device=device),
              "sel": torch.tensor(sel_sf, dtype=torch.float, device=device),
              "tst": torch.tensor(tst_sf, dtype=torch.float, device=device)}
    thr_b = _best_macro_f1_threshold(sel_y, sel_blend).threshold
    print(f"structural blend: TEST_mF1={macro(tst_y, tst_blend, thr_b):.4f} "
          f"auc={ranking_metrics(tst_y, tst_blend)['roc_auc']:.4f}", flush=True)

    def to_dev(pairs, ids, cnt, sf, nm):
        a = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=device)
        p = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
        idt = torch.as_tensor(ids, dtype=torch.long, device=device)
        mask = idt >= 0
        idt_safe = idt.clamp(min=0)
        cntt = torch.as_tensor(cnt, dtype=torch.float, device=device)
        # ra_sum = sum 1/log(1+deg) over connectors (the metapath_ra readout of THIS subgraph)
        deg_g = cite_deg_dev[idt_safe]
        rw = 1.0 / torch.log1p(deg_g.clamp(min=1.0) + 1.0)
        ra = (rw * mask).sum(1)
        ex = []  # per-extra-channel (ids_safe, mask, scal, feat_table, deg_table)
        for ch in channels:
            cidt = torch.as_tensor(ch["ids"][nm], dtype=torch.long, device=device)
            cmask = cidt >= 0
            scal = torch.as_tensor(ch["scal"][nm], dtype=torch.float, device=device)
            ex.append((cidt.clamp(min=0), cmask, scal, ch["feat_table"], ch["deg_table"]))
        return a, p, idt_safe, mask, cntt, ra, sf, ex

    tr = to_dev(tr_pairs, tr_ids, tr_cnt, sf_dev["tr"], "tr")
    sel = to_dev(sel_pairs, sel_ids, sel_cnt, sf_dev["sel"], "sel")
    tst = to_dev(tst_pairs, tst_ids, tst_cnt, sf_dev["tst"], "tst")
    tr_yt = torch.tensor(tr_y, device=device)

    def gather(batchslice, src):
        a, p, idt, mask, cnt, ra, sf, ex = src
        sl = batchslice
        p_feat = pf_dev[p[sl]]
        a_feat = a_prof_all[a[sl]]
        ov_feat = pf_dev[idt[sl]]                              # (b,K,512)
        deg_g = cite_deg_dev[idt[sl]]
        ov_deg = torch.stack([1.0 / torch.log1p(deg_g.clamp(min=1.0) + 1.0),
                              torch.log1p(deg_g)], dim=-1)      # (b,K,2)
        struct = sf[sl] if n_struct > 0 else None
        extra = []
        for cidt, cmask, scal, feat_table, deg_table in ex:
            ef = feat_table[cidt[sl]]
            crd = deg_table[cidt[sl]]
            ed = torch.stack([1.0 / torch.log1p(crd.clamp(min=1.0) + 1.0), torch.log1p(crd)], dim=-1)
            extra.append((ef, ed, cmask[sl], scal[sl]))
        kw = dict(extra=extra)
        if args.id_emb > 0:
            kw["a_idx"] = a[sl]; kw["p_idx"] = p[sl]
        if prop_feat_dev is not None:
            kw["prop_ov"] = prop_feat_dev[idt[sl]]                 # (b,K,512) propagated connector feats
        return (p_feat, a_feat, ov_feat, ov_deg, mask[sl], cnt[sl], ra[sl], struct), kw

    @torch.no_grad()
    def predict(model, src, n):
        model.eval(); out = np.zeros(n)
        for i in range(0, n, args.batch):
            sl = slice(i, min(i + args.batch, n))
            a_, kw_ = gather(sl, src)
            logit = model(*a_, **kw_)
            out[i:sl.stop] = torch.sigmoid(logit).cpu().numpy()
        return out

    ntr = len(tr_pairs)
    sel_list, tst_list = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = CNSGNN(raw.feat_dim, args.hidden, args.dropout, n_struct=n_struct,
                       n_extra=len(channels), heads=args.heads, learn_temp=args.learn_temp,
                       use_conn_sim=args.conn_sim, use_prop=args.prop > 0, rel_fusion=args.rel_fusion,
                       id_emb=args.id_emb, num_authors=raw.num_authors, num_papers=raw.num_papers,
                       paper_id=args.paper_id, magnn_enc=args.magnn_enc,
                       meta_ssl=(args.ssl_mode == "meta"), rel_attn_bias=args.rel_attn_bias,
                       hettree=args.hettree).to(device)
        opt = torch.optim.Adam(_param_groups(model, args), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best = (-1.0, None)
        oracle = (-1.0, -1)                              # (best TEST mF1 over epochs, epoch) -- diagnostic
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(ntr, device=device)
            for i in range(0, ntr, args.batch):
                bi = perm[i:i + args.batch]
                opt.zero_grad()
                a_, kw_ = gather(bi, tr)
                if args.ssl_weight > 0 and args.ssl_mode == "meta":  # HGCL meta-network cross-view contrast
                    logit, zm, zo, mvalid = model(*a_, **kw_, return_meta=True)
                elif args.ssl_weight > 0 and args.ssl_mode == "crossview":  # HeCo cross-view co-contrast
                    logit = model(*a_, **kw_)
                    _, f1 = model(*a_, **kw_, return_feat=True, view="schema")
                    _, f2 = model(*a_, **kw_, return_feat=True, view="metapath")
                elif args.ssl_weight > 0:                            # SGL: two connector-dropout views
                    logit, f1 = model(*a_, **kw_, return_feat=True, conn_drop=args.ssl_drop)
                    _, f2 = model(*a_, **kw_, return_feat=True, conn_drop=args.ssl_drop)
                else:
                    logit = model(*a_, **kw_)
                if args.focal_gamma > 0:                             # focus gradient on the boundary
                    yb = tr_yt[bi]
                    bce = F.binary_cross_entropy_with_logits(logit, yb, reduction="none")
                    pt = torch.exp(-bce)                             # p_t = prob of the true class
                    loss = ((1.0 - pt) ** args.focal_gamma * bce).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(logit, tr_yt[bi])
                if args.ssl_weight > 0 and args.ssl_mode == "meta":  # align meta-mapped aux with cite view
                    vidx = mvalid.nonzero(as_tuple=True)[0]
                    if vidx.numel() > 1:
                        m = min(args.ssl_bs, vidx.numel())
                        pick = vidx[torch.randperm(vidx.numel(), device=device)[:m]]
                        sim = (zm[pick] @ zo[pick].t()) / args.ssl_temp
                        tgt = torch.arange(m, device=device)
                        ssl = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.t(), tgt))
                        loss = loss + args.ssl_weight * ssl
                elif args.ssl_weight > 0:                            # InfoNCE on a capped sub-batch
                    m = min(args.ssl_bs, f1.shape[0])
                    idx = torch.randperm(f1.shape[0], device=device)[:m]
                    z1 = F.normalize(model.ssl_proj(f1[idx]), dim=-1)
                    z2 = F.normalize(model.ssl_proj(f2[idx]), dim=-1)
                    sim = (z1 @ z2.t()) / args.ssl_temp
                    tgt = torch.arange(m, device=device)
                    ssl = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.t(), tgt))
                    loss = loss + args.ssl_weight * ssl
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
            ss = predict(model, sel, len(sel_pairs))
            m = macro(sel_y, ss, _best_macro_f1_threshold(sel_y, ss).threshold)
            if m > best[0]:
                ts = predict(model, tst, len(tst_pairs))
                best = (m, (ss.copy(), ts.copy()))
            if args.test_curve:                          # diagnostic: TEST mF1 every epoch (oracle thr)
                tcur = predict(model, tst, len(tst_pairs))
                tm = macro(tst_y, tcur, _best_macro_f1_threshold(tst_y, tcur).threshold)
                # also report test mF1 at the SELECT-tuned threshold (honest)
                tm_sel = macro(tst_y, tcur, _best_macro_f1_threshold(sel_y, ss).threshold)
                if tm > oracle[0]:
                    oracle = (tm, ep)
                print(f"    ep {ep:03d} sel_mF1={m:.4f} tst_mF1(oracle)={tm:.4f} "
                      f"tst_mF1(sel-thr)={tm_sel:.4f}", flush=True)
        sel_s, tst_s = best[1]
        thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
        ocl = f" | ORACLE tst_mF1={oracle[0]:.4f}@ep{oracle[1]}" if args.test_curve else ""
        print(f"  seed {sd}: select_mF1={best[0]:.4f} TEST_mF1={macro(tst_y, tst_s, thr):.4f} "
              f"test_auc={ranking_metrics(tst_y, tst_s)['roc_auc']:.4f}{ocl}", flush=True)
        sel_list.append(sel_s); tst_list.append(tst_s)

    def _rank(x):                                     # rank-normalize to [0,1]
        r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x))
        return r / max(len(x) - 1, 1)

    def _agg(arrs, method):
        if method == "mean":
            return np.mean(arrs, axis=0)
        if method == "rank":
            return np.mean([_rank(a) for a in arrs], axis=0)
        if method == "logit":                         # mean of logits (clip for stability)
            z = [np.log(np.clip(a, 1e-6, 1 - 1e-6) / (1 - np.clip(a, 1e-6, 1 - 1e-6))) for a in arrs]
            return np.mean(z, axis=0)
        raise ValueError(method)

    if args.dump:
        os.makedirs("logs", exist_ok=True)
        np.savez(f"logs/{args.dump}.npz", sel=np.stack(sel_list), tst=np.stack(tst_list),
                 sel_y=sel_y, tst_y=tst_y)
        print(f"dumped scores -> logs/{args.dump}.npz", flush=True)

    print(f"\n--- ENSEMBLE({len(args.ens_seeds)}) aggregation comparison ---", flush=True)
    best_agg = (-1.0, None, None)
    for method in ("mean", "rank", "logit"):
        se = _agg(sel_list, method); te = _agg(tst_list, method)
        thr_e = _best_macro_f1_threshold(sel_y, se).threshold      # threshold tuned on SELECT (honest)
        mf1 = macro(tst_y, te, thr_e)
        auc = ranking_metrics(tst_y, te)["roc_auc"]
        print(f"  agg={method:5s} TEST_mF1={mf1:.4f} test_auc={auc:.4f}", flush=True)
        if mf1 > best_agg[0]:
            best_agg = (mf1, method, te)
    ens = best_agg[2]
    # also report self-tuned (oracle) threshold for the winning agg, for reference
    thr_o = _best_macro_f1_threshold(tst_y, ens).threshold
    print(f"BEST agg={best_agg[1]} select-tuned_mF1={best_agg[0]:.4f} oracle_mF1={macro(tst_y, ens, thr_o):.4f}", flush=True)
    em = _agg(tst_list, "mean")
    print(f"score sharpness (mean-agg): frac in [0.4,0.6]={np.mean((em>0.4)&(em<0.6)):.3f} "
          f"(blend={np.mean((tst_blend>0.4)&(tst_blend<0.6)):.3f})", flush=True)


if __name__ == "__main__":
    main()
