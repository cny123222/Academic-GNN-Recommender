"""CNS-GNN: meta-path-instance link predictor.

For each (author, paper) pair the model attends over the connecting papers
``refs(a) ∩ cite_nbr(p)`` (and optional coauthor / cocite / two-hop channels),
content-conditioning the aggregation. Empty connector sets yield sharp low scores.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 24    # cap on connecting (common-neighbour) papers per pair (p99 = 20)
KC = 16   # cap on coauthor connectors (a's coauthors who reference p) per pair


def build_overlap(pairs, a2p, p2p, cite_deg, drop_self=False):
    """For each (a,p) return padded ids of connecting papers q in refs(a) ∩ nbr(p),
    kept by SMALLEST citation degree (most informative, RA-style), + a mask."""
    ids = np.full((len(pairs), K), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a)
        p = int(p)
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
        a = int(a)
        p = int(p)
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


def build_twohop(pairs, a2p, p2p, cite_deg):
    """A-ref-P-cite-P-cite-P bridges: connector m is a citation-neighbor of p that is ALSO a
    citation-neighbor of some ref of a, but is NOT itself a ref of a (orthogonal to 1-hop)."""
    ids = np.full((len(pairs), KC), -1, dtype=np.int64)
    cnt = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        a = int(a)
        p = int(p)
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
                continue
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
        a = int(a)
        p = int(p)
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
                 heads=1, learn_temp=False, use_conn_sim=False, use_prop=False,
                 id_emb=0, num_authors=0, num_papers=0, paper_id=False):
        super().__init__()
        if n_extra is None:
            n_extra = 1 if use_coauthor else 0
        self.n_extra = n_extra
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.heads = heads
        self.proj = nn.Linear(feat_dim, hidden)
        self.deg_embed = nn.Linear(2, hidden)
        self.extra_deg_embed = nn.ModuleList([nn.Linear(2, hidden) for _ in range(n_extra)])
        self.use_prop = use_prop
        if use_prop:
            self.prop_embed = nn.Linear(feat_dim, hidden)
        self.q_lin = nn.Linear(2 * hidden, hidden)
        self.use_conn_sim = use_conn_sim
        if use_conn_sim:
            self.sim_embed = nn.Linear(2, hidden)
        self.learn_temp = learn_temp
        if learn_temp:
            self.temp_raw = nn.Parameter(torch.tensor(0.5413))
        self.drop = nn.Dropout(dropout)
        self.n_struct = n_struct
        self.id_emb = id_emb
        self.paper_id = paper_id
        n_id_repr = 0
        if id_emb > 0:
            self.author_emb = nn.Embedding(num_authors, id_emb)
            nn.init.zeros_(self.author_emb.weight)
            self.id_to_h = nn.Linear(id_emb, hidden)
            self.id_drop = nn.Dropout(dropout)
            n_id_repr += 2
            if paper_id:
                self.paper_emb = nn.Embedding(num_papers, id_emb)
                nn.init.zeros_(self.paper_emb.weight)
                n_id_repr += 2
        n_scal = 3 + n_struct + 2 * n_extra
        self.scalar_bn = nn.BatchNorm1d(n_scal)
        n_repr = 5 + n_extra + n_id_repr
        self.decoder = nn.Sequential(
            nn.Linear(n_repr * hidden + n_scal, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def _attend(self, val, q, mask):
        B, K_, h = val.shape
        H = self.heads
        d = h // H
        vh = val.view(B, K_, H, d)
        qh = q.view(B, H, d).unsqueeze(1)
        att = (vh * qh).sum(-1) / (d ** 0.5)
        if self.learn_temp:
            att = att * F.softplus(self.temp_raw)
        att = att.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        has = mask.any(dim=1, keepdim=True)
        w = torch.softmax(att, dim=1)
        w = torch.where(has.unsqueeze(-1), w, torch.zeros_like(w))
        out = (w.unsqueeze(-1) * vh).sum(1).reshape(B, h)
        return self.drop(out), has

    def _sims(self, feat, p_feat, a_prof):
        fn = F.normalize(feat, dim=-1)
        s_p = (fn * F.normalize(p_feat, dim=-1).unsqueeze(1)).sum(-1)
        s_a = (fn * F.normalize(a_prof, dim=-1).unsqueeze(1)).sum(-1)
        return self.sim_embed(torch.stack([s_p, s_a], dim=-1))

    def forward(self, p_feat, a_prof, ov_feat, ov_deg, ov_mask, count, ra_sum, struct=None,
                co_feat=None, co_deg=None, co_mask=None, co_frac=None, extra=None,
                a_idx=None, p_idx=None, prop_ov=None):
        if extra is None:
            extra = []
            if co_feat is not None:
                extra = [(co_feat, co_deg, co_mask, co_frac)]
        zp = F.normalize(self.proj(p_feat), dim=-1)
        za = F.normalize(self.proj(a_prof), dim=-1)
        q = self.q_lin(torch.cat([zp, za], dim=-1))
        val = self.proj(ov_feat) + self.deg_embed(ov_deg)
        if self.use_conn_sim:
            val = val + self._sims(ov_feat, p_feat, a_prof)
        if self.use_prop and prop_ov is not None:
            val = val + self.prop_embed(prop_ov)
        o_repr, has = self._attend(val, q, ov_mask)
        scal_parts = [torch.log1p(count), ra_sum, has.squeeze(-1).float()]
        reprs = [zp, za, zp * za, (zp - za).abs(), o_repr]
        for i, (ef, ed, em, efrac) in enumerate(extra):
            e_val = self.proj(ef) + self.extra_deg_embed[i](ed)
            if self.use_conn_sim:
                e_val = e_val + self._sims(ef, p_feat, a_prof)
            e_repr, has_e = self._attend(e_val, q, em)
            reprs.append(e_repr)
            scal_parts += [efrac, has_e.squeeze(-1).float()]
        if self.id_emb > 0:
            ua = self.id_drop(self.id_to_h(self.author_emb(a_idx)))
            reprs += [ua, ua * zp]
            if self.paper_id:
                up = self.id_drop(self.id_to_h(self.paper_emb(p_idx)))
                reprs += [up, ua * up]
        scal = torch.stack(scal_parts, dim=-1)
        if self.n_struct > 0:
            scal = torch.cat([scal, struct], dim=-1)
        scal = self.scalar_bn(scal)
        feat = torch.cat(reprs + [scal], dim=-1)
        return self.decoder(feat).squeeze(-1)
