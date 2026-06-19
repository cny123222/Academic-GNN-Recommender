"""TA-provided base model (project-example-2026-pygver.ipynb), evaluated on OUR
held-out split so it is directly comparable to the main table (M0-M4).

Faithful reproduction of the starter notebook:
  * 2-layer heterogeneous mean-aggregation GNN (HeteroMeanConv): per relation,
    mean-aggregate source features at the destination, apply a relation-specific
    linear, then average over relations + a self term.
  * author init = learnable Embedding(num_authors, 512); paper init = Linear(feat->512).
  * conv1: 512 -> hidden 64 (ReLU); conv2: 64 -> out 10.
  * decoder = dot product of author/paper embeddings; loss = (1 - pos + neg)_+ margin.
  * Adam lr 0.01, wd 1e-5, 60 epochs, one 32768 positive batch + equal negatives/epoch.
  * SCORING at eval time uses cosine similarity (as in the notebook), not the dot.

Differences from the notebook (for fair comparison only): the message-passing graph
and positives use the held-out TRAIN split (three_way_split seed 0); scoring/labels
use the identical select/test pairs as the main experiment (NegativeSampler seed 0).

Usage:
  python tools/eval_ta_baseline.py                 # single seed
  python tools/eval_ta_baseline.py --ens-seeds 0 1 2 --dump ta_baseline
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402
from tools.run_experiments import report_full, fmt_metrics  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class HeteroMeanConv(nn.Module):
    def __init__(self, metadata, in_dims, out_dim):
        super().__init__()
        node_types, edge_types = metadata
        self.node_types = list(node_types)
        self.edge_types = list(edge_types)
        self.rel_lins = nn.ModuleDict({
            self._key(et): nn.Linear(in_dims[et[0]], out_dim, bias=False)
            for et in self.edge_types
        })
        self.self_lins = nn.ModuleDict({
            nt: nn.Linear(in_dims[nt], out_dim) for nt in self.node_types
        })

    @staticmethod
    def _key(edge_type):
        return "__".join(edge_type)

    def forward(self, x_dict, edge_index_dict, num_nodes_dict):
        out = {nt: self.self_lins[nt](x_dict[nt]) for nt in self.node_types}
        rel_count = {nt: 1 for nt in self.node_types}
        for et, edge_index in edge_index_dict.items():
            src_type, _, dst_type = et
            src, dst = edge_index
            src_x = x_dict[src_type]
            agg = src_x.new_zeros((num_nodes_dict[dst_type], src_x.size(-1)))
            deg = src_x.new_zeros((num_nodes_dict[dst_type], 1))
            agg.index_add_(0, dst, src_x[src])
            deg.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=src_x.dtype, device=src_x.device))
            agg = agg / deg.clamp(min=1.0)
            out[dst_type] = out[dst_type] + self.rel_lins[self._key(et)](agg)
            rel_count[dst_type] += 1
        return {nt: out[nt] / rel_count[nt] for nt in self.node_types}


class HeteroRecommender(nn.Module):
    def __init__(self, metadata, num_authors, num_papers, paper_in_dim,
                 hidden_dim=64, out_dim=10, author_in_dim=512):
        super().__init__()
        self.num_nodes_dict = {"author": num_authors, "paper": num_papers}
        self.author_emb = nn.Embedding(num_authors, author_in_dim)
        self.paper_lin = nn.Linear(paper_in_dim, author_in_dim)
        self.conv1 = HeteroMeanConv(metadata, {"author": author_in_dim, "paper": author_in_dim}, hidden_dim)
        self.conv2 = HeteroMeanConv(metadata, {"author": hidden_dim, "paper": hidden_dim}, out_dim)
        nn.init.xavier_uniform_(self.author_emb.weight)

    def encode(self, x_paper, edge_index_dict):
        x = {"author": self.author_emb.weight, "paper": self.paper_lin(x_paper)}
        x = self.conv1(x, edge_index_dict, self.num_nodes_dict)
        x = {k: F.relu(v) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict, self.num_nodes_dict)
        return x

    @staticmethod
    def decode_dot(z, edge):
        src, dst = edge
        return (z["author"][src] * z["paper"][dst]).sum(-1)


def build_edges(raw, train_pos, device):
    rp = torch.as_tensor(train_pos, dtype=torch.long, device=device)
    cite = torch.as_tensor(np.asarray(raw.citation), dtype=torch.long, device=device)
    co = torch.as_tensor(np.asarray(raw.coauthor), dtype=torch.long, device=device)
    eid = {
        ("author", "ref", "paper"): rp.t().contiguous(),
        ("paper", "beref", "author"): rp[:, [1, 0]].t().contiguous(),
        ("paper", "cite", "paper"): torch.cat([cite, cite[:, [1, 0]]], 0).t().contiguous(),
        ("author", "coauthor", "author"): torch.cat([co, co[:, [1, 0]]], 0).t().contiguous(),
    }
    metadata = (["author", "paper"], list(eid.keys()))
    return eid, metadata


def cos_score(z, pairs):
    a = z["author"][torch.as_tensor(pairs[:, 0], device=z["author"].device)]
    p = z["paper"][torch.as_tensor(pairs[:, 1], device=z["paper"].device)]
    a = F.normalize(a, dim=1); p = F.normalize(p, dim=1)
    return (a * p).sum(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--out-dim", type=int, default=10)
    ap.add_argument("--author-dim", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--dump", type=str, default=None,
                    help="save sel/tst cosine scores + labels to logs/<dump>.npz")
    args = ap.parse_args()

    raw = load_raw()
    paper_x = raw.paper_feature.to(DEV).float()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=args.split_seed)
    sampler = NegativeSampler(raw, raw.train_refs, seed=args.split_seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
    eid, metadata = build_edges(raw, train_pos, DEV)
    pos_edge = torch.as_tensor(train_pos, dtype=torch.long, device=DEV).t().contiguous()
    print(f"train={len(train_pos)} select={len(sel_pairs)} test={len(tst_pairs)} | device={DEV}", flush=True)

    sel_scores, tst_scores = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = HeteroRecommender(metadata, raw.num_authors, raw.num_papers,
                                  paper_in_dim=paper_x.size(-1), hidden_dim=args.hidden,
                                  out_dim=args.out_dim, author_in_dim=args.author_dim).to(DEV)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        t0 = time.time()
        bs = min(args.batch, pos_edge.size(1))
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            perm = torch.randperm(pos_edge.size(1), device=DEV)[:bs]
            pos_b = pos_edge[:, perm]
            neg_p = sampler.sample_random(pos_b[0].cpu().numpy())
            neg_b = torch.as_tensor(np.stack([pos_b[0].cpu().numpy(), neg_p[:, 1]]), dtype=torch.long, device=DEV)
            z = model.encode(paper_x, eid)
            ps = model.decode_dot(z, pos_b); ns = model.decode_dot(z, neg_b)
            loss = (1.0 - ps + ns).clamp(min=0).mean()
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            z = model.encode(paper_x, eid)
            ss = cos_score(z, sel_pairs); ts = cos_score(z, tst_pairs)
        m = report_full(sel_y, tst_y, ss, ts)
        print(f"  seed {sd}: " + fmt_metrics(m) + f"  ({time.time()-t0:.1f}s)", flush=True)
        sel_scores.append(ss); tst_scores.append(ts)

    sel_ens = np.mean(sel_scores, axis=0); tst_ens = np.mean(tst_scores, axis=0)
    m = report_full(sel_y, tst_y, sel_ens, tst_ens)
    print(f"\nTA baseline ENSEMBLE({len(args.ens_seeds)}): " + fmt_metrics(m), flush=True)

    if args.dump:
        os.makedirs("logs", exist_ok=True)
        np.savez(f"logs/{args.dump}.npz",
                 sel=np.stack(sel_scores), tst=np.stack(tst_scores),
                 sel_y=sel_y, tst_y=tst_y)
        print(f"dumped -> logs/{args.dump}.npz", flush=True)


if __name__ == "__main__":
    main()
