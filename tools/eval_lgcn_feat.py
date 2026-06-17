"""Feature-initialized LightGCN: cold-start-capable CF member for fusion.

Pure LightGCN uses random ID embeddings, so cold/test papers get untrained embeddings
(why ours capped at AUC 0.9629). Here the initial node embeddings come from the USE
content features (papers <- projected 512-d feature; authors <- mean of their cited
papers' features), plus a small learnable ID residual. LightGCN propagation + BPR.

Same split + sampler sequence as eval_cnsgnn.py -> dump compatible with the faithful ruler.
"""
from __future__ import annotations
import argparse, os, sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config                                              # noqa: E402
from src.data import load_raw                                       # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.splits import NegativeSampler                             # noqa: E402
from src.models.lightgcn import build_norm_adj                     # noqa: E402
from tools.eval_fusion_holdout import three_way_split              # noqa: E402


class FeatLightGCN(nn.Module):
    def __init__(self, num_a, num_p, feat_a, feat_p, dim, layers, id_scale=0.1):
        super().__init__()
        self.num_a, self.num_p, self.layers = num_a, num_p, layers
        self.register_buffer("feat_a", feat_a)
        self.register_buffer("feat_p", feat_p)
        self.proj = nn.Linear(feat_p.size(1), dim, bias=False)
        self.id = nn.Embedding(num_a + num_p, dim)
        nn.init.normal_(self.id.weight, std=id_scale)

    def base(self):
        fa = self.proj(self.feat_a); fp = self.proj(self.feat_p)
        feat = torch.cat([fa, fp], 0)
        return feat + self.id.weight

    def propagate(self, adj):
        x = self.base(); out = x
        for _ in range(self.layers):
            x = torch.sparse.mm(adj, x); out = out + x
        return out / (self.layers + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=1e-6)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--neg-ratio", type=int, default=4)
    ap.add_argument("--id-scale", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=80)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dump", type=str, default=None)
    args = ap.parse_args()

    cfg = config.Config(seed=0); config.set_seed(0)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
    print(f"train={len(train_pos)} select={len(sel_pos)} test={len(tst_pos)} device={device}", flush=True)

    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    # feature init: papers <- USE features; authors <- mean of cited papers' features
    feat_p = F.normalize(raw.paper_feature.float(), dim=1)
    a2p = defaultdict(list)
    for a, p in train_pos:
        a2p[int(a)].append(int(p))
    feat_a = torch.zeros(raw.num_authors, feat_p.size(1))
    for a, ps in a2p.items():
        feat_a[a] = feat_p[torch.tensor(ps)].mean(0)
    feat_a = F.normalize(feat_a, dim=1)

    adj = build_norm_adj(train_pos, raw.num_authors, raw.num_papers).to(device)
    pos = torch.as_tensor(train_pos, dtype=torch.long, device=device); n_pos = pos.size(0)
    sa = torch.as_tensor(sel_pairs[:, 0], dtype=torch.long, device=device)
    sp = torch.as_tensor(sel_pairs[:, 1], dtype=torch.long, device=device)
    ta = torch.as_tensor(tst_pairs[:, 0], dtype=torch.long, device=device)
    tp = torch.as_tensor(tst_pairs[:, 1], dtype=torch.long, device=device)

    sel_list, tst_list = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd); rng = np.random.default_rng(sd)
        model = FeatLightGCN(raw.num_authors, raw.num_papers, feat_a.to(device), feat_p.to(device),
                             args.dim, args.layers, args.id_scale).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        best = (-1.0, None, -1)
        for ep in range(args.epochs):
            model.train(); opt.zero_grad()
            neg_p = torch.as_tensor(rng.integers(0, raw.num_papers, size=(n_pos, args.neg_ratio)),
                                    dtype=torch.long, device=device)
            emb = model.propagate(adj); ae, pe = emb[:raw.num_authors], emb[raw.num_authors:]
            ea = ae[pos[:, 0]]
            ps_ = (ea * pe[pos[:, 1]]).sum(-1, keepdim=True)
            ns_ = (ea.unsqueeze(1) * pe[neg_p]).sum(-1)
            loss = -F.logsigmoid(ps_ - ns_).mean()
            loss.backward(); opt.step()
            if ep % 5 == 0 or ep == args.epochs - 1:
                model.eval()
                with torch.no_grad():
                    emb = model.propagate(adj); ae, pe = emb[:raw.num_authors], emb[raw.num_authors:]
                    ss = torch.sigmoid((ae[sa] * pe[sp]).sum(-1)).cpu().numpy()
                m = thresholded_metrics(sel_y, ss, _best_macro_f1_threshold(sel_y, ss).threshold)["macro_f1"]
                if m > best[0]:
                    with torch.no_grad():
                        ts = torch.sigmoid((ae[ta] * pe[tp]).sum(-1)).cpu().numpy()
                    best = (m, (ss.copy(), ts.copy()), ep)
                elif ep - best[2] >= args.patience:
                    break
        ss, ts = best[1]
        thr = _best_macro_f1_threshold(sel_y, ss).threshold
        print(f"  seed {sd}: best_ep={best[2]} sel_mF1={best[0]:.4f} "
              f"TEST_mF1={thresholded_metrics(tst_y, ts, thr)['macro_f1']:.4f} "
              f"auc={ranking_metrics(tst_y, ts)['roc_auc']:.4f}", flush=True)
        sel_list.append(ss); tst_list.append(ts)

    ens = np.mean(tst_list, 0)
    thr = _best_macro_f1_threshold(sel_y, np.mean(sel_list, 0)).threshold
    print(f"ENSEMBLE({len(sel_list)}) TEST_mF1={thresholded_metrics(tst_y, ens, thr)['macro_f1']:.4f} "
          f"auc={ranking_metrics(tst_y, ens)['roc_auc']:.4f}", flush=True)
    if args.dump:
        np.savez(f"logs/{args.dump}.npz", sel=np.stack(sel_list), tst=np.stack(tst_list),
                 sel_y=sel_y, tst_y=tst_y)
        print(f"dumped -> logs/{args.dump}.npz", flush=True)


if __name__ == "__main__":
    main()
