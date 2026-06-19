#!/usr/bin/env python
"""Generate ACM-style result figures for the report.

All numbers are taken from the held-out experiment batch
(``outputs/experiments/full_run.md``) and the external-baseline logs
(``outputs/experiments/{ta,lgcn,hgnn,magnn}_baseline.log``). The figures are
written to ``paper_report/figures/``.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "paper_report", "figures")
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

C_BASE = "#9aa0a6"   # external baselines (grey)
C_OURS = "#1a73e8"   # our system stages (blue)
C_BEST = "#0b3d91"   # final system (dark blue)
C_ALT = "#e8710a"    # secondary series (orange)


def _bar_labels(ax, bars, fmt="{:.3f}", dy=0.004):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=7)


def fig_main():
    """Held-out Macro-F1 ladder: external baselines vs our progressive system."""
    names = ["LightGCN", "TA\nstarter", "M0\nstructural", "HGNN", "MAGNN",
             "M1\nGNN base", "M4\nfull system"]
    vals = [0.7328, 0.8496, 0.8667, 0.9007, 0.9237, 0.9530, 0.9568]
    cols = [C_BASE, C_BASE, C_BASE, C_BASE, C_BASE, C_OURS, C_BEST]

    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.68)
    _bar_labels(ax, bars)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("Held-out Macro-F1")
    ax.set_ylim(0.70, 0.98)
    ax.axhline(0.8667, color="#bdbdbd", lw=0.8, ls="--", zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_BASE),
               plt.Rectangle((0, 0), 1, 1, color=C_OURS),
               plt.Rectangle((0, 0), 1, 1, color=C_BEST)]
    ax.legend(handles, ["External / structural baseline", "Our encoder", "Our full system"],
              loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "results_main.png"), bbox_inches="tight")
    plt.close(fig)


def fig_stage_gains():
    """Progressive build-up M0..M4 (held-out test Macro-F1)."""
    names = ["M0\nstruct.", "M1\n+GNN", "M2\n+SSL", "M3\n+n2v", "M4\n+stack"]
    vals = [0.8667, 0.9530, 0.9546, 0.9555, 0.9568]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    cols = [C_BASE, C_OURS, C_OURS, C_OURS, C_BEST]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62)
    _bar_labels(ax, bars, dy=0.003)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Held-out Macro-F1")
    ax.set_ylim(0.85, 0.97)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "results_stages.png"), bbox_inches="tight")
    plt.close(fig)


def fig_importance():
    """GBDT permutation feature importance (AUC drop)."""
    data = [
        ("base", 0.1408), ("n2v max", 0.0167), ("pool", 0.0159),
        ("content max", 0.0032), ("n2v mean", 0.0002), ("overlap", 0.0002),
        ("nc", 0.0001), ("coauthor", 0.0001), ("cociteauthor", 0.0001),
        ("content mean", 0.0001), ("is_cold", 0.0000),
    ]
    data = data[::-1]
    labels = [d[0] for d in data]
    vals = [d[1] for d in data]
    cols = [C_BEST if v >= 0.01 else C_BASE for v in vals]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    bars = ax.barh(range(len(vals)), vals, color=cols, height=0.7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Permutation importance (AUC drop)")
    ax.set_xscale("symlog", linthresh=1e-4)
    for b, v in zip(bars, vals):
        ax.text(v * 1.15 + 1e-5, b.get_y() + b.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=6.5)
    ax.set_xlim(0, 0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ablation_importance.png"), bbox_inches="tight")
    plt.close(fig)


def fig_regime():
    """Within-regime Macro-F1 by connectivity (cociteauthor & total connectivity)."""
    bins = ["0", "1", "2-3", "4-7", "8+"]
    cocite = [0.8743, 0.9120, 0.9050, 0.8779, 0.7935]
    nc = [0.7797, 0.8642, 0.8888, 0.8725, 0.7872]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.plot(range(len(bins)), cocite, "-o", color=C_BEST, ms=4, label="co-citing-author count")
    ax.plot(range(len(bins)), nc, "-s", color=C_ALT, ms=4, label="total connectivity")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(bins)
    ax.set_xlabel("Connector count (binned)")
    ax.set_ylabel("Within-bin Macro-F1")
    ax.set_ylim(0.74, 0.95)
    ax.legend(loc="lower center", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "analysis_regime.png"), bbox_inches="tight")
    plt.close(fig)


def fig_sensitivity():
    """Threshold and blend-weight sensitivity (two panels)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.2, 2.3))

    off = [-0.10, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.10]
    thr_mf1 = [0.8961, 0.9380, 0.9532, 0.9559, 0.9568, 0.9554, 0.9523, 0.9356, 0.8949]
    a1.plot(off, thr_mf1, "-o", color=C_BEST, ms=3.5)
    a1.axvline(0.0, color="#bdbdbd", lw=0.8, ls="--")
    a1.set_xlabel("Threshold offset from optimum")
    a1.set_ylabel("Held-out Macro-F1")
    a1.set_title("(a) Threshold sensitivity")
    a1.set_ylim(0.88, 0.97)

    bw = [0.0, 0.3, 0.5, 0.55, 0.6, 0.65, 0.7, 1.0]
    bw_mf1 = [0.9556, 0.9565, 0.9568, 0.9570, 0.9572, 0.9572, 0.9573, 0.9571]
    a2.plot(bw, bw_mf1, "-o", color=C_ALT, ms=3.5)
    a2.set_xlabel(r"Blend weight $\gamma$ (linear$\to$GBDT)")
    a2.set_title("(b) Fusion-weight sensitivity")
    a2.set_ylim(0.9550, 0.9576)
    a2.ticklabel_format(axis="y", useOffset=False)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sensitivity.png"), bbox_inches="tight")
    plt.close(fig)


def fig_alignment():
    """Local held-out Macro-F1 vs public leaderboard Macro-F1 across milestones."""
    # (version, local held-out Macro-F1, public LB Macro-F1) from experiments.md
    pts = [
        ("v6", 0.9358, 0.94998),
        ("v9", 0.9412, 0.95389),
        ("v10", 0.9427, 0.95397),
        ("v13", 0.9447, 0.95472),
        ("v14", 0.9458, 0.95595),
        ("v50", 0.9555, 0.96416),
        ("v51", 0.9568, 0.96460),
    ]
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    r = sxy / (sxx * syy) ** 0.5
    b = sxy / sxx
    a = my - b * mx

    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    xr = [min(xs) - 0.002, max(xs) + 0.002]
    ax.plot(xr, [a + b * x for x in xr], "-", color=C_BASE, lw=1.0, zorder=1)
    ax.scatter(xs, ys, color=C_BEST, s=22, zorder=2)
    for name, x, y in pts:
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, -6),
                    fontsize=6.5, color="#444")
    ax.set_xlabel("Local held-out Macro-F1")
    ax.set_ylabel("Public leaderboard Macro-F1")
    ax.text(0.04, 0.92, f"Pearson $r={r:.3f}$", transform=ax.transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "analysis_alignment.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    fig_main()
    fig_stage_gains()
    fig_importance()
    fig_regime()
    fig_sensitivity()
    fig_alignment()
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
