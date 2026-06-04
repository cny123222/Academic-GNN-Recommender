"""Append run results to ``experiments.md`` as a markdown table."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

from . import config

EXPERIMENTS_FILE = config.PROJECT_ROOT / "experiments.md"

_COLUMNS = [
    "time", "model", "config", "val_f1", "val_roc_auc", "val_pr_auc",
    "threshold", "frac_pred_pos", "public_score", "notes",
]

_HEADER = (
    "# Experiment Log\n\n"
    "Each row is one run. Fill in `public_score` after submitting to Kaggle.\n\n"
    "| " + " | ".join(_COLUMNS) + " |\n"
    "| " + " | ".join(["---"] * len(_COLUMNS)) + " |\n"
)


def log_experiment(row: dict) -> None:
    if not EXPERIMENTS_FILE.exists():
        EXPERIMENTS_FILE.write_text(_HEADER, encoding="utf-8")

    row = dict(row)
    row.setdefault("time", _dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    row.setdefault("public_score", "")
    row.setdefault("notes", "")

    def fmt(v) -> str:
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    line = "| " + " | ".join(fmt(row.get(c, "")) for c in _COLUMNS) + " |\n"
    with open(EXPERIMENTS_FILE, "a", encoding="utf-8") as f:
        f.write(line)
