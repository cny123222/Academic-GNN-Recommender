"""Model definitions for the recommender pipeline."""

from __future__ import annotations

import importlib

__all__ = ["CNSGNN", "HeteroRecommender", "LightGCN", "MetapathGNN"]

_LAZY = {
    "CNSGNN": (".cnsgnn", "CNSGNN"),
    "HeteroRecommender": (".hgnn", "HeteroRecommender"),
    "LightGCN": (".lightgcn", "LightGCN"),
    "MetapathGNN": (".magnn", "MetapathGNN"),
}


def __getattr__(name: str):
    if name in _LAZY:
        mod_name, attr = _LAZY[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
