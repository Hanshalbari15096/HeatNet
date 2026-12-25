"""Phase 4: feature scaler fitted **strictly on the training split**.

Contract (spec/03-memory-and-context.md rule 2): never refit on val/test data.
Only *continuous input* features are standardised (z-score); binary flags
(``is_*``) and all targets (``T`` [K], ``u`` [m/s]) stay in physical units so
the physics-informed loss terms remain dimensionally honest.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from heatnet.config import ProjectConfig
from heatnet.graph_build import CONTINUOUS_NODE_FEATURES, CaseGraph


class ScalerError(ValueError):
    """Raised when scaler state is missing or inconsistent."""


def fit_scaler(cfg: ProjectConfig, train_graphs: Sequence[CaseGraph]) -> dict[str, Any]:
    """Compute per-feature mean/std over the concatenated training nodes."""
    if not train_graphs:
        raise ScalerError("cannot fit scaler on an empty training split")
    feature_names = list(cfg.graph.node_features)
    continuous = [f for f in CONTINUOUS_NODE_FEATURES if f in feature_names]
    if not continuous:
        raise ScalerError("no continuous node features to scale")

    stacked = np.concatenate([g.x for g in train_graphs], axis=0).astype(np.float64)
    stats: dict[str, dict[str, float]] = {}
    for name in continuous:
        j = feature_names.index(name)
        col = stacked[:, j]
        mean = float(col.mean())
        std = float(col.std())
        if not np.isfinite(mean) or not np.isfinite(std):
            raise ScalerError(f"non-finite stats for feature '{name}'")
        stats[name] = {"mean": mean, "std": std if std > 1e-12 else 1.0}

    # Target-field statistics (fit on TRAIN only): the model predicts the
    # standardised temperature T~ = (T - mean)/std; the loss reconstructs the
    # physical field before applying any physics term. Ground-truth tensors in
    # the graph store remain physical (contract) — these numbers only exist so
    # the network outputs an O(1) quantity the optimiser can actually reach.
    y_stacked = np.concatenate([g.y.reshape(-1) for g in train_graphs]).astype(np.float64)
    t_mean = float(y_stacked.mean())
    t_std = float(y_stacked.std())
    if not np.isfinite(t_mean) or not np.isfinite(t_std):
        raise ScalerError("non-finite target statistics")
    target = {"mean": t_mean, "std": t_std if t_std > 1e-12 else 1.0}

    return {
        "features": stats,
        "target": target,
        "fitted_on": "train",
        "n_train_cases": len(train_graphs),
        "n_train_nodes": int(stacked.shape[0]),
        "targets_normalised": False,
        "seed": int(cfg.seed),
        "config_hash": cfg.config_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_scaler(scaler: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    return path


def read_scaler(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ScalerError(f"scaler file not found: {path} (fit on train first)")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("fitted_on") != "train":
        raise ScalerError("scaler was not fitted on the train split — refusing to load")
    if not isinstance(data.get("target"), dict) or "mean" not in data["target"]:
        raise ScalerError("scaler lacks target statistics (re-run scripts/build_dataset.py)")
    return data


def transform_graph(graph: CaseGraph, scaler: Mapping[str, Any],
                    feature_names: Sequence[str]) -> CaseGraph:
    """Return a copy of ``graph`` with continuous inputs z-scored in place."""
    features = scaler["features"]
    x = graph.x.copy()
    for name, stat in features.items():
        if name not in feature_names:
            continue
        j = list(feature_names).index(name)
        x[:, j] = (x[:, j] - np.float32(stat["mean"])) / np.float32(stat["std"])
    return CaseGraph(
        case_id=graph.case_id,
        x=x,
        edge_index=graph.edge_index,
        edge_attr=graph.edge_attr,
        y=graph.y,
        u_aux=graph.u_aux,
        t_max=graph.t_max,
        hot_spot_index=graph.hot_spot_index,
        meta=dict(graph.meta),
    )


__all__ = [
    "ScalerError",
    "fit_scaler",
    "write_scaler",
    "read_scaler",
    "transform_graph",
]
