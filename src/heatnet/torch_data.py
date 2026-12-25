"""Phase 5: PyTorch Geometric dataset over the Phase-4 HDF5 graph store.

* loads per-case graphs, applies the **train-fitted** scaler to continuous
  input columns only (targets stay in physical units),
* attaches ``ops = [heat_flux_w_m2, inlet_temp_k]`` (raw operating
  conditions) so physics/boundary losses never read normalised columns,
* batches with ``torch_geometric.loader.DataLoader`` (seeded shuffling).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from heatnet.config import ProjectConfig
from heatnet.graph_build import load_case_graph, read_case_ids
from heatnet.scaler import read_scaler
from heatnet.seed_utils import make_generator, set_seed
from heatnet.splits import read_splits


def normalise_features(x: np.ndarray, scaler: dict[str, Any] | None,
                       feature_names: Sequence[str]) -> np.ndarray:
    """Z-score continuous input columns with train-fit stats.

    Scaler stats exist only for continuous columns (``read_scaler`` validates
    against ``CONTINUOUS_NODE_FEATURES``), so binary flags divide by 1.0 and
    stay exactly {0, 1}; per-graph constants are already mean-centred by
    ``fit_scaler`` (std fallback 1.0). Targets are never touched here.
    """
    out = x.astype(np.float32, copy=True)
    if scaler is None:
        return out
    for name, stat in scaler.get("features", {}).items():
        if name in feature_names:
            j = list(feature_names).index(name)
            out[:, j] = (out[:, j] - np.float32(stat["mean"])) / np.float32(stat["std"])
    return out


class GraphStore:
    """Lazy HDF5-backed access with precomputed normalisation vectors."""

    def __init__(self, cfg: ProjectConfig, h5_path: str | Path,
                 scaler: dict[str, Any] | None = None):
        self.cfg = cfg
        self.h5_path = Path(h5_path)
        if not self.h5_path.is_file():
            raise FileNotFoundError(
                f"graph store not found: {self.h5_path} (run scripts/build_dataset.py)"
            )
        self.feature_names = list(cfg.graph.node_features)
        self.scaler = scaler
        self._mean = np.zeros(len(self.feature_names), dtype=np.float32)
        self._std = np.ones(len(self.feature_names), dtype=np.float32)
        # target-field statistics (train-fit): model predicts standardised T
        self.t_mean = 0.0
        self.t_std = 1.0
        if scaler is not None:
            for name, stat in scaler.get("features", {}).items():
                if name in self.feature_names:
                    j = self.feature_names.index(name)
                    self._mean[j] = float(stat["mean"])
                    self._std[j] = float(stat["std"])
            target = scaler.get("target") or {}
            self.t_mean = float(target.get("mean", 0.0))
            self.t_std = float(target.get("std", 1.0)) or 1.0

    @classmethod
    def with_train_scaler(cls, cfg: ProjectConfig, h5_path: str | Path) -> "GraphStore":
        scaler_path = cfg.paths.resolve("scaler", Path(__file__).resolve().parents[2])
        return cls(cfg, h5_path, scaler=read_scaler(scaler_path))

    def get(self, case_id: str) -> Data:
        g = load_case_graph(self.h5_path, case_id)
        x = normalise_features(g.x, self.scaler, self.feature_names)
        params = g.meta.get("params", {})
        ops = torch.tensor(
            [float(params.get("heat_flux_w_m2", 0.0)), float(params.get("inlet_temp_k", 0.0))],
            dtype=torch.float32,
        )
        return Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(g.edge_index.astype(np.int64)),
            edge_attr=torch.from_numpy(g.edge_attr),
            y=torch.from_numpy(g.y),
            u_aux=torch.from_numpy(g.u_aux),
            t_max=torch.from_numpy(g.t_max),
            hot_spot_index=torch.from_numpy(g.hot_spot_index.astype(np.int64)),
            ops=ops,
            t_mean=torch.tensor([self.t_mean], dtype=torch.float32),
            t_std=torch.tensor([self.t_std], dtype=torch.float32),
            case_id=g.case_id,
        )


def make_loader(
    cfg: ProjectConfig,
    store: GraphStore,
    case_ids: Sequence[str],
    *,
    shuffle: bool,
    batch_size: int | None = None,
    seed: int | None = None,
) -> DataLoader:
    """Seeded DataLoader over ``case_ids`` (missing ids raise loudly)."""
    available = set(read_case_ids(store.h5_path))
    missing = [c for c in case_ids if c not in available]
    if missing:
        raise FileNotFoundError(f"{len(missing)} case(s) missing from graph store: {missing[:3]}")
    data_list = [store.get(c) for c in case_ids]
    bs = batch_size if batch_size is not None else cfg.training.batch_size
    generator = make_generator(cfg.seed if seed is None else seed)
    return DataLoader(
        data_list,
        batch_size=bs,
        shuffle=shuffle,
        generator=generator,
        num_workers=cfg.training.num_workers,
    )


def load_split_loaders(cfg: ProjectConfig, *, seed: int | None = None
                       ) -> tuple[dict[str, DataLoader], GraphStore, dict[str, Any]]:
    """Convenience: build train/val/test loaders + store + splits dict."""
    root = Path(__file__).resolve().parents[2]
    splits = read_splits(cfg.paths.resolve("splits", root))
    store = GraphStore.with_train_scaler(cfg, cfg.paths.resolve("graphs", root) / "graphs.h5")
    loaders = {
        "train": make_loader(cfg, store, splits["train"], shuffle=True, seed=seed),
        "val": make_loader(cfg, store, splits["val"], shuffle=False, seed=seed),
        "test": make_loader(cfg, store, splits["test"], shuffle=False, seed=seed),
    }
    return loaders, store, splits


def set_global_seed(seed: int) -> None:
    set_seed(seed)


__all__ = [
    "GraphStore",
    "make_loader",
    "load_split_loaders",
    "set_global_seed",
    "normalise_features",
]
