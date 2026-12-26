#!/usr/bin/env python3
"""Phase 6 CLI: evaluate every model on the identical held-out test split.

    python scripts/evaluate.py
    python scripts/evaluate.py --models heatnet fno --output artifacts/reports/benchmark_summary.csv

Reports per-model mean rel L2 / MAE / peak MAE, mean PDE-physics /
boundary / interface residual magnitudes (``HeatNetLoss.residuals`` on the
physical prediction — the quantitative full-vs-data-only physics check),
mean per-case inference wall-clock, speed-up over the CFD runtime recorded
in each case's
``cfd_qa.json`` (``cfd_runtime_s``), and pass/fail against the evaluation
targets in ``configs/default.yaml``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heatnet.baselines import (  # noqa: E402
    FNOBaseline,
    GRID_NX,
    GRID_NY,
    PODBaseline,
    UNetBaseline,
    graph_to_grid,
    grid_to_nodes,
)
from heatnet.config import ProjectConfig, load_config  # noqa: E402
from heatnet.graph_build import load_case_graph  # noqa: E402
from heatnet.losses import HeatNetLoss, residual_term_means  # noqa: E402
from heatnet.model import HeatNetGNO  # noqa: E402
from heatnet.seed_utils import set_seed  # noqa: E402
from heatnet.splits import read_splits  # noqa: E402
from heatnet.torch_data import GraphStore  # noqa: E402
from heatnet.trainer import resolve_under_repo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def case_metrics(t_pred: np.ndarray, t_true: np.ndarray) -> dict[str, float]:
    err = t_pred.astype(np.float64) - t_true.astype(np.float64)
    denom = float(np.linalg.norm(t_true))
    return {
        "rel_l2": float(np.linalg.norm(err) / max(denom, 1e-9)),
        "mae_k": float(np.abs(err).mean()),
        "peak_mae_k": float(abs(t_pred.max() - t_true.max())),
    }


def physics_metrics(loss: HeatNetLoss, data, t_pred: np.ndarray) -> dict[str, float]:
    """Physical-violation terms of one prediction on one held-out graph.

    Evaluates the same discrete residuals used in training
    (``HeatNetLoss.residuals``) on the predicted Kelvin field, returning the
    mean-squared physics / boundary / interface terms. Lower means the
    prediction better satisfies the governing PDE, the boundary conditions
    and the solid–fluid flux coupling — independent of field-error metrics.
    """
    t = torch.as_tensor(np.asarray(t_pred, dtype=np.float32)).reshape(-1, 1)
    return residual_term_means(loss.residuals(t, data))


def cfd_runtime(case_id: str, cfg: ProjectConfig) -> float | None:
    qa = (cfg.paths.resolve("raw_openfoam", REPO_ROOT) / case_id / "cfd_qa.json")
    if not qa.is_file():
        return None
    try:
        return float(json.loads(qa.read_text(encoding="utf-8")).get("cfd_runtime_s"))
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


class HeatNetScorer:
    def __init__(self, cfg: ProjectConfig, checkpoint: Path):
        self.cfg = cfg
        self.store = GraphStore.with_train_scaler(
            cfg, cfg.paths.resolve("graphs", REPO_ROOT) / "graphs.h5")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = HeatNetGNO(cfg)
        self.model.load_state_dict(payload["model"])
        self.model.eval()

    @torch.no_grad()
    def predict_nodes(self, case_id: str) -> np.ndarray:
        from torch_geometric.data import Batch

        data = self.store.get(case_id)
        b = Batch.from_data_list([data])
        t = self.model(b)
        mean = data.t_mean.item()
        std = data.t_std.item()
        return (mean + std * t.squeeze(-1).numpy()).astype(np.float32)


class GridScorer:
    """U-Net / FNO on the uniform grid, interpolated back to mesh nodes."""

    def __init__(self, cfg: ProjectConfig, model: torch.nn.Module):
        self.cfg = cfg
        self.model = model
        self.model.eval()

    @torch.no_grad()
    def predict_nodes(self, case_id: str) -> np.ndarray:
        g = load_case_graph(cfg_graphs_path(self.cfg), case_id)
        channels, _, _ = graph_to_grid(self.cfg, g)
        x = torch.from_numpy(channels[None])
        grid = self.model(x).squeeze(0).squeeze(0).numpy()
        return grid_to_nodes(grid, self.cfg, g)


class PodScorer:
    def __init__(self, cfg: ProjectConfig, npz_path: Path):
        self.cfg = cfg
        data = np.load(npz_path)
        self.pod = PODBaseline(cfg)
        self.pod.mean = data["mean"]
        self.pod.basis = data["basis"]
        self.pod.W = data["W"]

    def predict_nodes(self, case_id: str) -> np.ndarray:
        from heatnet.baselines import _param_vector

        g = load_case_graph(cfg_graphs_path(self.cfg), case_id)
        p = _param_vector(self.cfg, g.meta.get("params", {}))[None]
        grid = self.pod.predict(p)[0].reshape(GRID_NY, GRID_NX)
        return grid_to_nodes(grid.astype(np.float32), self.cfg, g)


def cfg_graphs_path(cfg: ProjectConfig) -> Path:
    return cfg.paths.resolve("graphs", REPO_ROOT) / "graphs.h5"


def build_scorers(cfg: ProjectConfig, models: list[str]) -> dict[str, object]:
    scorers: dict[str, object] = {}
    ckpt_dir = resolve_under_repo(cfg.paths.checkpoints_dir)
    base_dir = resolve_under_repo(cfg.paths.baselines_dir)
    if "heatnet" in models:
        ckpt = ckpt_dir / "heatnet_full.pt"
        if not ckpt.is_file():
            raise SystemExit(f"error: HeatNet checkpoint not found: {ckpt} "
                             "(run scripts/train.py first)")
        scorers["heatnet"] = HeatNetScorer(cfg, ckpt)
    if "heatnet_data_only" in models:
        ckpt = ckpt_dir / "heatnet_data_only.pt"
        if ckpt.is_file():
            scorers["heatnet_data_only"] = HeatNetScorer(cfg, ckpt)
    if "pod" in models:
        path = base_dir / "pod.npz"
        if not path.is_file():
            raise SystemExit(f"error: POD baseline not found: {path} "
                             "(run scripts/train_baselines.py first)")
        scorers["pod"] = PodScorer(cfg, path)
    if "unet" in models:
        path = base_dir / "unet.pt"
        if not path.is_file():
            raise SystemExit(f"error: U-Net baseline not found: {path} "
                             "(run scripts/train_baselines.py first)")
        model = UNetBaseline(base=int(cfg.baselines.unet_base_channels))
        model.load_state_dict(torch.load(path, map_location="cpu",
                                         weights_only=True)["model"])
        scorers["unet"] = GridScorer(cfg, model)
    if "fno" in models:
        path = base_dir / "fno.pt"
        if not path.is_file():
            raise SystemExit(f"error: FNO baseline not found: {path} "
                             "(run scripts/train_baselines.py first)")
        model = FNOBaseline(width=int(cfg.baselines.fno_width),
                            modes=int(cfg.baselines.fno_modes))
        model.load_state_dict(torch.load(path, map_location="cpu",
                                         weights_only=True)["model"])
        scorers["fno"] = GridScorer(cfg, model)
    return scorers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark all models on the test split")
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", nargs="+",
                        default=["heatnet", "heatnet_data_only", "pod", "unet", "fno"],
                        choices=["heatnet", "heatnet_data_only", "pod", "unet", "fno"])
    parser.add_argument("--output", default=None,
                        help="CSV path (default: benchmark_summary from config)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    splits = read_splits(cfg.paths.resolve("splits", REPO_ROOT))
    test_ids = splits["test"]
    scorers = build_scorers(cfg, args.models)
    # Shared graph store + loss for physics-residual reporting on every model
    # (grid baselines included): residuals need the mesh graph's operators,
    # masks and physical auxiliary fields, not a model forward pass.
    eval_loss = HeatNetLoss(cfg)
    eval_store = GraphStore.with_train_scaler(
        cfg, cfg.paths.resolve("graphs", REPO_ROOT) / "graphs.h5")

    # per-case metrics
    per_model: dict[str, list[dict[str, float]]] = {m: [] for m in scorers}
    infer_ms: dict[str, list[float]] = {m: [] for m in scorers}
    case_rows: list[dict] = []
    graphs_path = cfg_graphs_path(cfg)

    for cid in test_ids:
        truth = load_case_graph(graphs_path, cid).y.reshape(-1)
        for name, scorer in scorers.items():
            t0 = time.perf_counter()
            pred = scorer.predict_nodes(cid)
            ms = (time.perf_counter() - t0) * 1000.0
            infer_ms[name].append(ms)
            m = case_metrics(pred, truth)
            phys = physics_metrics(eval_loss, eval_store.get(cid), pred)
            per_model[name].append({**m, **phys})
            case_rows.append({"case_id": cid, "model": name,
                              **{k: round(v, 5) for k, v in m.items()},
                              **{"physics_residual": round(phys["physics"], 6),
                                 "boundary_residual": round(phys["boundary"], 6),
                                 "interface_residual": round(phys["interface"], 6)},
                              "inference_ms": round(ms, 2)})

    runtimes = [r for r in (cfd_runtime(c, cfg) for c in test_ids) if r is not None]
    cfd_mean = float(np.mean(runtimes)) if runtimes else float("nan")

    ev = cfg.evaluation
    rows = []
    for name in scorers:
        m = per_model[name]
        rel = float(np.mean([r["rel_l2"] for r in m]))
        mae = float(np.mean([r["mae_k"] for r in m]))
        peak = float(np.mean([r["peak_mae_k"] for r in m]))
        ms = float(np.mean(infer_ms[name]))
        speedup = cfd_mean / (ms / 1000.0) if np.isfinite(cfd_mean) else float("nan")
        rows.append({
            "model": name,
            "cfd_backend": cfg.cfd.backend,
            "n_test_cases": len(test_ids),
            "rel_l2_mean": round(rel, 5),
            "rel_l2_max": round(max(r["rel_l2"] for r in m), 5),
            "mae_k_mean": round(mae, 3),
            "peak_mae_k_mean": round(peak, 3),
            "physics_residual_mean": round(float(np.mean([r["physics"] for r in m])), 6),
            "boundary_residual_mean": round(float(np.mean([r["boundary"] for r in m])), 6),
            "interface_residual_mean": round(float(np.mean([r["interface"] for r in m])), 6),
            "inference_ms_mean": round(ms, 2),
            "cfd_s_mean": round(cfd_mean, 2) if np.isfinite(cfd_mean) else "",
            "speedup": round(speedup, 1) if np.isfinite(speedup) else "",
            "meets_rel_l2": rel <= ev.rel_l2_max,
            "meets_mae": mae <= ev.mae_k_max,
            "meets_peak": peak <= ev.peak_mae_k_max,
            "meets_speedup": bool(np.isfinite(speedup) and speedup >= ev.speedup_min),
        })

    out = Path(args.output) if args.output else resolve_under_repo(cfg.paths.benchmark_summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # per-case detail (consumed by the dashboard's Prediction-vs-CFD tab)
    per_case_path = out.parent / "per_case_results.csv"
    with per_case_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(case_rows[0].keys()))
        writer.writeheader()
        writer.writerows(case_rows)

    # pretty table
    print(f"{'model':10s} {'rel L2':>8s} {'MAE K':>7s} {'peak K':>7s} {'phys':>9s} "
          f"{'iface':>9s} {'ms/case':>8s} {'speedup':>9s}  targets")
    for r in rows:
        flags = "".join(
            "Y" if r[k] else "n" for k in
            ("meets_rel_l2", "meets_mae", "meets_peak", "meets_speedup"))
        print(f"{r['model']:10s} {r['rel_l2_mean']:8.4f} {r['mae_k_mean']:7.2f} "
              f"{r['peak_mae_k_mean']:7.2f} {r['physics_residual_mean']:9.4g} "
              f"{r['interface_residual_mean']:9.4g} {r['inference_ms_mean']:8.1f} "
              f"{str(r['speedup']):>9s}  {flags}")
    print(f"targets: rel_l2<={ev.rel_l2_max}, MAE<={ev.mae_k_max} K, "
          f"peak<={ev.peak_mae_k_max} K, speedup>={ev.speedup_min}x")
    print(f"CFD reference: {cfd_mean:.2f} s/case over {len(runtimes)} cases")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
