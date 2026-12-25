#!/usr/bin/env python3
"""Phase 6 CLI: train the reference baselines (POD / U-Net / FNO).

    python scripts/train_baselines.py --models pod unet fno
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heatnet.baselines import (  # noqa: E402
    FNOBaseline,
    PODBaseline,
    UNetBaseline,
    count_parameters,
    graph_to_grid,
    train_grid_model,
)
from heatnet.config import load_config  # noqa: E402
from heatnet.graph_build import load_case_graph  # noqa: E402
from heatnet.seed_utils import set_seed  # noqa: E402
from heatnet.splits import read_splits  # noqa: E402
from heatnet.trainer import resolve_under_repo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_grids(cfg, case_ids: list[str]):
    graphs_path = cfg.paths.resolve("graphs", REPO_ROOT) / "graphs.h5"
    channels, targets, params = [], [], []
    for cid in case_ids:
        g = load_case_graph(graphs_path, cid)
        c, t, p = graph_to_grid(cfg, g)
        channels.append(c)
        targets.append(t.reshape(-1))
        params.append(p)
    return (np.stack(channels).astype(np.float32),
            np.stack(targets).astype(np.float32),
            np.stack(params).astype(np.float32))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train HeatNet baseline models")
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", nargs="+", default=["pod", "unet", "fno"],
                        choices=["pod", "unet", "fno"])
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    splits = read_splits(cfg.paths.resolve("splits", REPO_ROOT))
    out_dir = resolve_under_repo(cfg.paths.baselines_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading training grids ...")
    X_tr, Y_tr, P_tr = _load_grids(cfg, splits["train"])
    print(f"  train: {X_tr.shape[0]} cases, grid {X_tr.shape[2]}x{X_tr.shape[3]}")
    summary: dict = {"config_hash": cfg.config_hash(), "seed": cfg.seed, "models": {}}

    if "pod" in args.models:
        t0 = time.perf_counter()
        pod = PODBaseline(cfg).fit(P_tr, Y_tr)
        secs = time.perf_counter() - t0
        path = out_dir / "pod.npz"
        np.savez(path, mean=pod.mean, basis=pod.basis, W=pod.W,
                 rank=pod.rank, lam=pod.lam)
        summary["models"]["pod"] = {
            "seconds": round(secs, 3), "checkpoint": str(path),
            "n_parameters": int(pod.basis.shape[0] * pod.basis.shape[1]),
        }
        print(f"[pod] fit {secs:.2f}s rank={pod.rank}")

    if "unet" in args.models:
        model = UNetBaseline(base=int(cfg.baselines.unet_base_channels))
        t0 = time.perf_counter()
        losses = train_grid_model(
            model, torch.from_numpy(X_tr), torch.from_numpy(Y_tr), cfg, "unet")
        secs = time.perf_counter() - t0
        path = out_dir / "unet.pt"
        torch.save({"model": model.state_dict(), "losses": losses,
                    "n_parameters": count_parameters(model)}, path)
        summary["models"]["unet"] = {
            "seconds": round(secs, 3), "checkpoint": str(path),
            "n_parameters": count_parameters(model), "final_mse": losses[-1],
        }
        print(f"[unet] trained {secs:.1f}s final mse {losses[-1]:.4f}")

    if "fno" in args.models:
        model = FNOBaseline(width=int(cfg.baselines.fno_width),
                            modes=int(cfg.baselines.fno_modes))
        t0 = time.perf_counter()
        losses = train_grid_model(
            model, torch.from_numpy(X_tr), torch.from_numpy(Y_tr), cfg, "fno")
        secs = time.perf_counter() - t0
        path = out_dir / "fno.pt"
        torch.save({"model": model.state_dict(), "losses": losses,
                    "n_parameters": count_parameters(model)}, path)
        summary["models"]["fno"] = {
            "seconds": round(secs, 3), "checkpoint": str(path),
            "n_parameters": count_parameters(model), "final_mse": losses[-1],
        }
        print(f"[fno] trained {secs:.1f}s final mse {losses[-1]:.4f}")

    report = resolve_under_repo(str(cfg.paths.artifacts_dir)) / "reports" / "baselines_summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary -> {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
