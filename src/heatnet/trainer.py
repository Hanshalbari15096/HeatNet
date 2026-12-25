"""Phase 5/6: training loop for HeatNet experiments.

Everything (epochs, patience, lr, weight decay, batch size, warmup, grad
clip, checkpoint paths) comes from ``configs/default.yaml``. Experiments:

* ``heatnet_full``      — all five loss terms with config weights.
* ``heatnet_data_only`` — ablation: non-data terms disabled (weights set to
  zero; no new hyper-parameter is introduced).

Checkpoints store the best-validation state plus provenance (config hash,
seed, experiment); history and a summary JSON land in ``artifacts/reports``.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from heatnet.config import LOSS_TERMS, ProjectConfig
from heatnet.losses import HeatNetLoss
from heatnet.model import HeatNetGNO, count_parameters
from heatnet.seed_utils import set_seed
from heatnet.torch_data import load_split_loaders

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_ONLY_EXPERIMENT = "heatnet_data_only"


def resolve_under_repo(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else REPO_ROOT / p


def _experiment_weights(cfg: ProjectConfig, experiment: str) -> dict[str, float]:
    weights = dict(cfg.loss.weights)
    if experiment == DATA_ONLY_EXPERIMENT:
        # ablation: only the data term remains active (plan: lambda_2..5 = 0)
        weights = {t: (weights[t] if t == "data" else 0.0) for t in weights}
    elif experiment != "heatnet_full":
        raise ValueError(
            f"unknown experiment '{experiment}' (expected heatnet_full | {DATA_ONLY_EXPERIMENT})"
        )
    return weights


@torch.no_grad()
def evaluate(model: nn.Module, loss_fn: HeatNetLoss, loader, device: torch.device
             ) -> dict[str, float]:
    """Mean per-graph rel L2 / MAE / peak MAE on physical Kelvin fields."""
    model.eval()
    rels, maes, peak_maes = [], [], []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)
        t = loss_fn.physical(pred, batch)
        y = batch.y
        # per-graph metrics via the batch pointer (identical to per-case
        # evaluation on the test split; monitoring only — the benchmark
        # script reports per-case numbers)
        ptr = batch.ptr
        for i in range(len(ptr) - 1):
            sl = slice(int(ptr[i]), int(ptr[i + 1]))
            tg, yg = t[sl], y[sl]
            rels.append(((tg - yg).norm() / yg.norm().clamp(min=1e-9)).item())
            maes.append((tg - yg).abs().mean().item())
            peak_maes.append((tg.max() - yg.max()).abs().item())
    model.train()
    return {
        "rel_l2": sum(rels) / len(rels),
        "mae_k": sum(maes) / len(maes),
        "peak_mae_k": sum(peak_maes) / len(peak_maes),
    }


def resolve_device(spec: str) -> torch.device:
    """'auto' -> cuda when available, else cpu; explicit specs honoured."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


class Trainer:
    def __init__(self, cfg: ProjectConfig, experiment: str, device: str | None = None):
        set_seed(cfg.seed)
        self.cfg = cfg
        self.experiment = experiment
        self.device = resolve_device(device or cfg.training.device)
        self.loaders, self.store, self.splits = load_split_loaders(cfg, seed=cfg.seed)

        weights = _experiment_weights(cfg, experiment)
        loss_cfg = cfg.model_copy(update={"loss": cfg.loss.model_copy(update={"weights": weights})})
        self.model = HeatNetGNO(cfg).to(self.device)
        self.loss_fn = HeatNetLoss(loss_cfg).to(self.device)

        t = cfg.training
        self.optimizer = torch.optim.AdamW(self.model.parameters(),
                                           lr=t.lr, weight_decay=t.weight_decay)
        self.epochs = int(t.epochs)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(self.epochs, 1))
        self.patience = int(t.early_stopping_patience)
        self.clip = float(cfg.loss.grad_clip_norm)
        self.warmup_epochs = int(cfg.loss.warmup_epochs)

        self.checkpoint_path = (resolve_under_repo(cfg.paths.checkpoints_dir)
                                / f"{experiment}.pt")
        self.history_path = (resolve_under_repo(str(cfg.paths.artifacts_dir)) / "reports"
                             / f"{experiment}_history.csv")
        self.summary_path = (resolve_under_repo(str(cfg.paths.artifacts_dir)) / "reports"
                             / f"{experiment}_summary.json")

    # -- one epoch ---------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        totals: dict[str, float] = {k: 0.0 for k in ("total", *LOSS_TERMS)}
        n_batches = 0
        for batch in self.loaders["train"]:
            batch = batch.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            pred = self.model(batch)
            out = self.loss_fn(pred, batch, epoch=epoch)
            out["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.optimizer.step()
            for k in totals:
                totals[k] += float(out[k].detach())
            n_batches += 1
        return {k: v / max(n_batches, 1) for k, v in totals.items()}

    # -- full fit ---------------------------------------------------------------
    def fit(self, max_epochs: int | None = None) -> dict[str, Any]:
        limit = min(max_epochs, self.epochs) if max_epochs else self.epochs
        best_rel = math.inf
        best_epoch = -1
        bad_epochs = 0
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        for epoch in range(limit):
            t0 = time.perf_counter()
            train_metrics = self._train_epoch(epoch)
            val = evaluate(self.model, self.loss_fn, self.loaders["val"], self.device)
            self.scheduler.step()
            elapsed = time.perf_counter() - t0
            lr = self.optimizer.param_groups[0]["lr"]

            row = {
                "epoch": epoch,
                "lr": lr,
                "seconds": round(elapsed, 3),
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val.items()},
            }
            history.append(row)

            improved = val["rel_l2"] < best_rel - 1e-6
            if improved:
                best_rel = val["rel_l2"]
                best_epoch = epoch
                bad_epochs = 0
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad_epochs += 1

            print(f"[{self.experiment}] epoch {epoch:4d} | lr {lr:.2e} | "
                  f"train {train_metrics['total']:.4f} | "
                  f"val rel {val['rel_l2']:.4f} peakMAE {val['peak_mae_k']:.2f} K | "
                  f"{elapsed:6.1f}s" + (" *" if improved else ""))

            if bad_epochs >= self.patience:
                print(f"[{self.experiment}] early stop at epoch {epoch} "
                      f"(best epoch {best_epoch}, val rel {best_rel:.4f})")
                break

        wall = time.perf_counter() - t_start
        if best_state is None:  # pathological: no improvement at all
            best_state = self.model.state_dict()
            best_epoch = limit - 1
            best_rel = float("nan")

        # restore best weights and persist
        self.model.load_state_dict(best_state)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": best_state,
            "experiment": self.experiment,
            "epoch": best_epoch,
            "val_rel_l2": best_rel,
            "config_hash": self.cfg.config_hash(),
            "seed": self.cfg.seed,
            "n_parameters": count_parameters(self.model),
        }, self.checkpoint_path)

        self._write_history(history)
        summary = {
            "experiment": self.experiment,
            "config_hash": self.cfg.config_hash(),
            "seed": self.cfg.seed,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "val_rel_l2": best_rel,
            "wall_seconds": round(wall, 2),
            "seconds_per_epoch_avg": round(wall / max(len(history), 1), 2),
            "n_parameters": count_parameters(self.model),
            "checkpoint": str(self.checkpoint_path),
            "splits": {k: len(v) for k, v in self.splits.items() if k != "meta"},
        }
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def _write_history(self, history: list[dict[str, Any]]) -> None:
        if not history:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)


__all__ = ["Trainer", "evaluate", "resolve_under_repo", "DATA_ONLY_EXPERIMENT"]
