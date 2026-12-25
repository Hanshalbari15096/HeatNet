"""Phase 5/6: trainer smoke tests (1-epoch fit on a synthetic store)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heatnet.config import load_config
from heatnet.graph_build import CaseGraph, write_graphs_h5
from heatnet.scaler import fit_scaler
from heatnet.trainer import DATA_ONLY_EXPERIMENT, Trainer, _experiment_weights
from tests.test_model_and_loss import make_grid_graph


def _case_graph(cfg, i: int) -> CaseGraph:
    d = make_grid_graph(cfg, origin=i * 1e-3)
    return CaseGraph(
        case_id=f"synthetic-{i:04d}",
        x=d.x.numpy(),
        edge_index=d.edge_index.numpy(),
        edge_attr=d.edge_attr.numpy(),
        y=d.y.numpy(),
        u_aux=d.u_aux.numpy(),
        t_max=d.t_max.numpy(),
        hot_spot_index=d.hot_spot_index.numpy(),
        meta={"status": "solved", "qa_status": "pass",
              "params": {"heat_flux_w_m2": 5000.0, "inlet_temp_k": 300.0}},
    )


@pytest.fixture(scope="module")
def tmp_cfg(tmp_path_factory) -> object:
    root = tmp_path_factory.mktemp("trainer_store")
    cfg = load_config()
    graphs_dir = root / "graphs"
    paths = cfg.paths.model_copy(update={
        "artifacts_dir": str(root),
        "graphs": str(graphs_dir),
        "splits": str(root / "splits.json"),
        "scaler": str(root / "scaler.json"),
        "checkpoints_dir": str(root / "checkpoints"),
        "reports_dir": str(root / "reports"),
    })
    cfg = cfg.model_copy(update={"paths": paths})

    # four synthetic graphs: 2 train / 1 val / 1 test
    graphs = [_case_graph(cfg, i) for i in range(4)]
    write_graphs_h5(graphs, graphs_dir / "graphs.h5", cfg)
    (root / "splits.json").write_text(json.dumps({
        "train": [graphs[0].case_id, graphs[1].case_id],
        "val": [graphs[2].case_id],
        "test": [graphs[3].case_id],
        "meta": {"n_ok": 4, "seed": cfg.seed},
    }), encoding="utf-8")
    scaler = fit_scaler(cfg, graphs[:2])
    (root / "scaler.json").write_text(json.dumps(scaler), encoding="utf-8")
    return cfg


def test_experiment_weights_presets(cfg=load_config()):
    full = _experiment_weights(cfg, "heatnet_full")
    assert full == cfg.loss.weights
    ablation = _experiment_weights(cfg, DATA_ONLY_EXPERIMENT)
    assert ablation["data"] == cfg.loss.weights["data"]
    assert all(v == 0.0 for k, v in ablation.items() if k != "data")
    with pytest.raises(ValueError, match="unknown experiment"):
        _experiment_weights(cfg, "magic")


def test_trainer_smoke_fit(tmp_cfg):
    trainer = Trainer(tmp_cfg, "heatnet_full")
    # loss weights honoured from config
    assert trainer.loss_fn.weights == tmp_cfg.loss.weights
    summary = trainer.fit(max_epochs=1)

    assert summary["epochs_run"] == 1
    assert np.isfinite(summary["val_rel_l2"])
    assert Path(summary["checkpoint"]).is_file()
    history = trainer.history_path
    assert history.is_file()
    header = history.read_text(encoding="utf-8").splitlines()[0]
    for col in ("epoch", "train_total", "val_rel_l2", "val_peak_mae_k", "seconds"):
        assert col in header
    assert trainer.summary_path.is_file()


def test_trainer_data_only_disables_physics(tmp_cfg):
    trainer = Trainer(tmp_cfg, DATA_ONLY_EXPERIMENT)
    assert trainer.loss_fn.weights["data"] == tmp_cfg.loss.weights["data"]
    assert all(v == 0.0 for k, v in trainer.loss_fn.weights.items() if k != "data")
