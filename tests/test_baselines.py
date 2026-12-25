"""Phase 6/7: baseline models + screening helpers (no training loops)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from heatnet.baselines import (  # noqa: E402
    FNOBaseline,
    GRID_NX,
    GRID_NY,
    PODBaseline,
    UNetBaseline,
    graph_to_grid,
    grid_to_nodes,
)
from heatnet.config import load_config  # noqa: E402
from screen_designs import pareto_fronts, sample_candidates, select_top_k  # noqa: E402
from tests.test_model_and_loss import make_grid_graph  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# --------------------------------------------------------------------------------------
# Grid conversion
# --------------------------------------------------------------------------------------
def test_graph_to_grid_shapes(cfg):
    from heatnet.graph_build import CaseGraph

    d = make_grid_graph(cfg, scale_inputs=False)
    g = CaseGraph(case_id="t-0000", x=d.x.numpy(), edge_index=d.edge_index.numpy(),
                  edge_attr=d.edge_attr.numpy(), y=d.y.numpy(), u_aux=d.u_aux.numpy(),
                  t_max=d.t_max.numpy(), hot_spot_index=d.hot_spot_index.numpy(),
                  meta={"params": {"heat_flux_w_m2": 5000.0, "inlet_temp_k": 300.0,
                                   "fin_height_mm": 15.0, "fin_thickness_mm": 2.0,
                                   "fin_spacing_mm": 5.0, "n_fins": 6.0,
                                   "inlet_velocity_mps": 2.0}})
    ch, target, params = graph_to_grid(cfg, g)
    assert ch.shape == (10, GRID_NY, GRID_NX)
    assert target.shape == (GRID_NY, GRID_NX)
    assert params.shape == (7,)
    assert np.isfinite(ch).all() and np.isfinite(target).all()
    # mask channel is binary
    assert set(np.unique(np.round(ch[0]))) <= {0.0, 1.0}

    # round-trip back to nodes: reconstructed field stays close to node values
    back = grid_to_nodes(target, cfg, g)
    y_true = d.y.numpy().reshape(-1)
    assert back.shape == y_true.shape
    rel = np.linalg.norm(back - y_true) / np.linalg.norm(y_true)
    assert rel < 0.15  # linear interpolation across a 128x48 grid


# --------------------------------------------------------------------------------------
# POD
# --------------------------------------------------------------------------------------
def test_pod_fit_predict_shapes(cfg):
    rng = np.random.default_rng(0)
    n, pix = 12, GRID_NX * GRID_NY
    params = rng.uniform(-1, 1, size=(n, 7)).astype(np.float32)
    base = rng.normal(300, 10, size=pix)
    coeffs = rng.normal(size=(n, 3))
    basis = rng.normal(size=(3, pix)) / np.sqrt(pix)
    targets = base[None] + coeffs @ basis

    pod = PODBaseline(cfg)
    assert pod.rank == cfg.baselines.pod_rank
    pod.fit(params, targets)
    pred = pod.predict(params)
    assert pred.shape == (n, pix)
    # rank-3 data lies in the learned subspace -> near-exact reconstruction
    # (small residual from the ridge regularisation)
    err = np.linalg.norm(pred - targets) / np.linalg.norm(targets)
    assert err < 1e-3


# --------------------------------------------------------------------------------------
# CNN forward shapes
# --------------------------------------------------------------------------------------
def test_unet_forward_shape(cfg):
    model = UNetBaseline(base=int(cfg.baselines.unet_base_channels))
    x = torch.randn(2, 10, GRID_NY, GRID_NX)
    y = model(x)
    assert y.shape == (2, 1, GRID_NY, GRID_NX)
    assert torch.isfinite(y).all()


def test_fno_forward_shape(cfg):
    model = FNOBaseline(width=int(cfg.baselines.fno_width),
                        modes=int(cfg.baselines.fno_modes))
    x = torch.randn(2, 10, GRID_NY, GRID_NX)
    y = model(x)
    assert y.shape == (2, 1, GRID_NY, GRID_NX)
    assert torch.isfinite(y).all()


# --------------------------------------------------------------------------------------
# Screening helpers
# --------------------------------------------------------------------------------------
def test_sample_candidates_respects_config_ranges_and_seed(cfg):
    a = sample_candidates(cfg, 20)
    b = sample_candidates(cfg, 20)
    names = list(cfg.dataset.parameters)
    assert len(a) == 20
    for row in a:
        for name in names:
            spec = cfg.dataset.parameters[name]
            assert spec.min <= row[name] <= spec.max
    # seeded determinism
    assert all(abs(a[i][k] - b[i][k]) < 1e-12 for i in range(20) for k in names)
    # integer parameter really is integral
    assert all(float(r["n_fins"]).is_integer() for r in a)


def test_pareto_selection_prefers_tradeoff_points():
    # (heat removal, peak T): maximise first, minimise second
    objs = [
        (10.0, 400.0),   # A: best heat, worst peak
        (5.0, 300.0),    # B: worst heat, best peak
        (7.0, 380.0),    # C: dominated by neither? A heat> C, peak< C? no: A peak worse
        (4.0, 420.0),    # D: dominated by B (less heat, hotter) and A
    ]
    fronts = pareto_fronts(objs)
    assert set(fronts[0]) == {0, 1, 2}   # D dominated
    assert 3 not in fronts[0]
    top2 = select_top_k(objs, 2)
    assert len(top2) == 2
    # first pick is the safest (lowest peak) non-dominated design: B
    assert top2[0] == 1


def test_pareto_non_comparable_all_front0():
    objs = [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
    fronts = pareto_fronts(objs)
    # trade-off curve: nobody dominates anybody (more heat == hotter)
    assert fronts[0] == [0, 1, 2]
