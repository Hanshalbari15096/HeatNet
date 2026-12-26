"""Phase 5 verification: HeatNet GNO + physics-informed composite loss.

Gate 5 (spec/04): single-batch overfit < 1% relative L2 with finite gradients
across all five loss terms.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from heatnet.config import LOSS_TERMS, ProjectConfig, load_config
from heatnet.losses import HeatNetLoss, lsq_divergence, lsq_gradient, residual_term_means
from heatnet.model import HeatNetGNO, count_parameters


# --------------------------------------------------------------------------------------
# Synthetic graph fixture (grid mesh with interface / inlet / base flags)
# --------------------------------------------------------------------------------------
def _physics_consistent_field(cfg: ProjectConfig, x: np.ndarray,
                              edge_index: np.ndarray, edge_attr: np.ndarray,
                              u_aux: np.ndarray, ops: np.ndarray,
                              y_coord: np.ndarray) -> np.ndarray:
    """Solve min ||residuals(T)||^2 + lam*||curvature(T)||^2 for the fixture.

    The system is affine in T; we build its Jacobian column-by-column and solve
    with the SVD driver (``gelsy`` is nondeterministic on this rank-deficient
    system), a tiny anchor at the inlet temperature to pin the nullspace, and a
    curvature (second-derivative) penalty that removes spurious near-nullspace
    spikes while leaving the legitimate linear base-flux gradient untouched.
    """
    from heatnet.losses import HeatNetLoss, lsq_divergence, lsq_gradient

    loss_fn = HeatNetLoss(cfg)
    n = x.shape[0]
    ei = torch.from_numpy(edge_index.astype(np.int64))
    ea = torch.from_numpy(edge_attr)
    # placeholder field only sets the per-row normalisation scales
    placeholder = (300.0 + 50.0 * (y_coord - y_coord.min())
                   / max(float(y_coord.max() - y_coord.min()), 1e-12)).astype(np.float32)
    g2 = Data(x=torch.from_numpy(x),
              edge_index=ei,
              edge_attr=ea,
              y=torch.from_numpy(placeholder).reshape(-1, 1),
              u_aux=torch.from_numpy(u_aux),
              ops=torch.from_numpy(ops.astype(np.float32)))

    def rows(field: torch.Tensor) -> torch.Tensor:
        return torch.cat([v[m] for v, m in loss_fn.residuals(field, g2).values()])

    def curvature(field: torch.Tensor) -> torch.Tensor:
        return lsq_divergence(lsq_gradient(field, ei, ea, n), ei, ea, n)

    r0 = rows(torch.zeros(n))
    ident = torch.eye(n)
    jac = torch.stack([rows(ident[i]) - r0 for i in range(n)], dim=1)
    curv = torch.stack([curvature(ident[i]) for i in range(n)], dim=1)
    anchor = 1e-3   # pins the nullspace at the inlet temperature (rows are O(1))
    lam = 1e-10     # curvature scale ~1e6 K/m^2 per 100 K spike => O(1) rows
    jac_aug = torch.cat([jac, anchor * ident, lam**0.5 * curv], dim=0)
    rhs_aug = torch.cat([-r0, torch.full((n,), anchor * float(ops[1])),
                         torch.zeros(n)], dim=0)
    sol = torch.linalg.lstsq(jac_aug, rhs_aug.unsqueeze(-1),
                             driver="gelsd").solution.squeeze(-1)
    if not torch.isfinite(sol).all():
        raise RuntimeError("physics-consistent fixture solve produced non-finite values")
    return sol.numpy()


def make_grid_graph(cfg: ProjectConfig, nx: int = 8, ny: int = 8,
                    origin: float = 0.0, scale_inputs: bool = True) -> Data:
    """Structured grid graph honouring the Phase-4 tensor contract."""
    names = list(cfg.graph.node_features)
    L = float(cfg.geometry.domain_length_mm) * 1e-3
    H = float(cfg.geometry.domain_height_mm) * 1e-3
    xs = np.linspace(0.0, L, nx) + origin
    ys = np.linspace(0.0, H, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pos = np.stack([gx.ravel(), gy.ravel()], axis=1)
    n = pos.shape[0]

    # edges: right + up neighbours, bidirectional
    src, dst, eattr = [], [], []
    idx = lambda i, j: i * ny + j
    for i in range(nx):
        for j in range(ny):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < nx and j + dj < ny:
                    a, b = idx(i, j), idx(i + di, j + dj)
                    d = pos[b] - pos[a]
                    dist = float(np.linalg.norm(d))
                    # interface = edges crossing the solid/fluid line x = L/3
                    is_iface = 1.0 if (di == 1 and xs[i] < L / 3 <= xs[i + 1]) else 0.0
                    for s, t, dd in ((a, b, d), (b, a, -d)):
                        src.append(s)
                        dst.append(t)
                        eattr.append([dd[0], dd[1], dist, is_iface])
    edge_index = np.array([src, dst], dtype=np.int64)
    edge_attr = np.array(eattr, dtype=np.float32)

    k_s = float(cfg.materials.solid["k"])
    k_f = float(cfg.materials.fluid["k"])
    params = cfg.dataset.parameters
    row = {
        name: float(np.random.default_rng(0).uniform(params[name].min, params[name].max))
        for name in ("fin_height_mm", "fin_thickness_mm", "fin_spacing_mm")
    }
    row["n_fins"] = float(int(np.random.default_rng(1).integers(
        params["n_fins"].min, params["n_fins"].max + 1)))
    row["inlet_velocity_mps"] = 2.0
    row["heat_flux_w_m2"] = 5000.0
    row["inlet_temp_k"] = 300.0

    x = np.zeros((n, len(names)), dtype=np.float32)
    for j, name in enumerate(names):
        if name == "x":
            x[:, j] = pos[:, 0]
        elif name == "y":
            x[:, j] = pos[:, 1]
        elif name == "is_solid":
            x[:, j] = (pos[:, 0] < L / 3).astype(np.float32)
        elif name == "is_fluid":
            x[:, j] = (pos[:, 0] >= L / 3).astype(np.float32)
        elif name == "k":
            x[:, j] = np.where(pos[:, 0] < L / 3, k_s, k_f)
        elif name == "is_inlet":
            x[:, j] = (pos[:, 0] <= xs[1]).astype(np.float32)
        elif name == "is_heated_base":
            x[:, j] = (pos[:, 1] <= ys[1]).astype(np.float32)
        elif name == "is_wall":
            x[:, j] = ((pos[:, 1] >= ys[-2]) | (pos[:, 0] <= xs[1])).astype(np.float32)
        elif name in row:
            x[:, j] = row[name]
        else:
            x[:, j] = 0.0

    # mimic the training pipeline: continuous input columns are z-scored
    # (GraphStore does this with train-fit stats) so no single physical scale
    # (k=205 vs x=0.001) can drown the positional signal. Operator tests keep
    # raw coordinates (scale_inputs=False) to check exact differentiation.
    if scale_inputs:
        from heatnet.graph_build import CONTINUOUS_NODE_FEATURES
        for name in CONTINUOUS_NODE_FEATURES:
            if name not in names:
                continue
            j = names.index(name)
            col = x[:, j]
            mean = float(col.mean())
            std = float(col.std())
            # exactly what fit_scaler/GraphStore do: always centre; divide by
            # std (or 1 for per-graph constants like heat_flux — leaving them
            # at raw scale would swamp the first linear layer)
            x[:, j] = (col - mean) / (std if std > 1e-12 else 1.0)

    u = np.zeros((n, 2), dtype=np.float32)
    fluid = x[:, names.index("is_fluid")] > 0.5
    u[fluid, 0] = 2.0 * (1.0 - ((pos[fluid, 1] - H / 2) / (H / 2)) ** 2)
    u[u[:, 0] < 0, 0] = 0.0

    # Ground truth = least-squares solution of the SAME discrete residual system
    # HeatNetLoss enforces (physics + boundary + interface). An invented field
    # would fight the physics terms during the composite-loss gate; this one is
    # consistent with them by construction, so data/physics share an optimum.
    t = _physics_consistent_field(cfg, x, edge_index, edge_attr, u,
                                  np.array([row["heat_flux_w_m2"],
                                            row["inlet_temp_k"]], dtype=np.float64),
                                  pos[:, 1])
    y = t.astype(np.float32).reshape(n, 1)
    hot = int(np.argmax(t))
    return Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        y=torch.from_numpy(y),
        u_aux=torch.from_numpy(u),
        t_max=torch.tensor([float(t.max())]),
        hot_spot_index=torch.tensor([hot]),
        ops=torch.tensor([row["heat_flux_w_m2"], row["inlet_temp_k"]]),
        t_mean=torch.tensor([float(t.mean())]),
        t_std=torch.tensor([float(t.std()) or 1.0]),
        case_id="synthetic-0000",
    )


@pytest.fixture(scope="module")
def cfg() -> ProjectConfig:
    c = load_config()
    # Fixture-only material override: an insulating solid under the same heat
    # flux produces a physics-consistent target with real spatial structure
    # (std ~34 K instead of a near-isothermal field that would make the
    # <1% overfit gate vacuous). Production configs are untouched.
    return c.model_copy(update={"materials": c.materials.model_copy(
        update={"solid": {**dict(c.materials.solid), "k": 2.0}})})


@pytest.fixture(scope="module")
def batch(cfg) -> Batch:
    return Batch.from_data_list([make_grid_graph(cfg), make_grid_graph(cfg, origin=1e-3)])


@pytest.fixture(scope="module")
def model(cfg) -> HeatNetGNO:
    torch.manual_seed(42)
    return HeatNetGNO(cfg)


# --------------------------------------------------------------------------------------
# Model contract
# --------------------------------------------------------------------------------------
def test_model_output_shape_and_finiteness(model, batch):
    pred = model(batch)
    assert pred.shape == (batch.num_nodes, 1)
    assert torch.isfinite(pred).all()
    assert pred.requires_grad


def test_model_parameter_count_is_config_driven(cfg):
    model = HeatNetGNO(cfg)
    n = count_parameters(model)
    # hidden 128, encoder 2 + processor 6 + decoder 2: sane CPU-sized network
    assert 100_000 < n < 5_000_000


def test_model_is_deterministic_under_seed(cfg, batch):
    torch.manual_seed(42)
    a = HeatNetGNO(cfg)(batch)
    torch.manual_seed(42)
    b = HeatNetGNO(cfg)(batch)
    assert torch.allclose(a, b)


# --------------------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------------------
def test_lsq_gradient_reproduces_linear_field():
    """A linear field f = a.x + b must be differentiated exactly."""
    g = make_grid_graph(load_config(), nx=9, ny=9, scale_inputs=False)
    pos_x = g.x[:, 0].numpy()
    pos_y = g.x[:, 1].numpy()
    a, b = 3.0, -1.5
    field = torch.from_numpy((a * pos_x + b * pos_y).astype(np.float32))
    grad = lsq_gradient(field, g.edge_index, g.edge_attr, g.x.size(0))
    assert torch.allclose(grad[:, 0], torch.full_like(grad[:, 0], a), atol=1e-3)
    assert torch.allclose(grad[:, 1], torch.full_like(grad[:, 1], b), atol=1e-3)


def test_lsq_divergence_of_linear_flux_is_zero():
    cfg = load_config()
    g = make_grid_graph(cfg, nx=9, ny=9, scale_inputs=False)
    n = g.x.size(0)
    flux = torch.stack([g.x[:, 0] * 2.0, -g.x[:, 1] * 3.0], dim=-1)  # div = 2 - 3 != 0
    div = lsq_divergence(flux, g.edge_index, g.edge_attr, n)
    assert torch.allclose(div, torch.full_like(div, -1.0), atol=1e-3)
    const_flux = torch.stack([torch.full((n,), 5.0), torch.zeros(n)], dim=-1)
    div0 = lsq_divergence(const_flux, g.edge_index, g.edge_attr, n)
    assert torch.allclose(div0, torch.zeros_like(div0), atol=1e-4)


# --------------------------------------------------------------------------------------
# Loss terms
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def loss_fn(cfg) -> HeatNetLoss:
    return HeatNetLoss(cfg)


def test_loss_terms_match_config(loss_fn, cfg):
    assert loss_fn.weights.keys() == cfg.loss.weights.keys()
    assert tuple(LOSS_TERMS) == tuple(cfg.loss.weights.keys())


def test_all_five_terms_finite_and_nonzero_after_warmup(loss_fn, model, batch, cfg):
    pred = model(batch)
    epoch = cfg.loss.warmup_epochs * 2  # all terms active
    out = loss_fn(pred, batch, epoch=epoch)
    assert set(out) == {"total", *LOSS_TERMS}
    for term, value in out.items():
        assert torch.isfinite(value), f"{term} is not finite"
        assert value.item() >= 0, f"{term} negative"
    for term in LOSS_TERMS:
        assert out[term].item() > 0, f"{term} term is exactly zero"


def test_warmup_switches_physics_terms_on(loss_fn, model, batch, cfg):
    pred = model(batch)
    cold = loss_fn(pred, batch, epoch=0)
    warm = loss_fn(pred, batch, epoch=cfg.loss.warmup_epochs)
    for term in ("physics", "boundary", "interface"):
        assert cold[term].item() == 0.0
        assert warm[term].item() > 0.0
    assert cold["data"].item() > 0.0
    assert cold["peak"].item() > 0.0  # peak is NOT a warmup term


def test_each_term_backpropagates_finite_gradients(loss_fn, model, batch, cfg):
    epoch = cfg.loss.warmup_epochs * 2
    for term in LOSS_TERMS:
        model.zero_grad(set_to_none=True)
        pred = model(batch)
        value = loss_fn(pred, batch, epoch=epoch)[term]
        value.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads, f"no gradients for {term}"
        assert all(torch.isfinite(g).all() for g in grads), f"non-finite grad in {term}"
        assert any(g.abs().sum() > 0 for g in grads), f"zero grad for {term}"


def test_total_equals_weighted_sum(loss_fn, model, batch, cfg):
    pred = model(batch)
    epoch = cfg.loss.warmup_epochs * 2
    out = loss_fn(pred, batch, epoch=epoch)
    expected = sum(cfg.loss.weights[t] * out[t] for t in LOSS_TERMS)
    assert math.isclose(out["total"].item(), expected.item(), rel_tol=1e-4)


# --------------------------------------------------------------------------------------
# Gate 5: single-batch overfit < 1% relative L2
# --------------------------------------------------------------------------------------
def test_gate5_single_batch_overfit(cfg, model, batch):
    """Gate 5 (spec/04): one batch, full composite loss, rel L2 < 1%.

    The peak term's constant-magnitude Huber gradient (errors exceed the 2 K
    delta early on) makes the first few hundred steps a slow crawl rather than
    an equilibrium, so the budget allows up to 5000 steps with early exit at
    the gate threshold (typically converges around ~2000-3500, ~0.65%;
    slower on runners whose BLAS threading perturbs the trajectory —
    2500 steps reached only 1.12% in CI, hence the larger budget).
    """
    torch.manual_seed(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=cfg.training.weight_decay)
    loss_fn = HeatNetLoss(cfg)
    epoch = cfg.loss.warmup_epochs * 2  # all five terms active
    rel_l2 = float("inf")
    for _step in range(5000):
        opt.zero_grad(set_to_none=True)
        pred = model(batch)
        out = loss_fn(pred, batch, epoch=epoch)
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.loss.grad_clip_norm)
        opt.step()
        with torch.no_grad():
            t_hat = loss_fn.physical(pred, batch)
            rel_l2 = ((t_hat - batch.y).norm() / batch.y.norm().clamp(min=1e-9)).item()
        if rel_l2 < 0.008:  # margin below the 1% gate threshold
            break
    assert math.isfinite(rel_l2), "overfit diverged (non-finite rel L2)"
    assert rel_l2 < 0.01, f"Gate 5 failed: single-batch rel L2 = {rel_l2:.4f} (need < 1%)"


# --------------------------------------------------------------------------------------
# Physics-residual reporting (full vs data-only ablation evidence)
# --------------------------------------------------------------------------------------
def test_residual_term_means_tracks_physical_violation(cfg, batch):
    """residual_term_means must expose finite per-term violations, and a
    non-physical perturbation of the field must increase them — this is the
    quantity scripts/evaluate.py logs for the physics-informed model vs the
    data-only ablation on held-out cases."""
    loss_fn = HeatNetLoss(cfg)
    truth = residual_term_means(loss_fn.residuals(batch.y, batch))
    assert set(truth) == {"physics", "boundary", "interface"}
    assert all(math.isfinite(v) and v >= 0 for v in truth.values())

    perturbed = batch.y.clone()
    perturbed[::3] += 10.0
    bad = residual_term_means(loss_fn.residuals(perturbed, batch))
    assert bad["physics"] > truth["physics"]
    assert bad["interface"] > truth["interface"]
