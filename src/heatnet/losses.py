"""Phase 5: discrete graph differential operators + the 5-term composite loss.

    L_total = l1*L_data + l2*L_physics + l3*L_boundary + l4*L_interface + l5*L_peak

Operators (mesh-free, work directly on the tensor contract ``[dx, dy,
distance, is_interface]``):

* ``lsq_gradient``   — per-node least-squares gradient from neighbour
  differences (solves the local 2x2 normal equations, Tikhonov-regularised).
* ``lsq_divergence`` — divergence of a node-wise vector field as the trace of
  its least-squares Jacobian.

All scaling constants are derived from ``configs/default.yaml`` (materials,
geometry) or from the batch ground truth (dT scale) — nothing physical is
hardcoded. Operating conditions (q'', T_in) arrive on each graph as the raw
``ops`` tensor attached by the dataset loader, so scaler-normalised input
columns are never mistaken for physical values.

The model predicts the train-standardised temperature; ``HeatNetLoss.physical``
reconstructs Kelvin before any term is evaluated, so every residual — physics
included — is dimensionally honest.

``HeatNetLoss.residuals`` exposes the underlying per-node/per-edge residual
vectors (with masks), which the overfit-gate fixture reuses to synthesise a
ground-truth field that actually satisfies the same discrete system.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from heatnet.config import ProjectConfig, LOSS_TERMS

_EPS = 1e-9

# residual entry keys -> which composite term they belong to
_RESIDUAL_TERMS: dict[str, tuple[str, ...]] = {
    "physics": ("physics_solid", "physics_fluid"),
    "boundary": ("inlet", "base"),
    "interface": ("iface_jump", "iface_flux"),
}


# --------------------------------------------------------------------------------------
# Graph differential operators
# --------------------------------------------------------------------------------------
def lsq_gradient(field: Tensor, edge_index: Tensor, edge_attr: Tensor,
                 n_nodes: int, reg: float = 1e-6) -> Tensor:
    """Least-squares gradient ``[N, 2]`` of a scalar node field.

    For every node i: minimise sum_j w_ij (f_j - f_i - g . d_ij)^2 over the
    directed edges stored with i as source (the dataset stores both
    directions, so each neighbour appears exactly once per centre).
    """
    if field.dim() > 1:
        field = field.reshape(-1)  # accept [N,1] temperature columns
    src, dst = edge_index[0], edge_index[1]
    d = edge_attr[:, 0:2]
    dist = edge_attr[:, 2]
    delta = field[dst] - field[src]
    w = 1.0 / dist.clamp(min=_EPS).pow(2)
    dx, dy = d[:, 0], d[:, 1]

    dtype, device = field.dtype, field.device
    a00 = torch.zeros(n_nodes, dtype=dtype, device=device)
    a01 = torch.zeros_like(a00)
    a11 = torch.zeros_like(a00)
    b0 = torch.zeros_like(a00)
    b1 = torch.zeros_like(a00)

    a00.index_add_(0, src, w * dx * dx)
    a01.index_add_(0, src, w * dx * dy)
    a11.index_add_(0, src, w * dy * dy)
    b0.index_add_(0, src, w * delta * dx)
    b1.index_add_(0, src, w * delta * dy)

    # Tikhonov-regularised 2x2 solve (closed form)
    trace = a00 + a11
    det = a00 * a11 - a01 * a01 + reg * (trace + 1.0)
    g0 = (a11 * b0 - a01 * b1) / det
    g1 = (a00 * b1 - a01 * b0) / det
    return torch.stack([g0, g1], dim=-1)


def lsq_divergence(flux: Tensor, edge_index: Tensor, edge_attr: Tensor,
                   n_nodes: int, reg: float = 1e-6) -> Tensor:
    """Divergence ``[N]`` of a node-wise vector field ``flux [N,2]``."""
    gx_x = lsq_gradient(flux[:, 0], edge_index, edge_attr, n_nodes, reg)[:, 0]
    gy_y = lsq_gradient(flux[:, 1], edge_index, edge_attr, n_nodes, reg)[:, 1]
    return gx_x + gy_y


def _node_index(feature_names: list[str], name: str) -> int:
    return feature_names.index(name)


def _graph_ids(data, n: int) -> Tensor:
    """Per-node graph index; all-zeros for a single unbatched ``Data``."""
    batch_vec = getattr(data, "batch", None)
    if batch_vec is None:
        return torch.zeros(n, dtype=torch.long)
    return batch_vec


def _mean_sq(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``values**2`` over ``mask``; 0 (graph-connected) when empty."""
    if mask.sum() == 0:
        return values.sum() * 0.0
    return values[mask].pow(2).mean()


def residual_term_means(residuals: dict[str, tuple[Tensor, Tensor]]) -> dict[str, float]:
    """Mean-squared residual per composite term (physics/boundary/interface).

    Sums the masked mean squares of each sub-residual, exactly as
    ``HeatNetLoss.composite_terms`` weights them into the total loss, so an
    evaluator can report the *physical violation of a prediction* (e.g. the
    full physics-informed model vs. the data-only ablation) on held-out
    cases alongside relative-L2 and peak-temperature errors. Sub-residuals
    with empty masks contribute 0, matching the training objective.
    """
    return {
        term: float(
            sum(_mean_sq(residuals[key][0], residuals[key][1]) for key in keys).item()
        )
        for term, keys in _RESIDUAL_TERMS.items()
    }


# --------------------------------------------------------------------------------------
# Scales (config + batch derived, never literal constants)
# --------------------------------------------------------------------------------------
def batch_scales(cfg: ProjectConfig, data, t_field: Tensor) -> dict[str, Any]:
    """Characteristic scales that make every residual O(1)."""
    names = list(cfg.graph.node_features)
    is_solid = data.x[:, _node_index(names, "is_solid")] > 0.5

    l_ref = float(cfg.geometry.domain_length_mm) * 1e-3  # m
    k_s = float(cfg.materials.solid["k"])
    k_f = float(cfg.materials.fluid["k"])
    rho = float(cfg.materials.fluid["rho"])
    cp = float(cfg.materials.fluid["cp"])

    t_scale = (t_field.max() - t_field.min()).clamp(min=1.0)
    u_scale = data.u_aux.norm(dim=-1).max().clamp(min=1e-3)

    solid_scale = k_s * t_scale / (l_ref**2)
    fluid_adv = rho * cp * u_scale * t_scale / l_ref
    fluid_diff = k_f * t_scale / (l_ref**2)
    fluid_scale = torch.maximum(fluid_adv, fluid_diff)
    k_ref = max(k_s, k_f)
    flux_scale = k_ref * t_scale / l_ref
    return {
        "t": t_scale,
        "solid": solid_scale.clamp(min=_EPS),
        "fluid": fluid_scale.clamp(min=_EPS),
        "flux": flux_scale.clamp(min=_EPS),
        "is_solid": is_solid,
        "l_ref": l_ref,
        "k_s": k_s,
        "k_f": k_f,
        "rho_cp": rho * cp,
    }


# --------------------------------------------------------------------------------------
# The composite loss
# --------------------------------------------------------------------------------------
class HeatNetLoss(nn.Module):
    """Five-term physics-informed objective with config-driven warmup."""

    def __init__(self, cfg: ProjectConfig):
        super().__init__()
        self.cfg = cfg
        self.weights: dict[str, float] = dict(cfg.loss.weights)
        self.warmup_epochs = int(cfg.loss.warmup_epochs)
        self.warmup_terms = set(cfg.loss.warmup_terms)
        self.top_k = int(cfg.loss.peak_top_k)
        self.huber_delta = float(cfg.loss.huber_delta_k)
        names = list(cfg.graph.node_features)
        self.idx = {
            "is_solid": _node_index(names, "is_solid"),
            "is_inlet": _node_index(names, "is_inlet"),
            "is_heated_base": _node_index(names, "is_heated_base"),
        }

    def lambda_for(self, term: str, epoch: int) -> float:
        """Effective weight of a term at ``epoch`` (smooth linear warmup ramp)."""
        w = float(self.weights.get(term, 0.0))
        if term in self.warmup_terms and self.warmup_epochs > 0:
            if epoch < self.warmup_epochs:
                return 0.0
            ramp = min(1.0, (epoch - self.warmup_epochs + 1) / float(self.warmup_epochs))
            return w * ramp
        return w

    # -- physical reconstruction -----------------------------------------------------
    def physical(self, pred: Tensor, data) -> Tensor:
        """Reconstruct the physical field ``T = t_mean + t_std * pred``.

        The network predicts the train-standardised temperature (otherwise the
        optimiser cannot reach absolute values of ~300 K from a zero-init
        output at the configured learning rate); every loss term — physics
        included — operates on the reconstructed Kelvin field.
        """
        n = pred.size(0)
        ids = _graph_ids(data, n)
        t_mean = getattr(data, "t_mean", None)
        t_std = getattr(data, "t_std", None)
        mu = t_mean[ids] if t_mean is not None else torch.zeros(n, device=pred.device)
        sigma = t_std[ids] if t_std is not None else torch.ones(n, device=pred.device)
        return mu.unsqueeze(-1) + sigma.unsqueeze(-1) * pred

    # -- raw residual vectors --------------------------------------------------------
    def residuals(self, t_phys: Tensor, data) -> dict[str, tuple[Tensor, Tensor]]:
        """Physics/boundary/interface residual vectors and their masks.

        ``t_phys`` must be the PHYSICAL (Kelvin) field, shape ``[N,1]`` or
        ``[N]``. Returns ``{name: (values, mask)}``; the scalar terms are
        ``mean(values[mask]**2)``.
        """
        cfg = self.cfg
        names = list(cfg.graph.node_features)
        n = t_phys.size(0)
        t_flat = t_phys.reshape(-1)
        t = t_phys if t_phys.dim() == 2 else t_phys.unsqueeze(-1)
        scales = batch_scales(cfg, data, data.y)
        ops = data.ops.view(-1, 2)
        graph_of_node = _graph_ids(data, n)
        # Use same-region edges only for interior PDE gradients/divergences so the
        # 9,000x solid/fluid conductivity jump never leaks into lsq_divergence;
        # coupling across the interface is enforced separately by iface_jump/iface_flux.
        edge_mask = data.edge_attr[:, 3] > 0.5
        same_region = ~edge_mask
        sr_edge_index = data.edge_index[:, same_region]
        sr_edge_attr = data.edge_attr[same_region]
        grad_t = lsq_gradient(t, sr_edge_index, sr_edge_attr, n)
        k_s, k_f = scales["k_s"], scales["k_f"]
        is_solid = scales["is_solid"]
        k = torch.where(is_solid,
                        torch.tensor(k_s, dtype=t.dtype, device=t.device),
                        torch.tensor(k_f, dtype=t.dtype, device=t.device))

        out: dict[str, tuple[Tensor, Tensor]] = {}

        # --- physics: solid div(k grad T)=0 ; fluid rho cp u.grad T - div(k grad T)=0
        flux = k.unsqueeze(-1) * grad_t
        div_t = lsq_divergence(flux, sr_edge_index, sr_edge_attr, n)
        out["physics_solid"] = (div_t / scales["solid"], is_solid)
        u_dot_grad = (data.u_aux * grad_t).sum(dim=-1)
        adv = scales["rho_cp"] * u_dot_grad
        out["physics_fluid"] = ((adv - div_t) / scales["fluid"], ~is_solid)

        # --- boundary: inlet Dirichlet + heated-base Neumann (outward normal -y)
        inlet_mask = data.x[:, self.idx["is_inlet"]] > 0.5
        t_in_node = ops[graph_of_node, 1]
        out["inlet"] = ((t_flat - t_in_node) / scales["t"], inlet_mask)

        q_node = ops[graph_of_node, 0]
        base_mask = data.x[:, self.idx["is_heated_base"]] > 0.5
        outward_flux = k_s * grad_t[:, 1]          # -k gradT . n_out, n_out = -y
        out["base"] = ((outward_flux + q_node) / q_node.clamp(min=_EPS), base_mask)

        # --- interface: temperature jump + heat-flux continuity
        # (full-length edge vectors; the mask selects the interface edges)
        src, dst = data.edge_index
        e = data.edge_attr
        n_hat = e[:, 0:2] / e[:, 2].clamp(min=_EPS).unsqueeze(-1)
        jump = (t_flat[src] - t_flat[dst]) / scales["t"]
        flux_src = k[src] * (grad_t[src] * n_hat).sum(dim=-1)
        flux_dst = k[dst] * (grad_t[dst] * n_hat).sum(dim=-1)
        flux_jump = (flux_src - flux_dst) / scales["flux"]
        out["iface_jump"] = (jump, edge_mask)
        out["iface_flux"] = (flux_jump, edge_mask)

        return out

    # -- individual terms ------------------------------------------------------------
    def data_loss(self, pred: Tensor, data) -> Tensor:
        t = self.physical(pred, data)
        y = data.y
        t_scale = (y.max() - y.min()).clamp(min=1.0)
        rel = (t - y).norm() / y.norm().clamp(min=_EPS)
        mse = F.mse_loss(t, y) / t_scale.pow(2)
        return rel + mse

    def peak_loss(self, pred: Tensor, data, epoch: int) -> Tensor:
        if self.lambda_for("peak", epoch) == 0.0:
            return pred.sum() * 0.0
        t = self.physical(pred, data)
        delta = self.huber_delta
        batch = _graph_ids(data, pred.size(0))
        n_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
        peak_terms = []
        topk_terms = []
        for g in range(n_graphs):
            mask = batch == g
            p = t.squeeze(-1)[mask]
            y = data.y.squeeze(-1)[mask]
            peak_terms.append(F.huber_loss(p.max(), y.max(), delta=delta))
            k = min(self.top_k, y.numel())
            top_idx = torch.topk(y, k).indices
            topk_terms.append(F.huber_loss(p[top_idx], y[top_idx], delta=delta).mean())
        if not peak_terms:
            return pred.sum() * 0.0
        return torch.stack(peak_terms).mean() + torch.stack(topk_terms).mean()

    def composite_terms(self, pred: Tensor, data, epoch: int) -> dict[str, Tensor]:
        """The five raw (unweighted) term values."""
        terms: dict[str, Tensor] = {"data": self.data_loss(pred, data)}
        active_res = [
            term for term in ("physics", "boundary", "interface")
            if self.lambda_for(term, epoch) != 0.0
        ]
        if active_res:
            t_phys = self.physical(pred, data)
            res = self.residuals(t_phys, data)
            for term in ("physics", "boundary", "interface"):
                if term in active_res:
                    terms[term] = sum(_mean_sq(res[k][0], res[k][1]) for k in _RESIDUAL_TERMS[term])
                else:
                    terms[term] = pred.sum() * 0.0
        else:
            zero = pred.sum() * 0.0
            for term in ("physics", "boundary", "interface"):
                terms[term] = zero
        terms["peak"] = self.peak_loss(pred, data, epoch)
        return terms

    def forward(self, pred: Tensor, data, epoch: int = 0) -> dict[str, Tensor]:
        terms = self.composite_terms(pred, data, epoch)
        total = sum(self.lambda_for(t, epoch) * v for t, v in terms.items())
        out: dict[str, Tensor] = {"total": total}
        out.update(terms)
        return out


def loss_terms() -> tuple[str, ...]:
    return LOSS_TERMS


__all__ = [
    "HeatNetLoss",
    "lsq_gradient",
    "lsq_divergence",
    "batch_scales",
    "loss_terms",
    "residual_term_means",
]
