"""Phase 6: reference baselines (POD-Galerkin, U-Net, FNO).

All three operate on a uniform grid of the rectangular domain (spec 07:
baselines interpolate to a grid, HeatNet does not). Inputs are the design
parameters + solid mask available at *inference* time — no CFD fields are
used as input anywhere (inference must stay CFD-free).

* ``PODBaseline``   — mean field + POD basis (rank from config), coefficients
  predicted by ridge regression from the 7-parameter design vector.
* ``UNetBaseline``  — small encoder/decoder CNN (base channels from config).
* ``FNOBaseline``   — 2D Fourier Neural Operator (modes/width from config).

Predictions are interpolated back onto the mesh nodes so every model is
scored with identical per-case metrics on the identical test split.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import griddata

from heatnet.config import ProjectConfig
from heatnet.graph_build import CaseGraph

# grid resolution: aspect 128/48 = 2.667 = 160 mm / 60 mm exactly, and both
# dims divide by 16 so the U-Net's four pooling stages stay integral
GRID_NX = 128
GRID_NY = 48


# --------------------------------------------------------------------------------------
# Grid conversion
# --------------------------------------------------------------------------------------
@dataclass
class GridSample:
    """One case on the uniform grid."""
    channels: np.ndarray  # (C_in, ny, nx) float32 — inference-time inputs
    target: np.ndarray    # (ny, nx) float32 [K]
    params: np.ndarray    # (7,) normalised design vector


def _param_vector(cfg: ProjectConfig, meta_params: dict[str, float]) -> np.ndarray:
    names = list(cfg.dataset.parameters)
    out = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        spec = cfg.dataset.parameters[name]
        mid = 0.5 * (spec.min + spec.max)
        span = max(spec.max - spec.min, 1e-12)
        out[i] = (float(meta_params.get(name, mid)) - mid) / span
    return out


def graph_to_grid(cfg: ProjectConfig, g: CaseGraph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (channels, target, params) for one case.

    channels: solid mask, normalised coordinates, and broadcast design
    conditions (q'', U_in, T_in, fin geometry) — all known at inference.
    """
    L = float(cfg.geometry.domain_length_mm) * 1e-3
    H = float(cfg.geometry.domain_height_mm) * 1e-3
    names = list(cfg.graph.node_features)
    x_m = g.x[:, names.index("x")].astype(np.float64)
    y_m = g.x[:, names.index("y")].astype(np.float64)
    t = g.y.reshape(-1).astype(np.float64)
    solid = g.x[:, names.index("is_solid")].astype(np.float64)

    gx = (np.arange(GRID_NX) + 0.5) * L / GRID_NX
    gy = (np.arange(GRID_NY) + 0.5) * H / GRID_NY
    gx, gy = np.meshgrid(gx, gy, indexing="xy")  # (ny, nx)
    pts = np.stack([x_m, y_m], axis=1)
    xi = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def interp(values: np.ndarray, method: str = "linear") -> np.ndarray:
        z = griddata(pts, values, xi, method=method)
        if np.isnan(z).any():  # hull-edge safety: nearest fill
            zn = griddata(pts, values, xi, method="nearest")
            z = np.where(np.isnan(z), zn, z)
        return z.reshape(GRID_NY, GRID_NX)

    target = interp(t).astype(np.float32)
    mask = np.round(interp(solid)).astype(np.float32)

    p = _param_vector(cfg, g.meta.get("params", {}))
    pnames = list(cfg.dataset.parameters)

    def const_channel(name: str) -> np.ndarray:
        spec = cfg.dataset.parameters[name]
        mid = 0.5 * (spec.min + spec.max)
        span = max(spec.max - spec.min, 1e-12)
        val = (float(g.meta.get("params", {}).get(name, mid)) - mid) / span
        return np.full((GRID_NY, GRID_NX), val, dtype=np.float32)

    channels = np.stack([
        mask,
        (gx / L).astype(np.float32),
        (gy / H).astype(np.float32),
        const_channel("heat_flux_w_m2"),
        const_channel("inlet_velocity_mps"),
        const_channel("inlet_temp_k"),
        const_channel("fin_height_mm"),
        const_channel("fin_thickness_mm"),
        const_channel("fin_spacing_mm"),
        const_channel("n_fins"),
    ], axis=0)
    assert channels.shape[0] == 10
    assert p.shape[0] == len(pnames)
    return channels, target, p


def grid_to_nodes(grid: np.ndarray, cfg: ProjectConfig, g: CaseGraph) -> np.ndarray:
    """Interpolate a (ny, nx) prediction back to this case's mesh nodes [K]."""
    L = float(cfg.geometry.domain_length_mm) * 1e-3
    H = float(cfg.geometry.domain_height_mm) * 1e-3
    names = list(cfg.graph.node_features)
    x_m = g.x[:, names.index("x")].astype(np.float64)
    y_m = g.x[:, names.index("y")].astype(np.float64)
    gx = (np.arange(GRID_NX) + 0.5) * L / GRID_NX
    gy = (np.arange(GRID_NY) + 0.5) * H / GRID_NY
    gx, gy = np.meshgrid(gx, gy, indexing="xy")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    z = griddata(pts, grid.ravel().astype(np.float64),
                 np.stack([x_m, y_m], axis=1), method="linear")
    if np.isnan(z).any():
        zn = griddata(pts, grid.ravel().astype(np.float64),
                      np.stack([x_m, y_m], axis=1), method="nearest")
        z = np.where(np.isnan(z), zn, z)
    return z.astype(np.float32)


# --------------------------------------------------------------------------------------
# POD baseline
# --------------------------------------------------------------------------------------
class PODBaseline:
    """Mean + POD modes; ridge map from design params to coefficients."""

    def __init__(self, cfg: ProjectConfig):
        self.rank = int(cfg.baselines.pod_rank)
        self.mean: np.ndarray | None = None
        self.basis: np.ndarray | None = None      # (rank, n_pixels)
        self.W: np.ndarray | None = None          # (n_params+1, ridge) -> coeffs
        self.lam = 1e-4                           # ridge (relative to trace)

    def fit(self, params: np.ndarray, targets: np.ndarray) -> "PODBaseline":
        """params (n,7) normalised; targets (n, ny*nx) flattened."""
        self.mean = targets.mean(axis=0)
        X = targets - self.mean
        # economy SVD
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        self.basis = Vt[: self.rank]                       # (rank, pix)
        coeffs = X @ self.basis.T                          # (n, rank)
        A = np.concatenate([params, np.ones((len(params), 1))], axis=1)
        reg = self.lam * np.trace(A.T @ A) / max(A.shape[1], 1)
        self.W = np.linalg.solve(A.T @ A + reg * np.eye(A.shape[1]), A.T @ coeffs)
        return self

    def predict(self, params: np.ndarray) -> np.ndarray:   # (n, pix)
        A = np.concatenate([params, np.ones((len(params), 1))], axis=1)
        coeffs = A @ self.W
        return self.mean[None, :] + coeffs @ self.basis


# --------------------------------------------------------------------------------------
# Grid CNNs
# --------------------------------------------------------------------------------------
class UNetBaseline(nn.Module):
    """4-level U-Net over the (10, 48, 128) input grid."""

    def __init__(self, in_ch: int = 10, base: int = 32):
        super().__init__()
        c = base
        self.enc1 = self._block(in_ch, c)
        self.enc2 = self._block(c, c * 2)
        self.enc3 = self._block(c * 2, c * 4)
        self.enc4 = self._block(c * 4, c * 8)
        self.bottleneck = self._block(c * 8, c * 16)
        self.dec4 = self._block(c * 16 + c * 8, c * 8)
        self.dec3 = self._block(c * 8 + c * 4, c * 4)
        self.dec2 = self._block(c * 4 + c * 2, c * 2)
        self.dec1 = self._block(c * 2 + c, c)
        self.head = nn.Conv2d(c, 1, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    @staticmethod
    def _block(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[-2:]), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[-2:]), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:]), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:]), e1], dim=1))
        return self.head(d1)


class FNOBlock(nn.Module):
    def __init__(self, width: int, modes_h: int, modes_w: int):
        super().__init__()
        self.modes_h = modes_h
        self.modes_w = modes_w
        self.scale = 1.0 / (width * width)
        # complex spectral weights: (in_ch, out_ch, modes_h, modes_w)
        self.w1 = nn.Parameter(
            self.scale * torch.randn(width, width, modes_h, modes_w, dtype=torch.cfloat))
        self.w2 = nn.Parameter(
            self.scale * torch.randn(width, width, modes_h, modes_w, dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.zeros(width))

    @staticmethod
    def _compl_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # a: (batch, c_in, h, w) complex kept modes; b: (c_out, c_in, mh, mw)
        return torch.einsum("bixy,ioxy->boxy", a, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, C, H, W) real
        b, c, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(b, c, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        mh = min(self.modes_h, h)
        mw = min(self.modes_w, w // 2 + 1)
        out_ft[:, :, :mh, :mw] = self._compl_mul(
            x_ft[:, :, :mh, :mw], self.w1[:, :, :mh, :mw])
        out_ft[:, :, -mh:, :mw] = self._compl_mul(
            x_ft[:, :, -mh:, :mw], self.w2[:, :, :mh, :mw])
        x = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")
        return x + self.bias.view(1, -1, 1, 1)


class FNOBaseline(nn.Module):
    """2D FNO: lift -> 4 Fourier layers -> project (modes/width from config)."""

    def __init__(self, in_ch: int = 10, width: int = 32, modes: int = 16):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.blocks = nn.ModuleList(FNOBlock(width, modes, modes) for _ in range(4))
        self.proj = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(),
                                  nn.Conv2d(width, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(x)


# --------------------------------------------------------------------------------------
# Shared training/eval for the grid models
# --------------------------------------------------------------------------------------
def train_grid_model(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, cfg: ProjectConfig,
                     label: str) -> list[float]:
    """Adam + cosine on the training grids; returns per-epoch train loss."""
    t = cfg.training
    opt = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(t.epochs, 1))
    n = X.shape[0]
    bs = max(t.batch_size, 1)
    losses: list[float] = []
    model.train()
    for epoch in range(t.epochs):
        perm = torch.randperm(n)
        total, steps = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            pred = model(X[idx]).squeeze(1)
            loss = F.mse_loss(pred, Y[idx].reshape_as(pred))
            loss.backward()
            opt.step()
            total += float(loss.detach())
            steps += 1
        sched.step()
        losses.append(total / max(steps, 1))
        if epoch % 50 == 0:
            print(f"  [{label}] epoch {epoch:4d} mse {losses[-1]:.4f}")
    return losses


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "GRID_NX", "GRID_NY", "GridSample",
    "graph_to_grid", "grid_to_nodes",
    "PODBaseline", "UNetBaseline", "FNOBaseline", "FNOBlock",
    "train_grid_model", "count_parameters",
]
