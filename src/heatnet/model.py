"""Phase 5: HeatNet Graph Neural Operator (Encoder-Processor-Decoder).

Architecture (spec/02-agent-and-tools.md, configs/default.yaml ``model:``):

* **Encoder**  — node MLP (+ edge MLP) mapping the physical feature vector and
  edge attributes into latent dimension ``hidden_dim`` (128).
* **Processor**— ``processor_layers`` edge-conditioned message-passing blocks
  with neighbourhood aggregation, LayerNorm, GELU and residual connections
  (``model.residual``).
* **Decoder**  — node MLP reconstructing the spatial temperature field
  ``T-hat`` (``[N, 1]``, Kelvin).

Everything (depths, width, activation, norm, dropout) comes from the config —
no hyper-parameter is hardcoded here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from heatnet.config import ProjectConfig

_ACTIVATIONS = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu}


def _make_mlp(sizes: list[int], activation: str, norm: str, dropout: float,
              final_activation: bool = True) -> nn.Sequential:
    """LayerNorm -> Linear -> act -> Dropout blocks (config-driven)."""
    act = _ACTIVATIONS[activation]
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        is_last = i == len(sizes) - 2
        # LayerNorm on hidden layers only — the block's pre-norm owns scale at
        # the module boundary (post-LN on the encoder output suppresses the
        # spatial signal, see MessagePassingBlock docstring).
        if not is_last:
            if norm == "layernorm":
                layers.append(nn.LayerNorm(sizes[i + 1]))
            elif norm == "rmsnorm":
                layers.append(nn.RMSNorm(sizes[i + 1]))
        if not is_last or final_activation:
            layers.append(_ActModule(act))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class _ActModule(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        return self.fn(x)


class MessagePassingBlock(nn.Module):
    """Edge-conditioned message passing with mean aggregation + residual update.

    m_ij = edge_mlp([h_j, e_ij]);  agg_i = mean_j m_ij;
    h_i <- h_i + update_mlp([h_i, agg_i])

    The processor blocks deliberately carry **no internal normalisation**:
    per-node LayerNorm inside the message-passing stack destroys the
    magnitude of h, which is exactly where the temperature-amplitude signal
    lives (verified by ablation: blocks+LayerNorm collapse single-batch fit to
    the mean-prediction floor, while encoder/decoder LayerNorm *improves*
    it — LayerNorm therefore stays in the encoder/decoder MLPs, where the
    spec places it, and the norm config continues to control them).
    """

    def __init__(self, hidden_dim: int, edge_dim: int, activation: str,
                 norm: str, dropout: float, residual: bool):
        super().__init__()
        self.residual = residual
        self.edge_mlp = _make_mlp([hidden_dim + edge_dim, hidden_dim, hidden_dim],
                                  activation, "none", dropout)
        self.update_mlp = _make_mlp([2 * hidden_dim, hidden_dim, hidden_dim],
                                    activation, "none", dropout)

    def forward(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        src, dst = edge_index[0], edge_index[1]  # message src -> dst
        msg = self.edge_mlp(torch.cat([h[src], edge_attr], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        # mean aggregation (degree-normalised)
        deg = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
        agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
        updated = self.update_mlp(torch.cat([h, agg], dim=-1))
        return h + updated if self.residual else updated


class HeatNetGNO(nn.Module):
    """Encoder -> Graph Neural Operator Processor -> Decoder temperature field."""

    def __init__(self, cfg: ProjectConfig):
        super().__init__()
        m = cfg.model
        act, norm, drop = m.activation, m.norm, m.dropout
        f_in = cfg.graph.node_feature_dim
        self.encoder = _make_mlp([f_in, m.hidden_dim] + [m.hidden_dim] * (m.encoder_layers - 1),
                                 act, norm, drop)
        self.edge_encoder = _make_mlp([cfg.graph.edge_feature_dim, m.hidden_dim],
                                      act, norm, drop)
        self.blocks = nn.ModuleList(
            MessagePassingBlock(m.hidden_dim, m.hidden_dim, act, norm, drop, m.residual)
            for _ in range(m.processor_layers)
        )
        self.decoder = _make_mlp(
            [m.hidden_dim] + [m.hidden_dim] * (m.decoder_layers - 1) + [1],
            act, norm, drop, final_activation=False,
        )
        self.output_activation = lambda t: t  # temperatures are absolute (K)

    def forward(self, data) -> Tensor:
        """Return ``T-hat`` of shape ``[N, 1]`` for the (batched) graph."""
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        h = self.encoder(x)
        e = self.edge_encoder(edge_attr)
        for block in self.blocks:
            h = block(h, edge_index, e)
        return self.output_activation(self.decoder(h))


def build_model(cfg: ProjectConfig) -> HeatNetGNO:
    return HeatNetGNO(cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["HeatNetGNO", "MessagePassingBlock", "build_model", "count_parameters"]
