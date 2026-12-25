"""Phase 4: mesh-to-graph conversion (VTK + Gmsh mesh -> per-case tensors).

Implements the tensor contract of ``spec/07-architecture.md``:

=====================  ==========================================
``x``                  ``[N, F_node]`` node features, order defined
                       by ``graph.node_features`` in the config
``edge_index``         ``[2, E]`` undirected (bidirectional) cell-face
                       adjacency across solid, fluid, interface
``edge_attr``          ``[E, 4]`` ``(dx, dy, distance, is_interface)``
``y``                  ``[N, 1]`` ground-truth cell temperature ``T`` [K]
``u_aux``              ``[N, 2]`` velocity ``(u_x, u_y)`` [m/s], 0 in solid
``t_max``              ``[1]`` scalar peak temperature [K]
``hot_spot_index``     ``[1]`` node index of the hottest cell
=====================  ==========================================

Cells (control volumes) are the graph nodes; internal mesh faces are the
edges. Boundary patches are encoded as cell-level flags (a cell "touches" a
patch if one of its faces lies on it). The graph is stored per case in a
single compressed HDF5 file (``paths.graphs``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np

from heatnet.config import ProjectConfig
from heatnet.fvm import load_mesh
from heatnet.qa import read_vtu

MM_TO_M = 1.0e-3

# Physical wall patches that carry no-slip/adiabatic wall physics. frontAndBack
# is the 2D truncation (empty patch), not a physical wall, so it is excluded.
WALL_PATCHES = ("top", "solidSides")

CONTINUOUS_NODE_FEATURES = (
    "x",
    "y",
    "k",
    "fin_height_mm",
    "fin_thickness_mm",
    "fin_spacing_mm",
    "n_fins",
    "inlet_velocity_mps",
    "heat_flux_w_m2",
    "inlet_temp_k",
)


class GraphBuildError(RuntimeError):
    """Raised when a solved case cannot be converted into a graph."""


@dataclass
class CaseGraph:
    """Raw (un-normalised) tensors for one case, numpy arrays."""

    case_id: str
    x: np.ndarray  # (N, F_node) float32
    edge_index: np.ndarray  # (2, E) int64, both directions stored
    edge_attr: np.ndarray  # (E, 4) float32
    y: np.ndarray  # (N, 1) float32 [K]
    u_aux: np.ndarray  # (N, 2) float32 [m/s]
    t_max: np.ndarray  # (1,) float32 [K]
    hot_spot_index: np.ndarray  # (1,) int64
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])


def _cell_patch_flags(mesh) -> dict[str, np.ndarray]:
    """Cell-level boundary flags: 1.0 when the cell touches the patch."""
    n = mesh.n_cells
    flags = {name: np.zeros(n, dtype=np.float32) for name in
             ("is_inlet", "is_heated_base", "is_wall")}
    owner_patch: dict[str, list[int]] = {"is_inlet": [], "is_heated_base": [], "is_wall": []}
    for f, patch in enumerate(mesh.face_patch):
        if patch is None:
            continue
        if patch == "inlet":
            owner_patch["is_inlet"].append(f)
        elif patch == "heatedBase":
            owner_patch["is_heated_base"].append(f)
        elif patch in WALL_PATCHES:
            owner_patch["is_wall"].append(f)
    for key, faces in owner_patch.items():
        if not faces:
            continue
        cells = mesh.face_cells[np.asarray(faces, dtype=np.int64), 0]
        flags[key][cells] = 1.0
    return flags


def build_case_graph(cfg: ProjectConfig, case_dir: str | Path, row: Mapping[str, Any]) -> CaseGraph:
    """Convert one solved case (mesh + VTK fields) into graph tensors.

    Raises:
        GraphBuildError: missing/invalid artifacts or non-finite fields.
    """
    case_dir = Path(case_dir)
    msh = case_dir / "mesh" / "heatnet.msh"
    if not msh.is_file():
        raise GraphBuildError(f"{row.get('case_id')}: missing {msh}")
    try:
        mesh = load_mesh(msh)
    except Exception as exc:  # noqa: BLE001
        raise GraphBuildError(f"{row.get('case_id')}: mesh load failed: {exc}") from exc

    # --- ground-truth fields from the VTK export (SI metres, Kelvin) ---
    vtime = int(cfg.cfd.end_time)
    t_field = np.zeros(mesh.n_cells, dtype=np.float64)
    u_field = np.zeros((mesh.n_cells, 3), dtype=np.float64)
    for region, mask in (("fluid", ~mesh.cell_is_solid), ("solid", mesh.cell_is_solid)):
        vtu = case_dir / "VTK" / region / f"case_{vtime}" / "internal.vtu"
        if not vtu.is_file():
            raise GraphBuildError(f"{row.get('case_id')}: missing {vtu}")
        data = read_vtu(vtu)
        t = np.asarray(data["cell"]["T"], dtype=np.float64)
        u = np.asarray(data["cell"]["U"], dtype=np.float64)
        if u.ndim == 1:
            u = u.reshape(-1, 1)
        idx = np.flatnonzero(mask)
        if len(t) != len(idx):
            raise GraphBuildError(
                f"{row.get('case_id')}: VTK cell count {len(t)} != mesh region count {len(idx)}"
            )
        t_field[idx] = t
        u_field[idx, : u.shape[1]] = u[:, :3]

    if not (np.isfinite(t_field).all() and np.isfinite(u_field).all()):
        raise GraphBuildError(f"{row.get('case_id')}: non-finite T/U in VTK fields")

    # --- shared mesh -> tensors path (used by both builders) -----------------------
    x, edge_index, edge_attr, base_meta = _mesh_tensors(cfg, mesh, row)
    n = x.shape[0]

    # --- targets ----------------------------------------------------------------
    y = t_field.astype(np.float32).reshape(n, 1)
    u_aux = u_field[:, :2].astype(np.float32)
    # solid cells have no flow by definition
    u_aux[mesh.cell_is_solid] = 0.0
    hot = int(np.argmax(t_field))
    t_max = np.array([float(t_field.max())], dtype=np.float32)

    meta = {
        **base_meta,
        "case_id": str(row["case_id"]),
        "geometry_family": str(row.get("geometry_family", "")),
        "selection_group": str(row.get("selection_group", "")),
        "t_max_k": float(t_max[0]),
        "params": _row_params(cfg, row),
    }
    return CaseGraph(
        case_id=str(row["case_id"]),
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        u_aux=u_aux,
        t_max=t_max,
        hot_spot_index=np.array([hot], dtype=np.int64),
        meta=meta,
    )


def build_inference_graph(cfg: ProjectConfig, case_dir: str | Path,
                          row: Mapping[str, Any]) -> CaseGraph:
    """Mesh-only graph for CFD-free inference (design screening).

    Same tensor contract as :func:`build_case_graph` for ``x`` /
    ``edge_index`` / ``edge_attr``; targets are placeholders (zeros) because
    no VTK/CFD output exists or is needed at prediction time.
    """
    case_dir = Path(case_dir)
    msh = case_dir / "mesh" / "heatnet.msh"
    if not msh.is_file():
        raise GraphBuildError(f"{row.get('case_id')}: missing {msh}")
    try:
        mesh = load_mesh(msh)
    except Exception as exc:  # noqa: BLE001
        raise GraphBuildError(f"{row.get('case_id')}: mesh load failed: {exc}") from exc

    x, edge_index, edge_attr, base_meta = _mesh_tensors(cfg, mesh, row)
    n = x.shape[0]
    meta = {
        **base_meta,
        "case_id": str(row["case_id"]),
        "geometry_family": str(row.get("geometry_family", "")),
        "selection_group": str(row.get("selection_group", "")),
        "params": _row_params(cfg, row),
        "inference_only": True,
    }
    return CaseGraph(
        case_id=str(row["case_id"]),
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=np.zeros((n, 1), dtype=np.float32),
        u_aux=np.zeros((n, 2), dtype=np.float32),
        t_max=np.array([np.nan], dtype=np.float32),
        hot_spot_index=np.array([0], dtype=np.int64),
        meta=meta,
    )


def _row_params(cfg: ProjectConfig, row: Mapping[str, Any]) -> dict[str, float]:
    return {name: float(row[name]) for name in cfg.dataset.parameters}


def _mesh_tensors(cfg: ProjectConfig, mesh, row: Mapping[str, Any]
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Node features + bidirectional face edges from a loaded mesh."""
    n = mesh.n_cells
    centroid = mesh.cell_centroid
    x_mm = centroid[:, 0] / MM_TO_M
    y_mm = centroid[:, 1] / MM_TO_M
    is_solid = mesh.cell_is_solid.astype(np.float32)
    is_fluid = (~mesh.cell_is_solid).astype(np.float32)
    k = np.where(mesh.cell_is_solid,
                 float(cfg.materials.solid["k"]),
                 float(cfg.materials.fluid["k"])).astype(np.float32)
    flags = _cell_patch_flags(mesh)

    params = _row_params(cfg, row)
    per_feature: dict[str, np.ndarray] = {
        "x": x_mm.astype(np.float32),
        "y": y_mm.astype(np.float32),
        "is_solid": is_solid,
        "is_fluid": is_fluid,
        "k": k,
        "is_inlet": flags["is_inlet"],
        "is_heated_base": flags["is_heated_base"],
        "is_wall": flags["is_wall"],
        "fin_height_mm": np.full(n, params["fin_height_mm"], dtype=np.float32),
        "fin_thickness_mm": np.full(n, params["fin_thickness_mm"], dtype=np.float32),
        "fin_spacing_mm": np.full(n, params["fin_spacing_mm"], dtype=np.float32),
        "n_fins": np.full(n, params["n_fins"], dtype=np.float32),
        "inlet_velocity_mps": np.full(n, params["inlet_velocity_mps"], dtype=np.float32),
        "heat_flux_w_m2": np.full(n, params["heat_flux_w_m2"], dtype=np.float32),
        "inlet_temp_k": np.full(n, params["inlet_temp_k"], dtype=np.float32),
    }
    expected = list(cfg.graph.node_features)
    missing = [f for f in expected if f not in per_feature]
    if missing:
        raise GraphBuildError(f"node feature builder missing {missing}")
    x = np.stack([per_feature[f] for f in expected], axis=1).astype(np.float32)

    # --- edges: internal faces, stored bidirectionally (undirected contract) ---
    internal = np.flatnonzero(mesh.face_cells[:, 1] >= 0)
    if internal.size == 0:
        raise GraphBuildError(f"{row.get('case_id')}: mesh has no internal faces")
    c0 = mesh.face_cells[internal, 0]
    c1 = mesh.face_cells[internal, 1]
    d = mesh.cell_centroid[c1] - mesh.cell_centroid[c0]
    dx, dy = d[:, 0].astype(np.float32), d[:, 1].astype(np.float32)
    dist = np.linalg.norm(d, axis=1).astype(np.float32)
    is_iface = mesh.face_is_interface[internal].astype(np.float32)

    fwd = np.stack([c0, c1])
    rev = np.stack([c1, c0])
    edge_index = np.concatenate([fwd, rev], axis=1).astype(np.int64)
    edge_attr = np.concatenate(
        [
            np.stack([dx, dy, dist, is_iface], axis=1),
            np.stack([-dx, -dy, dist, is_iface], axis=1),
        ],
        axis=0,
    ).astype(np.float32)

    interface_edges = int((is_iface > 0).sum())
    if interface_edges == 0:
        raise GraphBuildError(f"{row.get('case_id')}: no interface edges in graph")

    base_meta = {
        "n_nodes": n,
        "n_edges": int(edge_index.shape[1]),
        "interface_edges": interface_edges,
    }
    return x, edge_index, edge_attr, base_meta


# --------------------------------------------------------------------------------------
# HDF5 store
# --------------------------------------------------------------------------------------
def write_graphs_h5(graphs: list[CaseGraph], path: str | Path, cfg: ProjectConfig) -> Path:
    """Write all case graphs into one compressed HDF5 file with a case index."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as fh:
        fh.attrs["config_hash"] = cfg.config_hash()
        fh.attrs["seed"] = int(cfg.seed)
        fh.attrs["node_features"] = ",".join(cfg.graph.node_features)
        fh.attrs["edge_features"] = ",".join(cfg.graph.edge_features)
        fh.attrs["target"] = cfg.graph.target
        index = []
        for g in graphs:
            grp = fh.create_group(g.case_id)
            grp.create_dataset("x", data=g.x, compression="gzip", compression_opts=4)
            grp.create_dataset("edge_index", data=g.edge_index, compression="gzip", compression_opts=4)
            grp.create_dataset("edge_attr", data=g.edge_attr, compression="gzip", compression_opts=4)
            grp.create_dataset("y", data=g.y, compression="gzip", compression_opts=4)
            grp.create_dataset("u_aux", data=g.u_aux, compression="gzip", compression_opts=4)
            grp.create_dataset("t_max", data=g.t_max)
            grp.create_dataset("hot_spot_index", data=g.hot_spot_index)
            for key, value in g.meta.items():
                if key == "params":
                    continue
                grp.attrs[key] = value
            for key, value in g.meta.get("params", {}).items():
                grp.attrs[f"param_{key}"] = float(value)
            index.append(g.case_id)
        fh.create_dataset("case_ids", data=np.array(index, dtype="S"))
    return path


def read_case_ids(path: str | Path) -> list[str]:
    with h5py.File(path, "r") as fh:
        return [cid.decode() for cid in fh["case_ids"][()]]


def load_case_graph(path: str | Path, case_id: str) -> CaseGraph:
    """Read one case back from the HDF5 store."""
    with h5py.File(path, "r") as fh:
        if case_id not in fh:
            raise KeyError(f"case {case_id} not in {path}")
        grp = fh[case_id]
        meta = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in grp.attrs.items()}
        params = {
            k[len("param_"):]: float(v) for k, v in grp.attrs.items() if k.startswith("param_")
        }
        meta["params"] = params
        return CaseGraph(
            case_id=case_id,
            x=grp["x"][()],
            edge_index=grp["edge_index"][()],
            edge_attr=grp["edge_attr"][()],
            y=grp["y"][()],
            u_aux=grp["u_aux"][()],
            t_max=grp["t_max"][()],
            hot_spot_index=grp["hot_spot_index"][()],
            meta=meta,
        )


__all__ = [
    "CaseGraph",
    "GraphBuildError",
    "CONTINUOUS_NODE_FEATURES",
    "build_case_graph",
    "build_inference_graph",
    "write_graphs_h5",
    "read_case_ids",
    "load_case_graph",
]
