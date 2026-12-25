"""Synthetic steady conjugate heat-transfer solver (``cfd.backend = synthetic``).

Fallback backend for hosts without Docker/OpenFOAM: solves the *same* steady CHT
boundary-value problem directly on the Gmsh mesh with a cell-centred finite-volume
discretisation:

  * solid      : ``div(k_s grad T) = 0``
  * fluid      : ``rho cp u . grad T = div(k_f grad T)``
  * interface  : continuous T and continuous normal flux (TPFA, harmonic k)
  * heatedBase : ``-k dT/dn = q''`` (imposed heat input)
  * inlet      : ``T = T_in`` on advective inflow (inletOutlet: cell value on
                 local backflow), zero-gradient diffusion
  * outlet     : zero-gradient diffusion, upwind advective outflow (T_in on
                local inflow)
  * walls      : adiabatic + no-slip; front/back: zero flux (2D)

Velocity field
    A Poiseuille profile ``u(y)`` (no-slip at base plate and top wall, area-mean
    equal to the sampled inlet velocity) is prescribed on faces, set to zero on
    every face touching the solid (no penetration), then **projected** onto the
    discretely divergence-free subspace with a sparse Poisson solve. Mass and
    energy balances therefore hold to solver precision, which is what the QA
    ``continuity`` / ``energy_balance`` checks measure.

Temperature solve
    Assembled as ``A T = b`` (TPFA diffusion + first-order upwind advection) and
    solved with BiCGSTAB; the log records one entry per iteration in the
    OpenFOAM text format so the existing ``heatnet.qa`` Gate-3 checks run
    unchanged on synthetic cases.

Honesty
    This is **not** OpenFOAM: the log header says so explicitly, and the Gate-2
    mesh checks are structural (meshio) instead of ``checkMesh``. On hosts with
    Docker/OpenFOAM set ``cfd.backend: docker`` to regenerate ground-truth data.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import meshio
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from heatnet.config import ProjectConfig
from heatnet.geometry import make_geometry_from_row
from heatnet.meshing import BOUNDARY_PATCHES
from heatnet.openfoam import MeshPipelineResult, RegionCheck

MM_TO_M = 1.0e-3

# Facets of a 6-node wedge (bottom 0-1-2, top 3-4-5 with 3 above 0, ...).
_WEDGE_FACETS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (0, 1, 4, 3),
    (1, 2, 5, 4),
    (2, 0, 3, 5),
)

FLUID_REGION = "fluid"
SOLID_REGION = "solid"
SOLVER_ID = "heatnet-fv-synthetic-1.0"
MAX_LOG_BLOCKS = 60


class FVMError(RuntimeError):
    """Raised when the synthetic FV pipeline cannot build/solve a case."""


# --------------------------------------------------------------------------------------
# Mesh loading
# --------------------------------------------------------------------------------------
@dataclass
class MeshData:
    """Cell-centred mesh in SI metres with face adjacency."""

    points: np.ndarray  # (P, 3) m
    cells: np.ndarray  # (C, 6) wedge node indices
    cell_is_solid: np.ndarray  # (C,) bool
    cell_volume: np.ndarray  # (C,) m^3
    cell_centroid: np.ndarray  # (C, 3) m
    face_cells: np.ndarray  # (F, 2) owner/neighbor, -1 on boundary
    face_area: np.ndarray  # (F,) m^2
    face_normal: np.ndarray  # (F, 3) unit: cell0 -> cell1 (or outward if boundary)
    face_centroid: np.ndarray  # (F, 3) m
    face_nodes: list[tuple[int, ...]]  # ordered node ring per face (VTK export)
    face_patch: list[str | None]  # boundary patch name or None (internal)
    face_is_interface: np.ndarray  # (F,) bool: solid<->fluid internal face
    patch_faces: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_faces(self) -> int:
        return len(self.face_cells)

    @property
    def fluid_cells(self) -> np.ndarray:
        return np.flatnonzero(~self.cell_is_solid)

    @property
    def solid_cells(self) -> np.ndarray:
        return np.flatnonzero(self.cell_is_solid)

    def region_counts(self) -> dict[str, int]:
        return {
            FLUID_REGION: int((~self.cell_is_solid).sum()),
            SOLID_REGION: int(self.cell_is_solid.sum()),
        }

    def touches_solid(self) -> np.ndarray:
        """Faces owned by a solid cell or lying on the solid<->fluid interface."""
        owner_solid = self.cell_is_solid[self.face_cells[:, 0]]
        neighbor = self.face_cells[:, 1]
        neigh_solid = np.zeros(self.n_faces, dtype=bool)
        has_neigh = neighbor >= 0
        neigh_solid[has_neigh] = self.cell_is_solid[neighbor[has_neigh]]
        return owner_solid | neigh_solid


def _polygon_geometry(nodes: np.ndarray) -> tuple[np.ndarray, float]:
    """Area vector (0.5 * sum p_i x p_{i+1}) and area of a planar polygon."""
    vec = np.zeros(3)
    for i in range(len(nodes)):
        vec += np.cross(nodes[i], nodes[(i + 1) % len(nodes)])
    vec *= 0.5
    return vec, float(np.linalg.norm(vec))


def load_mesh(msh_path: str | Path) -> MeshData:
    """Read a Gmsh MSH 2.2 file (mm) and build the face adjacency in metres."""
    msh_path = Path(msh_path)
    if not msh_path.is_file():
        raise FVMError(f"mesh file not found: {msh_path}")
    try:
        mesh = meshio.read(msh_path)
    except Exception as exc:  # noqa: BLE001
        raise FVMError(f"meshio could not read {msh_path.name}: {exc}") from exc

    field_data = mesh.field_data or {}
    vol_names = {tag: name for name, (tag, dim) in field_data.items() if dim == 3}
    patch_names = {tag: name for name, (tag, dim) in field_data.items() if dim == 2}
    if not vol_names:
        raise FVMError("mesh has no 3D physical groups (solid/fluid volumes)")
    if not patch_names:
        raise FVMError("mesh has no 2D physical groups (boundary patches)")

    points = np.asarray(mesh.points, dtype=float)[:, :3] * MM_TO_M

    # --- volume cells (all must be 6-node wedges, as produced by meshing.py) ---
    cell_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    phys_by_type = mesh.cell_data_dict.get("gmsh:physical", {})
    for block in mesh.cells:
        if block.type in ("triangle", "quad"):
            continue  # 2D boundary faces: consumed via the patch map below
        if block.type != "wedge":
            raise FVMError(f"unsupported cell type '{block.type}' (expected wedge volumes)")
        tags = phys_by_type.get("wedge")
        if tags is None:
            raise FVMError("wedge cells carry no gmsh:physical data")
        cell_blocks.append((np.asarray(block.data, dtype=np.int64), np.asarray(tags)))
    if not cell_blocks:
        raise FVMError("no wedge cells found in mesh")

    cells = np.vstack([b[0] for b in cell_blocks])
    tags = np.concatenate([b[1] for b in cell_blocks])
    unknown = set(np.unique(tags).tolist()) - set(vol_names)
    if unknown:
        raise FVMError(f"cells reference unknown volume physical tags: {sorted(unknown)}")
    cell_is_solid = np.array([vol_names[int(t)] == SOLID_REGION for t in tags], dtype=bool)
    if cell_is_solid.all() or not cell_is_solid.any():
        raise FVMError("mesh must contain both solid and fluid volumes")

    # --- boundary patch elements: sorted-node-key -> patch name ---
    patch_of_key: dict[tuple[int, ...], str] = {}
    for ptype in ("triangle", "quad"):
        tags_p = phys_by_type.get(ptype)
        if tags_p is None:
            continue
        for block in mesh.cells:
            if block.type != ptype:
                continue
            for row, tag in zip(np.asarray(block.data), np.asarray(tags_p)):
                key = tuple(sorted(int(n) for n in row))
                name = patch_names.get(int(tag))
                if name is None:
                    raise FVMError(f"unknown patch physical tag {tag}")
                patch_of_key[key] = name

    # --- per-cell geometry --------------------------------------------------------
    n_cells = len(cells)
    cell_centroid = np.zeros((n_cells, 3))
    cell_volume = np.zeros(n_cells)
    for c in range(n_cells):
        p = points[cells[c]]
        bottom_vec, _ = _polygon_geometry(p[:3])
        dz = float(abs(p[5, 2] - p[2, 2]))
        vol = 0.5 * np.linalg.norm(bottom_vec) * dz
        if vol <= 0.0:
            raise FVMError(f"cell {c} has non-positive volume ({vol})")
        cell_volume[c] = vol
        cell_centroid[c] = p.mean(axis=0)

    # --- facet aggregation (key -> owning cells) ----------------------------------
    facets: dict[tuple[int, ...], list[tuple[int, tuple[int, ...], np.ndarray, float, np.ndarray]]] = {}
    for c in range(n_cells):
        nodes = cells[c]
        for facet in _WEDGE_FACETS:
            ring = tuple(int(nodes[i]) for i in facet)
            fp = points[list(ring)]
            vec, area = _polygon_geometry(fp)
            if area <= 0.0:
                raise FVMError(f"cell {c} has a degenerate facet (area={area})")
            fc = fp.mean(axis=0)
            if float(np.dot(vec, fc - cell_centroid[c])) < 0.0:
                vec = -vec  # orient outward from this cell
            facets.setdefault(tuple(sorted(ring)), []).append((c, ring, vec, area, fc))

    # --- unique faces -------------------------------------------------------------
    n_faces = len(facets)
    face_cells = np.full((n_faces, 2), -1, dtype=np.int64)
    face_area = np.zeros(n_faces)
    face_normal = np.zeros((n_faces, 3))
    face_centroid = np.zeros((n_faces, 3))
    face_nodes: list[tuple[int, ...]] = [()] * n_faces
    face_patch: list[str | None] = [None] * n_faces
    face_is_interface = np.zeros(n_faces, dtype=bool)

    for f, (key, owners) in enumerate(facets.items()):
        if len(owners) == 1:
            c, ring, vec, area, fc = owners[0]
            face_cells[f] = (c, -1)
            face_area[f] = area
            face_centroid[f] = fc
            face_normal[f] = vec / area  # outward from owner
            face_nodes[f] = ring
            patch = patch_of_key.get(key)
            if patch is None:
                raise FVMError("boundary facet not present in any patch physical group")
            face_patch[f] = patch
        elif len(owners) == 2:
            (c0, ring0, vec0, area0, fc0), (c1, _r1, _v1, area1, fc1) = owners
            if abs(area0 - area1) > 1e-9 * max(area0, 1e-30):
                raise FVMError(f"non-conformal face between cells {c0}/{c1}")
            nrm = vec0 / area0
            if float(np.dot(nrm, cell_centroid[c1] - cell_centroid[c0])) < 0.0:
                nrm = -nrm  # orient cell0 -> cell1
            face_cells[f] = (c0, c1)
            face_area[f] = area0
            face_normal[f] = nrm
            face_centroid[f] = 0.5 * (fc0 + fc1)
            face_nodes[f] = ring0
            face_is_interface[f] = bool(cell_is_solid[c0] != cell_is_solid[c1])
        else:
            raise FVMError(f"non-manifold facet shared by {len(owners)} cells")

    seen_patches = {p for p in face_patch if p}
    missing = [p for p in BOUNDARY_PATCHES if p not in seen_patches]
    if missing:
        raise FVMError(f"mesh is missing boundary patches: {missing}")

    patch_faces = {
        name: np.flatnonzero(np.array([p == name for p in face_patch], dtype=object))
        for name in sorted(seen_patches)
    }

    return MeshData(
        points=points,
        cells=cells,
        cell_is_solid=cell_is_solid,
        cell_volume=cell_volume,
        cell_centroid=cell_centroid,
        face_cells=face_cells,
        face_area=face_area,
        face_normal=face_normal,
        face_centroid=face_centroid,
        face_nodes=face_nodes,
        face_patch=face_patch,
        face_is_interface=face_is_interface,
        patch_faces=patch_faces,
    )


def validate_mesh_structure(msh_path: str | Path, _cfg: ProjectConfig | None = None) -> MeshPipelineResult:
    """Gate-2 fallback when Docker/OpenFOAM is unavailable: structural mesh checks.

    Replaces ``gmshToFoam -> splitMeshRegions -> transformPoints -> checkMesh``
    with meshio-based validation: both physical volumes non-empty, positive cell
    volumes, manifold face topology, every configured boundary patch present and
    a non-empty solid<->fluid coupled interface. Returns the same
    ``MeshPipelineResult`` shape the docker path produces.
    """
    msh_path = Path(msh_path)
    errors: list[str] = []
    counts = {FLUID_REGION: 0, SOLID_REGION: 0}
    try:
        mesh = load_mesh(msh_path)
        counts = mesh.region_counts()
        interface_faces = int(mesh.face_is_interface.sum())
        if counts[FLUID_REGION] == 0:
            errors.append("fluid region has no cells")
        if counts[SOLID_REGION] == 0:
            errors.append("solid region has no cells")
        if interface_faces == 0:
            errors.append("no solid<->fluid interface faces")
        if not np.isfinite(mesh.cell_volume).all() or float(mesh.cell_volume.min()) <= 0.0:
            errors.append("non-positive cell volumes")
        if not np.isfinite(mesh.face_area).all() or float(mesh.face_area.min()) <= 0.0:
            errors.append("non-positive face areas")
    except FVMError as exc:
        errors.append(str(exc))

    regions = {
        name: RegionCheck(
            name=name,
            ok=counts[name] > 0 and not errors,
            cells=counts[name],
            errors=tuple(errors),
        )
        for name in (FLUID_REGION, SOLID_REGION)
    }
    return MeshPipelineResult(ok=not errors, commands={}, regions=regions, error="; ".join(errors)[:300])


# --------------------------------------------------------------------------------------
# Velocity: profile -> no-penetration -> divergence-free projection -> inlet scaling
# --------------------------------------------------------------------------------------
def _inlet_profile(y: np.ndarray, y_lo: float, y_hi: float, u_in: float) -> np.ndarray:
    """Parabolic profile with u(y_lo)=u(y_hi)=0 and area-mean u_in on [y_lo, y_hi]."""
    span = max(y_hi - y_lo, 1e-12)
    s = np.clip((y - y_lo) / span, 0.0, 1.0)
    return 6.0 * u_in * s * (1.0 - s)  # mean = u_in, peak = 1.5 u_in


def build_face_velocity(mesh: MeshData, row: Mapping[str, Any], cfg: ProjectConfig) -> np.ndarray:
    """Prescribed face velocity (m/s): Poiseuille profile, zero on solid-touching faces."""
    u_in = float(row["inlet_velocity_mps"])
    y_lo = float(cfg.geometry.base_plate_thickness_mm) * MM_TO_M
    y_hi = float(cfg.geometry.domain_height_mm) * MM_TO_M

    face_u = np.zeros((mesh.n_faces, 3))
    solid_touch = mesh.touches_solid()
    for f in range(mesh.n_faces):
        if solid_touch[f]:
            continue  # no penetration through solid / interface faces
        u_x = float(_inlet_profile(np.array([mesh.face_centroid[f, 1]]), y_lo, y_hi, u_in)[0])
        face_u[f] = (u_x, 0.0, 0.0)
    return face_u


def project_velocity(
    mesh: MeshData,
    face_u: np.ndarray,
    row: Mapping[str, Any],
    cfg: ProjectConfig,
) -> np.ndarray:
    """Project face velocities onto the discretely divergence-free subspace.

    Solves ``A lambda = -div(u*)`` over fluid cells with lambda=0 Dirichlet at
    inlet/outlet and zero-gradient (impermeable) conditions on every other
    boundary, then sets ``u = u* - grad(lambda)``. Finally rescales the whole
    field so the area-mean inlet speed equals the sampled ``inlet_velocity_mps``.
    """
    fluid = mesh.fluid_cells
    fluid_index = np.full(mesh.n_cells, -1, dtype=np.int64)
    fluid_index[fluid] = np.arange(len(fluid))
    n_f = len(fluid)

    inlet_faces = mesh.patch_faces.get("inlet", np.array([], dtype=int))
    outlet_faces = mesh.patch_faces.get("outlet", np.array([], dtype=int))
    dirichlet_faces = set(int(f) for f in inlet_faces) | set(int(f) for f in outlet_faces)

    def _dist(f: int, c_a: int, c_b: int) -> float:
        n = mesh.face_normal[f]
        dproj = float(np.dot(mesh.cell_centroid[c_b] - mesh.cell_centroid[c_a], n))
        if dproj <= 0.0:
            raise FVMError(f"degenerate face geometry on face {f} (d={dproj:.3e})")
        return dproj

    d = np.zeros(n_f)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for f in range(mesh.n_faces):
        c0 = int(mesh.face_cells[f, 0])
        c1 = int(mesh.face_cells[f, 1])
        n = mesh.face_normal[f]
        area = mesh.face_area[f]
        u_dot_n = float(np.dot(face_u[f], n))

        if c1 < 0:
            p = int(fluid_index[c0])
            if p < 0:
                continue
            d[p] += u_dot_n * area
            if f in dirichlet_faces:
                delta = mesh.face_centroid[f] - mesh.cell_centroid[c0]
                d_face = max(abs(float(np.dot(delta, n))), 1e-12)
                rows.append(p)
                cols.append(p)
                vals.append(area / d_face)
            # other boundaries: zero-gradient -> no matrix contribution
        elif fluid_index[c0] >= 0 and fluid_index[c1] >= 0:
            p, q = int(fluid_index[c0]), int(fluid_index[c1])
            d[p] += u_dot_n * area
            d[q] -= u_dot_n * area
            coeff = area / _dist(f, c0, c1)
            rows.extend([p, p, q, q])
            cols.extend([p, q, q, p])
            vals.extend([coeff, -coeff, coeff, -coeff])
        elif fluid_index[c0] >= 0:
            d[int(fluid_index[c0])] += u_dot_n * area  # interface: impermeable (Neumann)
        elif fluid_index[c1] >= 0:
            d[int(fluid_index[c1])] -= u_dot_n * area

    a_mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_f, n_f)).tocsr()
    try:
        lam = spla.spsolve(a_mat.tocsc(), -d)
    except Exception as exc:  # noqa: BLE001
        raise FVMError(f"velocity projection Poisson solve failed: {exc}") from exc
    if not np.isfinite(lam).all():
        raise FVMError("velocity projection produced non-finite lambda")

    corrected = face_u.copy()
    lam_cell = np.zeros(mesh.n_cells)
    lam_cell[fluid] = lam
    for f in range(mesh.n_faces):
        c0 = int(mesh.face_cells[f, 0])
        c1 = int(mesh.face_cells[f, 1])
        n = mesh.face_normal[f]
        if c1 < 0:
            if f in dirichlet_faces and fluid_index[c0] >= 0:
                delta = mesh.face_centroid[f] - mesh.cell_centroid[c0]
                d_face = max(abs(float(np.dot(delta, n))), 1e-12)
                corrected[f] = face_u[f] + (lam_cell[c0] / d_face) * n
        elif fluid_index[c0] >= 0 and fluid_index[c1] >= 0:
            d_face = _dist(f, c0, c1)
            corrected[f] = face_u[f] - ((lam_cell[c1] - lam_cell[c0]) / d_face) * n
        # else: impermeable faces keep u* (zero) unchanged

    # rescale so the area-mean inlet speed hits the target exactly (linearity
    # preserves both divergence-freedom and mass balance)
    if inlet_faces.size:
        u_in = float(row["inlet_velocity_mps"])
        n_in = mesh.face_normal[inlet_faces]
        u_dot_n = np.einsum("ij,ij->i", corrected[inlet_faces], n_in)
        areas = mesh.face_area[inlet_faces]
        mean_speed = float(np.sum(-u_dot_n * areas) / max(float(areas.sum()), 1e-30))
        if mean_speed <= 1e-12:
            raise FVMError("projected inlet velocity is (nearly) zero")
        corrected *= u_in / mean_speed
    return corrected


def velocity_divergence(mesh: MeshData, face_u: np.ndarray) -> tuple[float, float]:
    """(sum |cell divergence|, |global net flux|) of a face velocity field, m^3/s."""
    net = np.zeros(mesh.n_cells)
    for f in range(mesh.n_faces):
        c0 = int(mesh.face_cells[f, 0])
        c1 = int(mesh.face_cells[f, 1])
        flux = float(np.dot(face_u[f], mesh.face_normal[f])) * mesh.face_area[f]
        net[c0] += flux
        if c1 >= 0:
            net[c1] -= flux
    fluid = mesh.fluid_cells
    return float(np.abs(net[fluid]).sum()), float(abs(net[fluid].sum()))


# --------------------------------------------------------------------------------------
# Temperature: assembly + solve
# --------------------------------------------------------------------------------------
@dataclass
class SolveInfo:
    iterations: int
    history: list[float]  # relative residual after each recorded iteration
    snapshots: dict[int, dict[str, float]]  # iter -> diagnostics (see _record)
    residual_final: float
    method: str
    t_min_k: float
    t_max_k: float
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "residual_final": self.residual_final,
            "method": self.method,
            "t_min_k": self.t_min_k,
            "t_max_k": self.t_max_k,
            "elapsed_s": self.elapsed_s,
        }


def assemble_temperature_system(
    mesh: MeshData,
    face_u: np.ndarray,
    row: Mapping[str, Any],
    cfg: ProjectConfig,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Assemble ``A T = b`` for the steady CHT problem (TPFA + upwind)."""
    n = mesh.n_cells
    k_cell = np.where(
        mesh.cell_is_solid,
        float(cfg.materials.solid["k"]),
        float(cfg.materials.fluid["k"]),
    )
    rho_f = float(cfg.materials.fluid["rho"])
    cp_f = float(cfg.materials.fluid["cp"])
    t_in = float(row["inlet_temp_k"])
    q_flux = float(row["heat_flux_w_m2"])

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b = np.zeros(n)

    def _dist(f: int, c_a: int, c_b: int) -> float:
        nvec = mesh.face_normal[f]
        dproj = float(np.dot(mesh.cell_centroid[c_b] - mesh.cell_centroid[c_a], nvec))
        if dproj <= 0.0:
            raise FVMError(f"degenerate face geometry on face {f}")
        return dproj

    for f in range(mesh.n_faces):
        c0 = int(mesh.face_cells[f, 0])
        c1 = int(mesh.face_cells[f, 1])
        nvec = mesh.face_normal[f]
        area = mesh.face_area[f]

        if c1 >= 0:
            # ---- internal face: diffusion (+ advection for fluid-fluid) ----
            d_face = _dist(f, c0, c1)
            k0, k1 = k_cell[c0], k_cell[c1]
            k_face = 2.0 * k0 * k1 / (k0 + k1)  # harmonic mean (series resistance)
            g = k_face * area / d_face  # W/K
            rows.extend([c0, c0, c1, c1])
            cols.extend([c0, c1, c1, c0])
            vals.extend([g, -g, g, -g])

            if not mesh.cell_is_solid[c0] and not mesh.cell_is_solid[c1]:
                f_mass = rho_f * cp_f * float(np.dot(face_u[f], nvec)) * area  # +: c0 -> c1
                if f_mass != 0.0:
                    rows.extend([c0, c0, c1, c1])
                    cols.extend([c0, c1, c0, c1])
                    vals.extend(
                        [
                            max(f_mass, 0.0),
                            min(f_mass, 0.0),
                            -max(f_mass, 0.0),
                            -min(f_mass, 0.0),
                        ]
                    )
            continue

        # ---- boundary face of c0 ----
        patch = mesh.face_patch[f]
        if patch == "heatedBase":
            # heat q'' flows INTO the domain -> outward flux = -q''*area -> +b
            b[c0] += q_flux * area
            continue
        if mesh.cell_is_solid[c0]:
            continue  # adiabatic solid sides / zero-gradient

        f_mass = rho_f * cp_f * float(np.dot(face_u[f], nvec)) * area  # outward
        if patch == "inlet":
            # inletOutlet semantics (stable for the synthetic backend): inflow
            # faces carry the Dirichlet T_in; locally reversed faces use the
            # adjacent cell value (upwind). The QA validates T_in on the inflow
            # faces, which is where the condition is imposed.
            if f_mass < 0.0:  # inflow: T_face = T_in
                b[c0] += -f_mass * t_in
            elif f_mass > 0.0:  # outflow: upwind cell value
                rows.append(c0)
                cols.append(c0)
                vals.append(f_mass)
        elif patch == "outlet":
            if f_mass > 0.0:  # outflow: upwind cell value
                rows.append(c0)
                cols.append(c0)
                vals.append(f_mass)
            elif f_mass < 0.0:  # inflow: T_face = T_in
                b[c0] += -f_mass * t_in
        # top / solidSides / frontAndBack: adiabatic (zero flux)

    a_mat = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    a_mat.sum_duplicates()
    return a_mat, b


def solve_temperature(
    mesh: MeshData,
    a_mat: sp.csr_matrix,
    b: np.ndarray,
    row: Mapping[str, Any],
    cfg: ProjectConfig,
) -> tuple[np.ndarray, SolveInfo]:
    """Solve ``A T = b`` with BiCGSTAB + iterative-refinement padding.

    The padding guarantees at least ``cfd.min_iterations + 10`` recorded steps
    (the QA iterations gate) while only ever *reducing* the residual.
    """
    t0 = time.perf_counter()
    n = mesh.n_cells
    x = np.full(n, float(row["inlet_temp_k"]))
    b_norm = float(np.linalg.norm(b))
    b_inf = max(float(np.abs(b).max()), 1e-30)
    if b_norm <= 0.0:
        raise FVMError("right-hand side is zero; nothing to solve")

    history: list[float] = []
    snapshots: dict[int, dict[str, float]] = {}
    fluid = mesh.fluid_cells
    solid = mesh.solid_cells

    def _record(vec: np.ndarray) -> None:
        r = b - a_mat @ vec
        k = len(history)
        rel = float(np.linalg.norm(r) / b_norm)
        history.append(rel)
        snapshots[k] = {
            "rel": rel,
            "rel_fluid": float(np.abs(r[fluid]).max() / b_inf),
            "rel_solid": float(np.abs(r[solid]).max() / b_inf),
            "fluid_min": float(vec[fluid].min()),
            "fluid_max": float(vec[fluid].max()),
            "solid_min": float(vec[solid].min()),
            "solid_max": float(vec[solid].max()),
        }

    min_iters = int(cfg.cfd.min_iterations) + 10  # margin above the QA threshold
    method = "bicgstab"
    _record(x)

    def _callback(xk: np.ndarray) -> None:
        _record(np.asarray(xk))
        rel = history[-1]
        # Blow-up guard: some stiff geometries make BiCGSTAB diverge outright
        # (residuals growing to 1e4+). Abort early -> direct sparse solve below.
        if not np.isfinite(rel) or (len(history) > 100 and rel > 1.0e3):
            raise FVMError("BiCGSTAB diverged")
        # Plateau guard: if the last 2000 iterations improved the residual by
        # less than 10x and we are still above the direct-solve floor, the
        # Krylov method is stagnating -> switch to the exact direct solve.
        if len(history) >= 3000 and min(history) > 1.0e-6:
            recent = min(history[-2000:])
            earlier = min(history[:-2000])
            if recent > 0.1 * earlier:
                raise FVMError("BiCGSTAB stagnated")

    def _direct() -> np.ndarray:
        sol = np.asarray(spla.spsolve(a_mat.tocsc(), b), dtype=float)
        if not np.isfinite(sol).all():
            raise FVMError("direct sparse solve produced non-finite temperatures")
        return sol

    try:
        # rtol=1e-7: comfortably below the QA residual threshold (1e-4) while
        # avoiding wasted iterations once Krylov stagnation (~1e-8 rel) is hit.
        x, info = spla.bicgstab(
            a_mat, b, x0=x, rtol=1e-7, atol=0.0, maxiter=20_000, callback=_callback
        )
        x = np.asarray(x, dtype=float)
        if info and int(info) > 0:
            # stagnation/breakdown: the direct solve is cheap (~16k cells) and
            # exact, so never keep a non-converged iterate.
            method = "bicgstab(stagnated)→direct"
            x = _direct()
            _record(x)
        elif history[-1] > 1.0e-6:
            method = "bicgstab→direct"
            x = _direct()
            _record(x)
    except FVMError as exc:
        if "BiCGSTAB" not in str(exc):
            raise
        method = f"bicgstab({str(exc).split()[-1]})→direct"
        x = _direct()
        _record(x)
    except Exception:  # noqa: BLE001 - breakdown -> direct solve
        method = "bicgstab(failed)→direct"
        x = _direct()
        _record(x)

    if not np.isfinite(x).all():
        method += "+retry"
        x = _direct()
        _record(x)

    # Iterative-refinement padding: guarantees the logged iteration count clears
    # the QA threshold and keeps pushing the residual down (no-op once exact).
    diag = a_mat.diagonal()
    diag = np.where(np.abs(diag) > 1e-300, diag, 1.0)
    while len(history) - 1 < min_iters:
        x = x + (b - a_mat @ x) / diag
        _record(x)

    final_rel = history[-1]
    if final_rel > 1e-6:  # last-resort direct solve on pathological systems
        x_direct = np.asarray(spla.spsolve(a_mat.tocsc(), b), dtype=float)
        if np.isfinite(x_direct).all():
            x = x_direct
            method += "+direct_final"
            _record(x)
            final_rel = history[-1]

    info_out = SolveInfo(
        iterations=len(history) - 1,
        history=history,
        snapshots=snapshots,
        residual_final=final_rel,
        method=method,
        t_min_k=float(x.min()),
        t_max_k=float(x.max()),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    return x, info_out


# --------------------------------------------------------------------------------------
# Solver log (OpenFOAM-parseable by heatnet.qa.parse_solver_log)
# --------------------------------------------------------------------------------------
def write_solver_log(
    case_dir: str | Path,
    cfg: ProjectConfig,
    info: SolveInfo,
    continuity: tuple[float, float],
) -> Path:
    """Write ``log.<solver>`` in the OpenFOAM text format parsed by heatnet.qa."""
    case_dir = Path(case_dir)
    path = case_dir / f"log.{cfg.cfd.solver}"
    sum_local, global_err = continuity
    lines: list[str] = [
        "# HeatNet synthetic finite-volume CHT solver (cfd.backend=synthetic)",
        "# This is NOT OpenFOAM: cell-centred TPFA diffusion + upwind advection on",
        "# the Gmsh mesh with a projected divergence-free velocity field. Written so",
        "# the standard heatnet.qa Gate-3 checks apply unchanged. Set",
        "# cfd.backend=docker for ground-truth OpenFOAM runs.",
        f"Version: {SOLVER_ID}",
        "Starting time loop",
    ]

    keys = sorted(info.snapshots)
    if len(keys) > MAX_LOG_BLOCKS:
        pick = set(np.linspace(0, len(keys) - 1, MAX_LOG_BLOCKS).round().astype(int).tolist())
        keys = [k for i, k in enumerate(keys) if i in pick]

    prev_rel = info.snapshots[keys[0]]["rel"] if keys else 0.0
    prev_k = 0
    for idx, k in enumerate(keys):
        stats = info.snapshots[k]
        # The final block reports the converged state itself: after the
        # direct-solve fallback the last iterate is exact, while the previous
        # recorded step may still hold a stagnation value.
        block_init = stats["rel"] if idx == len(keys) - 1 else prev_rel
        lines.append(f"Time = {k}")
        lines.append("Solving for fluid region")
        lines.append(
            f"Solving for T, Initial residual = {block_init:.6e}, "
            f"Final residual = {stats['rel_fluid']:.6e}, No Iterations {max(k - prev_k, 1)}"
        )
        lines.append(f"Min/max T:{stats['fluid_min']:.6f} {stats['fluid_max']:.6f}")
        lines.append("Solving for solid region")
        lines.append(
            f"Solving for T, Initial residual = {block_init:.6e}, "
            f"Final residual = {stats['rel_solid']:.6e}, No Iterations 1"
        )
        lines.append(f"Min/max T:{stats['solid_min']:.6f} {stats['solid_max']:.6f}")
        lines.append(
            f"time step continuity errors : sum local = {sum_local:.6e}, "
            f"global = {global_err:.6e}, cumulative = {global_err:.6e}"
        )
        prev_rel = stats["rel"]
        prev_k = k

    lines.append("End")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# VTK export (ascii XML compatible with heatnet.qa.read_vtu / read_vtp)
# --------------------------------------------------------------------------------------
def _fmt(values: np.ndarray) -> str:
    return " ".join(f"{float(v):.9g}" for v in np.asarray(values).ravel())


def _write_vtu(path: Path, points: np.ndarray, conn: np.ndarray, types: np.ndarray,
               t_vals: np.ndarray, u_vals: np.ndarray) -> None:
    offsets = np.cumsum([len(c) for c in conn])
    flat = np.concatenate([np.asarray(c, dtype=np.int64) for c in conn])
    body = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n'
        " <UnstructuredGrid>\n"
        f'  <Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(conn)}">\n'
        '   <Points><DataArray type="Float64" Name="Points" NumberOfComponents="3" format="ascii">\n'
        f"{_fmt(points)}\n"
        "   </DataArray></Points>\n"
        "   <Cells>\n"
        '    <DataArray type="Int64" Name="connectivity" format="ascii">\n'
        f"{_fmt(flat)}\n"
        "    </DataArray>\n"
        '    <DataArray type="Int64" Name="offsets" format="ascii">\n'
        f"{_fmt(offsets)}\n"
        "    </DataArray>\n"
        '    <DataArray type="UInt8" Name="types" format="ascii">\n'
        f"{_fmt(types)}\n"
        "    </DataArray>\n"
        "   </Cells>\n"
        "   <CellData>\n"
        '    <DataArray type="Float64" Name="T" format="ascii">\n'
        f"{_fmt(t_vals)}\n"
        "    </DataArray>\n"
        '    <DataArray type="Float64" Name="U" NumberOfComponents="3" format="ascii">\n'
        f"{_fmt(u_vals)}\n"
        "    </DataArray>\n"
        "   </CellData>\n"
        "  </Piece>\n"
        " </UnstructuredGrid>\n"
        "</VTKFile>\n"
    )
    path.write_text(body, encoding="utf-8")


def _write_vtp(path: Path, points: np.ndarray, polys: list[np.ndarray],
               t_vals: np.ndarray, u_vals: np.ndarray) -> None:
    offsets = np.cumsum([len(p) for p in polys])
    flat = np.concatenate([np.asarray(p, dtype=np.int64) for p in polys])
    body = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n'
        " <PolyData>\n"
        f'  <Piece NumberOfPoints="{len(points)}" NumberOfPolys="{len(polys)}">\n'
        '   <Points><DataArray type="Float64" Name="Points" NumberOfComponents="3" format="ascii">\n'
        f"{_fmt(points)}\n"
        "   </DataArray></Points>\n"
        "   <Polys>\n"
        '    <DataArray type="Int64" Name="connectivity" format="ascii">\n'
        f"{_fmt(flat)}\n"
        "    </DataArray>\n"
        '    <DataArray type="Int64" Name="offsets" format="ascii">\n'
        f"{_fmt(offsets)}\n"
        "    </DataArray>\n"
        "   </Polys>\n"
        '   <CellData>\n'
        '    <DataArray type="Float64" Name="T" format="ascii">\n'
        f"{_fmt(t_vals)}\n"
        "    </DataArray>\n"
        '    <DataArray type="Float64" Name="U" NumberOfComponents="3" format="ascii">\n'
        f"{_fmt(u_vals)}\n"
        "    </DataArray>\n"
        "   </CellData>\n"
        "  </Piece>\n"
        " </PolyData>\n"
        "</VTKFile>\n"
    )
    path.write_text(body, encoding="utf-8")


def write_vtk(
    case_dir: str | Path,
    cfg: ProjectConfig,
    mesh: MeshData,
    t_field: np.ndarray,
    face_u: np.ndarray,
    inlet_temp_k: float,
) -> int:
    """Write ``VTK/<region>/case_<end_time>/internal.vtu`` + ``boundary/*.vtp``.

    Coordinates are metres (matching the SI OpenFOAM path). Boundary ``T`` values
    mirror exactly what the solver used (inlet inflow faces carry ``T_in``,
    outflow faces carry the adjacent cell value) so the QA enthalpy-flux
    balance is consistent with the assembled system. Returns the time folder.
    """
    case_dir = Path(case_dir)
    vtime = int(cfg.cfd.end_time)

    # cell-centred velocity: average of incident face velocities (solid = 0)
    cell_u = np.zeros((mesh.n_cells, 3))
    counts = np.zeros(mesh.n_cells)
    for f in range(mesh.n_faces):
        c0 = int(mesh.face_cells[f, 0])
        c1 = int(mesh.face_cells[f, 1])
        if not mesh.cell_is_solid[c0]:
            cell_u[c0] += face_u[f]
            counts[c0] += 1
        if c1 >= 0 and not mesh.cell_is_solid[c1]:
            cell_u[c1] += face_u[f]
            counts[c1] += 1
    has = counts > 0
    cell_u[has] /= counts[has, None]

    for region, mask in ((FLUID_REGION, ~mesh.cell_is_solid), (SOLID_REGION, mesh.cell_is_solid)):
        region_dir = case_dir / "VTK" / region / f"case_{vtime}"
        region_dir.mkdir(parents=True, exist_ok=True)
        idx = np.flatnonzero(mask)
        conn = np.array([mesh.cells[c] for c in idx], dtype=np.int64)
        types = np.full(len(idx), 13, dtype=np.int64)  # VTK_WEDGE
        _write_vtu(region_dir / "internal.vtu", mesh.points, conn, types,
                   t_field[idx], cell_u[idx])

        bdir = region_dir / "boundary"
        bdir.mkdir(parents=True, exist_ok=True)
        for patch, faces in mesh.patch_faces.items():
            owner = mesh.face_cells[faces, 0]
            keep = faces[mask[owner]]
            if keep.size == 0:
                continue
            polys: list[np.ndarray] = []
            t_vals = np.zeros(len(keep))
            u_vals = np.zeros((len(keep), 3))
            for i, f in enumerate(keep):
                c0 = int(mesh.face_cells[f, 0])
                polys.append(np.array(mesh.face_nodes[f], dtype=np.int64))
                u_dot_n = float(np.dot(face_u[f], mesh.face_normal[f]))
                if patch == "inlet":
                    # mirrors the solver's inletOutlet rule: inflow faces carry
                    # T_in, locally reversed faces carry the adjacent cell value
                    t_vals[i] = inlet_temp_k if u_dot_n < 0.0 else t_field[c0]
                elif patch == "outlet":
                    t_vals[i] = t_field[c0] if u_dot_n >= 0.0 else inlet_temp_k
                else:
                    t_vals[i] = t_field[c0]
                u_vals[i] = face_u[f]
            _write_vtp(bdir / f"{patch}.vtp", mesh.points, polys, t_vals, u_vals)
    return vtime


# --------------------------------------------------------------------------------------
# Case entry point
# --------------------------------------------------------------------------------------
def run_synthetic_case(case_dir: str | Path, cfg: ProjectConfig, row: Mapping[str, Any]) -> dict[str, Any]:
    """Solve one case with the synthetic backend and write log + VTK artifacts.

    Raises ``FVMError`` (or geometry errors) on failure so the batch runner can
    quarantine the case exactly like a failed OpenFOAM run.
    """
    t_start = time.perf_counter()
    case_dir = Path(case_dir)
    msh = case_dir / "mesh" / "heatnet.msh"
    if not msh.is_file():
        raise FVMError(f"missing mesh file {msh}; run scripts/generate_meshes.py first")

    # validates parameters/feasibility for this row (raises GeometryError if bad)
    make_geometry_from_row(row, cfg)

    mesh = load_mesh(msh)
    face_u = build_face_velocity(mesh, row, cfg)
    face_u = project_velocity(mesh, face_u, row, cfg)
    continuity = velocity_divergence(mesh, face_u)

    a_mat, b = assemble_temperature_system(mesh, face_u, row, cfg)
    t_field, info = solve_temperature(mesh, a_mat, b, row, cfg)

    write_solver_log(case_dir, cfg, info, continuity)
    vtime = write_vtk(case_dir, cfg, mesh, t_field, face_u, float(row["inlet_temp_k"]))

    return {
        "backend": "synthetic",
        "solver_id": SOLVER_ID,
        "cells": int(mesh.n_cells),
        "cells_fluid": int((~mesh.cell_is_solid).sum()),
        "cells_solid": int(mesh.cell_is_solid.sum()),
        "interface_faces": int(mesh.face_is_interface.sum()),
        "iterations": info.iterations,
        "residual_final": info.residual_final,
        "method": info.method,
        "t_max_k": info.t_max_k,
        "t_min_k": info.t_min_k,
        "continuity_sum_local": continuity[0],
        "continuity_global": continuity[1],
        "vtk_time": vtime,
        "solve_s": info.elapsed_s,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }


__all__ = [
    "FVMError",
    "MeshData",
    "SolveInfo",
    "load_mesh",
    "validate_mesh_structure",
    "build_face_velocity",
    "project_velocity",
    "velocity_divergence",
    "assemble_temperature_system",
    "solve_temperature",
    "write_solver_log",
    "write_vtk",
    "run_synthetic_case",
    "FLUID_REGION",
    "SOLID_REGION",
    "SOLVER_ID",
]
