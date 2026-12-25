"""Gmsh-based parametric mesh generator for 2D conjugate heat transfer cases.

Produces a one-cell-thick extruded prism mesh in Gmsh MSH 2.2 format that
``gmshToFoam`` converts directly into an OpenFOAM polyMesh with:

  * cellZones ``solid`` and ``fluid`` (from physical volumes)
  * boundary patches ``inlet``, ``outlet``, ``top``, ``heatedBase``, ``solidSides`` and
    ``frontAndBack`` (from physical surfaces)

The lateral faces between the solid and fluid volumes are left as interior faces;
``splitMeshRegions -cellZones`` later turns them into ``solid_to_fluid`` / ``fluid_to_solid``
mapped wall patches.

Requires the Gmsh Python API (``pip install gmsh``). Docker/OpenFOAM are not needed here.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from heatnet.config import MeshingSettings
from heatnet.geometry import FinArrayGeometry

# Physical names shared with the OpenFOAM conversion/case setup.
SOLID_ZONE = "solid"
FLUID_ZONE = "fluid"
BOUNDARY_PATCHES: tuple[str, ...] = ("inlet", "outlet", "top", "heatedBase", "solidSides", "frontAndBack")
EMPTY_PATCH = "frontAndBack"

_BBOX_TOL_MM = 1e-3


class MeshGenerationError(RuntimeError):
    """Raised when Gmsh cannot build, mesh or classify a geometry."""


@dataclass(frozen=True)
class MeshStats:
    cells_total: int
    cells_fluid: int
    cells_solid: int
    nodes: int
    all_prisms: bool
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _approx(a: float, b: float, rtol: float = 1e-4, atol: float = 1e-3) -> bool:
    return abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


def _classify_boundary_faces(gmsh: Any, geom: FinArrayGeometry) -> dict[str, list[int]]:
    """Assign every outer boundary surface to a patch; interior interface faces are skipped."""
    L, H, tb, dz = geom.domain_length, geom.domain_height, geom.base_thickness, geom.depth
    tol = _BBOX_TOL_MM
    groups: dict[str, list[int]] = {name: [] for name in BOUNDARY_PATCHES}

    for dim, tag in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        z_extent = zmax - zmin
        if z_extent <= tol:
            # Bottom (z=0) or top (z=depth) copy of a meshed surface: empty front/back.
            groups["frontAndBack"].append(tag)
        elif xmax <= tol and ymin >= tb - tol:
            groups["inlet"].append(tag)
        elif xmin >= L - tol and ymin >= tb - tol:
            groups["outlet"].append(tag)
        elif ymin >= H - tol:
            groups["top"].append(tag)
        elif ymax <= tol:
            groups["heatedBase"].append(tag)
        elif (xmax <= tol or xmin >= L - tol) and ymax <= tb + tol:
            groups["solidSides"].append(tag)
        else:
            # Lateral solid-fluid interface face: keep as an interior face of the combined mesh.
            continue

    missing = [name for name, tags in groups.items() if not tags]
    if missing:
        raise MeshGenerationError(f"failed to classify boundary patches: {missing}")
    return groups


def generate_mesh(
    geometry: FinArrayGeometry,
    meshing: MeshingSettings,
    msh_path: str | Path,
    *,
    element_size_mm: float | None = None,
    interface_refinement_mm: float | None = None,
    verbose: bool = False,
) -> MeshStats:
    """Mesh ``geometry`` with Gmsh and write an OpenFOAM-ready MSH 2.2 file.

    ``element_size_mm`` / ``interface_refinement_mm`` override the config values (used by the
    mesh-independence study).
    """
    try:
        from heatnet.env import ensure_local_libs

        ensure_local_libs()  # no-root hosts: preload locally extracted libGLU/libOpenGL
        import gmsh
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MeshGenerationError("gmsh Python API is not installed (pip install gmsh)") from exc

    msh_path = Path(msh_path)
    msh_path.parent.mkdir(parents=True, exist_ok=True)

    size_max = float(element_size_mm if element_size_mm is not None else meshing.element_size_mm)
    size_min = float(
        interface_refinement_mm if interface_refinement_mm is not None else meshing.interface_refinement_mm
    )
    if not (0 < size_min <= size_max):
        raise MeshGenerationError(f"invalid mesh sizes: size_min={size_min}, size_max={size_max}")

    L, H, tb, dz = geometry.domain_length, geometry.domain_height, geometry.base_thickness, geometry.depth
    t0 = time.perf_counter()

    if getattr(gmsh, "isInitialized", lambda: False)():
        gmsh.finalize()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("heatnet")
        occ = gmsh.model.occ

        # --- 2D geometry ------------------------------------------------------------------
        domain = occ.addRectangle(0.0, 0.0, 0.0, L, H)
        base = occ.addRectangle(0.0, 0.0, 0.0, geometry.base_rect[2], geometry.base_rect[3])
        fin_tags = [
            occ.addRectangle(x0, y0, 0.0, x1 - x0, y1 - y0) for (x0, y0, x1, y1) in geometry.fin_rects
        ]
        solid, _ = occ.fuse([(2, base)], [(2, tag) for tag in fin_tags])
        occ.cut([(2, domain)], solid, removeTool=False)
        occ.synchronize()

        solid_area = geometry.solid_area
        solid_surfaces: list[int] = []
        fluid_surfaces: list[int] = []
        for dim, tag in gmsh.model.getEntities(2):
            area = occ.getMass(dim, tag)
            if _approx(area, solid_area):
                solid_surfaces.append(tag)
            else:
                fluid_surfaces.append(tag)
        if len(solid_surfaces) != 1 or len(fluid_surfaces) != 1:
            raise MeshGenerationError(
                f"expected one solid and one fluid surface, got solid={solid_surfaces}, fluid={fluid_surfaces}"
            )

        # --- Mesh size field: refine near all solid boundaries / interfaces -----------------
        gmsh.option.setNumber("Mesh.MeshSizeMax", size_max)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size_min)
        dist_field = gmsh.model.mesh.field.add("Distance")
        curves = [tag for _, tag in gmsh.model.getEntities(1)]
        gmsh.model.mesh.field.setNumbers(dist_field, "CurvesList", curves)
        gmsh.model.mesh.field.setNumber(dist_field, "Sampling", 100)
        threshold = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold, "InField", dist_field)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMin", size_min)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMax", size_max)
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", size_min)
        gmsh.model.mesh.field.setNumber(threshold, "DistMax", size_min * meshing.refinement_ratio)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

        # --- Extrude one cell in z -> prism cells -------------------------------------------
        occ.extrude(
            [(2, tag) for tag in (*solid_surfaces, *fluid_surfaces)],
            0.0,
            0.0,
            dz,
            numElements=[1],
            recombine=True,
        )
        occ.synchronize()

        solid_volumes: list[int] = []
        fluid_volumes: list[int] = []
        for dim, tag in gmsh.model.getEntities(3):
            volume = occ.getMass(dim, tag)
            if _approx(volume, solid_area * dz):
                solid_volumes.append(tag)
            else:
                fluid_volumes.append(tag)
        if len(solid_volumes) != 1 or len(fluid_volumes) != 1:
            raise MeshGenerationError(
                f"expected one solid and one fluid volume, got solid={solid_volumes}, fluid={fluid_volumes}"
            )

        gmsh.model.addPhysicalGroup(3, solid_volumes, name=SOLID_ZONE)
        gmsh.model.addPhysicalGroup(3, fluid_volumes, name=FLUID_ZONE)

        groups = _classify_boundary_faces(gmsh, geometry)
        for name, tags in groups.items():
            gmsh.model.addPhysicalGroup(2, tags, name=name)

        gmsh.model.mesh.generate(3)

        # --- Stats --------------------------------------------------------------------------
        node_tags, _, _ = gmsh.model.mesh.getNodes()
        solid_types, solid_tags, _ = gmsh.model.mesh.getElements(3, solid_volumes[0])
        fluid_types, fluid_tags, _ = gmsh.model.mesh.getElements(3, fluid_volumes[0])
        cells_solid = int(sum(len(t) for t in solid_tags))
        cells_fluid = int(sum(len(t) for t in fluid_tags))
        element_types = {int(t) for t in (*solid_types, *fluid_types)}
        all_prisms = element_types == {6}  # Gmsh type 6 = 6-node prism

        if cells_solid == 0 or cells_fluid == 0:
            raise MeshGenerationError("mesh generation produced an empty region")

        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.write(str(msh_path))
    except MeshGenerationError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface Gmsh's own error message
        try:
            last_error = gmsh.logger.getLastError()
        except Exception:  # noqa: BLE001
            last_error = ""
        raise MeshGenerationError(f"Gmsh failed: {exc}" + (f" | {last_error}" if last_error else "")) from exc
    finally:
        try:
            gmsh.finalize()
        except Exception:  # noqa: BLE001
            pass

    if not msh_path.exists() or msh_path.stat().st_size == 0:
        raise MeshGenerationError(f"Gmsh did not write {msh_path}")

    return MeshStats(
        cells_total=cells_solid + cells_fluid,
        cells_fluid=cells_fluid,
        cells_solid=cells_solid,
        nodes=int(len(node_tags)),
        all_prisms=bool(all_prisms),
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
